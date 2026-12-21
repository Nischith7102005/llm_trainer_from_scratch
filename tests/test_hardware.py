import math
import time
from types import SimpleNamespace

import pytest
import torch
from fastapi.testclient import TestClient
from PIL import Image

from app import hardware
from app.config import DEFAULT_CONFIG
from app.data import Dataset, TextSource
from app.main import create_app
from app.model import ForgeModel
from app.trainer import Trainer


GIB = 1024 ** 3


def fake_hardware(cores=1, ram=768 * 1024 ** 2, cuda=False, mps=False, gpus=None):
    return {
        'cpu': True, 'cuda': cuda, 'mps': mps, 'auto': 'cuda' if cuda else 'mps' if mps else 'cpu',
        'cpu_info': {'name': 'Test CPU', 'architecture': 'test', 'available_cores': cores, 'logical_cores': cores, 'physical_cores': cores, 'quota': None},
        'memory': {'total': ram, 'available': ram, 'system_total': ram, 'limit': None},
        'gpus': gpus or [], 'gpu_index': gpus[0]['index'] if gpus else None,
        'mps_info': {'name': 'Apple Silicon', 'available': ram, 'total': ram, 'shared_memory': True} if mps else None,
        'tier': 'low' if cores <= 2 or ram < 2 * GIB else 'high' if cores >= 8 and ram >= 8 * GIB else 'balanced',
    }


def wait_for(client, predicate, timeout=20):
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        state = client.get('/api/state').json()
        if predicate(state['training']):
            return state
        time.sleep(.05)
    raise AssertionError(state['training'])


def test_cpu_quota_affinity_and_memory_limits(monkeypatch):
    monkeypatch.setattr(hardware.psutil, 'cpu_count', lambda logical=True: 8 if logical else 4)
    monkeypatch.setattr(hardware.os, 'sched_getaffinity', lambda _: {0, 1, 2, 3}, raising=False)
    monkeypatch.setattr(hardware, 'cpu_name', lambda: 'Potato CPU')
    monkeypatch.setattr(hardware, 'cgroup_limits', lambda: {'cpu_quota': 1.5, 'memory_limit': GIB, 'memory_used': 600 * 1024 ** 2})
    monkeypatch.setattr(hardware.psutil, 'virtual_memory', lambda: SimpleNamespace(total=8 * GIB, available=6 * GIB))
    cpu = hardware.detect_cpu()
    assert cpu['name'] == 'Potato CPU'
    assert cpu['logical_cores'] == 8 and cpu['affinity_cores'] == 4
    assert cpu['available_cores'] == 1 and cpu['quota'] == 1.5
    memory = hardware.detect_memory()
    assert memory['total'] == GIB
    assert memory['available'] == 424 * 1024 ** 2


def test_cpu_plans_scale_and_preserve_explicit_batch():
    low = fake_hardware()
    high = fake_hardware(16, 16 * GIB)
    low_plan = hardware.training_plan(DEFAULT_CONFIG, low)
    high_plan = hardware.training_plan(DEFAULT_CONFIG, high)
    assert low_plan['device'] == 'cpu' and low_plan['cpu_threads'] == 1
    assert low_plan['batch_size'] == low_plan['micro_batch_size'] == 1
    assert low_plan['image_cache_size'] == 8
    assert high_plan['cpu_threads'] == 4 and high_plan['batch_size'] == 8
    assert hardware.training_plan({**DEFAULT_CONFIG, 'preset': 'medium'}, high)['cpu_threads'] == 8
    explicit = hardware.training_plan({**DEFAULT_CONFIG, 'batch_size': 32}, low)
    assert explicit['batch_size'] == 32 and explicit['micro_batch_size'] == 1
    assert explicit['accumulation_steps'] == 32 and not explicit['automatic_batch']


def test_cuda_detection_selects_best_gpu_and_precision(monkeypatch):
    monkeypatch.setattr(hardware, 'detect_cpu', lambda: fake_hardware(8, 16 * GIB)['cpu_info'])
    monkeypatch.setattr(hardware, 'detect_memory', lambda: fake_hardware(8, 16 * GIB)['memory'])
    monkeypatch.setattr(torch.cuda, 'is_available', lambda: True)
    monkeypatch.setattr(torch.cuda, 'device_count', lambda: 2)
    monkeypatch.setattr(torch.cuda, 'get_device_name', lambda index: f'GPU {index}')
    monkeypatch.setattr(torch.cuda, 'get_device_properties', lambda index: SimpleNamespace(major=7 if index == 0 else 8, minor=0, total_memory=(4 if index == 0 else 12) * GIB))
    monkeypatch.setattr(hardware, '_gpu_memory', lambda index: ((4 if index == 0 else 12) * GIB, (2 if index == 0 else 10) * GIB))
    monkeypatch.setattr(torch.backends.mps, 'is_available', lambda: False)
    snapshot = hardware.Hardware().snapshot(force=True)
    assert snapshot['cuda'] and snapshot['auto'] == 'cuda' and snapshot['gpu_index'] == 1
    assert snapshot['name'] == 'GPU 1' and len(snapshot['gpus']) == 2
    plan = hardware.training_plan(DEFAULT_CONFIG, snapshot)
    assert plan['device'] == 'cuda:1' and plan['precision'] == 'bf16'
    assert plan['batch_size'] > 4
    cpu = hardware.training_plan({**DEFAULT_CONFIG, 'device': 'cpu'}, snapshot)
    assert cpu['backend'] == 'cpu' and cpu['precision'] == 'fp32'


def test_mps_detection_and_conservative_plan(monkeypatch):
    monkeypatch.setattr(hardware, 'detect_cpu', lambda: fake_hardware(8, 16 * GIB)['cpu_info'])
    monkeypatch.setattr(hardware, 'detect_memory', lambda: fake_hardware(8, 16 * GIB)['memory'])
    monkeypatch.setattr(torch.cuda, 'is_available', lambda: False)
    monkeypatch.setattr(torch.backends.mps, 'is_available', lambda: True)
    monkeypatch.setattr(torch.mps, 'recommended_max_memory', lambda: 8 * GIB, raising=False)
    snapshot = hardware.Hardware().snapshot(force=True)
    assert snapshot['auto'] == 'mps' and snapshot['mps_info']['shared_memory']
    plan = hardware.training_plan(DEFAULT_CONFIG, snapshot)
    assert plan['device'] == 'mps' and plan['precision'] == 'fp32'
    assert plan['batch_size'] == 8


def test_memory_recovery_preserves_batch_and_falls_back_to_cpu():
    gpu = {'index': 0, 'name': 'GPU', 'total': 4 * GIB, 'available': 4 * GIB, 'capability': [6, 0]}
    info = fake_hardware(4, 8 * GIB, cuda=True, gpus=[gpu])
    config = {**DEFAULT_CONFIG, 'batch_size': 2}
    plan = hardware.training_plan(config, info)
    assert plan['micro_batch_size'] == 2
    reduced = hardware.recovery_plan(plan, config, info, RuntimeError('CUDA out of memory'))
    assert reduced['micro_batch_size'] == 1 and reduced['accumulation_steps'] == 2
    assert reduced['batch_size'] == 2
    fallback = hardware.recovery_plan(reduced, config, info, RuntimeError('CUDA out of memory'))
    assert fallback['backend'] == 'cpu' and fallback['fallback']
    assert fallback['batch_size'] == 2
    assert hardware.recovery_plan(plan, config, info, ValueError('unrelated')) is None
    assert hardware.recovery_plan({**plan, 'micro_batch_size': 1}, {**config, 'device': 'cuda'}, info, RuntimeError('CUDA out of memory')) is None


def test_low_cpu_api_training_and_portable_checkpoint(monkeypatch, tmp_path):
    monkeypatch.setattr(hardware, 'detect_cpu', lambda: fake_hardware()['cpu_info'])
    monkeypatch.setattr(hardware, 'detect_memory', lambda: fake_hardware()['memory'])
    monkeypatch.setattr(hardware, 'detect_gpus', lambda: {'cuda': False, 'mps': False, 'devices': []})
    root = tmp_path / 'low'
    with TestClient(create_app(root)) as client:
        state = client.get('/api/state').json()
        assert state['config']['batch_size'] == 'auto'
        assert state['hardware']['cpu_info']['name'] == 'Test CPU'
        assert state['hardware']['cpu_info']['available_cores'] == 1
        assert state['execution']['batch_size'] == 1 and state['execution']['cpu_threads'] == 1
        assert client.get('/api/hardware').json()['cpu_info']['name'] == 'Test CPU'
        assert client.patch('/api/settings', json={'batch_size': 'auto', 'steps': 2, 'context': 64, 'checkpoint_every': 1}).status_code == 200
        assert client.patch('/api/settings', json={'batch_size': True}).status_code == 400
        assert client.post('/api/upload', files=[('files', ('notes.txt', b'Hello from a potato CPU.\n', 'text/plain'))]).status_code == 200
        assert client.post('/api/training/start').status_code == 200
        state = wait_for(client, lambda t: t['status'] == 'completed')
        assert state['training']['step'] == 2 and state['training']['tokens'] > 0
        assert state['execution']['device'] == 'cpu'
        checkpoint = torch.load(root / 'checkpoints' / 'latest.pt', map_location='cpu', weights_only=False)
        assert all(value.device.type == 'cpu' for value in checkpoint['model_state'].values())
        assert all(value.device.type == 'cpu' for entry in checkpoint['optimizer_state']['state'].values() for value in entry.values() if isinstance(value, torch.Tensor))
        assert client.post('/api/chat', json={'prompt': 'Hello', 'max_tokens': 3}).status_code == 200


def test_unavailable_saved_device_does_not_prevent_startup(monkeypatch, tmp_path):
    monkeypatch.setattr(hardware, 'detect_gpus', lambda: {'cuda': False, 'mps': False, 'devices': []})
    root = tmp_path / 'moved'
    with TestClient(create_app(root)) as first:
        assert first.patch('/api/settings', json={'device': 'cuda'}).status_code == 200
    with TestClient(create_app(root)) as second:
        state = second.get('/api/state').json()
        assert state['config']['device'] == 'cuda'
        assert state['execution']['backend'] == 'cpu' and state['execution']['unavailable']
        assert 'Choose Auto or CPU' in state['execution']['note']


def test_gradient_accumulation_matches_full_batch(tmp_path):
    text = tmp_path / 'notes.txt'
    text.write_text('A short file. ' * 10)
    files = [{'kind': 'text', 'path': 'notes.txt', 'name': 'notes.txt'}]
    config = {**DEFAULT_CONFIG, 'context': 64, 'batch_size': 4}
    results = []
    for micro in (1, 4):
        torch.manual_seed(42)
        model = ForgeModel('tiny', 64)
        optimizer = torch.optim.AdamW(model.parameters(), lr=.001, weight_decay=.01)
        dataset = Dataset(tmp_path, files, 42)
        plan = {**hardware.training_plan(config, fake_hardware(4, 8 * GIB)), 'micro_batch_size': micro}
        loss, tokens = Trainer._training_step(model, optimizer, dataset, 0, config, plan, None)
        results.append((loss, tokens, model))
    assert results[0][1] == results[1][1]
    assert math.isclose(results[0][0], results[1][0], rel_tol=1e-6, abs_tol=1e-6)
    for (name, value), (_, other) in zip(results[0][2].state_dict().items(), results[1][2].state_dict().items()):
        assert torch.allclose(value, other, atol=1e-6, rtol=1e-5), name


def test_dataset_streams_large_text_and_bounds_image_cache(tmp_path):
    large = tmp_path / 'large.txt'
    large.write_text('Hello world. ' * 10000)
    dataset = Dataset(tmp_path, [{'kind': 'text', 'path': 'large.txt', 'name': 'large.txt'}], 42, text_cache_bytes=0)
    assert isinstance(dataset.texts[0], TextSource)
    x, y, images, tokens = dataset.batch(0, 2, 64, torch.device('cpu'), compact=True)
    assert x.shape == y.shape == (2, 64) and images is None and tokens == 128
    for index in range(3):
        Image.new('RGB', (8, 8), (index * 50, 0, 0)).save(tmp_path / f'{index}.png')
    images = Dataset(tmp_path, [{'kind': 'image', 'path': f'{index}.png', 'name': f'{index}.png', 'caption': 'Hi'} for index in range(3)], 42, image_cache_size=1)
    for index in (0, 1, 0, 2):
        images._image(tmp_path / f'{index}.png')
        assert len(images.image_cache) <= 1
    x, y, image, tokens = images.batch(0, 1, 64, torch.device('cpu'), compact=True)
    assert x.shape == y.shape == (1, 3) and image.shape == (1, 3, 32, 32) and tokens == 3


NVIDIA_SMI = """==============NVSMI LOG==============
Timestamp                                 : Sun Dec 21 16:20:01 2026
Driver Version                            : 560.94
CUDA Version                              : 12.6
Attached GPUs                             : 2
GPU 00000000:01:00.0
    Product Name                          : NVIDIA GeForce RTX 3060
GPU 00000000:02:00.0
    Product Name                          : NVIDIA GeForce GTX 1650
"""


def test_nvidia_driver_parsing_and_gpu_hints():
    driver = hardware.parse_nvidia_smi(NVIDIA_SMI)
    assert driver == {'driver': '560.94', 'cuda': '12.6', 'gpus': ['NVIDIA GeForce RTX 3060', 'NVIDIA GeForce GTX 1650']}
    assert hardware.parse_nvidia_smi('NVIDIA-SMI has failed') is None
    cpu_build = {'version': '2.16.0+cpu', 'cuda': None, 'hip': None}
    hint = hardware.gpu_hint(cpu_build, driver, False, 'Windows')
    assert 'NVIDIA GeForce RTX 3060, NVIDIA GeForce GTX 1650' in hint and '2.16.0+cpu' in hint and 'run.bat --cuda' in hint
    assert './run.sh --cuda' in hardware.gpu_hint(cpu_build, driver, False, 'Linux')
    old_driver = hardware.gpu_hint({'version': '2.16.0+cu128', 'cuda': '12.8', 'hip': None}, driver, False, 'Windows')
    assert 'built for CUDA 12.8' in old_driver and 'only supports CUDA 12.6' in old_driver
    other = hardware.gpu_hint({'version': '2.16.0+cu126', 'cuda': '12.6', 'hip': None}, driver, False, 'Windows')
    assert 'could not be initialized' in other
    assert hardware.gpu_hint(cpu_build, driver, True) is None, 'nothing to explain when CUDA works'
    assert hardware.gpu_hint(cpu_build, None, False) is None, 'nothing to explain without an NVIDIA driver'


def test_cpu_only_build_with_nvidia_gpu_is_explained_everywhere(monkeypatch, tmp_path):
    monkeypatch.setattr(hardware, 'detect_gpus', lambda: {'cuda': False, 'mps': False, 'devices': []})
    monkeypatch.setattr(hardware, 'detect_nvidia_driver', lambda: {'driver': '560.94', 'cuda': '12.6', 'gpus': ['NVIDIA GeForce RTX 3060']})
    monkeypatch.setattr(hardware, 'torch_build', lambda: {'version': '2.16.0+cpu', 'cuda': None, 'hip': None})
    monkeypatch.setattr(hardware.platform, 'system', lambda: 'Windows')
    with TestClient(create_app(tmp_path / 'data')) as client:
        detected = client.get('/api/hardware').json()
        assert detected['cuda'] is False and detected['torch']['version'] == '2.16.0+cpu'
        assert detected['nvidia_driver']['gpus'] == ['NVIDIA GeForce RTX 3060']
        assert 'run.bat --cuda' in detected['hint']
        state = client.get('/api/state').json()
        assert any(event['kind'] == 'warning' and event['message'] == detected['hint'] for event in state['events'])
        assert 'unavailable' not in state['execution'], 'Auto still trains on the CPU without complaint'
        assert client.patch('/api/settings', json={'device': 'cuda'}).status_code == 200
        execution = client.get('/api/state').json()['execution']
        assert execution['unavailable'] and execution['backend'] == 'cpu'
        assert 'CUDA is not available here' in execution['note'] and 'run.bat --cuda' in execution['note']
    with TestClient(create_app(tmp_path / 'data')) as client:
        events = client.get('/api/state').json()['events']
        assert sum(event['message'] == client.get('/api/hardware').json()['hint'] for event in events) == 1, 'the warning is not repeated on every start'
