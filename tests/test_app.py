import io
import time
from pathlib import Path

import gguf
import pytest
import torch
from fastapi.testclient import TestClient
from PIL import Image

from app.data import Dataset
from app.main import create_app
from app.model import BOS, EOS, IMAGE_TOKENS, ForgeModel, byte_token_strings


@pytest.fixture()
def client(tmp_path):
    app = create_app(tmp_path / 'data')
    with TestClient(app) as test_client:
        yield test_client


def upload_text(client, name='notes.txt', content='Hello from Forge.\nThis is a tiny model trained from scratch.\n'):
    return client.post('/api/upload', files=[('files', (name, content.encode(), 'text/plain'))])


def wait_for(client, predicate, timeout=20):
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        state = client.get('/api/state').json()
        if predicate(state['training']):
            return state
        time.sleep(.05)
    raise AssertionError(f'Training did not reach expected state: {state["training"]}')


def test_empty_state_and_static(client):
    assert client.get('/').status_code == 200
    assert 'Your data. Your model.' in client.get('/static/app.js').text
    state = client.get('/api/state').json()
    assert state['training']['status'] == 'idle'
    assert state['files'] == []
    assert state['parameters'] > 0
    assert client.get('/api/health').json()['status'] == 'ok'


def test_upload_validation_and_caption(client):
    assert upload_text(client).status_code == 200
    assert upload_text(client).json()['added'] == []
    assert client.post('/api/upload', files=[('files', ('bad.exe', b'bad', 'application/octet-stream'))]).status_code == 400
    assert client.post('/api/upload', files=[('files', ('bad.png', b'not an image', 'image/png'))]).status_code == 400
    assert upload_text(client, 'empty.txt', '  ').status_code == 400
    image = io.BytesIO()
    Image.new('RGB', (48, 48), 'red').save(image, format='PNG')
    response = client.post('/api/upload', files=[('files', ('cat.png', image.getvalue(), 'image/png')), ('files', ('cat.caption.txt', b'A red square.', 'text/plain'))])
    assert response.status_code == 200
    state = client.get('/api/state').json()
    record = next(f for f in state['files'] if f['name'] == 'cat.png')
    assert record['caption'] == 'A red square.'
    assert record['caption_source'] == 'sidecar'
    assert client.get(f'/api/files/{record["id"]}/preview?thumbnail=true').status_code == 200
    assert client.patch(f'/api/files/{record["id"]}', json={'caption':'A bright red square.'}).status_code == 200
    assert client.get('/api/state').json()['files'][-2]['caption_source'] in ('manual', 'sidecar')
    assert client.delete(f'/api/files/{record["id"]}').status_code == 200


def test_training_export_and_persistence(client, tmp_path):
    assert upload_text(client).status_code == 200
    assert client.patch('/api/settings', json={'steps':3,'batch_size':1,'context':64,'checkpoint_every':2,'device':'cpu'}).status_code == 200
    assert client.post('/api/training/start').status_code == 200
    state = wait_for(client, lambda t: t['status'] == 'completed')
    assert state['training']['step'] == 3
    assert state['training']['tokens'] > 0
    assert len(state['metrics']) == 3
    assert (tmp_path / 'data' / 'checkpoints' / 'latest.pt').exists()
    assert client.patch('/api/settings', json={'preset':'small'}).status_code == 400
    response = client.post('/api/export')
    assert response.status_code == 200, response.text
    export = response.json()
    path = tmp_path / 'data' / 'exports' / f'{export["id"]}.gguf'
    assert path.exists()
    assert path.read_bytes()[:4] == b'GGUF'
    reader = gguf.GGUFReader(path)
    assert reader.fields['general.architecture'].parts[-1].tobytes().decode() == 'llama'
    names = {tensor.name for tensor in reader.tensors}
    assert {'token_embd.weight', 'output.weight', 'blk.0.attn_q.weight'} <= names
    assert client.get(f'/api/exports/{export["id"]}/download').status_code == 200
    assert client.post('/api/export').json()['id'] == export['id']
    assert client.post('/api/chat', json={'prompt':'Hello','max_tokens':5}).status_code == 200
    assert len(client.get('/api/state').json()['chat']) == 2
    assert client.post('/api/training/reset').status_code == 200
    state = client.get('/api/state').json()
    assert state['training']['step'] == 0
    assert len(state['files']) == 1
    assert len(state['exports']) == 1


def test_pause_and_resume(client):
    upload_text(client)
    client.patch('/api/settings', json={'steps':100,'batch_size':1,'context':64,'checkpoint_every':50,'device':'cpu'})
    client.post('/api/training/start')
    wait_for(client, lambda t: t['step'] >= 1)
    client.post('/api/training/pause')
    state = wait_for(client, lambda t: t['status'] == 'paused')
    step = state['training']['step']
    assert step >= 1
    assert state['training']['checkpoint_step'] == step
    client.patch('/api/settings', json={'steps':step + 2})
    client.post('/api/training/start')
    state = wait_for(client, lambda t: t['status'] == 'completed')
    assert state['training']['step'] == step + 2


def test_state_survives_restart(tmp_path):
    root = tmp_path / 'persistent'
    with TestClient(create_app(root)) as first:
        upload_text(first)
        first.patch('/api/project', json={'name':'Persistent model'})
        first.patch('/api/settings', json={'steps':2,'context':64,'batch_size':1,'checkpoint_every':1})
        first.post('/api/training/start')
        wait_for(first, lambda t: t['status'] == 'completed')
    with TestClient(create_app(root)) as second:
        state = second.get('/api/state').json()
        assert state['project']['name'] == 'Persistent model'
        assert state['training']['status'] == 'completed'
        assert state['training']['step'] == 2
        assert len(state['files']) == 1
        assert len(state['metrics']) == 2


def test_model_and_dataset(tmp_path):
    model = ForgeModel('tiny', 64)
    assert model(torch.tensor([[BOS, 72, 105]])).shape == (1, 3, 259)
    assert model(torch.tensor([[BOS, 72, 105]]), torch.zeros(1, 3, 32, 32)).shape == (1, 3 + IMAGE_TOKENS, 259)
    tokens = byte_token_strings()
    assert len(tokens) == len(set(tokens)) == 259
    assert tokens[65] == 'A'
    assert tokens[32] == 'Ġ'
    assert tokens[EOS] == '</s>'
    text = tmp_path / 'text.txt'
    text.write_text('Hello world. ' * 100)
    dataset = Dataset(tmp_path, [{'kind':'text','path':'text.txt','name':'text.txt'}], 42)
    x, y, images, tokens = dataset.batch(0, 2, 64, torch.device('cpu'))
    assert x.shape == y.shape == (2, 64)
    assert images is None and tokens > 0
    assert int(y[0, -1]) != -100
