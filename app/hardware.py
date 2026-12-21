"""Hardware discovery and conservative, adaptive training plans.

Discovery is local and never requires a GPU. CPU quotas and memory limits are
honored when running in containers as well as on bare metal.
"""

from __future__ import annotations

import math
import os
import platform
import shutil
import subprocess
import threading
import time
from pathlib import Path
from typing import Any

import psutil
import torch

GIB = 1024 ** 3


def _read(path: Path) -> str | None:
    try:
        return path.read_text().strip()
    except (OSError, UnicodeError):
        return None


def _number(value: str | None) -> int | None:
    try:
        number = int(value) if value else None
    except (TypeError, ValueError):
        return None
    # Very large v1 sentinel values are effectively unlimited.
    return number if number is not None and 0 < number < 2 ** 60 else None


def _cgroup_paths() -> tuple[list[Path], list[Path], list[Path]]:
    """Return v2, v1 CPU and v1 memory paths, including their ancestors."""
    base = Path('/sys/fs/cgroup')
    v2: list[Path] = []
    cpu: list[Path] = []
    memory: list[Path] = []
    entries = _read(Path('/proc/self/cgroup')) or ''
    for line in entries.splitlines():
        parts = line.split(':', 2)
        if len(parts) != 3:
            continue
        _, controllers, group = parts
        if not group.startswith('/') or '..' in Path(group).parts:
            continue
        if not controllers:
            v2.append(base / group.lstrip('/'))
        else:
            names = controllers.split(',')
            if 'cpu' in names:
                cpu.append(base / 'cpu' / group.lstrip('/'))
            if 'memory' in names:
                memory.append(base / 'memory' / group.lstrip('/'))
    # Some v1 mounts use cpu,cpuacct and some environments expose v2 at root.
    for path in (base / 'cpu,cpuacct', base / 'cpuacct,cpu'):
        if path.is_dir() and not cpu:
            cpu.append(path)
    if not v2:
        v2.append(base)
    if not cpu and (base / 'cpu').is_dir():
        cpu.append(base / 'cpu')
    if not memory and (base / 'memory').is_dir():
        memory.append(base / 'memory')

    def ancestors(paths: list[Path], boundary: Path) -> list[Path]:
        found = []
        for path in paths:
            while path != boundary.parent and (path == boundary or boundary in path.parents):
                if path not in found:
                    found.append(path)
                if path == boundary:
                    break
                path = path.parent
        return found

    return ancestors(v2, base), ancestors(cpu, base), ancestors(memory, base)


def cgroup_limits() -> dict[str, Any]:
    v2, cpu, memory = _cgroup_paths()
    quotas = []
    limits = []
    usage = []
    for path in v2:
        parts = (_read(path / 'cpu.max') or '').split()
        if len(parts) == 2 and parts[0] != 'max':
            quota, period = _number(parts[0]), _number(parts[1])
            if quota and period:
                quotas.append(quota / period)
        limit = _number(_read(path / 'memory.max'))
        if limit:
            limits.append(limit)
        used = _number(_read(path / 'memory.current'))
        stats = _read(path / 'memory.stat') or ''
        reclaimable = next((_number(line.split()[1]) for line in stats.splitlines() if len(line.split()) == 2 and line.split()[0] == 'inactive_file'), None)
        if used is not None:
            usage.append((limit, used, reclaimable or 0))
    for path in cpu:
        quota = _number(_read(path / 'cpu.cfs_quota_us'))
        period = _number(_read(path / 'cpu.cfs_period_us'))
        if quota and period:
            quotas.append(quota / period)
    for path in memory:
        limit = _number(_read(path / 'memory.limit_in_bytes'))
        if limit:
            limits.append(limit)
        used = _number(_read(path / 'memory.usage_in_bytes'))
        stats = _read(path / 'memory.stat') or ''
        values = {parts[0]: _number(parts[1]) for line in stats.splitlines() if len(parts := line.split()) == 2}
        reclaimable = values.get('total_inactive_file') or values.get('inactive_file') or 0
        if used is not None:
            usage.append((limit, used, reclaimable))
    limit = min(limits) if limits else None
    matching = [item for item in usage if item[0] == limit] if limit else []
    used = max((item[1] for item in matching), default=None)
    reclaimable = max((item[2] for item in matching if item[1] == used), default=0)
    return {'cpu_quota': min(quotas) if quotas else None, 'memory_limit': limit, 'memory_used': used, 'memory_reclaimable': reclaimable}


def cpu_name() -> str:
    if platform.system() == 'Linux':
        try:
            for line in Path('/proc/cpuinfo').read_text().splitlines():
                if ':' not in line:
                    continue
                key, value = line.split(':', 1)
                if key.strip().lower() in ('model name', 'hardware', 'processor') and value.strip():
                    if key.strip().lower() == 'processor' and value.strip().isdigit():
                        continue
                    return value.strip()
        except (OSError, UnicodeError):
            pass
    if platform.system() == 'Darwin':
        try:
            result = subprocess.run(['sysctl', '-n', 'machdep.cpu.brand_string'], capture_output=True, text=True, timeout=2, check=False)
            if result.returncode == 0 and result.stdout.strip():
                return result.stdout.strip()
        except (OSError, subprocess.TimeoutExpired):
            pass
    if platform.system() == 'Windows':
        # platform.processor() only gives "Intel64 Family 6 Model 142 ..."; the
        # registry holds the marketing name without spawning wmic/PowerShell.
        try:
            import winreg
            with winreg.OpenKey(winreg.HKEY_LOCAL_MACHINE, r'HARDWARE\DESCRIPTION\System\CentralProcessor\0') as key:
                value, _ = winreg.QueryValueEx(key, 'ProcessorNameString')
            if isinstance(value, str) and value.strip():
                return ' '.join(value.split())
        except (ImportError, OSError):
            pass
    return platform.processor() or platform.machine() or 'CPU'


def detect_cpu() -> dict[str, Any]:
    try:
        logical = psutil.cpu_count(logical=True) or os.cpu_count() or 1
        physical = psutil.cpu_count(logical=False)
    except (OSError, NotImplementedError, psutil.Error):
        logical, physical = os.cpu_count() or 1, None
    affinity = None
    try:
        affinity = len(os.sched_getaffinity(0))
    except (AttributeError, OSError):
        try:
            affinity = len(psutil.Process().cpu_affinity())
        except (AttributeError, OSError, NotImplementedError, psutil.Error):
            pass
    limits = cgroup_limits()
    available = min(logical, affinity or logical)
    if limits['cpu_quota'] is not None:
        available = min(available, max(1, math.floor(limits['cpu_quota'])))
    try:
        capability = torch.backends.cpu.get_cpu_capability() if hasattr(torch.backends.cpu, 'get_cpu_capability') else None
    except Exception:
        capability = None
    return {
        'name': cpu_name(), 'architecture': platform.machine() or 'unknown',
        'logical_cores': logical, 'physical_cores': physical, 'affinity_cores': affinity,
        'available_cores': max(1, available), 'quota': limits['cpu_quota'], 'torch_capability': capability,
    }


def detect_memory() -> dict[str, Any]:
    try:
        memory = psutil.virtual_memory()
        system_total, available = int(memory.total), int(memory.available)
    except (OSError, psutil.Error):
        system_total, available = 0, 0
    limits = cgroup_limits()
    limit, used = limits['memory_limit'], limits['memory_used']
    reclaimable = limits.get('memory_reclaimable') or 0
    total = min(system_total, limit) if limit and system_total else limit or system_total
    if limit:
        cgroup_available = max(0, limit - max(0, (used or 0) - reclaimable))
        available = min(available, cgroup_available) if system_total else cgroup_available
    return {'total': int(total), 'available': int(available), 'system_total': int(system_total), 'limit': limit}


def _gpu_memory(index: int) -> tuple[int | None, int | None]:
    try:
        free, total = torch.cuda.mem_get_info(index)
        return int(total), int(free)
    except Exception:
        return None, None


def detect_gpus() -> dict[str, Any]:
    cuda = False
    devices = []
    try:
        cuda = bool(torch.cuda.is_available())
        if cuda:
            try:
                count = torch.cuda.device_count()
            except Exception:
                count = 1
            for index in range(count):
                try:
                    name = torch.cuda.get_device_name(index) or f'CUDA GPU {index}'
                except Exception:
                    name = f'CUDA GPU {index}'
                try:
                    props = torch.cuda.get_device_properties(index)
                except Exception:
                    props = None
                total, free = _gpu_memory(index)
                capability = (int(getattr(props, 'major', 0)), int(getattr(props, 'minor', 0)))
                devices.append({'index': index, 'name': name, 'total': total if total is not None else int(getattr(props, 'total_memory', 0)), 'available': free, 'capability': list(capability), 'backend': 'cuda'})
    except Exception:
        cuda = False
    cuda = cuda and bool(devices)
    mps = False
    try:
        mps = bool(hasattr(torch.backends, 'mps') and torch.backends.mps.is_available())
    except Exception:
        pass
    return {'cuda': cuda, 'mps': mps, 'devices': devices}


def nvidia_smi_path() -> str | None:
    found = shutil.which('nvidia-smi')
    if found:
        return found
    if platform.system() == 'Windows':
        # Drivers put nvidia-smi.exe in System32; very old ones used the NVSMI folder.
        for candidate in (
            Path(os.environ.get('SystemRoot', r'C:\Windows')) / 'System32' / 'nvidia-smi.exe',
            Path(os.environ.get('ProgramFiles', r'C:\Program Files')) / 'NVIDIA Corporation' / 'NVSMI' / 'nvidia-smi.exe',
        ):
            if candidate.exists():
                return str(candidate)
    return None


def parse_nvidia_smi(text: str) -> dict[str, Any] | None:
    """Parse ``nvidia-smi -q``: driver version, newest supported CUDA version, GPU names."""
    driver: dict[str, Any] = {'driver': None, 'cuda': None, 'gpus': []}
    for line in text.splitlines():
        if ':' not in line:
            continue
        key, value = line.split(':', 1)
        key, value = key.strip().lower(), value.strip()
        if key == 'driver version' and value:
            driver['driver'] = value
        elif key == 'cuda version' and value and value[0].isdigit():
            driver['cuda'] = value
        elif key == 'product name' and value:
            driver['gpus'].append(value)
    return driver if driver['gpus'] or driver['driver'] else None


def detect_nvidia_driver() -> dict[str, Any] | None:
    """Ask the NVIDIA driver about installed GPUs, independently of the PyTorch build."""
    binary = nvidia_smi_path()
    if not binary:
        return None
    try:
        result = subprocess.run([binary, '-q'], capture_output=True, text=True, timeout=15, check=False)
    except (OSError, subprocess.TimeoutExpired):
        return None
    return parse_nvidia_smi(result.stdout) if result.returncode == 0 else None


def torch_build() -> dict[str, Any]:
    version = getattr(torch, 'version', None)
    return {'version': str(torch.__version__), 'cuda': getattr(version, 'cuda', None), 'hip': getattr(version, 'hip', None)}


def _version_tuple(value: str | None) -> tuple[int, ...] | None:
    try:
        return tuple(int(part) for part in str(value).split('.')[:2]) if value else None
    except ValueError:
        return None


def gpu_hint(build: dict[str, Any], driver: dict[str, Any] | None, cuda_available: bool, system: str | None = None) -> str | None:
    """Explain why an installed NVIDIA GPU cannot be used, with the command that fixes it."""
    if cuda_available or not driver:
        return None
    system = system or platform.system()
    gpus = ', '.join(driver.get('gpus') or []) or 'An NVIDIA GPU'
    command = 'run.bat --cuda' if system == 'Windows' else './run.sh --cuda'
    if not build.get('cuda'):
        return (f"{gpus} is installed, but this PyTorch build ({build['version']}) has no CUDA support, so training runs on the CPU. "
                f"Stop Forge and run {command} to install the CUDA build of PyTorch.")
    driver_cuda, build_cuda = _version_tuple(driver.get('cuda')), _version_tuple(build.get('cuda'))
    if driver_cuda and build_cuda and driver_cuda < build_cuda:
        return (f"PyTorch {build['version']} was built for CUDA {build['cuda']}, but the NVIDIA driver ({driver.get('driver') or 'unknown version'}) "
                f"only supports CUDA {driver.get('cuda')}. Update the driver at nvidia.com/drivers and restart Forge.")
    return (f"PyTorch {build['version']} has CUDA {build.get('cuda')} support and {gpus} is installed, but CUDA could not be initialized. "
            "The GPU may be too old for this PyTorch build or in use by another program; check nvidia-smi and restart Forge.")


class Hardware:
    def __init__(self):
        self.cpu = detect_cpu()
        self.gpus = detect_gpus()
        self.build = torch_build()
        # Only ask the driver when PyTorch cannot see a GPU: that is the case worth explaining.
        self.driver = detect_nvidia_driver() if not self.gpus['cuda'] else None
        self.hint = gpu_hint(self.build, self.driver, self.gpus['cuda'])
        self._lock = threading.Lock()
        self._snapshot: dict[str, Any] | None = None
        self._updated = 0.0

    def snapshot(self, force: bool = False) -> dict[str, Any]:
        with self._lock:
            if not force and self._snapshot is not None and time.monotonic() - self._updated < 3:
                return self._snapshot
            memory = detect_memory()
            devices = []
            for original in self.gpus['devices']:
                gpu = original.copy()
                total, available = _gpu_memory(gpu['index'])
                if total:
                    gpu['total'] = total
                if available is not None:
                    gpu['available'] = available
                devices.append(gpu)
            mps_memory = None
            if self.gpus['mps']:
                try:
                    value = int(torch.mps.recommended_max_memory())
                    mps_memory = value if value > 0 else None
                except (RuntimeError, OSError, AttributeError, ValueError):
                    pass
            auto = 'cuda' if self.gpus['cuda'] else 'mps' if self.gpus['mps'] else 'cpu'
            selected = max(devices, key=lambda gpu: (gpu['available'] if gpu['available'] is not None else gpu['total'] or 0, -gpu['index'])) if devices else None
            name = selected['name'] if selected else 'Apple Silicon' if self.gpus['mps'] else self.cpu['name']
            mps_info = {'name': 'Apple Silicon', 'available': mps_memory if mps_memory is not None else memory['available'], 'total': mps_memory if mps_memory is not None else memory['total'], 'shared_memory': True, 'backend': 'mps'} if self.gpus['mps'] else None
            self._snapshot = {
                'cpu': True, 'cuda': self.gpus['cuda'], 'mps': self.gpus['mps'], 'auto': auto, 'name': name,
                'cpu_name': self.cpu['name'], 'gpu_name': selected['name'] if selected else 'Apple Silicon' if self.gpus['mps'] else None,
                'cpu_info': self.cpu.copy(), 'memory': memory, 'gpus': devices, 'gpu': selected or mps_info,
                'gpu_index': selected['index'] if selected else None, 'mps_info': mps_info,
                'threads': torch.get_num_threads(), 'tier': tier(self.cpu, memory),
                'torch': self.build, 'nvidia_driver': self.driver, 'hint': self.hint,
            }
            self._updated = time.monotonic()
            return self._snapshot


def tier(cpu: dict[str, Any], memory: dict[str, Any]) -> str:
    available = memory.get('available') or 0
    cores = cpu.get('available_cores', 1)
    if cores <= 2 or available < 2 * GIB:
        return 'low'
    if cores >= 8 and available >= 8 * GIB:
        return 'high'
    return 'balanced'


def resolve_device(requested: str, hardware: dict[str, Any]) -> tuple[str, int | None]:
    backend = hardware['auto'] if requested == 'auto' else requested
    if backend not in ('cpu', 'cuda', 'mps') or not hardware.get(backend, False):
        raise ValueError(f'{backend.upper()} is not available on this machine. Choose Auto or CPU.')
    return backend, hardware.get('gpu_index') if backend == 'cuda' else None


def device_string(backend: str, index: int | None = None) -> str:
    return f'cuda:{index}' if backend == 'cuda' and index is not None else backend


def cpu_threads(cpu: dict[str, Any], preset: str, backend: str) -> int:
    cores = max(1, cpu.get('available_cores', 1))
    if backend != 'cpu':
        return min(4, max(1, cores // 2))
    if cores <= 2:
        return 1
    if cores <= 4:
        return 2
    return min(8 if preset != 'tiny' else 4, max(2, cores // 2))


def _gpu_budget(hardware: dict[str, Any], backend: str, index: int | None) -> int:
    if backend == 'cuda':
        gpu = next((item for item in hardware.get('gpus', []) if item['index'] == index), {})
        available = gpu.get('available')
        return available if available is not None else gpu.get('total') or 0
    if backend == 'mps':
        available = (hardware.get('mps_info') or {}).get('available')
        return available if available is not None else 0
    return hardware.get('memory', {}).get('available') or 0


def training_plan(config: dict[str, Any], hardware: dict[str, Any], forced: str | None = None) -> dict[str, Any]:
    requested = config.get('device', 'auto')
    backend, index = resolve_device(forced or requested, hardware)
    cpu = hardware.get('cpu_info', {'available_cores': 1})
    memory = hardware.get('memory', {})
    preset = config.get('preset', 'tiny')
    context = config.get('context', 128)
    budget = _gpu_budget(hardware, backend, index)
    available_ram = memory.get('available') or 0
    threads = cpu_threads(cpu, preset, backend)
    level = hardware.get('tier') or tier(cpu, memory)
    if backend == 'cuda':
        if budget < 2 * GIB:
            automatic = 2
        elif budget < 4 * GIB:
            automatic = 4
        elif budget < 8 * GIB:
            automatic = 8
        elif budget < 16 * GIB:
            automatic = 16
        else:
            automatic = 32
    elif backend == 'mps':
        automatic = 2 if budget < 4 * GIB else 4 if budget < 8 * GIB else 8
    else:
        cores = cpu.get('available_cores', 1)
        if cores <= 1 or available_ram < 1536 * 1024 ** 2:
            automatic = 1
        elif cores <= 2 or available_ram < 4 * GIB:
            automatic = 2
        elif cores <= 4 or available_ram < 8 * GIB:
            automatic = 4
        else:
            automatic = 8
    if preset != 'tiny' and backend != 'cuda':
        automatic = min(automatic, 4 if preset == 'small' else 2)
    if context >= 512:
        automatic = min(automatic, 8)
    setting = config.get('batch_size', 'auto')
    automatic_batch = setting == 'auto'
    batch = automatic if automatic_batch else int(setting)
    micro = batch
    # Leave room for the PyTorch runtime, optimizer, gradients and activations.
    if backend == 'cpu':
        if available_ram < 1536 * 1024 ** 2:
            micro = min(micro, 1)
        elif available_ram < 3 * GIB:
            micro = min(micro, 2)
        elif available_ram < 6 * GIB:
            micro = min(micro, 4)
        else:
            micro = min(micro, 8)
        if preset == 'medium' and available_ram < 4 * GIB:
            micro = min(micro, 1)
    elif budget < 2 * GIB:
        micro = min(micro, 2)
    elif budget < 4 * GIB:
        micro = min(micro, 4)
    elif budget < 8 * GIB:
        micro = min(micro, 8)
    if context >= 512:
        micro = min(micro, 4 if backend == 'cpu' else 8)
    if preset == 'medium' and context >= 256:
        micro = min(micro, 2 if backend == 'cpu' else 4)
    micro = max(1, micro)
    precision = 'fp32'
    if backend == 'cuda':
        gpu = next((item for item in hardware.get('gpus', []) if item['index'] == index), {})
        capability = tuple(gpu.get('capability') or ())
        if capability >= (8, 0):
            precision = 'bf16'
        elif capability >= (7, 0):
            precision = 'fp16'
    gpu_name = None
    if backend == 'cuda':
        gpu_name = next((item.get('name') for item in hardware.get('gpus', []) if item['index'] == index), None)
    elif backend == 'mps':
        gpu_name = 'Apple Silicon'
    recommended = 'tiny' if level == 'low' or available_ram < 4 * GIB else 'small' if level == 'balanced' else 'medium'
    if backend == 'cuda' and budget >= 8 * GIB and available_ram >= 4 * GIB:
        recommended = 'small' if budget < 16 * GIB else 'medium'
    return {
        'device': device_string(backend, index), 'backend': backend, 'gpu_index': index, 'gpu_name': gpu_name,
        'requested_device': requested, 'cpu_threads': threads, 'batch_size': batch, 'micro_batch_size': micro,
        'accumulation_steps': math.ceil(batch / micro), 'precision': precision, 'automatic_batch': automatic_batch,
        'image_cache_size': 8 if available_ram < 1536 * 1024 ** 2 else 32 if available_ram < 4 * GIB else 128,
        'text_cache_bytes': 2 * 1024 ** 2 if available_ram < 1536 * 1024 ** 2 else 8 * 1024 ** 2 if available_ram < 4 * GIB else 16 * 1024 ** 2,
        'tier': level, 'recommended_preset': recommended, 'fallback': forced == 'cpu' and requested == 'auto',
        'config_key': [preset, context, setting, requested],
    }


def is_device_error(exc: BaseException) -> bool:
    message = str(exc).lower()
    return any(value in message for value in ('not implemented for the mps', 'not currently implemented for the mps', 'no kernel image', 'cuda driver', 'cuda error', 'mps backend', 'not compiled with cuda', 'invalid device ordinal'))


def recovery_plan(plan: dict[str, Any], config: dict[str, Any], hardware: dict[str, Any], exc: BaseException) -> dict[str, Any] | None:
    if is_out_of_memory(exc):
        if plan['micro_batch_size'] > 1:
            retry = {**plan, 'micro_batch_size': max(1, plan['micro_batch_size'] // 2)}
            retry['accumulation_steps'] = math.ceil(retry['batch_size'] / retry['micro_batch_size'])
            retry['note'] = 'Memory pressure detected; using a smaller microbatch while keeping the requested batch size.'
            return retry
        if plan['backend'] in ('cuda', 'mps') and config.get('device') == 'auto':
            retry = training_plan(config, hardware, 'cpu')
            retry['note'] = 'GPU memory was insufficient; automatically switched to CPU without losing progress.'
            return retry
    elif is_device_error(exc) and plan['backend'] in ('cuda', 'mps') and config.get('device') == 'auto':
        retry = training_plan(config, hardware, 'cpu')
        retry['note'] = 'The GPU backend could not run this operation; automatically switched to CPU without losing progress.'
        return retry
    return None


def configure_torch(threads: int) -> None:
    torch.set_num_threads(max(1, threads))
    # Inter-op parallelism adds overhead for this small, sequential model. PyTorch
    # only allows setting it once, before any inter-op work, so tolerate a host
    # that has already initialized its global runtime.
    try:
        if torch.get_num_interop_threads() != 1:
            torch.set_num_interop_threads(1)
    except RuntimeError:
        pass


def is_out_of_memory(exc: BaseException) -> bool:
    if isinstance(exc, (MemoryError, torch.OutOfMemoryError)):
        return True
    message = str(exc).lower()
    return any(value in message for value in ('out of memory', 'outofmemory', 'cannot allocate memory', "can't allocate memory", 'not enough memory', 'failed to allocate', 'memory allocation failed'))


def clear_device(backend: str) -> None:
    try:
        if backend == 'cuda' and torch.cuda.is_available():
            torch.cuda.empty_cache()
        elif backend == 'mps' and hasattr(torch.mps, 'empty_cache'):
            torch.mps.empty_cache()
    except (RuntimeError, OSError, AttributeError):
        pass
