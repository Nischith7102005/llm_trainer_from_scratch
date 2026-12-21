"""Start Forge locally. The default address is http://localhost:3000.

    python run.py                  # first run: creates .venv and installs dependencies
    python run.py --port 8080
    python run.py --setup-only     # prepare .venv without starting the server
    python run.py --cuda           # (re)install the CUDA build of PyTorch for an NVIDIA GPU
    python run.py --no-venv        # use the current interpreter (dependencies already installed)

This file is the single entry point on Windows, macOS, and Linux; ``run.bat``
and ``run.sh`` are thin wrappers around it. It only uses the standard library
until the dependencies are known to be installed, so it can explain what went
wrong instead of crashing with a traceback.

On Windows the PyTorch package on PyPI is CPU-only. When an NVIDIA driver is
present, setup offers the CUDA build from download.pytorch.org instead, picking
the CUDA version that matches the driver and the Python version. The choice is
remembered in .venv so later installs keep it; ``--cuda``, ``--no-cuda`` and
``--torch-index URL`` override it.
"""

from __future__ import annotations

import argparse
import json
import os
import platform
import re
import shutil
import subprocess
import sys
import urllib.error
import urllib.parse
import urllib.request
from html import unescape
from pathlib import Path
from typing import Any, NoReturn

ROOT = Path(__file__).resolve().parent
VENV = ROOT / ".venv"
REQUIREMENTS = ROOT / "requirements.txt"
STAMP = VENV / ".requirements-installed"
INSTALL_LOG = VENV / "install.log"
TORCH_STATE = VENV / "forge-torch.json"
WINDOWS = os.name == "nt"
VENV_PYTHON = VENV / ("Scripts" if WINDOWS else "bin") / ("python.exe" if WINDOWS else "python")
MIN_PYTHON = (3, 10)
# Newest Python minor version that had PyTorch wheels when this was written. Newer
# versions are allowed; this only shapes the advice if the installation fails.
NEWEST_KNOWN_PYTHON = (3, 15)
PYTHON_DOWNLOAD = "https://www.python.org/downloads/"
VC_REDIST = "https://aka.ms/vs/17/release/vc_redist.x64.exe"
TORCH_INDEX_ROOT = "https://download.pytorch.org/whl/"
NVIDIA_DRIVERS = "https://www.nvidia.com/drivers"
RELAUNCH_FLAG = "FORGE_RELAUNCHED"
GIB = 1024**3


def say(message: str = "") -> None:
    print(message, flush=True)


def fail(message: str) -> NoReturn:
    say()
    say("ERROR: " + message)
    raise SystemExit(1)


def python_info(python: Path | None = None) -> tuple[str, int, str]:
    """Return (version, bits, machine) for the current interpreter or the one at ``python``."""
    if python is None or python == Path(sys.executable):
        return platform.python_version(), 64 if sys.maxsize > 2**32 else 32, platform.machine()
    try:
        result = run([str(python), "-c", "import platform, sys; print(platform.python_version(), 64 if sys.maxsize > 2**32 else 32, platform.machine())"], capture_output=True, text=True, timeout=60)
        version, bits, machine = result.stdout.split()
        return version, int(bits), machine
    except (OSError, ValueError, subprocess.SubprocessError):
        return "unknown", 64, "unknown"


def python_label(python: Path | None = None) -> str:
    version, bits, machine = python_info(python)
    return f"Python {version} ({bits}-bit, {machine or 'unknown'}) at {python or sys.executable}"


def launcher_command(options: str = "") -> str:
    base = "run.bat" if WINDOWS else "./run.sh"
    return f"{base} {options}".strip()


def new_python_hint() -> str:
    if WINDOWS:
        return (
            f"Install Python 3.12 or 3.13 (64-bit) from {PYTHON_DOWNLOAD} next to your current Python, tick \"Add python.exe to PATH\"\n"
            "  in the installer, then start Forge once with that version:  py -3.13 run.py\n"
            "  (.venv remembers which Python created it, so afterwards run.bat works as usual.)"
        )
    return (
        f"Install Python 3.12 or 3.13 from {PYTHON_DOWNLOAD} or your package manager, then start Forge once with it:  python3.13 run.py\n"
        "  (.venv remembers which Python created it, so afterwards ./run.sh works as usual.)"
    )


def intel_mac() -> bool:
    return platform.system() == "Darwin" and platform.machine().lower() in ("x86_64", "amd64")


def preflight() -> None:
    """Explain unsupported interpreters before pip produces a confusing error."""
    if sys.version_info < MIN_PYTHON:
        fail(
            f"Forge needs Python {MIN_PYTHON[0]}.{MIN_PYTHON[1]} or newer, but this is {python_label()}.\n  "
            + new_python_hint()
        )
    if sys.maxsize <= 2**32:
        fail(
            f"This is a 32-bit Python ({sys.executable}) and PyTorch only publishes 64-bit builds.\n  "
            f"Install the 64-bit Python from {PYTHON_DOWNLOAD} and run this file with it."
        )
    if WINDOWS and platform.machine().lower() in ("arm64", "aarch64"):
        say(
            "Note: this is Windows on Arm. PyPI has no PyTorch wheels for Arm64 Windows, so the automatic\n"
            "install may fail. Either use the 64-bit x86 Python build (it runs under emulation), or install\n"
            "PyTorch from https://pytorch.org/get-started/locally/ into .venv and run this file again."
        )
    if intel_mac():
        say("Note: PyTorch no longer publishes builds for Intel Macs that are new enough for Forge, so the install may fail.")


def in_project_venv() -> bool:
    try:
        return os.path.normcase(os.path.realpath(sys.prefix)) == os.path.normcase(os.path.realpath(VENV))
    except OSError:
        return False


def requirements_changed() -> bool:
    try:
        return STAMP.read_text(encoding="utf-8") != REQUIREMENTS.read_text(encoding="utf-8")
    except OSError:
        return True


def run(command: list[str], **kwargs) -> subprocess.CompletedProcess:
    env = {**os.environ, "PIP_DISABLE_PIP_VERSION_CHECK": "1", "PYTHONUTF8": "1", **kwargs.pop("env", {})}
    return subprocess.run(command, cwd=str(ROOT), env=env, **kwargs)


def interactive() -> bool:
    try:
        return bool(sys.stdin and sys.stdin.isatty() and sys.stdout.isatty())
    except (AttributeError, ValueError):
        return False


def confirm(question: str, default: bool = True) -> bool:
    """Ask a yes/no question on the console; Enter picks the default."""
    suffix = " [Y/n] " if default else " [y/N] "
    while True:
        try:
            answer = input(question + suffix).strip().lower()
        except (EOFError, KeyboardInterrupt):
            say()
            return default
        if not answer:
            return default
        if answer in ("y", "yes"):
            return True
        if answer in ("n", "no"):
            return False
        say("Please answer y or n.")


def remove_tree(path: Path) -> None:
    def make_writable(func, target, _):
        os.chmod(target, 0o700)
        func(target)

    options = {"onexc": make_writable} if sys.version_info >= (3, 12) else {"onerror": make_writable}
    shutil.rmtree(path, **options)


def venv_works() -> bool:
    if not VENV_PYTHON.exists():
        return False
    try:
        return run([str(VENV_PYTHON), "-c", "import sys"], capture_output=True, timeout=60).returncode == 0
    except (OSError, subprocess.SubprocessError):
        return False


def create_venv() -> None:
    if VENV.exists():
        # A venv whose base interpreter was uninstalled or upgraded prints
        # "No Python at ..." on Windows. Start over instead of failing forever.
        say(f"The existing virtual environment in {VENV} no longer works; recreating it.")
        try:
            remove_tree(VENV)
        except OSError as exc:
            fail(f"Could not remove {VENV}: {exc}\n  Close any program using that folder (or delete it by hand) and run again.")
    say(f"Creating a virtual environment in {VENV} using {python_label()} ...")
    result = run([sys.executable, "-m", "venv", str(VENV)], capture_output=True, text=True, encoding="utf-8", errors="replace")
    if result.returncode != 0 or not VENV_PYTHON.exists():
        output = (result.stdout or "") + (result.stderr or "")
        hint = ""
        if "ensurepip" in output or "python3-venv" in output:
            hint = "\n  On Debian/Ubuntu install the venv module first: sudo apt install python3-venv"
        elif WINDOWS:
            hint = f"\n  Repair Python from {PYTHON_DOWNLOAD} (Modify > keep \"pip\" selected), or run this file with a different Python: py -0 lists the installed versions."
        fail(f"Could not create the virtual environment.{hint}\n\n{output.strip()}")


def ensure_pip(python: Path) -> None:
    check = run([str(python), "-m", "pip", "--version"], capture_output=True, text=True, encoding="utf-8", errors="replace")
    if check.returncode != 0:
        say("pip is missing from the virtual environment; bootstrapping it ...")
        if run([str(python), "-m", "ensurepip", "--upgrade"]).returncode != 0:
            fail("pip is not available in this Python." + ("\n  On Debian/Ubuntu: sudo apt install python3-venv python3-pip" if not WINDOWS else f"\n  Reinstall Python from {PYTHON_DOWNLOAD} with the pip option selected."))
        check = run([str(python), "-m", "pip", "--version"], capture_output=True, text=True, encoding="utf-8", errors="replace")
    try:
        major = int(check.stdout.split()[1].split(".")[0])
    except (IndexError, ValueError):
        major = 0
    if major < 23:
        say("Updating pip (old versions cannot read current package metadata) ...")
        # Not fatal: an old pip usually still works, and a failure here would mask the real problem.
        run([str(python), "-m", "pip", "install", "--quiet", "--upgrade", "pip"])


def install_hints(log: str, version: str | None = None, index: str | None = None) -> list[str]:
    """Translate the usual pip failure modes into concrete next steps."""
    text = log.lower()
    version = version or platform.python_version()
    try:
        minor = tuple(int(part) for part in version.split(".")[:2])
    except ValueError:
        minor = sys.version_info[:2]
    hints: list[str] = []
    no_wheel = any(
        phrase in text
        for phrase in (
            "no matching distribution found for torch",
            "could not find a version that satisfies the requirement torch",
            "no matching distribution found for numpy",
            "no matching distribution found for pillow",
        )
    )
    compile_attempt = any(
        phrase in text
        for phrase in ("microsoft visual c++ 14.0", "metadata-generation-failed", "failed building wheel", "error: subprocess-exited-with-error")
    )
    if (no_wheel or compile_attempt) and index:
        hints.append(
            f"No suitable PyTorch build for Python {version} was found at {index}.\n"
            f"  Run again with --no-cuda to use the CPU build from PyPI, pass another index with --torch-index URL\n"
            "  (see https://pytorch.org/get-started/locally/), or use Python 3.12/3.13, which every PyTorch build supports."
        )
    elif (no_wheel or compile_attempt) and intel_mac():
        hints.append("PyTorch stopped publishing macOS builds for Intel processors after version 2.2, and Forge needs 2.5 or newer. It runs on Apple Silicon Macs, Windows, and Linux.")
    elif no_wheel or compile_attempt:
        too_new = minor > NEWEST_KNOWN_PYTHON
        reason = f"PyTorch has no prebuilt package for Python {version} on this computer yet" if too_new else f"pip found no prebuilt package for Python {version} on this computer"
        if compile_attempt and not no_wheel:
            reason = "pip tried to compile a package from source, which fails without a C compiler. That usually means there is no prebuilt package for this Python version or platform"
        hints.append(f"{reason}.\n  " + new_python_hint())
        if WINDOWS:
            hints.append("Tip: py -0 lists the Python versions installed on this PC.")
    if any(phrase in text for phrase in ("winerror 206", "filename too long", "path too long", "name too long", "filename or extension is too long")):
        hints.append(
            "Windows path length limit: the folder path is too long for some files inside PyTorch.\n"
            "  Move this folder to a short path such as C:\\forge, or enable long paths once in an administrator PowerShell:\n"
            "  New-ItemProperty -Path HKLM:\\SYSTEM\\CurrentControlSet\\Control\\FileSystem -Name LongPathsEnabled -Value 1 -PropertyType DWORD -Force"
        )
    if any(phrase in text for phrase in ("winerror 5", "winerror 32", "access is denied", "permissionerror", "being used by another process", "permission denied")):
        hints.append(
            "A file in .venv was locked or not writable. Close any running Forge window, pause antivirus/OneDrive sync for this folder,\n"
            "  then run again. If it keeps happening, delete the .venv folder and start over."
        )
    if any(phrase in text for phrase in ("no space left", "errno 28", "winerror 112", "not enough space")):
        hints.append("The disk is full. Free a few GB (the CPU build of PyTorch needs about 1 GB, the CUDA build about 6 GB) and run again.")
    if any(phrase in text for phrase in ("could not fetch url", "connectionerror", "connection error", "read timed out", "temporary failure in name resolution", "proxyerror", "newconnectionerror", "certificate verify failed", "sslerror")):
        hints.append(
            "pip could not download packages. Check the internet connection, VPN, or proxy and run again.\n"
            "  Behind a corporate proxy set HTTPS_PROXY, or configure pip: pip config set global.proxy http://user:password@proxy:port"
        )
    if not hints:
        hints.append("Run this file again; downloads sometimes fail halfway. If it still fails, delete the .venv folder and retry.")
    return hints


def reset_install_log() -> None:
    try:
        INSTALL_LOG.unlink()
    except OSError:
        pass


def pip_install(python: Path, arguments: list[str], index: str | None = None) -> bool:
    """Run ``pip install`` with the given arguments, appending to the install log. Returns success."""
    command = [str(python), "-m", "pip", "install", "--log", str(INSTALL_LOG), *arguments]
    if index:
        command += ["--index-url", index]
    return run(command).returncode == 0


def install_failure(python: Path, what: str, index: str | None = None) -> NoReturn:
    try:
        log = INSTALL_LOG.read_text(encoding="utf-8", errors="replace")
    except OSError:
        log = ""
    version, _, _ = python_info(python)
    details = "\n".join(f"- {hint}" for hint in install_hints(log, version, index))
    fail(f"Installing {what} failed ({python_label(python)}).\n{details}\n  The full pip log is in {INSTALL_LOG}; include it when asking for help.")


def install_requirements(python: Path) -> None:
    if not requirements_changed():
        return
    ensure_pip(python)
    if installed_torch():
        say("Installing the remaining dependencies into .venv ...")
    else:
        say("Installing dependencies into .venv (PyTorch is a large download; this can take several minutes) ...")
    if not pip_install(python, ["-r", str(REQUIREMENTS)]):
        install_failure(python, "the dependencies")
    STAMP.write_text(REQUIREMENTS.read_text(encoding="utf-8"), encoding="utf-8")
    say("Dependencies installed.")


# --- PyTorch build selection (CUDA on Windows, or any explicit index) -------------------


def nvidia_smi_path() -> str | None:
    found = shutil.which("nvidia-smi")
    if found:
        return found
    if WINDOWS:
        for candidate in (
            Path(os.environ.get("SystemRoot", r"C:\Windows")) / "System32" / "nvidia-smi.exe",
            Path(os.environ.get("ProgramFiles", r"C:\Program Files")) / "NVIDIA Corporation" / "NVSMI" / "nvidia-smi.exe",
        ):
            if candidate.exists():
                return str(candidate)
    return None


def parse_nvidia_smi(text: str) -> dict[str, Any] | None:
    """Parse ``nvidia-smi -q``: driver version, newest supported CUDA version, GPU names."""
    driver: dict[str, Any] = {"driver": None, "cuda": None, "gpus": []}
    for line in text.splitlines():
        if ":" not in line:
            continue
        key, value = line.split(":", 1)
        key, value = key.strip().lower(), value.strip()
        if key == "driver version" and value:
            driver["driver"] = value
        elif key == "cuda version" and value and value[0].isdigit():
            driver["cuda"] = value
        elif key == "product name" and value:
            driver["gpus"].append(value)
    return driver if driver["gpus"] or driver["driver"] else None


def nvidia_driver() -> dict[str, Any] | None:
    """Ask the NVIDIA driver about installed GPUs; None when there is no NVIDIA driver."""
    binary = nvidia_smi_path()
    if not binary:
        return None
    try:
        result = run([binary, "-q"], capture_output=True, text=True, encoding="utf-8", errors="replace", timeout=30)
    except (OSError, subprocess.SubprocessError):
        return None
    return parse_nvidia_smi(result.stdout) if result.returncode == 0 else None


def version_tuple(value: str | None) -> tuple[int, ...] | None:
    try:
        return tuple(int(part) for part in str(value).strip().split(".")) if value else None
    except ValueError:
        return None


def installed_torch() -> dict[str, Any] | None:
    """Read the installed PyTorch build from .venv without importing it (fast, no DLL loading)."""
    if WINDOWS:
        candidates = [VENV / "Lib" / "site-packages" / "torch" / "version.py"]
    else:
        candidates = sorted(VENV.glob("lib/python3.*/site-packages/torch/version.py"))
    for path in candidates:
        try:
            text = path.read_text(encoding="utf-8", errors="replace")
        except OSError:
            continue
        version = re.search(r"^__version__\s*=\s*['\"]([^'\"]+)['\"]", text, re.M)
        cuda = re.search(r"^cuda(?:\s*:[^=]*)?\s*=\s*(?:None|['\"]([^'\"]*)['\"])", text, re.M)
        if version:
            return {"version": version.group(1), "cuda": cuda.group(1) if cuda and cuda.group(1) else None}
    return None


def torch_requirement() -> str:
    """The torch line from requirements.txt, e.g. ``torch>=2.5.1,<3``."""
    try:
        for line in REQUIREMENTS.read_text(encoding="utf-8").splitlines():
            line = line.split("#", 1)[0].strip()
            if re.match(r"^torch\b(?![-_\w])", line):
                return line
    except OSError:
        pass
    return "torch>=2.5.1,<3"


def torch_minimum() -> tuple[int, ...]:
    match = re.search(r">=\s*(\d+(?:\.\d+)*)", torch_requirement())
    minimum = version_tuple(match.group(1)) if match else None
    return minimum or (2, 5, 1)


def fetch(url: str) -> tuple[int, str]:
    """GET a page; (status, body). Status 0 means the request itself failed (offline, proxy, DNS)."""
    request = urllib.request.Request(url, headers={"User-Agent": "forge-launcher"})
    try:
        with urllib.request.urlopen(request, timeout=30) as response:
            return response.status, response.read().decode("utf-8", errors="replace")
    except urllib.error.HTTPError as exc:
        return exc.code, ""
    except (urllib.error.URLError, OSError, ValueError):
        return 0, ""


WHEEL = re.compile(r"(?<![\w])torch-(\d+(?:\.\d+)*)(?:\+[\w.]+)?-cp(\d+)-cp(\d+)(t?)-([\w.]+)\.whl")


def platform_tag_matches(tag: str, machine: str | None = None) -> bool:
    machine = (machine or platform.machine()).lower()
    if WINDOWS:
        return tag == "win_amd64" if machine in ("amd64", "x86_64") else tag == f"win_{machine}"
    if platform.system() == "Linux":
        arch = "aarch64" if machine in ("aarch64", "arm64") else machine
        return bool(re.fullmatch(rf"(?:many)?linux[\w.]*?_{re.escape(arch)}", tag))
    return False


def newest_torch_in_index(index: str, python_version: str, machine: str | None = None) -> tuple[int, ...] | None:
    """Newest torch release in a pip index that has a wheel for this Python and platform; None if none (or offline)."""
    status, body = fetch(index.rstrip("/") + "/torch/")
    if status != 200:
        return None
    major, minor = python_version.split(".")[:2]
    wanted = f"{major}{minor}"
    best: tuple[int, ...] | None = None
    for release, py_tag, abi_tag, threaded, plat in WHEEL.findall(unescape(urllib.parse.unquote(body))):
        if py_tag != wanted or abi_tag != wanted or threaded or not platform_tag_matches(plat, machine):
            continue
        version = version_tuple(release)
        if version and (best is None or version > best):
            best = version
    return best


def cuda_tag_order(driver_cuda: tuple[int, ...] | None) -> tuple[list[str], list[str]]:
    """CUDA index tags to try: those the driver supports (newest first), then newer minors of the same major.

    Tags look like cu128 (CUDA 12.8). CUDA 11.8 is the oldest line with builds new enough for Forge.
    """
    if driver_cuda:
        major, minor = driver_cuda[0], driver_cuda[1] if len(driver_cuda) > 1 else 0
    else:
        major, minor = 13, 9
    supported: list[str] = []
    for candidate_major in range(major, 11, -1):
        top = minor if candidate_major == major else 9
        supported += [f"cu{candidate_major}{m}" for m in range(top, -1, -1)]
    if (major, minor) >= (11, 8):
        supported.append("cu118")
    newer = [f"cu{major}{m}" for m in range(minor + 1, 10)] if major >= 12 else []
    return supported, newer


def find_cuda_index(driver: dict[str, Any], python_version: str, machine: str | None = None) -> tuple[str | None, str, bool]:
    """Pick the download.pytorch.org index for this driver and Python.

    Returns (index or None, explanation, retry) where retry means the lookup failed for a
    temporary reason (offline), as opposed to there being no suitable build.
    """
    minimum = torch_minimum()
    driver_cuda = version_tuple(driver.get("cuda"))
    supported, newer = cuda_tag_order(driver_cuda)
    root_status, _ = fetch(TORCH_INDEX_ROOT)
    if root_status == 0:
        return None, f"Could not reach {TORCH_INDEX_ROOT} to look for a CUDA build of PyTorch (offline or proxy?).", True
    for group, tags in (("supported", supported), ("newer", newer)):
        for tag in tags:
            index = f"{TORCH_INDEX_ROOT}{tag}"
            newest = newest_torch_in_index(index, python_version, machine)
            if newest is None or newest < minimum:
                continue
            label = ".".join(str(part) for part in newest)
            note = f"PyTorch {label} with CUDA {tag[2:-1]}.{tag[-1]} from {index}"
            if group == "newer":
                note += (f"\n  Note: the NVIDIA driver ({driver.get('driver') or 'unknown version'}) reports CUDA {driver.get('cuda')}, which is older than this build."
                         f"\n  It usually still works thanks to CUDA minor-version compatibility; if the GPU stays undetected, update the driver at {NVIDIA_DRIVERS}.")
            return index, note, False
    if driver_cuda and driver_cuda < (11, 8):
        return None, f"The NVIDIA driver only supports CUDA {driver.get('cuda')}, which is too old for any current PyTorch build. Update it at {NVIDIA_DRIVERS} and run {launcher_command('--cuda')}.", False
    return None, f"download.pytorch.org has no CUDA build of PyTorch for Python {python_version} on this platform yet. Python 3.12 or 3.13 is the safest choice for GPU training.", False


def load_torch_state() -> dict[str, Any]:
    try:
        data = json.loads(TORCH_STATE.read_text(encoding="utf-8"))
        return data if isinstance(data, dict) else {}
    except (OSError, ValueError):
        return {}


def save_torch_state(**state: Any) -> None:
    try:
        TORCH_STATE.write_text(json.dumps(state, indent=2), encoding="utf-8")
    except OSError:
        pass


def describe_driver(driver: dict[str, Any]) -> str:
    gpus = ", ".join(driver.get("gpus") or []) or "An NVIDIA GPU"
    details = ", ".join(part for part in (f"driver {driver['driver']}" if driver.get("driver") else "", f"CUDA {driver['cuda']}" if driver.get("cuda") else "") if part)
    return f"{gpus} ({details})" if details else gpus


DOWNLOAD_SIZE = "roughly 3 GB to download, about 6 GB on disk"


def choose_torch(args: argparse.Namespace, python: Path, fresh: bool) -> tuple[str | None, bool]:
    """Decide where PyTorch comes from.

    Returns (pip index or None for PyPI, install_now). With install_now the build is
    (re)installed right away; otherwise the index is only used when requirements change.
    """
    if args.torch_index:
        save_torch_state(index=args.torch_index)
        return args.torch_index, True
    if args.no_cuda:
        save_torch_state(declined=True)
        return None, False
    state = load_torch_state()
    installed = installed_torch()
    if args.cuda:
        driver = nvidia_driver()
        if not driver:
            fail(f"No NVIDIA driver was found (nvidia-smi is missing), so there is no GPU for the CUDA build to use.\n  Install the driver from {NVIDIA_DRIVERS} first; AMD and Intel GPUs are not supported by Forge.")
        say(f"{describe_driver(driver)} detected. Looking for a matching CUDA build of PyTorch ...")
        version, _, machine = python_info(python)
        index, note, _ = find_cuda_index(driver, version, machine)
        if not index:
            fail(note + "\n  You can still pass an index yourself with --torch-index URL (see https://pytorch.org/get-started/locally/).")
        say(f"Selected {note}")
        save_torch_state(index=index, driver=driver)
        return index, True
    if state.get("index"):
        # Keep using the index chosen earlier whenever requirements.txt changes, so a
        # version bump never silently swaps a CUDA build for the CPU one from PyPI.
        return (state["index"], False) if fresh else (None, False)
    if state.get("declined") or platform.system() == "Darwin":
        return None, False
    cpu_only = installed["cuda"] is None if installed else WINDOWS
    if not cpu_only:
        return None, False
    driver = nvidia_driver()
    if not driver:
        return None, False
    say()
    say(f"{describe_driver(driver)} detected.")
    if installed:
        say(f"The installed PyTorch ({installed['version']}) has no CUDA support, so Forge trains on the CPU.")
    else:
        say("The PyTorch package on PyPI is CPU-only on Windows; the CUDA build from download.pytorch.org can use the GPU.")
    size_note = DOWNLOAD_SIZE
    try:
        free = shutil.disk_usage(VENV).free
    except OSError:
        free = None
    if free is not None and free < 8 * GIB:
        size_note += f"; only {free / GIB:.1f} GB are free on this disk"
    if interactive():
        if not confirm(f"Install the CUDA build of PyTorch so training can use the GPU? ({size_note})"):
            say(f"Staying with the CPU build. Run {launcher_command('--cuda')} at any time to switch.")
            save_torch_state(declined=True)
            return None, False
    elif installed:
        say(f"Note: run {launcher_command('--cuda')} to install the CUDA build ({size_note}).")
        return None, False
    else:
        say(f"Installing the CUDA build of PyTorch ({size_note}); pass --no-cuda to skip this.")
    version, _, machine = python_info(python)
    index, note, retry = find_cuda_index(driver, version, machine)
    if not index:
        say(f"Note: {note}")
        if not retry:
            save_torch_state(declined=True, reason=note)
        say("Continuing with the CPU build of PyTorch." + ("" if retry else f" Run {launcher_command('--cuda')} to try again later."))
        return None, False
    say(f"Selected {note}")
    save_torch_state(index=index, driver=driver)
    return index, True


def install_torch(python: Path, index: str, upgrade: bool) -> None:
    ensure_pip(python)
    requirement = torch_requirement()
    say(f"Installing {requirement} from {index} ...")
    arguments = (["--upgrade"] if upgrade else []) + [requirement]
    if not pip_install(python, arguments, index):
        install_failure(python, "PyTorch", index)


def verify_cuda(python: Path) -> None:
    """After a CUDA install, confirm PyTorch can actually talk to the GPU."""
    code = (
        "import torch\n"
        "ok = torch.cuda.is_available()\n"
        "print(torch.__version__, torch.version.cuda, ok, torch.cuda.get_device_name(0) if ok else '-')"
    )
    try:
        result = run([str(python), "-c", code], capture_output=True, text=True, encoding="utf-8", errors="replace", timeout=300)
        version, cuda, ok, name = result.stdout.strip().split(" ", 3)
    except (OSError, ValueError, subprocess.SubprocessError):
        say("Could not verify the PyTorch installation; Forge will report what it finds when it starts.")
        return
    if ok == "True":
        say(f"PyTorch {version} is ready and can use {name}.")
    elif cuda == "None":
        say(f"PyTorch {version} was installed, but it is a CPU-only build; the selected index did not provide a CUDA build for this Python.")
    else:
        say(
            f"PyTorch {version} (CUDA {cuda}) is installed, but CUDA could not be initialized.\n"
            f"  Update the NVIDIA driver at {NVIDIA_DRIVERS} (it must support CUDA {cuda} or newer), then start Forge again.\n"
            "  Training falls back to the CPU until then."
        )


def setup(python: Path, args: argparse.Namespace) -> None:
    """Install or update everything .venv needs, including the right PyTorch build."""
    fresh = requirements_changed()
    if fresh or args.cuda or args.torch_index:
        reset_install_log()
    index, install_now = choose_torch(args, python, fresh)
    if index and (fresh or install_now):
        install_torch(python, index, upgrade=install_now)
    install_requirements(python)
    if index and (fresh or install_now) and index.startswith(TORCH_INDEX_ROOT + "cu"):
        verify_cuda(python)


def relaunch(args: argparse.Namespace) -> int:
    """Run this script again inside .venv and pass the exit code through."""
    # Pass resolved values so the child cannot interpret relative paths differently.
    command = [str(VENV_PYTHON), str(ROOT / "run.py"), "--host", args.host, "--port", str(args.port), "--data-dir", args.data_dir]
    env = {**os.environ, RELAUNCH_FLAG: "1"}
    if not WINDOWS:
        os.execve(command[0], command, env)
    process = subprocess.Popen(command, env=env)
    while True:
        try:
            return process.wait()
        except KeyboardInterrupt:
            # Ctrl+C reaches the server as well; wait for it to save its checkpoint and exit.
            continue


def browser_url(host: str, port: int) -> str:
    shown = "localhost" if host in ("0.0.0.0", "::", "", "127.0.0.1", "localhost") else host
    return f"http://{shown}:{port}"


def serve(args: argparse.Namespace) -> int:
    os.environ["FORGE_DATA_DIR"] = args.data_dir
    try:
        import uvicorn
        import app.main  # noqa: F401  (imports PyTorch and builds the app once, so errors surface here)
    except ModuleNotFoundError as exc:
        fail(
            f"The Python package '{exc.name}' is missing in {sys.executable}.\n"
            "  Run \"python run.py\" (without --no-venv) to install everything into .venv, or install requirements.txt into this interpreter.\n"
            "  If .venv already exists and still fails, delete the .venv folder and run again."
        )
    except (ImportError, OSError) as exc:
        message = str(exc)
        if WINDOWS and ("torch" in message.lower() or "dll" in message.lower() or "winerror" in message.lower()):
            fail(
                "PyTorch is installed but Windows could not load it:\n  " + message + "\n\n"
                f"  1. Install the Microsoft Visual C++ Redistributable (x64): {VC_REDIST} and restart the computer.\n"
                "  2. If that does not help, delete the .venv folder and run this file again (an interrupted download can leave a broken PyTorch).\n"
                "  3. Very long folder paths also break PyTorch on Windows; try a short path such as C:\\forge."
            )
        fail(f"A dependency could not be loaded: {message}\n  Delete the .venv folder and run this file again. If it persists, include this message when asking for help.")
    say(f"Forge is starting. Open {browser_url(args.host, args.port)} in your browser. Press Ctrl+C to stop.")
    say(f"Data directory: {args.data_dir}")
    uvicorn.run("app.main:app", host=args.host, port=args.port, log_level="info")
    return 0


def parse_args(argv: list[str]) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run Forge: a local, from-scratch LLM trainer")
    parser.add_argument("--host", default=os.environ.get("HOST", "0.0.0.0"), help="interface to listen on (default: 0.0.0.0; use 127.0.0.1 for this computer only)")
    parser.add_argument("--port", type=int, default=int(os.environ.get("PORT", "3000")), help="port to listen on (default: 3000)")
    parser.add_argument("--data-dir", default=os.environ.get("FORGE_DATA_DIR") or str(ROOT / "workspace"), help="where uploads, checkpoints and exports are stored (default: ./workspace)")
    parser.add_argument("--setup-only", action="store_true", help="create .venv and install dependencies, then exit")
    parser.add_argument("--no-venv", action="store_true", help="skip the .venv bootstrap and run with the current Python interpreter")
    gpu = parser.add_mutually_exclusive_group()
    gpu.add_argument("--cuda", action="store_true", help="install (or switch to) the CUDA build of PyTorch for an NVIDIA GPU, then start")
    gpu.add_argument("--no-cuda", action="store_true", help="never offer the CUDA build; keep the PyTorch package from PyPI")
    gpu.add_argument("--torch-index", metavar="URL", help="install PyTorch from this pip index, e.g. https://download.pytorch.org/whl/cpu for a small CPU-only build on Linux")
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    argv = sys.argv[1:] if argv is None else argv
    args = parse_args(argv)
    args.data_dir = os.path.abspath(args.data_dir)
    if args.no_venv:
        return 0 if args.setup_only else serve(args)
    if os.environ.get(RELAUNCH_FLAG):
        # The parent process already prepared .venv; never set up twice or loop.
        pass
    elif in_project_venv():
        setup(Path(sys.executable), args)
    else:
        preflight()
        if not venv_works():
            create_venv()
        setup(VENV_PYTHON, args)
        if args.setup_only:
            say(f"Setup complete. Start Forge with {launcher_command()} or: python run.py")
            return 0
        return relaunch(args)
    if args.setup_only:
        say("Setup complete.")
        return 0
    return serve(args)


if __name__ == "__main__":
    try:
        sys.exit(main())
    except KeyboardInterrupt:
        sys.exit(0)
