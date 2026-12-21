"""Start Forge locally. The default address is http://localhost:3000.

    python run.py                  # first run: creates .venv and installs dependencies
    python run.py --port 8080
    python run.py --setup-only     # prepare .venv without starting the server
    python run.py --no-venv        # use the current interpreter (dependencies already installed)

This file is the single entry point on Windows, macOS, and Linux; ``run.bat``
and ``run.sh`` are thin wrappers around it. It only uses the standard library
until the dependencies are known to be installed, so it can explain what went
wrong instead of crashing with a traceback.
"""

from __future__ import annotations

import argparse
import os
import platform
import shutil
import subprocess
import sys
from pathlib import Path
from typing import NoReturn

ROOT = Path(__file__).resolve().parent
VENV = ROOT / ".venv"
REQUIREMENTS = ROOT / "requirements.txt"
STAMP = VENV / ".requirements-installed"
INSTALL_LOG = VENV / "install.log"
WINDOWS = os.name == "nt"
VENV_PYTHON = VENV / ("Scripts" if WINDOWS else "bin") / ("python.exe" if WINDOWS else "python")
MIN_PYTHON = (3, 10)
# Newest Python minor version that had PyTorch wheels when this was written. Newer
# versions are allowed; this only shapes the advice if the installation fails.
NEWEST_KNOWN_PYTHON = (3, 15)
PYTHON_DOWNLOAD = "https://www.python.org/downloads/"
VC_REDIST = "https://aka.ms/vs/17/release/vc_redist.x64.exe"
RELAUNCH_FLAG = "FORGE_RELAUNCHED"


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


def intel_mac() -> bool:
    return platform.system() == "Darwin" and platform.machine().lower() in ("x86_64", "amd64")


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


def install_hints(log: str, version: str | None = None) -> list[str]:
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
    if (no_wheel or compile_attempt) and intel_mac():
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
        hints.append("The disk is full. Free a few GB (PyTorch alone needs about 1 GB on Windows/macOS and up to 5 GB on Linux) and run again.")
    if any(phrase in text for phrase in ("could not fetch url", "connectionerror", "connection error", "read timed out", "temporary failure in name resolution", "proxyerror", "newconnectionerror", "certificate verify failed", "sslerror")):
        hints.append(
            "pip could not download packages from pypi.org. Check the internet connection, VPN, or proxy and run again.\n"
            "  Behind a corporate proxy set HTTPS_PROXY, or configure pip: pip config set global.proxy http://user:password@proxy:port"
        )
    if not hints:
        hints.append("Run this file again; downloads sometimes fail halfway. If it still fails, delete the .venv folder and retry.")
    return hints


def install_requirements(python: Path) -> None:
    if not requirements_changed():
        return
    ensure_pip(python)
    say("Installing dependencies into .venv (PyTorch is a large download; this can take several minutes) ...")
    try:
        INSTALL_LOG.unlink()
    except OSError:
        pass
    command = [str(python), "-m", "pip", "install", "--log", str(INSTALL_LOG), "-r", str(REQUIREMENTS)]
    result = run(command)
    if result.returncode != 0:
        try:
            log = INSTALL_LOG.read_text(encoding="utf-8", errors="replace")
        except OSError:
            log = ""
        version, _, _ = python_info(python)
        details = "\n".join(f"- {hint}" for hint in install_hints(log, version))
        fail(f"Installing the dependencies failed ({python_label(python)}).\n{details}\n  The full pip log is in {INSTALL_LOG}; include it when asking for help.")
    STAMP.write_text(REQUIREMENTS.read_text(encoding="utf-8"), encoding="utf-8")
    say("Dependencies installed.")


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
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    argv = sys.argv[1:] if argv is None else argv
    args = parse_args(argv)
    args.data_dir = os.path.abspath(args.data_dir)
    if args.no_venv:
        return 0 if args.setup_only else serve(args)
    if in_project_venv():
        install_requirements(Path(sys.executable))
    elif os.environ.get(RELAUNCH_FLAG):
        # Safety net: the relaunched interpreter should always be .venv; never loop.
        pass
    else:
        preflight()
        if not venv_works():
            create_venv()
        install_requirements(VENV_PYTHON)
        if args.setup_only:
            say(f"Setup complete. Start Forge with {'run.bat' if WINDOWS else './run.sh'} or: python run.py")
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
