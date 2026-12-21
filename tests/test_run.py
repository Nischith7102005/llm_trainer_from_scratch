"""Tests for the cross-platform launcher (run.py) that do not need a network."""

import importlib.util
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def load_launcher():
    spec = importlib.util.spec_from_file_location("forge_launcher", ROOT / "run.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


launcher = load_launcher()


def test_launcher_only_needs_the_standard_library():
    source = (ROOT / "run.py").read_text(encoding="utf-8")
    header = source.split("def say(")[0]
    for name in ("uvicorn", "torch", "fastapi", "numpy"):
        assert f"import {name}" not in header, f"{name} must be imported lazily so run.py can explain install problems"


def test_browser_url_never_shows_wildcard_addresses():
    assert launcher.browser_url("0.0.0.0", 3000) == "http://localhost:3000"
    assert launcher.browser_url("127.0.0.1", 8080) == "http://localhost:8080"
    assert launcher.browser_url("::", 3000) == "http://localhost:3000"
    assert launcher.browser_url("192.168.1.20", 3000) == "http://192.168.1.20:3000"


def test_requirements_stamp_tracks_requirements_file(tmp_path, monkeypatch):
    requirements = tmp_path / "requirements.txt"
    requirements.write_text("torch>=2.5.1,<3\n", encoding="utf-8")
    stamp = tmp_path / ".venv" / ".requirements-installed"
    monkeypatch.setattr(launcher, "REQUIREMENTS", requirements)
    monkeypatch.setattr(launcher, "STAMP", stamp)
    assert launcher.requirements_changed()
    stamp.parent.mkdir()
    stamp.write_text("torch>=2.5.1,<3\n", encoding="utf-8")
    assert not launcher.requirements_changed()
    requirements.write_text("torch>=2.6,<3\n", encoding="utf-8")
    assert launcher.requirements_changed()


def test_install_hints_explain_common_failures():
    hints = launcher.install_hints("ERROR: No matching distribution found for torch<3,>=2.5.1")
    assert any("python.org" in hint for hint in hints)
    hints = launcher.install_hints("error: Microsoft Visual C++ 14.0 or greater is required. ERROR: Failed building wheel for numpy")
    assert any("compile" in hint for hint in hints)
    hints = launcher.install_hints("OSError: [WinError 206] The filename or extension is too long")
    assert any("LongPathsEnabled" in hint for hint in hints)
    hints = launcher.install_hints("PermissionError: [WinError 5] Access is denied: '.venv\\\\Lib\\\\site-packages\\\\torch\\\\lib\\\\c10.dll'")
    assert any("locked" in hint for hint in hints)
    hints = launcher.install_hints("ReadTimeoutError: HTTPSConnectionPool(host='files.pythonhosted.org', port=443)")
    assert any("download" in hint for hint in hints)
    hints = launcher.install_hints("OSError: [Errno 28] No space left on device")
    assert any("disk is full" in hint for hint in hints)
    assert launcher.install_hints("something unexpected"), "there is always a next step"


def test_parse_args_defaults_and_overrides(monkeypatch):
    for name in ("HOST", "PORT", "FORGE_DATA_DIR"):
        monkeypatch.delenv(name, raising=False)
    args = launcher.parse_args([])
    assert args.host == "0.0.0.0" and args.port == 3000
    assert Path(args.data_dir) == launcher.ROOT / "workspace"
    assert not args.setup_only and not args.no_venv
    args = launcher.parse_args(["--port", "8080", "--host", "127.0.0.1", "--data-dir", "elsewhere", "--setup-only", "--no-venv"])
    assert args.port == 8080 and args.host == "127.0.0.1" and args.data_dir == "elsewhere"
    assert args.setup_only and args.no_venv
    monkeypatch.setenv("PORT", "4000")
    monkeypatch.setenv("FORGE_DATA_DIR", "from-env")
    args = launcher.parse_args([])
    assert args.port == 4000 and args.data_dir == "from-env"


def test_no_venv_setup_only_is_a_no_op(tmp_path, monkeypatch):
    monkeypatch.setattr(launcher, "VENV", tmp_path / ".venv")
    assert launcher.main(["--no-venv", "--setup-only"]) == 0
    assert not (tmp_path / ".venv").exists()


def test_preflight_rejects_unsupported_interpreters(monkeypatch, capsys):
    import pytest
    import sys

    monkeypatch.setattr(sys, "version_info", (3, 8, 10, "final", 0))
    with pytest.raises(SystemExit):
        launcher.preflight()
    assert "Python 3.10 or newer" in capsys.readouterr().out
    monkeypatch.setattr(sys, "version_info", (3, 12, 0, "final", 0))
    monkeypatch.setattr(sys, "maxsize", 2**31 - 1)
    with pytest.raises(SystemExit):
        launcher.preflight()
    assert "32-bit" in capsys.readouterr().out
    monkeypatch.setattr(sys, "maxsize", 2**63 - 1)
    launcher.preflight()  # a supported interpreter passes silently


def test_install_hints_follow_the_interpreter_that_pip_used(monkeypatch):
    hints = launcher.install_hints("No matching distribution found for torch", version="3.99.0")
    assert any("yet" in hint for hint in hints), "a Python newer than PyTorch supports is explained as such"
    monkeypatch.setattr(launcher, "intel_mac", lambda: True)
    hints = launcher.install_hints("No matching distribution found for torch")
    assert any("Intel" in hint for hint in hints)


NVIDIA_SMI = """==============NVSMI LOG==============

Timestamp                                 : Sun Dec 21 16:20:01 2026
Driver Version                            : 560.94
CUDA Version                              : 12.6

Attached GPUs                             : 1
GPU 00000000:01:00.0
    Product Name                          : NVIDIA GeForce RTX 3060
    Product Brand                         : GeForce
"""


def listing(*names):
    return "<html><body>" + "".join(f'<a href="/whl/x/{n.replace("+", "%2B")}#sha256=abc">{n}</a><br>' for n in names) + "</body></html>"


def test_launcher_parses_nvidia_smi_output():
    driver = launcher.parse_nvidia_smi(NVIDIA_SMI)
    assert driver == {"driver": "560.94", "cuda": "12.6", "gpus": ["NVIDIA GeForce RTX 3060"]}
    assert launcher.parse_nvidia_smi("nothing useful") is None
    assert launcher.describe_driver(driver) == "NVIDIA GeForce RTX 3060 (driver 560.94, CUDA 12.6)"


def test_installed_torch_is_read_without_importing_it(tmp_path, monkeypatch):
    monkeypatch.setattr(launcher, "VENV", tmp_path)
    monkeypatch.setattr(launcher, "WINDOWS", True)
    assert launcher.installed_torch() is None
    version_file = tmp_path / "Lib" / "site-packages" / "torch" / "version.py"
    version_file.parent.mkdir(parents=True)
    version_file.write_text("from typing import Optional\n__version__ = '2.16.0+cpu'\ndebug = False\ncuda: Optional[str] = None\nhip: Optional[str] = None\n", encoding="utf-8")
    assert launcher.installed_torch() == {"version": "2.16.0+cpu", "cuda": None}
    version_file.write_text("__version__ = '2.16.0+cu128'\ncuda: Optional[str] = '12.8'\n", encoding="utf-8")
    assert launcher.installed_torch() == {"version": "2.16.0+cu128", "cuda": "12.8"}
    monkeypatch.setattr(launcher, "WINDOWS", False)
    posix = tmp_path / "lib" / "python3.12" / "site-packages" / "torch" / "version.py"
    posix.parent.mkdir(parents=True)
    posix.write_text("__version__ = '2.5.1'\ncuda = '12.4'\n", encoding="utf-8")
    assert launcher.installed_torch() == {"version": "2.5.1", "cuda": "12.4"}


def test_torch_requirement_comes_from_requirements_file(tmp_path, monkeypatch):
    monkeypatch.setattr(launcher, "REQUIREMENTS", tmp_path / "requirements.txt")
    (tmp_path / "requirements.txt").write_text("torchvision>=0.20\n# torch==1.0\ntorch>=2.6,<3  # comment\n", encoding="utf-8")
    assert launcher.torch_requirement() == "torch>=2.6,<3"
    assert launcher.torch_minimum() == (2, 6)
    monkeypatch.setattr(launcher, "REQUIREMENTS", tmp_path / "missing.txt")
    assert launcher.torch_minimum() == (2, 5, 1)


def test_newest_torch_in_index_matches_python_and_platform(monkeypatch):
    page = listing(
        "torch-2.16.0+cu126-cp312-cp312-win_amd64.whl", "torch-2.9.1+cu126-cp312-cp312-win_amd64.whl",
        "torch-2.16.0+cu126-cp313-cp313-win_amd64.whl", "torch-2.16.0+cu126-cp314-cp314t-win_amd64.whl",
        "torch-2.16.0+cu126-cp312-cp312-manylinux_2_28_x86_64.whl", "torchvision-0.21.0+cu126-cp312-cp312-win_amd64.whl",
    )
    monkeypatch.setattr(launcher, "fetch", lambda url: (200, page) if url.endswith("/torch/") else (404, ""))
    monkeypatch.setattr(launcher, "WINDOWS", True)
    assert launcher.newest_torch_in_index("https://download.pytorch.org/whl/cu126", "3.12.4", "AMD64") == (2, 16, 0)
    assert launcher.newest_torch_in_index("https://download.pytorch.org/whl/cu126", "3.14.0", "AMD64") is None, "free-threaded wheels do not count"
    assert launcher.newest_torch_in_index("https://download.pytorch.org/whl/cu126", "3.11.9", "AMD64") is None
    monkeypatch.setattr(launcher, "WINDOWS", False)
    monkeypatch.setattr(launcher.platform, "system", lambda: "Linux")
    assert launcher.newest_torch_in_index("https://download.pytorch.org/whl/cu126", "3.12.4", "x86_64") == (2, 16, 0)
    assert launcher.newest_torch_in_index("https://download.pytorch.org/whl/cu126", "3.12.4", "aarch64") is None
    monkeypatch.setattr(launcher, "fetch", lambda url: (0, ""))
    assert launcher.newest_torch_in_index("https://download.pytorch.org/whl/cu126", "3.12.4", "x86_64") is None


def test_find_cuda_index_prefers_builds_the_driver_supports(monkeypatch):
    pages = {
        "cu128": listing("torch-2.16.0+cu128-cp312-cp312-win_amd64.whl"),
        "cu126": listing("torch-2.16.0+cu126-cp312-cp312-win_amd64.whl"),
        "cu124": listing("torch-2.4.0+cu124-cp312-cp312-win_amd64.whl"),
    }

    def fake_fetch(url):
        if url == launcher.TORCH_INDEX_ROOT:
            return 200, "<a href='cu126/'>cu126</a>"
        tag = url.rstrip("/").split("/")[-2]
        return (200, pages[tag]) if tag in pages else (404, "")

    monkeypatch.setattr(launcher, "fetch", fake_fetch)
    monkeypatch.setattr(launcher, "WINDOWS", True)
    index, note, retry = launcher.find_cuda_index({"driver": "560.94", "cuda": "12.6", "gpus": ["RTX"]}, "3.12.4", "AMD64")
    assert index == "https://download.pytorch.org/whl/cu126" and "2.16.0" in note and "CUDA 12.6" in note and not retry
    index, note, retry = launcher.find_cuda_index({"driver": "571.0", "cuda": "12.8", "gpus": ["RTX"]}, "3.12.4", "AMD64")
    assert index == "https://download.pytorch.org/whl/cu128"
    # cu124 only has torch 2.4, below the minimum: fall through to a newer build and warn about the driver.
    index, note, retry = launcher.find_cuda_index({"driver": "551.0", "cuda": "12.4", "gpus": ["RTX"]}, "3.12.4", "AMD64")
    assert index == "https://download.pytorch.org/whl/cu126" and "older than this build" in note
    index, note, retry = launcher.find_cuda_index({"driver": "470.0", "cuda": "11.4", "gpus": ["RTX"]}, "3.12.4", "AMD64")
    assert index is None and "too old" in note and not retry
    index, note, retry = launcher.find_cuda_index({"driver": "560.94", "cuda": "12.6", "gpus": ["RTX"]}, "3.15.0", "AMD64")
    assert index is None and "Python 3.15.0" in note and not retry
    monkeypatch.setattr(launcher, "fetch", lambda url: (0, ""))
    index, note, retry = launcher.find_cuda_index({"driver": "560.94", "cuda": "12.6", "gpus": ["RTX"]}, "3.12.4", "AMD64")
    assert index is None and "Could not reach" in note and retry


def test_choose_torch_policy(tmp_path, monkeypatch):
    import pytest

    index = "https://download.pytorch.org/whl/cu126"
    calls = {"driver": 0}
    driver = {"driver": "560.94", "cuda": "12.6", "gpus": ["NVIDIA GeForce RTX 3060"]}

    def fake_driver():
        calls["driver"] += 1
        return driver

    monkeypatch.setattr(launcher, "TORCH_STATE", tmp_path / "forge-torch.json")
    monkeypatch.setattr(launcher, "VENV", tmp_path)
    monkeypatch.setattr(launcher, "WINDOWS", True)
    monkeypatch.setattr(launcher.platform, "system", lambda: "Windows")
    monkeypatch.setattr(launcher, "nvidia_driver", fake_driver)
    monkeypatch.setattr(launcher, "find_cuda_index", lambda d, v, m=None: (index, "PyTorch 2.16.0 with CUDA 12.6", False))
    monkeypatch.setattr(launcher, "python_info", lambda python=None: ("3.12.4", 64, "AMD64"))
    monkeypatch.setattr(launcher, "installed_torch", lambda: None)
    monkeypatch.setattr(launcher, "interactive", lambda: False)
    python = tmp_path / "python"

    # Fresh Windows install, NVIDIA driver present, no terminal: default to the CUDA build and remember it.
    assert launcher.choose_torch(launcher.parse_args([]), python, fresh=True) == (index, True)
    assert launcher.load_torch_state()["index"] == index
    # Later requirement changes reuse the remembered index; ordinary starts do nothing.
    assert launcher.choose_torch(launcher.parse_args([]), python, fresh=True) == (index, False)
    assert launcher.choose_torch(launcher.parse_args([]), python, fresh=False) == (None, False)
    assert calls["driver"] == 1

    # An existing CPU-only install is never replaced without asking; the user gets the command instead.
    launcher.TORCH_STATE.unlink()
    monkeypatch.setattr(launcher, "installed_torch", lambda: {"version": "2.16.0+cpu", "cuda": None})
    assert launcher.choose_torch(launcher.parse_args([]), python, fresh=False) == (None, False)
    assert not launcher.TORCH_STATE.exists()
    # When the lookup fails because the machine is offline, nothing is remembered either.
    monkeypatch.setattr(launcher, "interactive", lambda: True)
    monkeypatch.setattr(launcher, "confirm", lambda question, default=True: True)
    monkeypatch.setattr(launcher, "find_cuda_index", lambda d, v, m=None: (None, "Could not reach download.pytorch.org", True))
    assert launcher.choose_torch(launcher.parse_args([]), python, fresh=False) == (None, False)
    assert not launcher.TORCH_STATE.exists()
    # No build for this Python: remembered, so the user is not asked on every start.
    monkeypatch.setattr(launcher, "find_cuda_index", lambda d, v, m=None: (None, "no CUDA build for Python 3.15", False))
    assert launcher.choose_torch(launcher.parse_args([]), python, fresh=False) == (None, False)
    assert launcher.load_torch_state()["declined"] is True and "3.15" in launcher.load_torch_state()["reason"]
    launcher.TORCH_STATE.unlink()
    monkeypatch.setattr(launcher, "find_cuda_index", lambda d, v, m=None: (index, "PyTorch 2.16.0 with CUDA 12.6", False))
    # With a terminal the user is asked; accepting upgrades the installed torch, declining is remembered.
    monkeypatch.setattr(launcher, "interactive", lambda: True)
    monkeypatch.setattr(launcher, "confirm", lambda question, default=True: True)
    assert launcher.choose_torch(launcher.parse_args([]), python, fresh=False) == (index, True)
    launcher.TORCH_STATE.unlink()
    monkeypatch.setattr(launcher, "confirm", lambda question, default=True: False)
    assert launcher.choose_torch(launcher.parse_args([]), python, fresh=False) == (None, False)
    assert launcher.load_torch_state()["declined"] is True
    before = calls["driver"]
    assert launcher.choose_torch(launcher.parse_args([]), python, fresh=True) == (None, False)
    assert calls["driver"] == before, "a declined offer is not repeated"

    # Explicit flags win over everything that was remembered.
    assert launcher.choose_torch(launcher.parse_args(["--cuda"]), python, fresh=False) == (index, True)
    assert launcher.load_torch_state()["index"] == index
    assert launcher.choose_torch(launcher.parse_args(["--no-cuda"]), python, fresh=True) == (None, False)
    assert launcher.load_torch_state().get("declined") is True
    assert launcher.choose_torch(launcher.parse_args(["--torch-index", "https://download.pytorch.org/whl/cpu"]), python, fresh=True) == ("https://download.pytorch.org/whl/cpu", True)
    assert launcher.load_torch_state()["index"] == "https://download.pytorch.org/whl/cpu"

    # --cuda without an NVIDIA driver explains itself instead of downloading anything.
    monkeypatch.setattr(launcher, "nvidia_driver", lambda: None)
    with pytest.raises(SystemExit):
        launcher.choose_torch(launcher.parse_args(["--cuda"]), python, fresh=False)

    # Linux and macOS never get the offer: the PyPI build already has CUDA there, or there is no CUDA at all.
    monkeypatch.setattr(launcher, "nvidia_driver", fake_driver)
    launcher.TORCH_STATE.unlink()
    monkeypatch.setattr(launcher, "WINDOWS", False)
    monkeypatch.setattr(launcher, "installed_torch", lambda: None)
    monkeypatch.setattr(launcher.platform, "system", lambda: "Linux")
    assert launcher.choose_torch(launcher.parse_args([]), python, fresh=True) == (None, False)
    monkeypatch.setattr(launcher.platform, "system", lambda: "Darwin")
    assert launcher.choose_torch(launcher.parse_args([]), python, fresh=True) == (None, False)


def test_setup_installs_torch_only_when_something_changes(tmp_path, monkeypatch):
    events = []
    monkeypatch.setattr(launcher, "INSTALL_LOG", tmp_path / "install.log")
    monkeypatch.setattr(launcher, "install_torch", lambda python, index, upgrade: events.append(("torch", index, upgrade)))
    monkeypatch.setattr(launcher, "install_requirements", lambda python: events.append(("requirements",)))
    monkeypatch.setattr(launcher, "verify_cuda", lambda python: events.append(("verify",)))
    index = "https://download.pytorch.org/whl/cu126"
    monkeypatch.setattr(launcher, "choose_torch", lambda args, python, fresh: (index, False) if fresh else (None, False))
    monkeypatch.setattr(launcher, "requirements_changed", lambda: True)
    launcher.setup(tmp_path / "python", launcher.parse_args([]))
    assert events == [("torch", index, False), ("requirements",), ("verify",)]
    events.clear()
    monkeypatch.setattr(launcher, "requirements_changed", lambda: False)
    launcher.setup(tmp_path / "python", launcher.parse_args([]))
    assert events == [("requirements",)]
    events.clear()
    monkeypatch.setattr(launcher, "choose_torch", lambda args, python, fresh: ("https://download.pytorch.org/whl/cpu", True))
    launcher.setup(tmp_path / "python", launcher.parse_args(["--torch-index", "https://download.pytorch.org/whl/cpu"]))
    assert events == [("torch", "https://download.pytorch.org/whl/cpu", True), ("requirements",)], "no CUDA verification for a CPU index"


def test_parse_args_gpu_flags_are_exclusive():
    import pytest

    assert launcher.parse_args(["--cuda"]).cuda and not launcher.parse_args(["--cuda"]).no_cuda
    assert launcher.parse_args(["--torch-index", "https://x"]).torch_index == "https://x"
    with pytest.raises(SystemExit):
        launcher.parse_args(["--cuda", "--no-cuda"])
