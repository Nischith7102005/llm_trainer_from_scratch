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
