@echo off
rem Start Forge on Windows. Double-click this file or run it from a terminal.
rem The first run creates .venv and installs the dependencies; later runs start immediately.
rem Options are passed through, e.g.:  run.bat --port 8080
rem With an NVIDIA GPU, run.bat --cuda installs the CUDA build of PyTorch (see README).
setlocal
cd /d "%~dp0"

set "FORGE_PYTHON="
py -3 -c "import sys" >nul 2>&1 && set "FORGE_PYTHON=py -3"
if not defined FORGE_PYTHON (
    python -c "import sys" >nul 2>&1 && set "FORGE_PYTHON=python"
)
if not defined FORGE_PYTHON (
    python3 -c "import sys" >nul 2>&1 && set "FORGE_PYTHON=python3"
)
if not defined FORGE_PYTHON (
    echo Python 3 was not found on this computer.
    echo.
    echo Install Python 3.12 or 3.13 ^(64-bit^) from https://www.python.org/downloads/windows/
    echo and tick "Add python.exe to PATH" in the installer. Then run this file again.
    echo If you just installed Python, close this window and open a new one first.
    echo.
    pause
    exit /b 1
)

%FORGE_PYTHON% run.py %*
set "FORGE_EXIT=%ERRORLEVEL%"
if not "%FORGE_EXIT%"=="0" (
    echo.
    echo Forge stopped with an error ^(code %FORGE_EXIT%^). Read the messages above.
    pause
)
endlocal & exit /b %FORGE_EXIT%
