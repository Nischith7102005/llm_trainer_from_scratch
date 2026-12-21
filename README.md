# Forge — local LLM trainer from scratch

Forge is a localhost web app that trains a small language model from **random weights**, using text and images you upload. It saves your dataset, settings, training status, checkpoints, and exports locally. It can export the trained text decoder as a real **GGUF** file for llama.cpp and compatible chat apps.

## Run locally

Requirements: a 64-bit **Python 3.10–3.15** (3.12 or 3.13 recommended), internet access for the first run, and free disk space for PyTorch: about 1 GB on Windows and macOS, up to 5 GB on Linux where the default PyTorch build bundles CUDA libraries, and about 6 GB for the CUDA build on Windows. No GPU is required: Tiny is designed to run on low-end CPUs, and the app reduces batch/cache sizes and CPU threads when resources are limited. NVIDIA GPUs (CUDA) and Apple Silicon (MPS) are used automatically when the installed PyTorch build supports them; see [Using an NVIDIA GPU](#using-an-nvidia-gpu).

One command does everything on every platform: it creates a private `.venv` next to the code, installs the dependencies into it, and starts the server. Later runs start in seconds. No Node.js or frontend build is required.

### Windows

1. Install Python from [python.org](https://www.python.org/downloads/windows/) and tick **"Add python.exe to PATH"** in the installer (Python from the Microsoft Store works too).
2. Get the code: `git clone https://github.com/Nischith7102005/llm_trainer_from_scratch.git`, or **Code → Download ZIP** on GitHub and extract it.
3. Double-click **`run.bat`**, or run it from a terminal in that folder:

   ```powershell
   cd llm_trainer_from_scratch
   .\run.bat
   ```

   `py run.py` (or `python run.py`) does exactly the same. If Windows Defender Firewall asks whether Python may communicate on networks, either answer is fine: `localhost` always works, allowing it only matters for other devices on your network.
4. Open **http://localhost:3000**. Press `Ctrl+C` in the window to stop (answer `Y` if asked to terminate the batch job).

If an NVIDIA driver is installed, the first run asks whether to install the CUDA build of PyTorch (about 3 GB to download) so training can use the GPU; press Enter to accept. See [Using an NVIDIA GPU](#using-an-nvidia-gpu) for the details. If anything goes wrong, the launcher prints what to do next; see [Troubleshooting](#troubleshooting) below.

### macOS and Linux

```bash
git clone https://github.com/Nischith7102005/llm_trainer_from_scratch.git
cd llm_trainer_from_scratch
./run.sh
```

Open **http://localhost:3000**. To stop, press `Ctrl+C`. `python3 run.py` does the same as `./run.sh`, which also works from Git Bash and WSL on Windows. On minimal Debian/Ubuntu systems, install `python3-venv` first if the launcher asks for it.

### Options

```bash
./run.sh --port 8080                      # Windows: run.bat --port 8080
./run.sh --host 127.0.0.1 --port 3000
./run.sh --data-dir /path/to/persistent/workspace
./run.sh --setup-only                     # install dependencies without starting the server
./run.sh --no-venv                        # use the current interpreter (e.g. an activated conda env) instead of .venv
./run.sh --cuda                           # install the CUDA build of PyTorch for an NVIDIA GPU (Windows: run.bat --cuda)
./run.sh --no-cuda                        # never offer the CUDA build; keep the PyTorch package from PyPI
./run.sh --torch-index https://download.pytorch.org/whl/cpu   # install PyTorch from a specific index (here: the small CPU-only build on Linux)
```

The default host is `0.0.0.0` so a development preview can reach it. Use `--host 127.0.0.1` if you only want loopback access. Do not expose this unauthenticated app to the public internet. The API documentation is at **http://localhost:3000/docs**. `HOST`, `PORT`, and `FORGE_DATA_DIR` environment variables set the same options.

### Using an NVIDIA GPU

The PyTorch package on PyPI is **CPU-only on Windows**, so a plain `pip install torch` can never see a GPU there: Forge then shows *GPU found but not usable yet* in the Hardware panel together with the command to fix it. The launcher handles this for you:

- On the **first run** on Windows, if an NVIDIA driver is installed (`nvidia-smi` works), the launcher offers the CUDA build from [download.pytorch.org](https://download.pytorch.org/whl/) instead. It picks the newest CUDA version your driver supports that has a build for your Python, downloads about 3 GB (about 6 GB on disk), and checks that PyTorch can actually use the GPU before Forge starts.
- If Forge is **already installed** with the CPU build, nothing is replaced behind your back: run `run.bat --cuda` (or `./run.sh --cuda`) once to switch. The choice is remembered in `.venv/forge-torch.json`, so later dependency updates keep the CUDA build. `--no-cuda` stops the offer for good; to return to the small CPU-only package, delete `.venv` and run `run.bat --no-cuda`.
- If the launcher reports that the driver is too old for current PyTorch builds, update it at [nvidia.com/drivers](https://www.nvidia.com/drivers) and run `run.bat --cuda` again. If PyTorch installs but CUDA still cannot be initialized, the Hardware panel says which CUDA version the driver needs to support.
- On **Linux** the PyPI package already contains CUDA support, so there is nothing to do; on **macOS** Apple Silicon is used through MPS. AMD and Intel GPUs are not supported: Forge trains on the CPU on those machines.

To check by hand: `nvidia-smi` shows the driver and the CUDA version it supports, and `.\.venv\Scripts\python -c "import torch; print(torch.__version__, torch.version.cuda, torch.cuda.is_available())"` prints the installed build (`2.x.x+cpu` is the CPU-only build; `+cu128` and similar are CUDA builds).

### Manual setup

If you prefer to manage the environment yourself, install `requirements.txt` into any Python 3.10–3.15 and start `run.py` with it. `run.py` recognizes the project's own `.venv`; for any other interpreter pass `--no-venv`.

```powershell
py -m venv .venv                                        # Windows
.\.venv\Scripts\python -m pip install -r requirements.txt
.\.venv\Scripts\python run.py
```

```bash
python3 -m venv .venv                                   # macOS / Linux
.venv/bin/python -m pip install -r requirements.txt
.venv/bin/python run.py
```

To start over at any time, delete the `.venv` folder and run the launcher again; your data in `workspace/` is untouched. For an NVIDIA GPU on Windows run `run.bat --cuda`, or install the CUDA build yourself with the pip command from [pytorch.org](https://pytorch.org/get-started/locally/), run as `.\.venv\Scripts\python -m pip install ...`; the launcher keeps whatever PyTorch is installed as long as it satisfies `requirements.txt`.

## Use it

1. **Upload data.** Drop in UTF-8 text (`.txt`, `.md`, `.csv`, `.json`, `.jsonl`, and more) and images (`.png`, `.jpg`, `.jpeg`, `.webp`, `.bmp`, `.gif`). Limit: 20 MB per file, 200 MB total.
2. **Caption images.** Pair `cat.jpg` with `cat.txt` or `cat.caption.txt`, or click an image and edit its caption. If Tesseract is installed locally, OCR is tried when no caption is available; otherwise the filename is a weak fallback label. Tesseract is optional and is not the language model.
3. **Configure and train.** Choose Tiny, Small, or Medium, then set context, target steps, batch size, and learning rate. The default **Auto** batch adapts to available CPU cores, RAM, and GPU memory. Auto device prefers CUDA, then Apple MPS, then CPU; CPU-only training is fully supported. The model starts from random weights; no pretrained model, tokenizer, or weights are downloaded. It is a causal transformer with RMSNorm, RoPE, and SwiGLU. Images use a from-scratch convolutional encoder; text and image batches are alternated when both are present.
4. **Pause or resume.** The app saves checkpoints at the configured interval and when you pause or finish. On restart, an interrupted run recovers to its latest saved checkpoint. The checkpoint includes model weights, optimizer state, and random state.
5. **Export.** Click **Convert to GGUF** after at least one training step. Pause first if training is running. The download is an F32 Llama-compatible GGUF with a reversible 259-token byte tokenizer. The optional visual encoder stays in the PyTorch checkpoint; **GGUF exports are text-only**.
6. **Chat.** The Playground can generate text from the latest checkpoint on the selected device. For external chat, open the GGUF in a recent llama.cpp, LM Studio, or Ollama. A basic completion-style chat template is embedded; it is not instruction tuning.

### Hardware and performance

- **Settings → Hardware & performance** shows the detected CPU model, available/logical cores, RAM, CUDA GPUs and their memory, or Apple MPS. The overview also shows a compact hardware summary; `/api/hardware` exposes the same detection and effective plan. Container CPU quotas and memory limits are respected when exposed by the OS.
- **Low-end CPUs:** Tiny, short context (64–128), and Auto batch are the safest defaults. The app uses fewer PyTorch threads, small microbatches, bounded caches, and streams large text files rather than loading them all into RAM. Short samples do not run through unnecessary padding.
- **Better hardware:** more CPU cores increase the number of training threads and the automatic batch; CUDA can use larger batches and BF16/FP16 mixed precision on supported GPUs. Apple MPS is used when available. Explicit batches are preserved through gradient accumulation when memory calls for smaller microbatches.
- **Memory pressure:** Auto reduces the microbatch and, if a GPU still runs out of memory, retries on CPU without discarding completed steps. Explicit GPU selection reports an error instead of silently switching; choose Auto or CPU if needed. Checkpoints store model and optimizer tensors on CPU so a run can resume on a different device.

### Example: llama.cpp

After exporting, download the file from Forge, then run it with a current llama.cpp build:

```bash
./build/bin/llama-completion -m /path/to/your-model.gguf -p "Once upon a time" -n 100
```

### Example: Ollama

Create a `Modelfile` next to your exported GGUF:

```text
FROM ./your-model.gguf
```

Then run:

```bash
ollama create my-forge-model -f Modelfile
ollama run my-forge-model
```

## What is saved?

By default, everything is under `workspace/` (ignored by Git):

```text
workspace/
  forge.sqlite3          # project, settings, file metadata, metrics, events, exports, chat
  uploads/              # original files and image thumbnails
  checkpoints/latest.pt # resumable model and optimizer checkpoint
  exports/              # exported GGUF files
```

Keep this directory to preserve progress. Resetting training removes the current checkpoint and metrics but keeps uploads and exported files. Deleting an uploaded file removes it from disk. No cloud storage or account is used.

## Honest expectations

A tiny model trained from scratch is an educational/experimental model, not a replacement for a large pretrained assistant. It learns byte patterns, not general world knowledge, unless your data and compute are sufficient. Early outputs can be noisy or repetitive. Use substantial, varied data and enough training steps; image-only training is limited by caption quality. The visual encoder is trained jointly with the decoder but is not exported to standard text GGUF.

## Troubleshooting

The launcher checks the Python version and architecture before installing anything and translates the usual pip errors into instructions. The complete pip output of the last install is in `.venv/install.log`.

| What you see | What it means and what to do |
| --- | --- |
| `Python was not found; run without arguments to install from the Microsoft Store`, `'py' is not recognized` | Python is not installed or not on `PATH`. Install it from [python.org](https://www.python.org/downloads/windows/) with **"Add python.exe to PATH"** ticked, then open a **new** terminal. |
| `No matching distribution found for torch`, or pip tries to build `numpy`/`Pillow` and fails with `Microsoft Visual C++ 14.0 or greater is required` | There is no prebuilt PyTorch for this Python: it is newer than PyTorch supports, 32-bit, or Windows on Arm. Install 64-bit Python 3.12 or 3.13 alongside and run `py -3.13 run.py` once; `py -0` lists installed versions. `.venv` remembers the Python it was created with. |
| `OSError: [WinError 126] ... c10.dll or one of its dependencies` or `DLL load failed` when starting | Windows cannot load PyTorch. Install the [Microsoft Visual C++ Redistributable (x64)](https://aka.ms/vs/17/release/vc_redist.x64.exe) and restart. If it persists, delete `.venv` and run again (an interrupted download can leave PyTorch half installed). |
| `[WinError 206] The filename or extension is too long` during the install | The folder path is too long for some files inside PyTorch. Move the folder to a short path such as `C:\forge`, or enable long paths once in an administrator PowerShell: `New-ItemProperty -Path HKLM:\SYSTEM\CurrentControlSet\Control\FileSystem -Name LongPathsEnabled -Value 1 -PropertyType DWORD -Force`. |
| `No Python at 'C:\...\python3xx.dll'` | The Python that created `.venv` was uninstalled or upgraded. The launcher recreates `.venv` automatically; if you started the venv Python by hand, delete the `.venv` folder. |
| `Access is denied`, `[WinError 5]`, `[WinError 32]`, or an install that hangs | Antivirus, OneDrive/Dropbox sync, or a still-running Forge is holding a file. Close Forge, keep the folder outside synced locations, and run again. |
| `running scripts is disabled on this system` | PowerShell's execution policy blocks `Activate.ps1`. You never need to activate: use `run.bat` or `.\.venv\Scripts\python run.py`. |
| Browser cannot open `http://0.0.0.0:3000` | Browsers refuse that address; use **http://localhost:3000**, which the launcher prints. |
| Windows Defender Firewall prompt | Allow or cancel: `localhost` works either way. Use `--host 127.0.0.1` to avoid the prompt entirely. |
| `ensurepip is not available` on Debian/Ubuntu | `sudo apt install python3-venv`, then run `./run.sh` again. |
| The Hardware panel says **GPU found but not usable yet**, or the activity log warns that the PyTorch build has no CUDA support | PyTorch is the CPU-only build from PyPI, which is all `pip` offers on Windows. Stop Forge and run `run.bat --cuda` (or `./run.sh --cuda`); see [Using an NVIDIA GPU](#using-an-nvidia-gpu). |
| `PyTorch ... was built for CUDA 12.8, but the NVIDIA driver only supports CUDA 12.6` | The driver is older than the installed PyTorch build. Update it at [nvidia.com/drivers](https://www.nvidia.com/drivers) and restart Forge; no reinstall is needed. |
| `No NVIDIA driver was found (nvidia-smi is missing)` after `--cuda` | Windows has no NVIDIA driver, or the GPU is AMD/Intel. Install the driver from [nvidia.com/drivers](https://www.nvidia.com/drivers); other GPU brands are not supported and Forge trains on the CPU. |
| The CUDA install fails with `No matching distribution found for torch` from `download.pytorch.org` | There is no CUDA build for this Python version yet. Use Python 3.12 or 3.13 (`py -3.13 run.py --cuda` after deleting `.venv`), or pass another index with `--torch-index`. |
| `$'\r': command not found` from `./run.sh` | The script was checked out with Windows line endings. `.gitattributes` prevents this; if you edited the file, save it with LF endings or run `python run.py` directly. |

## Development and tests

```bash
./run.sh --setup-only                                   # Windows: run.bat --setup-only
.venv/bin/python -m pip install -r requirements-dev.txt  # Windows: .\.venv\Scripts\python -m pip install -r requirements-dev.txt
.venv/bin/python -m pytest -q                            # Windows: .\.venv\Scripts\python -m pytest -q
```

Dependencies are declared as compatible ranges in `requirements.txt` rather than exact pins, because exact pins only have prebuilt wheels for a narrow set of Python versions and made installation fail on Windows with a current Python. The frontend is plain HTML/CSS/JavaScript served by FastAPI. The Inter font is bundled locally under its OFL license. No frontend build step or external font service is needed.
