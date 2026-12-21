# Forge — local LLM trainer from scratch

Forge is a localhost web app that trains a small language model from **random weights**, using text and images you upload. It saves your dataset, settings, training status, checkpoints, and exports locally. It can export the trained text decoder as a real **GGUF** file for llama.cpp and compatible chat apps.

## Run locally

Requirements: Python **3.10–3.12**, ~5 GB free disk space for the default PyTorch installation, and a CPU supported by PyTorch. No GPU is required: Tiny is designed to run on low-end CPUs, and the app reduces batch/cache sizes and CPU threads when resources are limited. CUDA-compatible NVIDIA/ROCm GPUs and Apple Silicon MPS are detected automatically when supported by the installed PyTorch build.

```bash
git clone https://github.com/Nischith7102005/llm_trainer_from_scratch.git
cd llm_trainer_from_scratch
./run.sh
```

Open **http://localhost:3000**. The first run creates `.venv` and installs dependencies; later runs start immediately. No Node.js or frontend build is required. To stop, press `Ctrl+C`.

Windows (PowerShell):

```powershell
git clone https://github.com/Nischith7102005/llm_trainer_from_scratch.git
cd llm_trainer_from_scratch
py -3 -m venv .venv
.\.venv\Scripts\python -m pip install -r requirements.txt
.\.venv\Scripts\python run.py
```

Manual Linux/macOS setup:

```bash
python3 -m venv .venv
.venv/bin/python -m pip install -r requirements.txt
.venv/bin/python run.py
```

Options:

```bash
./run.sh --port 8080
./run.sh --host 127.0.0.1 --port 3000
./run.sh --data-dir /path/to/persistent/workspace
```

The default host is `0.0.0.0` so a development preview can reach it. Use `--host 127.0.0.1` if you only want loopback access. Do not expose this unauthenticated app to the public internet. The API documentation is at **http://localhost:3000/docs**. On minimal Debian/Ubuntu systems, install `python3-venv` if `python3 -m venv` is unavailable.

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

## Development and tests

```bash
python3 -m venv .venv
.venv/bin/python -m pip install -r requirements-dev.txt
.venv/bin/python -m pytest -q
```

The frontend is plain HTML/CSS/JavaScript served by FastAPI. The Inter font is bundled locally under its OFL license. No frontend build step or external font service is needed.
