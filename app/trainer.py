"""Background training, resumable checkpoints, export, and local generation."""

from __future__ import annotations

import gc
import math
import os
import re
import threading
import time
import uuid
from contextlib import nullcontext
from pathlib import Path
from typing import Any

import torch
from torch.nn import functional as F

from .config import PRESETS, parameter_count
from .data import Dataset
from .hardware import Hardware, clear_device, configure_torch, device_string, is_device_error, is_out_of_memory, recovery_plan, resolve_device, training_plan
from .model import ForgeModel, IMAGE_TOKENS, export_gguf
from .store import Store, now


def replace_file(source: Path, target: Path, attempts: int = 6) -> None:
    """Atomically move ``source`` over ``target``.

    On Windows the rename fails with PermissionError while antivirus, search
    indexing, or a sync client briefly holds the previous file open; those
    locks clear within a moment, so retry before giving up.
    """
    for attempt in range(attempts):
        try:
            os.replace(source, target)
            return
        except PermissionError:
            if attempt == attempts - 1:
                raise
            time.sleep(0.25 * (attempt + 1))


class Trainer:
    def __init__(self, store: Store):
        self.store = store
        self.lock = threading.RLock()
        self.chat_lock = threading.Lock()
        self.stop_event = threading.Event()
        self.thread: threading.Thread | None = None
        self.chat_model: ForgeModel | None = None
        self.chat_key: tuple[int, int, str] | None = None
        self.checkpoint = store.root / "checkpoints" / "latest.pt"
        self.hardware = Hardware()
        configure_torch(self.plan()['cpu_threads'])
        self.recover()
        hint = self.hardware.hint
        if hint and all(event['message'] != hint for event in self.store.events()):
            self.store.add_event('warning', hint)

    def recover(self) -> None:
        state = self.store.training()
        if state["status"] in ("running", "pausing"):
            checkpoint_step = 0
            if self.checkpoint.exists():
                checkpoint = torch.load(self.checkpoint, map_location="cpu", weights_only=False)
                if checkpoint["run_id"] == state["run_id"]:
                    checkpoint_step = checkpoint["step"]
                    self.store.clear_metrics_after(state["run_id"], checkpoint_step)
                    self.store.update_meta("training", status="paused", step=checkpoint_step, tokens=checkpoint["tokens"], elapsed=checkpoint["elapsed"], loss=checkpoint.get("loss"), best_loss=checkpoint.get("best_loss"), checkpoint_step=checkpoint_step, error=None)
            if not checkpoint_step:
                self.store.clear_metrics(state["run_id"])
                self.store.update_meta("training", status="idle", step=0, tokens=0, elapsed=0.0, loss=None, best_loss=None, checkpoint_step=0, error=None)
            self.store.add_event("warning", f"Recovered after an interrupted session. Resume from step {checkpoint_step}.")
        elif state["status"] == "idle" and state["step"]:
            self.store.update_meta("training", status="paused")

    def devices(self) -> dict[str, Any]:
        hardware = self.hardware.snapshot()
        return {**hardware, 'threads': torch.get_num_threads()}

    def plan(self, config: dict[str, Any] | None = None, forced: str | None = None) -> dict[str, Any]:
        config = config or self.store.config()
        try:
            return training_plan(config, self.devices(), forced)
        except ValueError:
            plan = training_plan(config, self.devices(), 'cpu')
            plan['unavailable'] = True
            hint = self.devices().get('hint') if config['device'] == 'cuda' else None
            plan['note'] = f"{config['device'].upper()} is not available here. Choose Auto or CPU to start." + (f" {hint}" if hint else '')
            return plan

    def device(self, requested: str) -> torch.device:
        backend, index = resolve_device(requested, self.devices())
        return torch.device(device_string(backend, index))

    def is_running(self) -> bool:
        return self.thread is not None and self.thread.is_alive()

    def start(self) -> dict[str, Any]:
        with self.lock:
            state = self.store.training()
            if self.is_running() or state["status"] in ("running", "pausing"):
                raise ValueError("Training is already running.")
            config = self.store.config()
            if state["step"] >= config["steps"]:
                raise ValueError("The target has been reached. Increase training steps or reset to start again.")
            if not self.store.files():
                raise ValueError("Upload at least one text file or image before starting training.")
            if state["step"] and not self.checkpoint.exists():
                raise ValueError("The checkpoint is missing. Reset training to start a new run.")
            device = self.device(config["device"])
            plan = self.plan(config)
            if not self.chat_lock.acquire(blocking=False):
                raise ValueError("Wait for the Playground response to finish before starting training.")
            try:
                configure_torch(plan['cpu_threads'])
                self.stop_event.clear()
                self.store.update_meta("training", status="running", error=None, started_at=state["started_at"] or now(), finished_at=None, device=str(device), execution=plan)
                self.store.add_event("info", f"Training {'resumed from checkpoint' if state['step'] else 'started from random weights'} at step {state['step']} on {plan['gpu_name'] or 'CPU'}.")
                self.thread = threading.Thread(target=self._run, args=(config.copy(),), name="forge-training", daemon=True)
                self.thread.start()
                return self.store.training()
            finally:
                self.chat_lock.release()

    def pause(self) -> dict[str, Any]:
        with self.lock:
            state = self.store.training()
            if not self.is_running() and state["status"] not in ("running", "pausing"):
                raise ValueError("Training is not running.")
            self.stop_event.set()
            self.store.update_meta("training", status="pausing")
            return self.store.training()

    def reset(self) -> dict[str, Any]:
        with self.lock:
            if self.is_running():
                raise ValueError("Pause training before resetting.")
            state = self.store.reset_training()
            if self.checkpoint.exists():
                self.checkpoint.unlink()
            self.chat_model = None
            self.chat_key = None
            return state

    @staticmethod
    def _cpu_tree(value: Any) -> Any:
        if isinstance(value, torch.Tensor):
            return value.detach().cpu()
        if isinstance(value, dict):
            return {key: Trainer._cpu_tree(item) for key, item in value.items()}
        if isinstance(value, list):
            return [Trainer._cpu_tree(item) for item in value]
        if isinstance(value, tuple):
            return tuple(Trainer._cpu_tree(item) for item in value)
        return value

    def _save_checkpoint(self, model: ForgeModel, optimizer: torch.optim.Optimizer, dataset: Dataset, step: int, tokens: int, elapsed: float, config: dict[str, Any], run_id: int) -> None:
        tmp = self.checkpoint.with_suffix(".tmp")
        current = self.store.training()
        device = next(model.parameters()).device
        payload = {
            "version": 1, "model_state": self._cpu_tree(model.state_dict()),
            "optimizer_state": self._cpu_tree(optimizer.state_dict()), "step": step, "tokens": tokens, "elapsed": elapsed,
            "loss": current["loss"], "best_loss": current["best_loss"], "config": config, "run_id": run_id,
            "rng_state": dataset.rng.getstate(), "torch_rng_state": torch.get_rng_state(), "device": str(device),
        }
        if device.type == 'cuda':
            payload['cuda_rng_state'] = torch.cuda.get_rng_state(device).cpu()
        elif device.type == 'mps' and hasattr(torch.mps, 'get_rng_state'):
            payload['mps_rng_state'] = torch.mps.get_rng_state().cpu()
        torch.save(payload, tmp)
        replace_file(tmp, self.checkpoint)
        self.store.update_meta("training", checkpoint_step=step, checkpoint_at=now())

    @staticmethod
    def _training_step(model: ForgeModel, optimizer: torch.optim.Optimizer, dataset: Dataset, step: int, config: dict[str, Any], plan: dict[str, Any], scaler: Any) -> tuple[float, int]:
        device = torch.device(plan['device'])
        remaining = plan['batch_size']
        batches = []
        total_tokens = 0
        while remaining:
            size = min(remaining, plan['micro_batch_size'])
            x, y, images, count = dataset.batch(step, size, config['context'], torch.device('cpu'), compact=True)
            batches.append((x, y, images))
            total_tokens += count
            remaining -= size
        if not total_tokens:
            raise ValueError('The dataset produced no training tokens.')
        optimizer.zero_grad(set_to_none=True)
        loss_sum = None
        precision = plan['precision']
        for x, y, images in batches:
            x, y = x.to(device, non_blocking=True), y.to(device, non_blocking=True)
            if images is not None:
                images = images.to(device, non_blocking=True)
            context = torch.autocast(device_type=plan['backend'], dtype=torch.bfloat16 if precision == 'bf16' else torch.float16) if precision in ('bf16', 'fp16') else nullcontext()
            with context:
                logits = model(x, images)
                if images is not None:
                    logits = logits[:, IMAGE_TOKENS:, :]
                loss = F.cross_entropy(logits.float().reshape(-1, logits.shape[-1]), y.reshape(-1), ignore_index=-100, reduction='sum')
            loss_sum = loss.detach() if loss_sum is None else loss_sum + loss.detach()
            if scaler is not None:
                scaler.scale(loss / total_tokens).backward()
            else:
                (loss / total_tokens).backward()
            del logits, loss, x, y, images
        loss_value = float(loss_sum.item()) / total_tokens
        if not math.isfinite(loss_value):
            raise ValueError('Training loss became non-finite. Try a lower learning rate or reset the run.')
        if scaler is not None:
            scaler.unscale_(optimizer)
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        if scaler is not None:
            scaler.step(optimizer)
            scaler.update()
        else:
            optimizer.step()
        return loss_value, total_tokens

    def _run(self, config: dict[str, Any]) -> None:
        state = self.store.training()
        step = state['step']
        tokens = state['tokens']
        elapsed_base = state['elapsed']
        best_loss = state['best_loss']
        run_id = state['run_id']
        plan = state.get('execution') or self.plan(config)
        started = time.monotonic()
        while True:
            model = optimizer = dataset = scaler = None
            rng_before = None
            try:
                device = torch.device(plan['device'])
                configure_torch(plan['cpu_threads'])
                torch.manual_seed(config['seed'])
                model = ForgeModel(config['preset'], config['context']).to(device)
                optimizer = torch.optim.AdamW(model.parameters(), lr=config['learning_rate'], weight_decay=0.01)
                dataset = Dataset(self.store.root, self.store.files(), config['seed'], image_cache_size=plan['image_cache_size'], text_cache_bytes=plan.get('text_cache_bytes', 8 * 1024 * 1024))
                if step:
                    checkpoint = torch.load(self.checkpoint, map_location='cpu', weights_only=False)
                    if checkpoint['run_id'] != run_id or checkpoint['step'] != step:
                        raise ValueError('The checkpoint does not match the current run. Reset training to start again.')
                    model.load_state_dict(checkpoint['model_state'])
                    optimizer.load_state_dict(checkpoint['optimizer_state'])
                    for group in optimizer.param_groups:
                        group['lr'] = config['learning_rate']
                    dataset.rng.setstate(checkpoint['rng_state'])
                    torch.set_rng_state(checkpoint['torch_rng_state'])
                    if device.type == 'cuda' and checkpoint.get('cuda_rng_state') is not None:
                        try:
                            torch.cuda.set_rng_state(checkpoint['cuda_rng_state'], device)
                        except (RuntimeError, ValueError):
                            pass
                    elif device.type == 'mps' and checkpoint.get('mps_rng_state') is not None and hasattr(torch.mps, 'set_rng_state'):
                        try:
                            torch.mps.set_rng_state(checkpoint['mps_rng_state'])
                        except (RuntimeError, ValueError):
                            pass
                if plan['precision'] == 'fp16':
                    scaler = torch.amp.GradScaler('cuda')
                model.train()
                while step < config['steps'] and not self.stop_event.is_set():
                    rng_before = dataset.rng.getstate()
                    loss_value, batch_tokens = self._training_step(model, optimizer, dataset, step, config, plan, scaler)
                    rng_before = None
                    step += 1
                    tokens += batch_tokens
                    best_loss = loss_value if best_loss is None else min(best_loss, loss_value)
                    elapsed = elapsed_base + time.monotonic() - started
                    self.store.add_metric(run_id, step, loss_value, tokens, elapsed)
                    self.store.update_meta('training', step=step, tokens=tokens, elapsed=elapsed, loss=loss_value, best_loss=best_loss)
                    if step % config['checkpoint_every'] == 0:
                        self._save_checkpoint(model, optimizer, dataset, step, tokens, elapsed, config, run_id)
                        self.store.add_event('checkpoint', f'Checkpoint saved at step {step:,}.')
                elapsed = elapsed_base + time.monotonic() - started
                if step and (not self.checkpoint.exists() or self.store.training()['checkpoint_step'] != step):
                    self._save_checkpoint(model, optimizer, dataset, step, tokens, elapsed, config, run_id)
                completed = step >= config['steps']
                self.store.update_meta('training', status='completed' if completed else 'paused', elapsed=elapsed, finished_at=now() if completed else None)
                self.store.add_event('success' if completed else 'info', f"Training {'completed' if completed else 'paused'} at step {step:,}." + (' Your model is ready to export.' if completed else ' Progress was saved.'))
                return
            except Exception as exc:
                elapsed = elapsed_base + time.monotonic() - started
                if dataset is not None and rng_before is not None:
                    dataset.rng.setstate(rng_before)
                if step and model is not None and optimizer is not None and dataset is not None:
                    try:
                        self._save_checkpoint(model, optimizer, dataset, step, tokens, elapsed, config, run_id)
                    except Exception:
                        pass
                retry = recovery_plan(plan, config, self.devices(), exc)
                if retry is not None:
                    message = retry['note']
                    self.store.update_meta('training', execution=retry, device=retry['device'], elapsed=elapsed)
                    self.store.add_event('warning', message)
                    model = optimizer = dataset = scaler = None
                    clear_device(plan['backend'])
                    gc.collect()
                    plan = retry
                    continue
                message = str(exc)
                if is_out_of_memory(exc):
                    if plan['backend'] == 'cpu':
                        message = 'Not enough CPU memory. Try Tiny, a shorter context, or close other apps. ' + message
                    else:
                        message = f"{plan['backend'].upper()} ran out of memory. Choose Auto or CPU, or reduce the batch size/context. {message}"
                elif is_device_error(exc) and plan['backend'] != 'cpu':
                    message = f"The {plan['backend'].upper()} backend could not run this operation. Choose Auto or CPU. {message}"
                self.store.update_meta('training', status='failed', error=message, elapsed=elapsed)
                self.store.add_event('error', f'Training failed: {message}')
                return

    def export(self) -> dict[str, Any]:
        with self.lock:
            state = self.store.training()
            if self.is_running() or state["status"] in ("running", "pausing"):
                raise ValueError("Pause training before exporting so the latest checkpoint can be saved.")
            if not state["step"] or not self.checkpoint.exists():
                raise ValueError("Train at least one step before exporting a model.")
            for old in self.store.exports():
                if old["run_id"] == state["run_id"] and old["step"] == state["step"] and (self.store.root / old["path"]).exists():
                    return old
            checkpoint = torch.load(self.checkpoint, map_location="cpu", weights_only=False)
            if checkpoint["step"] != state["step"]:
                raise ValueError("The latest checkpoint does not match this run. Resume and pause to save it first.")
            config = checkpoint["config"]
            model = ForgeModel(config["preset"], config["context"])
            model.load_state_dict(checkpoint["model_state"])
            model.eval()
            project = self.store.get_meta("project")["name"]
            slug = re.sub(r"[^a-zA-Z0-9._-]+", "-", project.strip()).strip(".-")[:60] or "forge-model"
            filename = f"{slug}-step-{state['step']}.gguf"
            export_id = uuid.uuid4().hex
            path = self.store.root / "exports" / f"{export_id}.gguf"
            try:
                export_gguf(model, path, config, project, state["step"])
            except Exception:
                if path.exists():
                    path.unlink()
                raise
            result = self.store.add_export(filename, path, path.stat().st_size, state["step"], state["run_id"], export_id)
            self.store.add_event("success", f"GGUF exported at step {state['step']:,}. The text model is ready to download.")
            return result

    def _load_chat_model(self, key: tuple[int, int, str], device: torch.device) -> ForgeModel:
        if self.chat_key == key and self.chat_model is not None:
            return self.chat_model
        self.chat_model = None
        self.chat_key = None
        checkpoint = torch.load(self.checkpoint, map_location='cpu', weights_only=False)
        model = ForgeModel(checkpoint['config']['preset'], checkpoint['config']['context'])
        model.load_state_dict(checkpoint['model_state'])
        model = model.to(device).eval()
        self.chat_model = model
        self.chat_key = key
        return model

    def chat(self, prompt: str, max_tokens: int = 100, temperature: float = 0.8) -> str:
        state = self.store.training()
        if self.is_running() or state['status'] in ('running', 'pausing'):
            raise ValueError('Pause training before chatting with the latest checkpoint.')
        if not state['step'] or not self.checkpoint.exists():
            raise ValueError('Train and save a checkpoint before chatting with your model.')
        if not prompt.strip():
            raise ValueError('Enter a prompt to continue.')
        if not self.chat_lock.acquire(blocking=False):
            raise ValueError('Another Playground response is being generated. Please wait.')
        try:
            config = self.store.config()
            plan = self.plan(config)
            if plan.get('unavailable'):
                plan = self.plan(config, 'cpu')
            device = torch.device(plan['device'])
            configure_torch(plan['cpu_threads'])
            stat = self.checkpoint.stat()
            history = self.store.chat()[-6:]
            parts = [f"{message['role'].capitalize()}: {message['content']}" for message in history]
            parts.extend([f'User: {prompt}', 'Assistant:'])
            context = '\n'.join(parts)

            def generate(target: torch.device, precision: str) -> str:
                model = self._load_chat_model((stat.st_mtime_ns, stat.st_size, str(target)), target)
                tokens = min(max_tokens, max(1, model.context // 2))
                max_prompt = model.context - tokens - 1
                encoded = context.encode('utf-8')
                text = encoded[-max_prompt:].decode('utf-8', errors='ignore') if len(encoded) > max_prompt else context
                autocast = torch.autocast(device_type=target.type, dtype=torch.bfloat16 if precision == 'bf16' else torch.float16) if precision in ('bf16', 'fp16') else nullcontext()
                with autocast:
                    return model.generate(text, max_tokens=tokens, temperature=temperature)

            try:
                response = generate(device, plan['precision'])
            except Exception as exc:
                if not (is_out_of_memory(exc) or is_device_error(exc)) or device.type == 'cpu' or config['device'] != 'auto':
                    raise
                self.chat_model = None
                self.chat_key = None
                clear_device(device.type)
                gc.collect()
                message = 'Playground GPU memory was insufficient; generated on CPU instead.' if is_out_of_memory(exc) else 'The Playground GPU backend could not run this operation; generated on CPU instead.'
                self.store.add_event('warning', message)
                response = generate(torch.device('cpu'), 'fp32')
            response = ''.join(ch for ch in response if ch in '\n\t' or ord(ch) >= 32).strip()
            if not response:
                response = '[The model produced an empty response. Try a longer prompt or train it more.]'
            self.store.add_chat('user', prompt)
            self.store.add_chat('assistant', response)
            return response
        finally:
            self.chat_lock.release()

    def state(self) -> dict[str, Any]:
        training = self.store.training()
        config = self.store.config()
        files = self.store.files()
        public_files = [{k: v for k, v in f.items() if k not in ("path", "sha256")} for f in files]
        exports = [{k: v for k, v in e.items() if k != "path"} for e in self.store.exports()]
        plan = self.plan(config)
        last = training.get('execution')
        hardware = self.devices()
        last_available = bool(last and (last.get('backend') == 'cpu' or (last.get('backend') == 'cuda' and hardware['cuda'] and any(g['index'] == last.get('gpu_index') for g in hardware['gpus'])) or (last.get('backend') == 'mps' and hardware['mps'])))
        if last_available and last.get('config_key') == plan.get('config_key') and training['step']:
            plan = last
        return {
            "project": self.store.get_meta("project"), "config": config, "training": training,
            "files": public_files, "metrics": self.store.metrics(training["run_id"]),
            "events": self.store.events(), "exports": exports, "chat": self.store.chat(),
            "hardware": hardware, "execution": plan, "presets": PRESETS, "parameters": parameter_count(config["preset"]),
            "stats": {"files": len(files), "text": sum(f["kind"] == "text" for f in files), "images": sum(f["kind"] == "image" for f in files), "bytes": sum(f["size"] for f in files), "tokens": sum(f["tokens"] for f in files)},
        }
