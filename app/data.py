"""Dataset preparation and batching for text and captioned images."""

from __future__ import annotations

import random
import re
from collections import OrderedDict
from pathlib import Path
from typing import Any

import numpy as np
import torch
from PIL import Image, ImageOps

from .model import BOS, EOS, IMAGE_SIZE, IMAGE_TOKENS


def read_text(path: Path) -> str:
    return path.read_text(encoding="utf-8-sig")


def image_tensor(path: Path) -> torch.Tensor:
    with Image.open(path) as image:
        image = ImageOps.exif_transpose(image).convert("RGB").resize((IMAGE_SIZE, IMAGE_SIZE), Image.Resampling.BILINEAR)
        pixels = np.asarray(image, dtype=np.float32) / 127.5 - 1.0
    return torch.from_numpy(pixels.copy()).permute(2, 0, 1)


def filename_caption(name: str) -> str:
    stem = Path(name).stem
    stem = re.sub(r"[_-]+", " ", stem)
    stem = re.sub(r"\s+", " ", stem).strip()
    return stem or "image"


class TextSource:
    """A large UTF-8 file indexed by byte length, without loading it into RAM."""

    def __init__(self, path: Path):
        self.path = path
        with path.open('rb') as file:
            self.offset = 3 if file.read(3) == b'\xef\xbb\xbf' else 0
        self.length = path.stat().st_size - self.offset

    def __len__(self) -> int:
        return self.length

    def window(self, start: int, end: int) -> bytes:
        with self.path.open('rb') as file:
            file.seek(self.offset + start)
            return file.read(end - start)


def text_source(path: Path, cache_bytes: int) -> bytes | TextSource | None:
    if path.stat().st_size <= min(64 * 1024, cache_bytes):
        text = read_text(path)
        return text.encode('utf-8') if text.strip() else None
    # Check that large files are not whitespace-only without holding them in RAM.
    with path.open('r', encoding='utf-8-sig') as file:
        while chunk := file.read(64 * 1024):
            if chunk.strip():
                return TextSource(path)
    return None


class Dataset:
    def __init__(self, root: Path, files: list[dict[str, Any]], seed: int, image_cache_size: int = 32, text_cache_bytes: int = 8 * 1024 * 1024):
        self.root = root
        self.rng = random.Random(seed)
        self.texts: list[bytes | TextSource] = []
        self.images: list[tuple[Path, str]] = []
        self.image_cache_size = max(0, image_cache_size)
        self.image_cache: OrderedDict[Path, torch.Tensor] = OrderedDict()
        remaining_cache = max(0, text_cache_bytes)
        for file in files:
            path = root / file['path']
            if file['kind'] == 'text':
                source = text_source(path, remaining_cache)
                if source is not None:
                    self.texts.append(source)
                    if isinstance(source, bytes):
                        remaining_cache -= len(source)
            elif file['kind'] == 'image':
                caption = file.get('caption') or filename_caption(file['name'])
                self.images.append((path, caption))
        if not self.texts and not self.images:
            raise ValueError('Add at least one non-empty text file or image before training.')

    def kind_for_step(self, step: int) -> str:
        if self.texts and self.images:
            return 'image' if step % 2 == 0 else 'text'
        return 'image' if self.images else 'text'

    def _image(self, path: Path) -> torch.Tensor:
        if path in self.image_cache:
            self.image_cache.move_to_end(path)
            return self.image_cache[path]
        image = image_tensor(path)
        if self.image_cache_size:
            self.image_cache[path] = image
            while len(self.image_cache) > self.image_cache_size:
                self.image_cache.popitem(last=False)
        return image

    def batch(self, step: int, batch_size: int, context: int, device: torch.device, compact: bool = False) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor | None, int]:
        kind = self.kind_for_step(step)
        max_text = context - (IMAGE_TOKENS if kind == 'image' else 0)
        x = torch.zeros((batch_size, max_text), dtype=torch.long)
        y = torch.full((batch_size, max_text), -100, dtype=torch.long)
        image_tensors = []
        for i in range(batch_size):
            if kind == 'text':
                source = self.rng.choice(self.texts)
            else:
                path, caption = self.rng.choice(self.images)
                image_tensors.append(self._image(path))
                source = caption.encode('utf-8')
            total = len(source) + 2
            start = self.rng.randrange(total - max_text) if total > max_text + 1 else 0
            end = min(total, start + max_text + 1)
            full = []
            if start == 0:
                full.append(BOS)
            data_start, data_end = max(0, start - 1), min(len(source), end - 1)
            if data_start < data_end:
                full.extend(source[data_start:data_end] if isinstance(source, bytes) else source.window(data_start, data_end))
            if end == total:
                full.append(EOS)
            length = len(full) - 1
            x[i, :length] = torch.tensor(full[:-1], dtype=torch.long)
            y[i, :length] = torch.tensor(full[1:], dtype=torch.long)
        tokens = int((y != -100).sum().item())
        if compact:
            valid = (y != -100).any(dim=0).nonzero()
            if len(valid):
                width = int(valid[-1].item()) + 1
                x, y = x[:, :width], y[:, :width]
        images = torch.stack(image_tensors) if image_tensors else None
        return x.to(device), y.to(device), images.to(device) if images is not None else None, tokens
