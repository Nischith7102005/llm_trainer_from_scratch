"""Shared defaults and validation for the trainer."""

from __future__ import annotations

from typing import Any

PRESETS = {
    "tiny": {"dim": 128, "layers": 2, "heads": 4, "ffn": 256, "description": "Fastest to train; good for learning and quick experiments."},
    "small": {"dim": 256, "layers": 4, "heads": 4, "ffn": 640, "description": "A balanced starting point for a larger personal dataset."},
    "medium": {"dim": 384, "layers": 6, "heads": 6, "ffn": 1024, "description": "More capacity; requires more data and compute."},
}

DEFAULT_CONFIG = {
    "preset": "tiny",
    "context": 128,
    "steps": 1000,
    "batch_size": "auto",
    "learning_rate": 0.001,
    "seed": 42,
    "device": "auto",
    "checkpoint_every": 100,
}

TEXT_EXTENSIONS = {".txt", ".md", ".markdown", ".csv", ".tsv", ".json", ".jsonl", ".ndjson", ".log", ".xml", ".html", ".htm", ".yaml", ".yml", ".py", ".js", ".ts", ".css", ".rst", ".tex"}
IMAGE_EXTENSIONS = {".png", ".jpg", ".jpeg", ".webp", ".bmp", ".gif"}
MAX_FILE_SIZE = 20 * 1024 * 1024
MAX_TOTAL_SIZE = 200 * 1024 * 1024


def validate_config(data: dict[str, Any]) -> dict[str, Any]:
    clean = {key: data[key] for key in DEFAULT_CONFIG if key in data}
    unknown = set(data) - set(DEFAULT_CONFIG)
    if unknown:
        raise ValueError(f"Unknown setting: {', '.join(sorted(unknown))}")
    if "preset" in clean and clean["preset"] not in PRESETS:
        raise ValueError("Model size must be tiny, small, or medium.")
    if "context" in clean and clean["context"] not in (64, 128, 256, 512):
        raise ValueError("Context length must be 64, 128, 256, or 512.")
    if "steps" in clean and (type(clean["steps"]) is not int or not 1 <= clean["steps"] <= 100000):
        raise ValueError("Training steps must be between 1 and 100,000.")
    if "batch_size" in clean and clean["batch_size"] != "auto" and (type(clean["batch_size"]) is not int or not 1 <= clean["batch_size"] <= 32):
        raise ValueError("Batch size must be auto or between 1 and 32.")
    if "learning_rate" in clean and (type(clean["learning_rate"]) not in (int, float) or not 0.00001 <= clean["learning_rate"] <= 0.05):
        raise ValueError("Learning rate must be between 0.00001 and 0.05.")
    if "seed" in clean and (type(clean["seed"]) is not int or not 0 <= clean["seed"] <= 2147483647):
        raise ValueError("Seed must be between 0 and 2,147,483,647.")
    if "device" in clean and clean["device"] not in ("auto", "cpu", "cuda", "mps"):
        raise ValueError("Device must be auto, cpu, cuda, or mps.")
    if "checkpoint_every" in clean and (type(clean["checkpoint_every"]) is not int or not 1 <= clean["checkpoint_every"] <= 10000):
        raise ValueError("Checkpoint interval must be between 1 and 10,000 steps.")
    return clean


def parameter_count(preset: str) -> int:
    p = PRESETS[preset]
    d, f, layers = p["dim"], p["ffn"], p["layers"]
    decoder = 2 * 259 * d + layers * (4 * d * d + 3 * d * f + 2 * d) + d
    vision = 3 * 8 * 8 * d + d + d * d + d + d
    return decoder + vision
