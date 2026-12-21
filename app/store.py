"""Durable SQLite state; uploaded data and model files live alongside it."""

from __future__ import annotations

import json
import sqlite3
import threading
import uuid
from contextlib import contextmanager
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Iterator

from .config import DEFAULT_CONFIG


def now() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def default_training(run_id: int = 1) -> dict[str, Any]:
    return {
        "status": "idle", "step": 0, "tokens": 0, "elapsed": 0.0,
        "loss": None, "best_loss": None, "checkpoint_step": 0,
        "checkpoint_at": None, "error": None, "run_id": run_id,
        "started_at": None, "finished_at": None, "device": None, "execution": None,
    }


class Store:
    def __init__(self, root: Path):
        self.root = Path(root).resolve()
        self.root.mkdir(parents=True, exist_ok=True)
        for name in ("uploads", "checkpoints", "exports"):
            (self.root / name).mkdir(exist_ok=True)
        self.db = self.root / "forge.sqlite3"
        self.lock = threading.RLock()
        with self.connection() as db:
            db.executescript("""
                PRAGMA journal_mode=WAL;
                CREATE TABLE IF NOT EXISTS meta (key TEXT PRIMARY KEY, value TEXT NOT NULL);
                CREATE TABLE IF NOT EXISTS files (
                    id TEXT PRIMARY KEY, name TEXT NOT NULL, kind TEXT NOT NULL,
                    size INTEGER NOT NULL, tokens INTEGER NOT NULL, path TEXT NOT NULL,
                    caption TEXT NOT NULL DEFAULT '', caption_source TEXT NOT NULL DEFAULT '',
                    preview TEXT NOT NULL DEFAULT '', sha256 TEXT NOT NULL, created_at TEXT NOT NULL
                );
                CREATE TABLE IF NOT EXISTS metrics (
                    run_id INTEGER NOT NULL, step INTEGER NOT NULL, loss REAL NOT NULL,
                    perplexity REAL NOT NULL, tokens INTEGER NOT NULL, elapsed REAL NOT NULL,
                    created_at TEXT NOT NULL, PRIMARY KEY(run_id, step)
                );
                CREATE TABLE IF NOT EXISTS events (
                    id INTEGER PRIMARY KEY AUTOINCREMENT, kind TEXT NOT NULL,
                    message TEXT NOT NULL, created_at TEXT NOT NULL
                );
                CREATE TABLE IF NOT EXISTS exports (
                    id TEXT PRIMARY KEY, name TEXT NOT NULL, path TEXT NOT NULL,
                    size INTEGER NOT NULL, step INTEGER NOT NULL, run_id INTEGER NOT NULL,
                    created_at TEXT NOT NULL
                );
                CREATE TABLE IF NOT EXISTS chat (
                    id INTEGER PRIMARY KEY AUTOINCREMENT, role TEXT NOT NULL,
                    content TEXT NOT NULL, created_at TEXT NOT NULL
                );
            """)
        if self.get_meta("project") is None:
            self.set_meta("project", {"name": "My first model", "created_at": now()})
            self.add_event("info", "Workspace created. Ready when you are.")
        if self.get_meta("config") is None:
            self.set_meta("config", DEFAULT_CONFIG.copy())
        if self.get_meta("training") is None:
            self.set_meta("training", default_training())
        if self.get_meta("hardware_defaults_v1") is None:
            config = self.get_meta("config")
            if config == {**DEFAULT_CONFIG, "batch_size": 4} and not self.training()["step"] and not self.files():
                self.set_meta("config", {**config, "batch_size": "auto"})
            self.set_meta("hardware_defaults_v1", True)

    @contextmanager
    def connection(self) -> Iterator[sqlite3.Connection]:
        db = sqlite3.connect(self.db, timeout=30)
        db.row_factory = sqlite3.Row
        try:
            yield db
            db.commit()
        except Exception:
            db.rollback()
            raise
        finally:
            db.close()

    def get_meta(self, key: str) -> Any:
        with self.connection() as db:
            row = db.execute("SELECT value FROM meta WHERE key = ?", (key,)).fetchone()
        return json.loads(row["value"]) if row else None

    def set_meta(self, key: str, value: Any) -> None:
        with self.lock, self.connection() as db:
            db.execute("INSERT INTO meta(key,value) VALUES(?,?) ON CONFLICT(key) DO UPDATE SET value=excluded.value", (key, json.dumps(value)))

    def update_meta(self, key: str, **values: Any) -> dict[str, Any]:
        with self.lock:
            current = self.get_meta(key) or {}
            current.update(values)
            self.set_meta(key, current)
            return current

    def training(self) -> dict[str, Any]:
        return {**default_training(), **(self.get_meta("training") or {})}

    def config(self) -> dict[str, Any]:
        return {**DEFAULT_CONFIG, **(self.get_meta("config") or {})}

    def add_file(self, **values: Any) -> None:
        columns = ("id", "name", "kind", "size", "tokens", "path", "caption", "caption_source", "preview", "sha256", "created_at")
        with self.connection() as db:
            db.execute(f"INSERT INTO files ({','.join(columns)}) VALUES ({','.join('?' for _ in columns)})", [values.get(k, "") for k in columns])

    def files(self) -> list[dict[str, Any]]:
        with self.connection() as db:
            rows = db.execute("SELECT * FROM files ORDER BY created_at, rowid").fetchall()
        return [dict(r) for r in rows]

    def file(self, file_id: str) -> dict[str, Any] | None:
        with self.connection() as db:
            row = db.execute("SELECT * FROM files WHERE id = ?", (file_id,)).fetchone()
        return dict(row) if row else None

    def update_file(self, file_id: str, **values: Any) -> None:
        allowed = {"caption", "caption_source", "preview", "tokens"}
        if set(values) - allowed:
            raise ValueError("Invalid file fields")
        with self.connection() as db:
            db.execute(f"UPDATE files SET {','.join(k+'=?' for k in values)} WHERE id=?", [*values.values(), file_id])

    def delete_file(self, file_id: str) -> None:
        with self.connection() as db:
            db.execute("DELETE FROM files WHERE id=?", (file_id,))

    def add_metric(self, run_id: int, step: int, loss: float, tokens: int, elapsed: float) -> None:
        import math
        with self.connection() as db:
            db.execute("INSERT OR REPLACE INTO metrics VALUES (?,?,?,?,?,?,?)", (run_id, step, loss, math.exp(min(loss, 20)), tokens, elapsed, now()))

    def metrics(self, run_id: int, limit: int = 1000) -> list[dict[str, Any]]:
        with self.connection() as db:
            count = db.execute("SELECT COUNT(*) FROM metrics WHERE run_id=?", (run_id,)).fetchone()[0]
            stride = max(1, (count + limit - 1) // limit)
            rows = db.execute("SELECT * FROM metrics WHERE run_id=? AND (step=1 OR step % ?=0 OR step=(SELECT MAX(step) FROM metrics WHERE run_id=?)) ORDER BY step", (run_id, stride, run_id)).fetchall()
        return [dict(r) for r in rows]

    def clear_metrics_after(self, run_id: int, step: int) -> None:
        with self.connection() as db:
            db.execute("DELETE FROM metrics WHERE run_id=? AND step>?", (run_id, step))

    def clear_metrics(self, run_id: int) -> None:
        with self.connection() as db:
            db.execute("DELETE FROM metrics WHERE run_id=?", (run_id,))

    def add_event(self, kind: str, message: str) -> None:
        with self.connection() as db:
            db.execute("INSERT INTO events(kind,message,created_at) VALUES (?,?,?)", (kind, message, now()))
            db.execute("DELETE FROM events WHERE id NOT IN (SELECT id FROM events ORDER BY id DESC LIMIT 100)", ())

    def events(self) -> list[dict[str, Any]]:
        with self.connection() as db:
            rows = db.execute("SELECT * FROM events ORDER BY id DESC LIMIT 50").fetchall()
        return [dict(r) for r in rows]

    def add_export(self, name: str, path: Path, size: int, step: int, run_id: int, export_id: str | None = None) -> dict[str, Any]:
        export_id = export_id or uuid.uuid4().hex
        created = now()
        with self.connection() as db:
            db.execute("INSERT INTO exports VALUES (?,?,?,?,?,?,?)", (export_id, name, str(path.relative_to(self.root)), size, step, run_id, created))
        return {"id": export_id, "name": name, "path": str(path.relative_to(self.root)), "size": size, "step": step, "run_id": run_id, "created_at": created}

    def exports(self) -> list[dict[str, Any]]:
        with self.connection() as db:
            rows = db.execute("SELECT * FROM exports ORDER BY rowid DESC").fetchall()
        return [dict(r) for r in rows]

    def export(self, export_id: str) -> dict[str, Any] | None:
        with self.connection() as db:
            row = db.execute("SELECT * FROM exports WHERE id=?", (export_id,)).fetchone()
        return dict(row) if row else None

    def add_chat(self, role: str, content: str) -> None:
        with self.connection() as db:
            db.execute("INSERT INTO chat(role,content,created_at) VALUES (?,?,?)", (role, content, now()))

    def chat(self) -> list[dict[str, Any]]:
        with self.connection() as db:
            rows = db.execute("SELECT * FROM chat ORDER BY id DESC LIMIT 100").fetchall()
        return [dict(r) for r in reversed(rows)]

    def clear_chat(self) -> None:
        with self.connection() as db:
            db.execute("DELETE FROM chat")

    def reset_training(self) -> dict[str, Any]:
        with self.lock:
            old = self.training()
            new = default_training(old["run_id"] + 1)
            self.set_meta("training", new)
            self.clear_metrics(old["run_id"])
            self.add_event("warning", "Training reset. Your dataset and exported models were kept.")
            return new
