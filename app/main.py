"""FastAPI app and local HTTP API."""

from __future__ import annotations

import hashlib
import mimetypes
import os
import re
import shutil
import subprocess
import uuid
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Any

from fastapi import FastAPI, File, HTTPException, Request, UploadFile
from fastapi.responses import FileResponse, JSONResponse
from fastapi.staticfiles import StaticFiles
from PIL import Image, ImageOps, UnidentifiedImageError
from pydantic import BaseModel, Field

from .config import IMAGE_EXTENSIONS, MAX_FILE_SIZE, MAX_TOTAL_SIZE, TEXT_EXTENSIONS, validate_config
from .data import filename_caption, read_text
from .model import IMAGE_TOKENS
from .store import Store, now
from .trainer import Trainer

STATIC = Path(__file__).parent / "static"


class ProjectUpdate(BaseModel):
    name: str = Field(min_length=1, max_length=80)


class CaptionUpdate(BaseModel):
    caption: str = Field(max_length=4000)


class ChatRequest(BaseModel):
    prompt: str = Field(min_length=1, max_length=4000)
    max_tokens: int = Field(default=100, ge=1, le=256)
    temperature: float = Field(default=0.8, ge=0.0, le=2.0)


def safe_name(name: str) -> str:
    name = name.replace("\\", "/").split("/")[-1]
    name = re.sub(r"[\x00-\x1f\x7f]", "", name).strip()
    if not name or name in (".", ".."):
        raise ValueError("A file has an invalid name.")
    if len(name) > 180:
        raise ValueError("File names must be 180 characters or fewer.")
    return name


def stem(name: str) -> str:
    value = Path(name).stem.casefold()
    return re.sub(r"\.(caption|label)$", "", value)


def sidecar(store: Store, name: str) -> str | None:
    matches = [f for f in store.files() if f["kind"] == "text" and stem(f["name"]) == stem(name)]
    if not matches:
        return None
    matches.sort(key=lambda f: (not f["name"].casefold().endswith((".caption.txt", ".label.txt")), f["name"]))
    text = read_text(store.root / matches[0]["path"]).strip()
    return text[:4000] if text else None


def ocr(path: Path) -> str | None:
    binary = shutil.which("tesseract")
    if not binary:
        return None
    try:
        result = subprocess.run([binary, str(path), "stdout", "--psm", "6"], capture_output=True, text=True, timeout=15, check=False)
        text = result.stdout.strip()
        return text[:4000] if result.returncode == 0 and text else None
    except (OSError, subprocess.TimeoutExpired):
        return None


def assign_caption(store: Store, file: dict[str, Any]) -> None:
    if file["kind"] != "image" or file["caption_source"] == "manual":
        return
    caption = sidecar(store, file["name"])
    if caption:
        store.update_file(file["id"], caption=caption, caption_source="sidecar", tokens=IMAGE_TOKENS + len(caption.encode("utf-8")))
        return
    if file["caption_source"] == "ocr" and file["caption"]:
        return
    caption = filename_caption(file["name"])
    store.update_file(file["id"], caption=caption, caption_source="filename", tokens=IMAGE_TOKENS + len(caption.encode("utf-8")))


def create_app(data_dir: Path | None = None) -> FastAPI:
    root = Path(data_dir) if data_dir is not None else Path(os.environ.get("FORGE_DATA_DIR", "workspace"))
    store = Store(root)
    trainer = Trainer(store)

    @asynccontextmanager
    async def lifespan(_: FastAPI):
        yield
        if trainer.is_running():
            trainer.pause()
            if trainer.thread:
                trainer.thread.join(timeout=30)

    app = FastAPI(title="Forge", description="Local, from-scratch LLM training", version="1.0.0", lifespan=lifespan)
    app.state.store = store
    app.state.trainer = trainer
    app.mount("/static", StaticFiles(directory=STATIC), name="static")

    @app.get("/", include_in_schema=False)
    def index() -> FileResponse:
        return FileResponse(STATIC / "index.html")

    @app.get("/favicon.svg", include_in_schema=False)
    def favicon() -> FileResponse:
        return FileResponse(STATIC / "favicon.svg", media_type="image/svg+xml")

    @app.get("/api/health")
    def health() -> dict[str, Any]:
        return {"status": "ok", "app": "forge", "version": "1.0.0"}

    @app.get("/api/state")
    def state() -> JSONResponse:
        return JSONResponse(trainer.state(), headers={"Cache-Control": "no-store"})

    @app.get("/api/hardware")
    def hardware() -> JSONResponse:
        return JSONResponse({**trainer.devices(), "execution": trainer.plan()}, headers={"Cache-Control": "no-store"})

    @app.patch("/api/project")
    def project(update: ProjectUpdate) -> dict[str, Any]:
        name = update.name.strip()
        if not name:
            raise HTTPException(400, "Enter a project name.")
        return store.update_meta("project", name=name)

    @app.patch("/api/settings")
    def settings(update: dict[str, Any]) -> dict[str, Any]:
        if trainer.is_running():
            raise HTTPException(409, "Pause training before changing settings.")
        try:
            clean = validate_config(update)
        except ValueError as exc:
            raise HTTPException(400, str(exc)) from exc
        current = store.config()
        state = store.training()
        if state["step"]:
            for key in ("preset", "context", "seed"):
                if key in clean and clean[key] != current[key]:
                    raise HTTPException(400, "Reset training before changing model size, context, or seed.")
            if "steps" in clean and clean["steps"] < state["step"]:
                raise HTTPException(400, "Target steps cannot be below the current step.")
        current.update(clean)
        store.set_meta("config", current)
        return current

    @app.post("/api/upload")
    async def upload(files: list[UploadFile] = File(...)) -> dict[str, Any]:
        if trainer.is_running():
            raise HTTPException(409, "Pause training before changing the dataset.")
        if not files:
            raise HTTPException(400, "Choose at least one file.")
        existing = store.files()
        total = sum(f["size"] for f in existing)
        pending = []
        for file in files:
            try:
                name = safe_name(file.filename or "")
            except ValueError as exc:
                raise HTTPException(400, str(exc)) from exc
            extension = Path(name).suffix.lower()
            if extension not in TEXT_EXTENSIONS | IMAGE_EXTENSIONS:
                raise HTTPException(400, f"Unsupported file type: {name}. Upload text, Markdown, CSV, JSON, or an image.")
            content = await file.read(MAX_FILE_SIZE + 1)
            if len(content) > MAX_FILE_SIZE:
                raise HTTPException(400, f"{name} is larger than 20 MB.")
            if not content:
                raise HTTPException(400, f"{name} is empty.")
            digest = hashlib.sha256(content).hexdigest()
            duplicate = next((f for f in existing if f["name"] == name and f["sha256"] == digest), None)
            if duplicate:
                continue
            if any(p[0] == name and p[3] == digest for p in pending):
                continue
            if any(f["name"] == name for f in existing) or any(p[0] == name for p in pending):
                raise HTTPException(400, f"A file named {name} already exists. Remove it before uploading a different version.")
            total += len(content)
            if total > MAX_TOTAL_SIZE:
                raise HTTPException(400, "The dataset limit is 200 MB. Remove files before adding more.")
            if extension in TEXT_EXTENSIONS:
                try:
                    text = content.decode("utf-8-sig")
                except UnicodeDecodeError as exc:
                    raise HTTPException(400, f"{name} is not UTF-8 text. Save it as UTF-8 and try again.") from exc
                if not text.strip():
                    raise HTTPException(400, f"{name} contains no text.")
            else:
                from io import BytesIO
                try:
                    with Image.open(BytesIO(content)) as image:
                        if image.width * image.height > 25_000_000:
                            raise ValueError("Image is too large")
                        image.verify()
                    with Image.open(BytesIO(content)) as image:
                        image.load()
                except (UnidentifiedImageError, OSError, ValueError, SyntaxError, Image.DecompressionBombError) as exc:
                    raise HTTPException(400, f"{name} is not a valid image or exceeds 25 megapixels.") from exc
            pending.append((name, extension, content, digest))
        added = []
        for name, extension, content, digest in pending:
            file_id = uuid.uuid4().hex
            relative = Path("uploads") / f"{file_id}{extension}"
            path = store.root / relative
            path.write_bytes(content)
            kind = "text" if extension in TEXT_EXTENSIONS else "image"
            record = {"id": file_id, "name": name, "kind": kind, "size": len(content), "tokens": 0, "path": str(relative), "caption": "", "caption_source": "", "preview": "", "sha256": digest, "created_at": now()}
            if kind == "text":
                text = content.decode("utf-8-sig")
                record.update(tokens=len(text.encode("utf-8")), preview=text[:300])
            else:
                with Image.open(path) as image:
                    thumb = ImageOps.exif_transpose(image).convert("RGB")
                    thumb.thumbnail((256, 256))
                    thumb.save(path.with_name(f"{file_id}-thumb.jpg"), "JPEG", quality=82)
                caption = sidecar(store, name) or ocr(path) or filename_caption(name)
                source = "sidecar" if sidecar(store, name) else "ocr" if caption != filename_caption(name) else "filename"
                record.update(caption=caption, caption_source=source, tokens=IMAGE_TOKENS + len(caption.encode("utf-8")))
            store.add_file(**record)
            added.append(file_id)
        for file in store.files():
            if file["kind"] == "image":
                assign_caption(store, file)
        if added:
            store.add_event("upload", f"{len(added)} file{'s' if len(added) != 1 else ''} added to the dataset.")
        return {"added": added, "files": len(store.files())}

    @app.delete("/api/files/{file_id}")
    def delete_file(file_id: str) -> dict[str, Any]:
        if trainer.is_running():
            raise HTTPException(409, "Pause training before changing the dataset.")
        file = store.file(file_id)
        if not file:
            raise HTTPException(404, "File not found.")
        path = store.root / file["path"]
        if path.exists():
            path.unlink()
        thumb = path.with_name(f"{file_id}-thumb.jpg")
        if thumb.exists():
            thumb.unlink()
        store.delete_file(file_id)
        if file["kind"] == "text":
            for image in store.files():
                if image["kind"] == "image" and image["caption_source"] == "sidecar" and stem(image["name"]) == stem(file["name"]):
                    assign_caption(store, image)
        store.add_event("warning", f"Removed {file['name']} from the dataset.")
        return {"deleted": file_id}

    @app.patch("/api/files/{file_id}")
    def caption(file_id: str, update: CaptionUpdate) -> dict[str, Any]:
        if trainer.is_running():
            raise HTTPException(409, "Pause training before editing captions.")
        file = store.file(file_id)
        if not file or file["kind"] != "image":
            raise HTTPException(404, "Image not found.")
        if update.caption.strip():
            text = update.caption.strip()
            store.update_file(file_id, caption=text, caption_source="manual", tokens=IMAGE_TOKENS + len(text.encode("utf-8")))
        else:
            store.update_file(file_id, caption="", caption_source="", tokens=0)
            assign_caption(store, store.file(file_id))
        return store.file(file_id)

    @app.get("/api/files/{file_id}/preview")
    def preview(file_id: str, thumbnail: bool = False) -> FileResponse:
        file = store.file(file_id)
        if not file or file["kind"] != "image":
            raise HTTPException(404, "Image not found.")
        path = store.root / file["path"]
        if thumbnail:
            thumb = path.with_name(f"{file_id}-thumb.jpg")
            if thumb.exists():
                path = thumb
        if not path.exists():
            raise HTTPException(404, "Image file is missing from disk.")
        return FileResponse(path, media_type=mimetypes.guess_type(path.name)[0] or "application/octet-stream")

    @app.get("/api/files/{file_id}/content")
    def content(file_id: str) -> dict[str, Any]:
        file = store.file(file_id)
        if not file or file["kind"] != "text":
            raise HTTPException(404, "Text file not found.")
        path = store.root / file["path"]
        if not path.exists():
            raise HTTPException(404, "Text file is missing from disk.")
        return {"name": file["name"], "content": read_text(path)[:20000], "truncated": file["size"] > 20000}

    @app.post("/api/training/start")
    def start() -> dict[str, Any]:
        try:
            return trainer.start()
        except ValueError as exc:
            raise HTTPException(400, str(exc)) from exc

    @app.post("/api/training/pause")
    def pause() -> dict[str, Any]:
        try:
            return trainer.pause()
        except ValueError as exc:
            raise HTTPException(400, str(exc)) from exc

    @app.post("/api/training/reset")
    def reset() -> dict[str, Any]:
        try:
            return trainer.reset()
        except ValueError as exc:
            raise HTTPException(409, str(exc)) from exc

    @app.post("/api/export")
    def export() -> dict[str, Any]:
        try:
            return trainer.export()
        except ValueError as exc:
            raise HTTPException(400, str(exc)) from exc

    @app.get("/api/exports/{export_id}/download")
    def download(export_id: str) -> FileResponse:
        item = store.export(export_id)
        if not item:
            raise HTTPException(404, "Export not found.")
        path = store.root / item["path"]
        if not path.exists():
            raise HTTPException(404, "Export file is missing from disk.")
        return FileResponse(path, filename=item["name"], media_type="application/octet-stream")

    @app.post("/api/chat")
    def chat(request: ChatRequest) -> dict[str, Any]:
        try:
            return {"response": trainer.chat(request.prompt, request.max_tokens, request.temperature)}
        except ValueError as exc:
            raise HTTPException(400, str(exc)) from exc

    @app.delete("/api/chat")
    def clear_chat() -> dict[str, Any]:
        store.clear_chat()
        return {"cleared": True}

    return app


app = create_app()
