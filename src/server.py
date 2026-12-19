from __future__ import annotations

import base64
import io
import json
import mimetypes
import re
import shutil
import tempfile
import threading
import time
import uuid
import zipfile
from collections import OrderedDict
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any
from urllib.parse import unquote, urlparse

import numpy as np
from PIL import Image, ImageDraw, ImageOps

from .pipeline import export_texture_maps, generate_texture_maps

ALLOWED_IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".webp", ".bmp"}
TEXTURE_MAP_NAMES = ("albedo", "height", "normal", "roughness")
MAX_UPLOAD_BYTES = 25 * 1024 * 1024  # 25 MB
MAX_SESSIONS = 16


def sanitize_name(raw: str, fallback: str = "material") -> str:
    """Convert an arbitrary string into a filesystem-safe folder/file stem."""
    cleaned = re.sub(r"[^A-Za-z0-9_-]+", "_", raw.strip()).strip("_-")
    return cleaned[:64] or fallback


def encode_png(array: np.ndarray) -> bytes:
    """Encode a uint8 NumPy texture array to PNG bytes."""
    buffer = io.BytesIO()
    Image.fromarray(array).save(buffer, format="PNG")
    return buffer.getvalue()


def build_preview_png(maps: dict[str, np.ndarray]) -> bytes:
    """Create the same 2x2 labeled preview grid as export_texture_maps."""
    side, label = 256, 24
    preview = Image.new("RGB", (2 * side, 2 * (side + label)), "#202020")
    draw = ImageDraw.Draw(preview)
    for i, name in enumerate(TEXTURE_MAP_NAMES):
        if name not in maps:
            continue
        x = (i % 2) * side
        y = (i // 2) * (side + label)
        thumbnail = (
            Image.fromarray(maps[name])
            .convert("RGB")
            .resize((side, side), Image.Resampling.LANCZOS)
        )
        draw.text((x + 8, y + 5), name.upper(), fill="white")
        preview.paste(thumbnail, (x, y + label))
    buffer = io.BytesIO()
    preview.save(buffer, format="PNG")
    return buffer.getvalue()


def _is_within(child: Path, parent: Path) -> bool:
    try:
        child.resolve().relative_to(parent.resolve())
        return True
    except ValueError:
        return False


def _decode_base64_image(data_uri: str) -> bytes:
    payload = data_uri.strip()
    if "," in payload and payload.lower().startswith("data:"):
        payload = payload.split(",", 1)[1]
    try:
        raw = base64.b64decode(payload, validate=True)
    except Exception as exc:
        raise ValueError("Invalid base64 image payload.") from exc
    if not raw:
        raise ValueError("Uploaded image is empty.")
    if len(raw) > MAX_UPLOAD_BYTES:
        raise ValueError("Uploaded image exceeds 25 MB limit.")
    return raw


class PlaygroundState:
    """Shared thread-safe server state holding directories and generated sessions."""

    def __init__(
        self,
        root_dir: Path,
        web_dir: Path | None = None,
        inputs_dir: Path | None = None,
        outputs_dir: Path | None = None,
    ) -> None:
        self.root_dir = Path(root_dir).resolve()
        self.web_dir = (web_dir or self.root_dir / "web").resolve()
        self.inputs_dir = (inputs_dir or self.root_dir / "inputs").resolve()
        self.outputs_dir = (outputs_dir or self.root_dir / "outputs" / "textures").resolve()
        self._lock = threading.Lock()
        self._sessions: OrderedDict[str, dict[str, Any]] = OrderedDict()

    def store_session(
        self,
        name: str,
        maps: dict[str, np.ndarray],
        size: int,
        elapsed_ms: float,
        saved_path: str | None = None,
    ) -> dict[str, Any]:
        session_id = uuid.uuid4().hex[:12]
        png_cache = {k: encode_png(v) for k, v in maps.items()}
        png_cache["preview"] = build_preview_png(maps)
        entry = {
            "id": session_id,
            "name": name,
            "size": size,
            "elapsed_ms": round(elapsed_ms, 2),
            "saved_path": saved_path,
            "maps": maps,
            "pngs": png_cache,
        }
        with self._lock:
            self._sessions[session_id] = entry
            self._sessions.move_to_end(session_id)
            while len(self._sessions) > MAX_SESSIONS:
                self._sessions.popitem(last=False)
        return entry

    def get_session(self, session_id: str) -> dict[str, Any] | None:
        with self._lock:
            entry = self._sessions.get(session_id)
            if entry is not None:
                self._sessions.move_to_end(session_id)
            return entry

    def list_presets(self) -> dict[str, list[dict[str, Any]]]:
        textures: list[dict[str, Any]] = []
        if self.outputs_dir.is_dir():
            for child in sorted(self.outputs_dir.iterdir(), key=lambda p: p.name.lower()):
                if not child.is_dir():
                    continue
                if all((child / f"{m}.png").is_file() for m in TEXTURE_MAP_NAMES):
                    size = None
                    try:
                        with Image.open(child / "albedo.png") as img:
                            size = img.size[0]
                    except Exception:
                        pass
                    textures.append(
                        {
                            "id": child.name,
                            "name": child.name,
                            "source": "preset",
                            "size": size,
                            "maps": {
                                m: f"/api/textures/{child.name}/{m}.png"
                                for m in TEXTURE_MAP_NAMES
                            },
                            "preview": (
                                f"/api/textures/{child.name}/preview.png"
                                if (child / "preview.png").is_file()
                                else None
                            ),
                            "download_url": f"/api/download/preset/{child.name}.zip",
                        }
                    )

        inputs: list[dict[str, Any]] = []
        if self.inputs_dir.is_dir():
            for child in sorted(self.inputs_dir.iterdir(), key=lambda p: p.name.lower()):
                if not child.is_file():
                    continue
                if child.suffix.lower() not in ALLOWED_IMAGE_EXTENSIONS:
                    continue
                width = height = None
                try:
                    with Image.open(child) as src:
                        transposed = ImageOps.exif_transpose(src)
                        width, height = transposed.size
                except Exception:
                    continue
                inputs.append(
                    {
                        "filename": child.name,
                        "name": child.stem,
                        "width": width,
                        "height": height,
                        "url": f"/api/inputs/{child.name}",
                    }
                )

        return {"textures": textures, "inputs": inputs}


def _parse_crop(
    raw_crop: Any, image_width: int, image_height: int
) -> tuple[int, int, int, int] | None:
    if raw_crop is None:
        return None
    if not isinstance(raw_crop, (list, tuple)) or len(raw_crop) != 4:
        raise ValueError("Crop must be a 4-element array [left, top, right, bottom].")
    try:
        left, top, right, bottom = (int(round(float(v))) for v in raw_crop)
    except (TypeError, ValueError) as exc:
        raise ValueError("Crop coordinates must be numeric.") from exc

    # Normalize minor 1px rounding differences into an exact square inside bounds.
    left = max(0, min(left, image_width - 1))
    top = max(0, min(top, image_height - 1))
    side = min(right - left, bottom - top, image_width - left, image_height - top)
    if side < 1:
        raise ValueError("Crop rectangle must have positive area inside the image.")
    return (left, top, left + side, top + side)


def _make_handler(state: PlaygroundState) -> type[BaseHTTPRequestHandler]:
    class PlaygroundRequestHandler(BaseHTTPRequestHandler):
        protocol_version = "HTTP/1.1"

        def log_message(self, format: str, *args: Any) -> None:
            # Keep server stdout concise and clean.
            return

        def _send_bytes(
            self,
            status: HTTPStatus,
            body: bytes,
            content_type: str,
            extra_headers: dict[str, str] | None = None,
        ) -> None:
            self.send_response(int(status))
            self.send_header("Content-Type", content_type)
            self.send_header("Content-Length", str(len(body)))
            self.send_header("Cache-Control", "no-store")
            if extra_headers:
                for key, value in extra_headers.items():
                    self.send_header(key, value)
            self.end_headers()
            self.wfile.write(body)

        def _send_json(self, status: HTTPStatus, payload: dict[str, Any]) -> None:
            data = json.dumps(payload).encode("utf-8")
            self._send_bytes(status, data, "application/json; charset=utf-8")

        def _send_error_json(self, status: HTTPStatus, message: str) -> None:
            self._send_json(status, {"error": message})

        def _read_json_body(self) -> dict[str, Any]:
            length_header = self.headers.get("Content-Length")
            if length_header is None:
                raise ValueError("Missing Content-Length header.")
            try:
                length = int(length_header)
            except ValueError as exc:
                raise ValueError("Invalid Content-Length header.") from exc
            if length < 0 or length > MAX_UPLOAD_BYTES * 2:
                raise ValueError("Request payload too large.")
            raw = self.rfile.read(length)
            try:
                parsed = json.loads(raw.decode("utf-8"))
            except Exception as exc:
                raise ValueError("Request body must be valid JSON.") from exc
            if not isinstance(parsed, dict):
                raise ValueError("JSON body must be an object.")
            return parsed

        def do_GET(self) -> None:
            parsed = urlparse(self.path)
            path = unquote(parsed.path)

            if path == "/api/health":
                self._send_json(HTTPStatus.OK, {"status": "ok"})
                return

            if path == "/api/presets":
                self._send_json(HTTPStatus.OK, state.list_presets())
                return

            if path.startswith("/api/inputs/"):
                self._serve_input_image(path[len("/api/inputs/") :])
                return

            if path.startswith("/api/textures/"):
                self._serve_preset_texture(path[len("/api/textures/") :])
                return

            if path.startswith("/api/session/"):
                self._serve_session_texture(path[len("/api/session/") :])
                return

            if path.startswith("/api/download/"):
                self._serve_zip_download(path[len("/api/download/") :])
                return

            self._serve_static(path)

        def do_POST(self) -> None:
            parsed = urlparse(self.path)
            path = unquote(parsed.path)

            if path == "/api/generate":
                self._handle_generate()
                return

            if path == "/api/export":
                self._handle_export()
                return

            self._send_error_json(HTTPStatus.NOT_FOUND, "Unknown API endpoint.")

        def do_DELETE(self) -> None:
            parsed = urlparse(self.path)
            path = unquote(parsed.path)

            if path.startswith("/api/textures/"):
                self._handle_delete_preset(path[len("/api/textures/") :])
                return

            self._send_error_json(HTTPStatus.NOT_FOUND, "Unknown API endpoint.")

        def _handle_delete_preset(self, raw_name: str) -> None:
            name = raw_name.strip("/")
            if not name or "/" in name or "\\" in name or name in (".", ".."):
                self._send_error_json(HTTPStatus.BAD_REQUEST, "Invalid material name.")
                return
            folder = (state.outputs_dir / name).resolve()
            if (
                folder == state.outputs_dir.resolve()
                or not _is_within(folder, state.outputs_dir)
                or not folder.is_dir()
            ):
                self._send_error_json(HTTPStatus.NOT_FOUND, "Material not found.")
                return
            try:
                shutil.rmtree(folder)
            except Exception as exc:
                self._send_error_json(
                    HTTPStatus.INTERNAL_SERVER_ERROR, f"Delete failed: {exc}"
                )
                return
            self._send_json(HTTPStatus.OK, {"deleted": name})

        def _serve_static(self, url_path: str) -> None:
            rel = "index.html" if url_path in ("", "/") else url_path.lstrip("/")
            candidate = (state.web_dir / rel).resolve()
            if not _is_within(candidate, state.web_dir) or not candidate.is_file():
                self._send_error_json(HTTPStatus.NOT_FOUND, "File not found.")
                return
            mime, _ = mimetypes.guess_type(str(candidate))
            content_type = mime or "application/octet-stream"
            if content_type.startswith("text/") or content_type.endswith("javascript"):
                content_type = f"{content_type}; charset=utf-8"
            self._send_bytes(HTTPStatus.OK, candidate.read_bytes(), content_type)

        def _serve_input_image(self, filename: str) -> None:
            safe_file = Path(filename).name
            candidate = (state.inputs_dir / safe_file).resolve()
            if (
                not _is_within(candidate, state.inputs_dir)
                or not candidate.is_file()
                or candidate.suffix.lower() not in ALLOWED_IMAGE_EXTENSIONS
            ):
                self._send_error_json(HTTPStatus.NOT_FOUND, "Input image not found.")
                return
            mime, _ = mimetypes.guess_type(str(candidate))
            self._send_bytes(
                HTTPStatus.OK,
                candidate.read_bytes(),
                mime or "application/octet-stream",
            )

        def _serve_preset_texture(self, rest: str) -> None:
            parts = [p for p in rest.split("/") if p]
            if len(parts) != 2:
                self._send_error_json(HTTPStatus.BAD_REQUEST, "Invalid texture path.")
                return
            material_name, filename = parts
            if filename not in {f"{m}.png" for m in (*TEXTURE_MAP_NAMES, "preview")}:
                self._send_error_json(HTTPStatus.NOT_FOUND, "Unknown texture map.")
                return
            candidate = (state.outputs_dir / material_name / filename).resolve()
            if not _is_within(candidate, state.outputs_dir) or not candidate.is_file():
                self._send_error_json(HTTPStatus.NOT_FOUND, "Texture file not found.")
                return
            self._send_bytes(HTTPStatus.OK, candidate.read_bytes(), "image/png")

        def _serve_session_texture(self, rest: str) -> None:
            parts = [p for p in rest.split("/") if p]
            if len(parts) != 2:
                self._send_error_json(HTTPStatus.BAD_REQUEST, "Invalid session path.")
                return
            session_id, filename = parts
            entry = state.get_session(session_id)
            if entry is None:
                self._send_error_json(HTTPStatus.NOT_FOUND, "Session expired or not found.")
                return
            map_key = filename[:-4] if filename.endswith(".png") else ""
            png_bytes = entry["pngs"].get(map_key)
            if png_bytes is None:
                self._send_error_json(HTTPStatus.NOT_FOUND, "Texture map not found.")
                return
            self._send_bytes(HTTPStatus.OK, png_bytes, "image/png")

        def _serve_zip_download(self, rest: str) -> None:
            parts = [p for p in rest.split("/") if p]
            if len(parts) != 2 or not parts[1].endswith(".zip"):
                self._send_error_json(HTTPStatus.BAD_REQUEST, "Invalid download path.")
                return
            source, zip_name = parts
            item_id = zip_name[:-4]
            buf = io.BytesIO()

            if source == "session":
                entry = state.get_session(item_id)
                if entry is None:
                    self._send_error_json(HTTPStatus.NOT_FOUND, "Session not found.")
                    return
                download_stem = sanitize_name(entry["name"])
                with zipfile.ZipFile(buf, "w", compression=zipfile.ZIP_DEFLATED) as zf:
                    for name in (*TEXTURE_MAP_NAMES, "preview"):
                        if name in entry["pngs"]:
                            zf.writestr(f"{download_stem}/{name}.png", entry["pngs"][name])
            elif source == "preset":
                folder = (state.outputs_dir / item_id).resolve()
                if not _is_within(folder, state.outputs_dir) or not folder.is_dir():
                    self._send_error_json(HTTPStatus.NOT_FOUND, "Preset not found.")
                    return
                download_stem = sanitize_name(folder.name)
                with zipfile.ZipFile(buf, "w", compression=zipfile.ZIP_DEFLATED) as zf:
                    for name in (*TEXTURE_MAP_NAMES, "preview"):
                        file_path = folder / f"{name}.png"
                        if file_path.is_file():
                            zf.write(file_path, arcname=f"{download_stem}/{name}.png")
            else:
                self._send_error_json(HTTPStatus.BAD_REQUEST, "Unknown download source.")
                return

            self._send_bytes(
                HTTPStatus.OK,
                buf.getvalue(),
                "application/zip",
                extra_headers={
                    "Content-Disposition": f'attachment; filename="{download_stem}_textures.zip"'
                },
            )

        def _handle_generate(self) -> None:
            try:
                body = self._read_json_body()
                size = int(body.get("size", 512))
                if size < 16 or size > 2048:
                    raise ValueError("Size must be between 16 and 2048.")

                correct_lighting = bool(body.get("correct_lighting", True))
                seamless = bool(body.get("seamless", True))
                normal_strength = float(body.get("normal_strength", 8.0))
                if normal_strength < 0:
                    raise ValueError("Normal strength must be non-negative.")

                save_to_disk = bool(body.get("save_to_disk", False))
                raw_crop = body.get("crop")
                source_input = body.get("source_input")
                image_data = body.get("image_data")

                if not source_input and not image_data:
                    raise ValueError("Provide either 'image_data' or 'source_input'.")

                temp_file: Path | None = None
                try:
                    if image_data:
                        raw_bytes = _decode_base64_image(str(image_data))
                        with Image.open(io.BytesIO(raw_bytes)) as opened:
                            transposed = ImageOps.exif_transpose(opened).convert("RGB")
                            img_w, img_h = transposed.size
                        with tempfile.NamedTemporaryFile(suffix=".png", delete=False) as tf:
                            temp_file = Path(tf.name)
                            transposed.save(temp_file, format="PNG")
                        input_path = temp_file
                        default_name = "uploaded_material"
                    else:
                        safe_file = Path(str(source_input)).name
                        candidate = (state.inputs_dir / safe_file).resolve()
                        if not _is_within(candidate, state.inputs_dir) or not candidate.is_file():
                            raise ValueError(f"Input image not found: {safe_file}")
                        with Image.open(candidate) as opened:
                            img_w, img_h = ImageOps.exif_transpose(opened).size
                        input_path = candidate
                        default_name = candidate.stem

                    crop = _parse_crop(raw_crop, img_w, img_h)
                    material_name = sanitize_name(
                        str(body.get("name") or default_name), fallback=default_name
                    )

                    start = time.perf_counter()
                    maps = generate_texture_maps(
                        input_path,
                        size=size,
                        crop=crop,
                        correct_lighting=correct_lighting,
                        seamless=seamless,
                        normal_strength=normal_strength,
                    )
                    elapsed_ms = (time.perf_counter() - start) * 1000.0
                finally:
                    if temp_file is not None and temp_file.exists():
                        temp_file.unlink(missing_ok=True)

                saved_path: str | None = None
                if save_to_disk:
                    out_dir = (state.outputs_dir / material_name).resolve()
                    if not _is_within(out_dir, state.outputs_dir):
                        raise ValueError("Invalid output material name.")
                    export_texture_maps(maps, out_dir)
                    saved_path = str(out_dir.relative_to(state.root_dir)).replace("\\", "/")

                entry = state.store_session(
                    name=material_name,
                    maps=maps,
                    size=size,
                    elapsed_ms=elapsed_ms,
                    saved_path=saved_path,
                )
                sid = entry["id"]
                self._send_json(
                    HTTPStatus.OK,
                    {
                        "id": sid,
                        "name": entry["name"],
                        "source": "session",
                        "size": entry["size"],
                        "elapsed_ms": entry["elapsed_ms"],
                        "saved_path": entry["saved_path"],
                        "maps": {
                            m: f"/api/session/{sid}/{m}.png" for m in TEXTURE_MAP_NAMES
                        },
                        "preview": f"/api/session/{sid}/preview.png",
                        "download_url": f"/api/download/session/{sid}.zip",
                    },
                )
            except ValueError as exc:
                self._send_error_json(HTTPStatus.BAD_REQUEST, str(exc))
            except Exception as exc:
                self._send_error_json(
                    HTTPStatus.INTERNAL_SERVER_ERROR, f"Pipeline error: {exc}"
                )

        def _handle_export(self) -> None:
            try:
                body = self._read_json_body()
                session_id = str(body.get("session_id", "")).strip()
                if not session_id:
                    raise ValueError("Missing 'session_id'.")
                entry = state.get_session(session_id)
                if entry is None:
                    self._send_error_json(
                        HTTPStatus.NOT_FOUND, "Session expired or not found."
                    )
                    return

                material_name = sanitize_name(
                    str(body.get("name") or entry["name"]), fallback=entry["name"]
                )
                out_dir = (state.outputs_dir / material_name).resolve()
                if not _is_within(out_dir, state.outputs_dir):
                    raise ValueError("Invalid material name.")

                export_texture_maps(entry["maps"], out_dir)
                try:
                    rel_path = str(out_dir.relative_to(state.root_dir)).replace("\\", "/")
                except ValueError:
                    rel_path = str(out_dir)

                self._send_json(
                    HTTPStatus.OK,
                    {
                        "name": material_name,
                        "saved_path": rel_path,
                        "files": [f"{m}.png" for m in (*TEXTURE_MAP_NAMES, "preview")],
                    },
                )
            except ValueError as exc:
                self._send_error_json(HTTPStatus.BAD_REQUEST, str(exc))
            except Exception as exc:
                self._send_error_json(
                    HTTPStatus.INTERNAL_SERVER_ERROR, f"Export error: {exc}"
                )

    return PlaygroundRequestHandler


def create_server(
    host: str = "127.0.0.1",
    port: int = 8000,
    root_dir: Path | None = None,
    web_dir: Path | None = None,
    inputs_dir: Path | None = None,
    outputs_dir: Path | None = None,
) -> ThreadingHTTPServer:
    resolved_root = (root_dir or Path(__file__).resolve().parent.parent).resolve()
    state = PlaygroundState(
        root_dir=resolved_root,
        web_dir=web_dir,
        inputs_dir=inputs_dir,
        outputs_dir=outputs_dir,
    )
    handler_cls = _make_handler(state)
    server = ThreadingHTTPServer((host, port), handler_cls)
    server.daemon_threads = True
    return server
