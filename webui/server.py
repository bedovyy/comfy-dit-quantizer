#!/usr/bin/env python3
"""Local, dependency-free HTTP/SSE server for the comfy-dit-quantizer WebUI.

Pure transport layer: serves static assets (`index.html`, `static/*`), hosts a
reconnectable background `JobManager` for long-running CLI subprocesses, and
routes HTTP/SSE endpoints to `webui/bridge.py`, which owns the single connection
boundary to `main.py` (`quantize` / `compare`).

Security: binds 127.0.0.1 by default, argv is always a list (never a shell
string), and every user-supplied path is resolved and contained under allowed
roots by `bridge.resolve_under`.
"""
from __future__ import annotations

import argparse
import json
import math
import os
import queue
import subprocess
import sys
import tempfile
import threading
import time
import webbrowser
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any
from urllib.parse import parse_qs, urlparse, urlsplit

_WEBUI_DIR = Path(__file__).resolve().parent
if not __package__:
    _REPO_ROOT = str(_WEBUI_DIR.parent)
    if _REPO_ROOT not in sys.path:
        sys.path.insert(0, _REPO_ROOT)
    __package__ = "webui"

from . import bridge  # noqa: E402
from .jobs import JobConflictError, JobManager, JobRecord  # noqa: E402, F401

# ---------------------------------------------------------------------------
# Global runtime state (JobManager + parsed CLI config)
# ---------------------------------------------------------------------------
JOBS = JobManager()
CFG = argparse.Namespace()
_GPU_OP_LOCK = threading.Lock()
_LATENT_EXPORT_ACTIVE = 0

MODEL_DIRS = bridge.MODEL_DIRS_DEFAULT
CLIP_DIRS = bridge.CLIP_DIRS_DEFAULT
CONFIG_EXTS = bridge.CONFIG_EXTS
MAX_BODY = 8 * 1024 * 1024  # 8 MB request-body cap

_MIME = {
    ".html": "text/html; charset=utf-8",
    ".css": "text/css; charset=utf-8",
    ".js": "application/javascript; charset=utf-8",
    ".mjs": "application/javascript; charset=utf-8",
    ".svg": "image/svg+xml",
    ".json": "application/json; charset=utf-8",
    ".png": "image/png",
    ".webp": "image/webp",
    ".mp4": "video/mp4",
    ".webm": "video/webm",
    ".wav": "audio/wav",
}

# Re-exported thin shims so callers/tests importing server.py stay valid.
build_flag_args = bridge.build_flag_args


def _bridge_cfg() -> bridge.BridgeConfig:
    b = getattr(CFG, "_bridge", None)
    if isinstance(b, bridge.BridgeConfig):
        return b
    repo_root = Path(getattr(CFG, "repo_root", _WEBUI_DIR.parent)).resolve()
    comfyui = getattr(CFG, "comfyui", None)
    comfy_p = Path(comfyui).resolve() if comfyui else None
    models_raw = getattr(CFG, "models_dir", None)
    cli_models = Path(models_raw) if models_raw else None
    models_dir, models_src = bridge.resolve_models_dir(repo_root, comfy_p, cli_models)
    save_raw = getattr(CFG, "save_dir", None)
    save_dir = (
        Path(save_raw).resolve()
        if save_raw
        else bridge.resolve_save_dir(models_dir, comfy_p, cli_models, repo_root)
    )
    work_dir = Path(getattr(CFG, "work_dir", repo_root / "output")).resolve()
    user_raw = getattr(CFG, "user_dir", None)
    user_dir = Path(user_raw).resolve() if user_raw else None
    results_dir = Path(getattr(CFG, "results_dir", work_dir / "results")).resolve()
    hessians_raw = getattr(CFG, "hessians_dir", None)
    hessians_dir = Path(hessians_raw).resolve() if hessians_raw else (work_dir / "hessians").resolve()
    cmp_cache_raw = getattr(CFG, "compare_cache_dir", None)
    compare_cache_dir = (
        Path(cmp_cache_raw).resolve() if cmp_cache_raw else (work_dir / "compare_cache").resolve()
    )
    b = bridge.BridgeConfig(
        repo_root=repo_root,
        models_dir=models_dir,
        results_dir=results_dir,
        comfyui=comfy_p,
        comfyui_source=getattr(CFG, "comfyui_source", None),
        models_dir_source=models_src,
        save_dir=save_dir,
        work_dir=work_dir,
        user_dir=user_dir,
        hessians_dir=hessians_dir,
        compare_cache_dir=compare_cache_dir,
        model_dirs=MODEL_DIRS,
        clip_dirs=CLIP_DIRS,
        gpu=getattr(CFG, "gpu", None),
        gpu_ids=tuple(getattr(CFG, "gpu_ids", ()) or ()),
    )
    CFG._bridge = b
    return b


def catalog_names() -> dict | None:
    return bridge.catalog_names(_bridge_cfg().repo_root)


# ---------------------------------------------------------------------------
# HTTP handler (thin transport -> bridge.py & JOBS)
# ---------------------------------------------------------------------------
class Handler(BaseHTTPRequestHandler):
    server_version = "comfy-dit-quantizer-webui/2.2"
    protocol_version = "HTTP/1.1"

    def log_message(self, format: str, *args) -> None:
        sys.stderr.write(f"[webui] {self.address_string()} {format % args}\n")

    def _drain_unread_body(self) -> None:
        """Consume small unread POST bodies or close Keep-Alive socket on large/bad ones."""
        if self.command != "POST" or getattr(self, "_body_consumed", False):
            return
        self._body_consumed = True
        if (self.headers.get("Transfer-Encoding") or "").strip():
            self.close_connection = True
            return
        try:
            rem = int(self.headers.get("Content-Length") or 0)
        except ValueError:
            self.close_connection = True
            return
        if 0 < rem <= 65536:
            try:
                got = self.rfile.read(rem)
                if len(got) < rem:
                    self.close_connection = True
            except OSError:
                self.close_connection = True
        elif rem > 65536:
            self.close_connection = True

    @staticmethod
    def _sanitize_json(obj):
        from ditquant.safetensors_meta import sanitize_json

        return sanitize_json(obj)

    def _json(self, obj, status: int = 200) -> None:
        self._drain_unread_body()
        body = json.dumps(self._sanitize_json(obj), allow_nan=False).encode("utf-8")
        self.send_response(status)
        self.send_header("Content-Type", "application/json; charset=utf-8")
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Cache-Control", "no-store")
        if self.close_connection:
            self.send_header("Connection", "close")
        self.end_headers()
        self.wfile.write(body)

    def _bytes(self, body: bytes, content_type: str, cache: str = "no-store") -> None:
        self._drain_unread_body()
        self.send_response(200)
        self.send_header("Content-Type", content_type)
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Cache-Control", cache)
        if self.close_connection:
            self.send_header("Connection", "close")
        self.end_headers()
        self.wfile.write(body)

    def _read_json_body(self):
        if (self.headers.get("Transfer-Encoding") or "").strip():
            self._body_consumed = True
            self.close_connection = True
            return None, ({"error": "chunked Transfer-Encoding not supported"}, 400)
        try:
            length = int(self.headers.get("Content-Length") or 0)
        except ValueError:
            self._body_consumed = True
            self.close_connection = True
            return None, ({"error": "bad Content-Length"}, 400)
        if length <= 0:
            self._body_consumed = True
            if length < 0:
                self.close_connection = True
            return None, ({"error": "empty body"}, 400)
        if length > MAX_BODY:
            self._body_consumed = True
            self.close_connection = True
            return None, ({"error": "body too large"}, 413)
        raw = self.rfile.read(length)
        self._body_consumed = True
        if len(raw) < length:
            self.close_connection = True
            return None, ({"error": "truncated request body"}, 400)
        try:
            return json.loads(raw.decode("utf-8")), None
        except (json.JSONDecodeError, UnicodeDecodeError):
            return None, ({"error": "invalid JSON body"}, 400)

    def _preview_argv(self, payload: dict) -> list[str]:
        return bridge.preview_quantize_argv(_bridge_cfg(), payload)

    # ---- GET ---------------------------------------------------------------
    def _check_host(self) -> tuple[dict, int] | None:
        """Block DNS rebinding attacks by validating the Host header against bind address."""
        srv = getattr(self, "server", None)
        addr = getattr(srv, "server_address", None)
        bind_host = str(addr[0]).strip().lower() if (isinstance(addr, tuple) and addr) else ""
        if bind_host in ("", "0.0.0.0", "::", "*"):
            return None
        host_hdr = (self.headers.get("Host") or "").strip()
        if not host_hdr:
            return {"error": "missing Host header"}, 400
        try:
            req_host = (urlsplit(f"//{host_hdr}").hostname or "").strip().lower()
        except ValueError:
            return {"error": f"invalid Host header: {host_hdr!r}"}, 400
        loopbacks = {"127.0.0.1", "localhost", "::1"}
        allowed = loopbacks if bind_host in loopbacks else (loopbacks | {bind_host})
        if req_host not in allowed:
            return {"error": f"untrusted Host header {host_hdr!r}"}, 421
        return None

    def do_GET(self) -> None:
        host_err = self._check_host()
        if host_err is not None:
            self.close_connection = True
            return self._json(host_err[0], host_err[1])
        url = urlparse(self.path)
        q = parse_qs(url.query)
        b = _bridge_cfg()

        if url.path == "/":
            return self._serve_file(_WEBUI_DIR / "index.html")
        if url.path.startswith("/static/"):
            rel = url.path[len("/static/"):]
            target = bridge.resolve_under(_WEBUI_DIR / "static", rel)
            if target is None or not target.is_file():
                return self._json({"error": "static asset not found"}, 404)
            return self._serve_file(target)

        if url.path == "/api/env":
            schema = bridge.get_schema(b.repo_root, b.comfyui)
            hess = bridge.list_hessian_bundles(b)
            ccache = bridge.list_compare_cache(b)
            return self._json({
                "repo_root": str(b.repo_root),
                "catalog": schema["catalog"],
                "schema": schema,
                "comfyui": str(b.comfyui) if b.comfyui else None,
                "comfyui_source": b.comfyui_source,
                "models_dir": str(b.models_dir),
                "models_dir_source": b.models_dir_source,
                "save_dir": str(bridge.effective_save_dir(b)),
                "user_dir": str(bridge.effective_user_dir(b)),
                "work_dir": str(b.work_dir or (b.repo_root / "output")),
                "hessians_dir": str(bridge.effective_hessians_dir(b)),
                "hessians_summary": {"count": hess["count"], "total_bytes": hess["total_bytes"]},
                "compare_cache_dir": str(bridge.effective_compare_cache_dir(b)),
                "compare_cache_summary": {
                    "count": ccache["count"],
                    "total_bytes": ccache["total_bytes"],
                    "unused_bytes": ccache["unused_bytes"],
                    "unused_files": ccache["unused_files"],
                },
                "default_prompt_count": bridge.count_prompts(b.repo_root),
                "python": sys.executable,
                "gpu": b.gpu,
                "gpus": list(b.gpu_ids),
                "results_dir": str(b.results_dir),
                "prompts": bridge.list_prompts(b),
                "samples": bridge.list_samples(b),
                "configs": bridge.list_configs(b),
                "model_assets": bridge.list_model_assets(b),
            })
        if url.path == "/api/model-assets":
            return self._json(bridge.list_model_assets(b))
        if url.path == "/api/schema":
            return self._json(bridge.get_schema(b.repo_root, b.comfyui))
        if url.path == "/api/job/status":
            return self._json(JOBS.status_dict())
        if url.path == "/api/job/stream":
            id_raw = q.get("id", [""])[0].strip()
            if id_raw:
                try:
                    job_id = int(id_raw)
                except ValueError:
                    return self._json({"error": "invalid job id"}, 400)
                job = JOBS.get(job_id)
                if job is None:
                    return self._json({"error": f"job {job_id} not found"}, 404)
            else:
                job = JOBS.current
                if job is None:
                    return self._json({"error": "no job recorded"}, 404)
            try:
                after = int(q.get("after", ["0"])[0] or "0")
            except ValueError:
                after = 0
            last_hdr = self.headers.get("Last-Event-ID")
            if last_hdr:
                try:
                    after = max(after, int(last_hdr.strip()))
                except ValueError:
                    pass
            return self._stream_job(job, after_seq=after)
        if url.path == "/api/hessians":
            return self._json(bridge.list_hessian_bundles(b))
        if url.path == "/api/compare-cache":
            return self._json(bridge.list_compare_cache(b))
        if url.path == "/api/files":
            kind = q.get("kind", [""])[0]
            cfg_name = q.get("config", [""])[0] or None
            if q.get("refresh", [""])[0] in ("1", "true"):
                bridge.clear_path_cache(b)
            if kind in ("models", "clip", "vae"):
                mapped = "diffusion" if kind == "models" else kind
                return self._json(bridge.list_model_items(b, mapped, cfg_name))
            if kind == "config":
                return self._json(bridge.list_configs(b))
            if kind == "prompts":
                return self._json(bridge.list_prompts(b))
            if kind == "samples":
                return self._json(bridge.list_samples(b))
            return self._json({"error": "kind must be models|clip|vae|config|prompts|samples"}, 400)
        if url.path == "/api/config":
            path = bridge.resolve_config(b, q.get("name", [""])[0])
            if path is None:
                return self._json({"error": "config not found or outside configs dir"}, 400)
            return self._bytes(path.read_bytes(), "text/plain; charset=utf-8")
        if url.path == "/api/prompt":
            path = bridge.resolve_prompt_file(b, q.get("name", [""])[0])
            if path is None:
                return self._json({"error": "prompt preset not found"}, 404)
            return self._bytes(path.read_bytes(), "text/plain; charset=utf-8")
        if url.path == "/api/sample":
            path = bridge.resolve_sample_spec(b, q.get("name", [""])[0])
            if path is None:
                return self._json({"error": "sample spec not found"}, 404)
            return self._bytes(path.read_bytes(), "text/plain; charset=utf-8")
        if url.path == "/api/compare/runs":
            return self._json(bridge.list_compare_runs(b))
        if url.path == "/api/compare/result":
            data, err = bridge.load_compare_result(b, q.get("name", [""])[0])
            if err is not None:
                return self._json({"error": err}, 404 if "not found" in err else 500)
            return self._json(data)
        if url.path == "/api/compare/image":
            p = bridge.resolve_compare_image(b, q.get("run", [""])[0], q.get("file", [""])[0])
            if p is None:
                return self._json({"error": "image not found"}, 404)
            ctype = _MIME.get(p.suffix.lower(), "image/png")
            return self._serve_media_file(p, ctype, cache="max-age=3600")
        if url.path == "/api/model-compare/weights/result":
            return self._api_weight_compare_result(q)
        if url.path == "/api/plan/result":
            return self._api_plan_result(q)
        return self._json({"error": "not found"}, 404)

    def _serve_media_file(self, path: Path, ctype: str, *, cache: str = "max-age=3600") -> None:
        """Serve images and MP4 video clips with HTTP byte-range (`206 Partial Content`) support."""
        try:
            total = int(path.stat().st_size)
        except OSError:
            return self._json({"error": "media unreadable"}, 500)
        range_hdr = (self.headers.get("Range") or "").strip()
        start = 0
        end = max(0, total - 1)
        status = 200
        if range_hdr and range_hdr.lower().startswith("bytes=") and total > 0:
            spec = range_hdr[6:].split(",", 1)[0].strip()
            parts = spec.split("-", 1)
            if len(parts) == 2:
                try:
                    if parts[0] == "":
                        suffix_len = int(parts[1])
                        if suffix_len <= 0:
                            raise ValueError("empty suffix")
                        start = max(0, total - suffix_len)
                        end = total - 1
                    else:
                        start = int(parts[0])
                        end = int(parts[1]) if parts[1] else (total - 1)
                    if start < 0 or start >= total or end < start:
                        self.send_response(416)
                        self.send_header("Content-Range", f"bytes */{total}")
                        self.send_header("Content-Length", "0")
                        self.end_headers()
                        return
                    end = min(end, total - 1)
                    status = 206
                except ValueError:
                    start, end, status = 0, max(0, total - 1), 200

        length = (end - start + 1) if total > 0 else 0
        self.send_response(status)
        self.send_header("Content-Type", ctype)
        self.send_header("Accept-Ranges", "bytes")
        if status == 206:
            self.send_header("Content-Range", f"bytes {start}-{end}/{total}")
        self.send_header("Content-Length", str(length))
        self.send_header("Cache-Control", cache)
        self.end_headers()
        if length <= 0:
            return
        try:
            with path.open("rb") as f:
                if start:
                    f.seek(start)
                rem = length
                while rem > 0:
                    chunk = f.read(min(262144, rem))
                    if not chunk:
                        break
                    self.wfile.write(chunk)
                    rem -= len(chunk)
        except (BrokenPipeError, ConnectionResetError):
            pass

    def _serve_file(self, path: Path) -> None:
        if not path.is_file():
            return self._json({"error": f"{path.name} missing"}, 500)
        try:
            st = path.stat()
        except OSError:
            return self._json({"error": f"{path.name} unreadable"}, 500)
        etag = f'W/"{st.st_mtime_ns:x}-{st.st_size:x}"'
        inm = (self.headers.get("If-None-Match") or "").strip()
        if inm and (inm == etag or etag in {t.strip() for t in inm.split(",")}):
            self.send_response(304)
            self.send_header("ETag", etag)
            self.send_header("Cache-Control", "no-cache")
            self.send_header("Content-Length", "0")
            self.end_headers()
            return
        body = path.read_bytes()
        ctype = _MIME.get(path.suffix.lower(), "application/octet-stream")
        self.send_response(200)
        self.send_header("Content-Type", ctype)
        self.send_header("Content-Length", str(len(body)))
        self.send_header("ETag", etag)
        self.send_header("Cache-Control", "no-cache")
        self.end_headers()
        self.wfile.write(body)

    # ---- POST --------------------------------------------------------------
    def _check_post_origin(self) -> tuple[dict, int] | None:
        """Block browser drive-by CSRF against localhost POST endpoints."""
        sfs = (self.headers.get("Sec-Fetch-Site") or "").strip().lower()
        if sfs and sfs not in ("same-origin", "none"):
            return {"error": f"cross-site POST rejected (Sec-Fetch-Site={sfs})"}, 403
        origin = (self.headers.get("Origin") or "").strip()
        if origin:
            host = (self.headers.get("Host") or "").strip().lower()
            if not host or urlparse(origin).netloc.lower() != host:
                return {"error": "cross-origin POST rejected"}, 403
        ctype = (self.headers.get("Content-Type") or "").split(";", 1)[0].strip().lower()
        if ctype != "application/json":
            return {"error": "Content-Type must be application/json"}, 415
        return None

    def do_POST(self) -> None:
        self._body_consumed = False
        host_err = self._check_host()
        if host_err is not None:
            self.close_connection = True
            return self._json(host_err[0], host_err[1])
        origin_err = self._check_post_origin()
        if origin_err is not None:
            self.close_connection = True
            return self._json(origin_err[0], origin_err[1])
        url = urlparse(self.path)
        if url.path == "/api/config":
            return self._api_config_post()
        if url.path == "/api/config/inspect":
            return self._api_config_inspect()
        if url.path == "/api/config/dump":
            return self._api_config_dump()
        if url.path == "/api/check-dst":
            return self._api_check_dst()
        if url.path == "/api/prompt":
            return self._api_prompt_post()
        if url.path == "/api/sample":
            return self._api_sample_post()
        if url.path == "/api/user-file/rename":
            return self._api_user_file_rename()
        if url.path == "/api/user-file/delete":
            return self._api_user_file_delete()
        if url.path == "/api/hessians/check":
            return self._api_hessians_check()
        if url.path == "/api/hessians/delete":
            return self._api_hessians_delete()
        if url.path == "/api/model/layers":
            return self._api_model_layers()
        if url.path == "/api/model-compare/inspect":
            return self._api_model_compare_inspect()
        if url.path == "/api/model-compare/weights":
            return self._api_model_compare_weights()
        if url.path == "/api/patch/inspect":
            return self._api_patch_inspect()
        if url.path == "/api/patch/preview":
            return self._api_patch_preview()
        if url.path == "/api/patch/run":
            return self._api_patch_run()
        if url.path == "/api/compare-cache/delete":
            return self._api_compare_cache_delete()
        if url.path == "/api/compare/delete-preview":
            return self._api_compare_delete_preview()
        if url.path == "/api/compare/delete":
            return self._api_compare_delete()
        if url.path == "/api/compare/export-video":
            return self._api_compare_export_video()
        if url.path == "/api/model-hints":
            return self._api_model_hints()
        if url.path == "/api/preview":
            return self._api_preview()
        if url.path == "/api/validate":
            return self._api_validate()
        if url.path == "/api/run":
            return self._api_run()
        if url.path == "/api/plan":
            return self._api_plan()
        if url.path == "/api/compare/preview":
            return self._api_compare_preview()
        if url.path == "/api/compare/detect-loaders":
            return self._api_compare_detect_loaders()
        if url.path == "/api/compare":
            return self._api_compare()
        if url.path == "/api/cancel":
            return self._api_cancel()
        if url.path == "/api/files/refresh":
            bridge.clear_path_cache(_bridge_cfg())
            return self._json({"ok": True})
        return self._json({"error": "not found"}, 404)

    def _api_config_post(self) -> None:
        payload, err = self._read_json_body()
        if err:
            return self._json(*err)
        b = _bridge_cfg()
        name, text = str(payload.get("name") or "").strip(), payload.get("text")
        res, save_err = bridge.save_user_asset(b, "configs", name, text)
        if save_err:
            return self._json(*save_err)
        assert res is not None
        # Only flush model path cache if custom `calibration.folders` is present.
        raw_cfg, _ = bridge._parse_yaml_or_json(text, Path(res["name"]).suffix)
        cal_cfg = raw_cfg.get("calibration") if isinstance(raw_cfg, dict) else None
        folders_changed = bool(isinstance(cal_cfg, dict) and cal_cfg.get("folders"))
        if folders_changed:
            bridge.clear_path_cache(b)
        res["folders_changed"] = folders_changed
        return self._json(res)

    def _api_config_inspect(self) -> None:
        payload, err = self._read_json_body()
        if err:
            return self._json(*err)
        b = _bridge_cfg()
        text = payload.get("text")
        name = str(payload.get("name") or "")
        cfg_path = bridge.resolve_config(b, name) if name else None
        suffix = Path(name).suffix or ".yaml"
        if not isinstance(text, str):
            if cfg_path is None:
                return self._json({"ok": False, "parse_error": "config not found"}, 404)
            text = cfg_path.read_text(encoding="utf-8")
            suffix = cfg_path.suffix
        return self._json(
            bridge.inspect_config_text(
                b.repo_root, text, suffix, config_path=cfg_path, user_dir=bridge.effective_user_dir(b)
            )
        )

    def _api_config_dump(self) -> None:
        payload, err = self._read_json_body()
        if err:
            return self._json(*err)
        raw = payload.get("raw")
        if not isinstance(raw, dict):
            return self._json({"error": "raw must be a JSON object"}, 400)
        fmt = str(payload.get("format") or "yaml")
        text = bridge.dump_config_text(raw, fmt)
        out: dict[str, Any] = {"text": text, "format": fmt}
        if payload.get("inspect"):
            b = _bridge_cfg()
            name = str(payload.get("name") or "")
            cfg_path = bridge.resolve_config(b, name) if name else None
            suffix = Path(name or f"config.{fmt}").suffix or f".{fmt}"
            out["info"] = bridge.inspect_config_text(
                b.repo_root, text, suffix, config_path=cfg_path, user_dir=bridge.effective_user_dir(b)
            )
        return self._json(out)

    def _api_check_dst(self) -> None:
        payload, err = self._read_json_body()
        if err:
            return self._json(*err)
        b = _bridge_cfg()
        return self._json(bridge.check_dst_status(b, str(payload.get("dst") or "")))

    def _api_prompt_post(self) -> None:
        payload, err = self._read_json_body()
        if err:
            return self._json(*err)
        b = _bridge_cfg()
        res, save_err = bridge.save_user_asset(
            b, "prompts", str(payload.get("name") or ""), payload.get("text")
        )
        if save_err:
            return self._json(*save_err)
        assert res is not None
        return self._json(res)

    def _api_sample_post(self) -> None:
        payload, err = self._read_json_body()
        if err:
            return self._json(*err)
        b = _bridge_cfg()
        res, save_err = bridge.save_user_asset(
            b, "samples", str(payload.get("name") or ""), payload.get("text")
        )
        if save_err:
            return self._json(*save_err)
        assert res is not None
        return self._json(res)

    def _api_user_file_rename(self) -> None:
        payload, err = self._read_json_body()
        if err:
            return self._json(*err)
        b = _bridge_cfg()
        res, rerr = bridge.rename_user_asset(
            b,
            str(payload.get("kind") or ""),
            str(payload.get("from") or ""),
            str(payload.get("to") or ""),
        )
        if rerr:
            return self._json(*rerr)
        assert res is not None
        return self._json(res)

    def _api_user_file_delete(self) -> None:
        payload, err = self._read_json_body()
        if err:
            return self._json(*err)
        b = _bridge_cfg()
        res, derr = bridge.delete_user_asset(
            b,
            str(payload.get("kind") or ""),
            str(payload.get("name") or ""),
        )
        if derr:
            return self._json(*derr)
        assert res is not None
        return self._json(res)

    def _api_hessians_check(self) -> None:
        payload, err = self._read_json_body()
        if err:
            return self._json(*err)
        return self._json(bridge.check_hessian_cache(_bridge_cfg(), payload))

    def _api_model_layers(self) -> None:
        payload, err = self._read_json_body()
        if err:
            return self._json(*err)
        model_val = str(payload.get("model") or "").strip()
        if not model_val:
            return self._json({"error": "model is required"}, 400)
        res = bridge.inspect_model_layers(
            _bridge_cfg(), model_val, str(payload.get("config") or "") or None
        )
        return self._json(res, 200 if res.get("ok") else 404)

    def _api_model_compare_inspect(self) -> None:
        payload, err = self._read_json_body()
        if err:
            return self._json(*err)
        ref_val = payload.get("ref")
        models = payload.get("models") or []
        if isinstance(models, str):
            models = [models]
        if not isinstance(models, list):
            return self._json({"error": "models must be a list"}, 400)
        res = bridge.compare_model_metadata(
            _bridge_cfg(),
            str(ref_val) if ref_val else None,
            [str(m) for m in models],
            all_tensors=bool(payload.get("all_tensors")),
        )
        if not res.get("ok"):
            status = 404 if "not found" in str(res.get("error") or "") else 400
            return self._json(res, status)
        return self._json(res)

    def _api_model_compare_weights(self) -> None:
        """Start a Phase 2 `compare-weights` job; returns {ok, job} (result_id in job.meta)."""
        payload, err = self._read_json_body()
        if err:
            return self._json(*err)
        b = _bridge_cfg()
        orig_val = str(payload.get("orig") or "").strip()
        raw_ckpts = payload.get("ckpts") or []
        if isinstance(raw_ckpts, str):
            raw_ckpts = [raw_ckpts]
        if not isinstance(raw_ckpts, list):
            return self._json({"error": "ckpts must be a list"}, 400)
        ckpts = [str(c or "").strip() for c in raw_ckpts if str(c or "").strip()]
        if not orig_val:
            return self._json({"error": "reference model (orig) is required"}, 400)
        if not ckpts:
            return self._json({"error": "at least one candidate checkpoint is required"}, 400)
        orig = bridge.resolve_model_path(b, orig_val)
        if orig is None or not orig.is_file():
            return self._json({"error": f"reference model not found: {orig_val}"}, 404)
        if orig.suffix.lower() == ".gguf":
            return self._json({"error": "compare-weights reference model (--orig) must be a .safetensors checkpoint"}, 400)
        loader_mode = str(payload.get("loader_mode") or "auto").strip().lower()
        if loader_mode not in ("auto", "native", "custom"):
            return self._json({"error": f"invalid loader_mode: {loader_mode!r}"}, 400)
        raw_loaders = payload.get("loaders")
        ckpt_paths: list[str] = []
        for val in ckpts:
            p = bridge.resolve_model_path(b, val)
            if p is None or not p.is_file():
                return self._json({"error": f"model file not found: {val}"}, 404)
            if loader_mode == "native" and p.suffix.lower() == ".gguf":
                return self._json(
                    {"error": f"GGUF checkpoint requires Model Loader set to Auto or Custom: {p.name}"},
                    400,
                )
            ckpt_paths.append(str(p))

        auto_loader_needed = False
        if loader_mode == "auto":
            det = bridge.detect_compare_loaders(b, ckpt_paths)
            auto_loader_needed = bool(det.get("needs_auto"))
            if auto_loader_needed and b.comfyui is None:
                return self._json(
                    {"error": "start the server with --comfyui to analyze custom-loader checkpoints"},
                    400,
                )
        elif loader_mode == "custom":
            root_str = str(b.repo_root)
            if root_str not in sys.path:
                sys.path.insert(0, root_str)
            from tools.custom_loaders import parse_loader_spec, split_loader_specs

            spec_list: list[str] = []
            if isinstance(raw_loaders, list):
                for item in raw_loaders:
                    spec_list.extend(split_loader_specs(str(item)))
            elif isinstance(raw_loaders, str):
                spec_list.extend(split_loader_specs(raw_loaders))
            for raw_spec in spec_list:
                try:
                    parse_loader_spec(raw_spec)
                except ValueError as exc:
                    return self._json({"error": str(exc)}, 400)
            if spec_list and b.comfyui is None:
                return self._json(
                    {"error": "start the server with --comfyui to analyze custom-loader checkpoints"},
                    400,
                )
            if not spec_list and any(Path(cp).suffix.lower() == ".gguf" for cp in ckpt_paths):
                return self._json(
                    {"error": "GGUF checkpoints require a custom --loader spec or Auto loader mode"},
                    400,
                )

        bundle_arg = str(payload.get("bundle") or "").strip()
        bundle_path: str | None = None
        if bundle_arg:
            bp = bridge.resolve_under(bridge.effective_hessians_dir(b), bundle_arg)
            if bp is None or not bp.is_file():
                return self._json({"error": f"hessian bundle not found: {bundle_arg}"}, 404)
            bundle_path = str(bp)
        cache_dir = bridge.effective_inspect_cache_dir(b)
        try:
            cache_dir.mkdir(parents=True, exist_ok=True)
        except OSError as exc:
            return self._json({"error": f"cannot create result cache dir: {exc}"}, 500)
        result_id = f"{time.strftime('%Y%m%d-%H%M%S')}-{os.urandom(3).hex()}"
        json_out = cache_dir / f"{result_id}.json"
        argv = bridge.build_weight_compare_argv(
            b,
            str(orig),
            ckpt_paths,
            bundle=bundle_path,
            json_out=json_out,
            loader_mode=loader_mode,
            loaders=raw_loaders,
            auto_loader_needed=auto_loader_needed,
        )
        meta = {
            "result_id": result_id,
            "orig": str(orig),
            "ckpts": ckpt_paths,
            "bundle": bundle_path,
        }
        return self._start_job("weight-compare", argv, meta=meta, extra={"result_id": result_id})

    def _api_weight_compare_result(self, q: dict) -> None:
        """Return the parsed `compare-weights --json` output for a finished job."""
        b = _bridge_cfg()
        result_id = str(q.get("id", [""])[0] or "").strip()
        if not result_id or not all(c.isalnum() or c in "-_" for c in result_id):
            return self._json({"error": "invalid result id"}, 400)
        cache_dir = bridge.effective_inspect_cache_dir(b)
        path = bridge.resolve_under(cache_dir, f"{result_id}.json")
        if path is None or not path.is_file():
            return self._json({"error": "result not found"}, 404)
        try:
            data = json.loads(path.read_text(encoding="utf-8"))
        except (OSError, ValueError) as exc:
            return self._json({"error": f"could not read result: {exc}"}, 500)
        return self._json(data)

    def _api_hessians_delete(self) -> None:
        payload, err = self._read_json_body()
        if err:
            return self._json(*err)
        delete_all = bool(payload.get("all"))
        names = payload.get("names")
        if isinstance(names, str):
            names = [names]
        if not delete_all and (not isinstance(names, list) or not names):
            return self._json({"error": "provide non-empty 'names' list or all=true"}, 400)
        cur_job = JOBS.current
        if cur_job is not None and cur_job.status == "running" and cur_job.kind in ("quantize", "plan"):
            return self._json(
                {"error": f"cannot delete Hessian bundles while a {cur_job.kind} job is running"},
                409,
            )
        res = bridge.delete_hessian_bundles(
            _bridge_cfg(),
            [str(n) for n in (names or [])],
            delete_all=delete_all,
        )
        status = 200 if (res["deleted"] or delete_all) else 404
        return self._json(res, status)

    def _api_compare_cache_delete(self) -> None:
        payload, err = self._read_json_body()
        if err:
            return self._json(*err)
        prune_unused = bool(payload.get("prune_unused"))
        shas = payload.get("shas")
        if isinstance(shas, str):
            shas = [shas]
        if not prune_unused and (not isinstance(shas, list) or not shas):
            return self._json({"error": "provide non-empty 'shas' list or prune_unused=true"}, 400)
        cur_job = JOBS.current
        if cur_job is not None and cur_job.status == "running" and cur_job.kind == "compare":
            return self._json(
                {"error": "cannot delete compare cache while a compare job is running"},
                409,
            )
        min_age_raw = payload.get("min_age_sec")
        min_age_sec = 0.0
        if min_age_raw is not None:
            if isinstance(min_age_raw, bool):
                return self._json({"error": "min_age_sec must be a non-negative finite number"}, 400)
            try:
                val = float(min_age_raw)
            except (TypeError, ValueError):
                return self._json({"error": "min_age_sec must be a non-negative finite number"}, 400)
            if not math.isfinite(val) or val < 0.0:
                return self._json({"error": "min_age_sec must be a non-negative finite number"}, 400)
            min_age_sec = val
        res = bridge.delete_compare_cache(
            _bridge_cfg(),
            shas=[str(s) for s in (shas or [])] if shas else None,
            prune_unused=prune_unused,
            min_age_sec=min_age_sec,
        )
        status = 200 if (res["ok"] or prune_unused or res["deleted_models"]) else 404
        return self._json(res, status)

    def _api_compare_delete_preview(self) -> None:
        payload, err = self._read_json_body()
        if err:
            return self._json(*err)
        names = payload.get("names")
        if isinstance(names, str):
            names = [names]
        if not isinstance(names, list) or not names:
            return self._json({"error": "names must be a non-empty list"}, 400)
        return self._json(bridge.preview_delete_compare_runs(_bridge_cfg(), [str(n) for n in names]))

    def _api_compare_delete(self) -> None:
        payload, err = self._read_json_body()
        if err:
            return self._json(*err)
        names = payload.get("names")
        if isinstance(names, str):
            names = [names]
        if not isinstance(names, list) or not names:
            return self._json({"error": "names must be a non-empty list"}, 400)
        res = bridge.delete_compare_runs(
            _bridge_cfg(),
            [str(n) for n in names],
            delete_orphans=bool(payload.get("delete_orphans")),
        )
        status = 200 if res["deleted"] else 404
        return self._json(res, status)

    def _api_compare_export_video(self) -> None:
        global _LATENT_EXPORT_ACTIVE
        payload, err = self._read_json_body()
        if err:
            return self._json(*err)
        want_latent = bool(payload.get("from_latent", False))
        if want_latent:
            with _GPU_OP_LOCK:
                cur_job = JOBS.current
                if cur_job is not None and cur_job.status == "running" and cur_job.kind in ("quantize", "plan", "compare"):
                    return self._json(
                        {
                            "error": (
                                f"cannot decode from latent while a {cur_job.kind} job is running; "
                                "uncheck 'Decode from latent' to export from cached MP4 on CPU"
                            )
                        },
                        409,
                    )
                if _LATENT_EXPORT_ACTIVE > 0:
                    return self._json(
                        {
                            "error": (
                                "another latent GPU video export is already running; "
                                "wait for it to finish or uncheck 'Decode from latent'"
                            )
                        },
                        409,
                    )
                _LATENT_EXPORT_ACTIVE += 1
        try:
            with tempfile.TemporaryDirectory(prefix="dq_exp_srv_") as td_str:
                out_path, ctype, fname, err_msg, status = bridge.export_compare_video_to_file(
                    _bridge_cfg(), payload, Path(td_str)
                )
                if err_msg is not None or out_path is None or ctype is None or not out_path.is_file():
                    return self._json({"error": err_msg or "video export failed"}, status)
                size = out_path.stat().st_size
                safe_fn = (fname or "export.bin").replace('"', "").replace("\r", "").replace("\n", "")
                self._drain_unread_body()
                self.send_response(200)
                self.send_header("Content-Type", ctype)
                self.send_header("Content-Length", str(size))
                self.send_header("Content-Disposition", f'attachment; filename="{safe_fn}"')
                self.send_header("Cache-Control", "no-store")
                if self.close_connection:
                    self.send_header("Connection", "close")
                self.end_headers()
                with out_path.open("rb") as fp:
                    while True:
                        chunk = fp.read(262144)
                        if not chunk:
                            break
                        self.wfile.write(chunk)
        finally:
            if want_latent:
                with _GPU_OP_LOCK:
                    _LATENT_EXPORT_ACTIVE = max(0, _LATENT_EXPORT_ACTIVE - 1)

    def _api_preview(self) -> None:
        payload, err = self._read_json_body()
        if err:
            return self._json(*err)
        b = _bridge_cfg()
        out: dict[str, Any] = {"argv": bridge.preview_quantize_argv(b, payload)}
        try:
            timing = bridge.estimate_quantize_preview(b, payload)
            if timing is not None:
                out["timing"] = timing
        except Exception as exc:
            sys.stderr.write(f"[webui] warn: quantize timing preview failed: {exc}\n")
        return self._json(out)

    def _api_model_hints(self) -> None:
        payload, err = self._read_json_body()
        if err:
            return self._json(*err)
        models = payload.get("models") or []
        if isinstance(models, str):
            models = [models]
        if not isinstance(models, list):
            return self._json({"error": "models must be a list"}, 400)
        return self._json(bridge.read_model_hints(_bridge_cfg(), [str(m) for m in models]))

    def _prepare_temp_overrides(
        self, payload: dict
    ) -> tuple[tempfile.TemporaryDirectory | None, Path | None, Path | None, Path | None]:
        """Write any unsaved config / prompt / sample texts into one auto-cleaned temp dir."""
        cfg_text = payload.get("config_text") if isinstance(payload.get("config_text"), str) else None
        prompt_text = payload.get("prompt_text") if isinstance(payload.get("prompt_text"), str) else None
        samp_text = payload.get("sample_text") if isinstance(payload.get("sample_text"), str) else None
        samp_map_raw = payload.get("sample_texts") if isinstance(payload.get("sample_texts"), dict) else None
        has_samp_map = bool(
            samp_map_raw
            and any(isinstance(k, str) and isinstance(v, str) for k, v in samp_map_raw.items())
        )
        if cfg_text is None and prompt_text is None and samp_text is None and not has_samp_map:
            return None, None, None, None
        td = tempfile.TemporaryDirectory(prefix="ditquant-webui-")
        root = Path(td.name)
        cfg_p = prompt_p = samp_p = None
        if cfg_text is not None:
            suffix = Path(str(payload.get("config") or "unsaved.yaml")).suffix.lower()
            if suffix not in CONFIG_EXTS:
                suffix = ".yaml"
            cfg_p = root / f"unsaved{suffix}"
            cfg_p.write_text(cfg_text, encoding="utf-8")
        if prompt_text is not None:
            prompt_p = root / "unsaved_prompts.txt"
            prompt_p.write_text(prompt_text, encoding="utf-8")
        if samp_text is not None:
            orig_for = str(payload.get("sample_text_for") or payload.get("input") or "unsaved_samples.json")
            base_name = Path(orig_for.replace("\\", "/")).name or "unsaved_samples.json"
            if not base_name.lower().endswith(".json"):
                base_name += ".json"
            sub = root / ("user/samples" if orig_for.replace("\\", "/").startswith("user/") else "samples")
            sub.mkdir(parents=True, exist_ok=True)
            samp_p = sub / base_name
            samp_p.write_text(samp_text, encoding="utf-8")
        return td, cfg_p, prompt_p, samp_p

    def _write_temp_sample_map(self, root: Path, payload: dict) -> dict[str, Path]:
        out: dict[str, Path] = {}
        raw_map = payload.get("sample_texts")
        if not isinstance(raw_map, dict):
            return out
        for idx, (k, v) in enumerate(raw_map.items()):
            if not isinstance(k, str) or not isinstance(v, str):
                continue
            norm_k = k.strip()
            base_name = Path(norm_k.replace("\\", "/")).name or f"unsaved_{idx}.json"
            if not base_name.lower().endswith(".json"):
                base_name += ".json"
            sub = root / f"s{idx}" / ("user/samples" if norm_k.replace("\\", "/").startswith("user/") else "samples")
            sub.mkdir(parents=True, exist_ok=True)
            p = sub / base_name
            p.write_text(v, encoding="utf-8")
            out[norm_k] = p
        return out

    def _api_validate(self) -> None:
        payload, err = self._read_json_body()
        if err:
            return self._json(*err)
        b = _bridge_cfg()
        td, cfg_p, prompt_p, _ = self._prepare_temp_overrides(payload)
        try:
            argv, verr = bridge.build_validate_argv(
                b, payload, config_override_path=cfg_p, prompt_override_path=prompt_p
            )
            if argv is None:
                return self._json(verr or {"ok": False, "errors": ["invalid request"], "exit_code": 2})
            try:
                proc = subprocess.run(
                    argv,
                    cwd=b.repo_root,
                    env=bridge.subprocess_env(b),
                    capture_output=True,
                    text=True,
                    encoding="utf-8",
                    errors="replace",
                    timeout=300,
                )
            except (OSError, subprocess.SubprocessError) as exc:
                return self._json({"ok": False, "errors": [f"failed to run CLI: {exc}"], "exit_code": -1})
            return self._json(bridge.extract_validate_json(proc))
        finally:
            if td is not None:
                td.cleanup()

    def _api_run(self) -> None:
        payload, err = self._read_json_body()
        if err:
            return self._json(*err)
        b = _bridge_cfg()
        td, cfg_p, prompt_p, _ = self._prepare_temp_overrides(payload)
        argv, verr = bridge.build_quantize_argv(
            b, payload, config_override_path=cfg_p, prompt_override_path=prompt_p
        )
        if argv is None:
            if td is not None:
                td.cleanup()
            return self._json(verr or {"error": "invalid request"}, 400)
        dst_norm = bridge.normalize_dst(str(payload.get("dst") or ""))
        meta = {"dst": dst_norm} if dst_norm else {}
        return self._start_job(
            "quantize",
            argv,
            meta=meta,
            cleanup=td,
            on_complete=bridge.make_quantize_asset_recorder(b, payload, cfg_p),
        )

    def _api_plan(self) -> None:
        payload, err = self._read_json_body()
        if err:
            return self._json(*err)
        b = _bridge_cfg()
        td, _, prompt_p, _ = self._prepare_temp_overrides(payload)
        cache_dir = bridge.effective_inspect_cache_dir(b)
        try:
            cache_dir.mkdir(parents=True, exist_ok=True)
        except OSError as exc:
            if td is not None:
                td.cleanup()
            return self._json({"error": f"cannot create plan cache dir: {exc}"}, 500)
        result_id = f"plan-{time.strftime('%Y%m%d-%H%M%S')}-{os.urandom(3).hex()}"
        json_out = cache_dir / f"{result_id}.json"
        argv, verr = bridge.build_plan_argv(
            b, payload, json_out=json_out, prompt_override_path=prompt_p
        )
        if argv is None:
            if td is not None:
                td.cleanup()
            return self._json(verr or {"error": "invalid plan request"}, 400)
        meta = {
            "result_id": result_id,
            "model": str(payload.get("model") or ""),
            "profile": str(payload.get("profile") or "both"),
            "algorithm": str(payload.get("algorithm") or "ldlq"),
        }
        return self._start_job(
            "plan",
            argv,
            meta=meta,
            extra={"result_id": result_id},
            cleanup=td,
            on_complete=bridge.make_plan_asset_recorder(b, payload),
        )

    def _api_plan_result(self, q: dict) -> None:
        """Return the parsed `main.py plan --json` output (including YAML strings)."""
        b = _bridge_cfg()
        result_id = str(q.get("id", [""])[0] or "").strip()
        if not result_id or not result_id.startswith("plan-") or not all(
            c.isalnum() or c in "-_" for c in result_id
        ):
            return self._json({"error": "invalid plan result id"}, 400)
        cache_dir = bridge.effective_inspect_cache_dir(b)
        path = bridge.resolve_under(cache_dir, f"{result_id}.json")
        if path is None or not path.is_file():
            return self._json({"error": "plan result not found"}, 404)
        try:
            data = json.loads(path.read_text(encoding="utf-8"))
        except (OSError, ValueError) as exc:
            return self._json({"error": f"could not read plan result: {exc}"}, 500)
        return self._json(data)

    def _api_compare_preview(self) -> None:
        payload, err = self._read_json_body()
        if err:
            return self._json(*err)
        b = _bridge_cfg()
        out: dict[str, Any] = {"argv": bridge.preview_compare_argv(b, payload)}
        try:
            _, chosen = bridge.resolve_compare_selected_samples(b, payload)
            out["selected_samples"] = [name for name, _ in chosen]
        except Exception:
            pass
        try:
            timing = bridge.estimate_compare_preview(b, payload)
            if timing is not None:
                out["timing"] = timing
        except Exception as exc:
            sys.stderr.write(f"[webui] warn: compare timing preview failed: {exc}\n")
        return self._json(out)

    def _api_compare_detect_loaders(self) -> None:
        payload, err = self._read_json_body()
        if err:
            return self._json(*err)
        models = payload.get("models") or []
        if not isinstance(models, list):
            return self._json({"error": "models must be a list"}, 400)
        return self._json(bridge.detect_compare_loaders(_bridge_cfg(), [str(m) for m in models]))

    def _api_compare(self) -> None:
        payload, err = self._read_json_body()
        if err:
            return self._json(*err)
        b = _bridge_cfg()
        td, _, _, samp_p = self._prepare_temp_overrides(payload)
        samp_map = self._write_temp_sample_map(Path(td.name), payload) if td is not None else {}
        argv, run_name, verr = bridge.build_compare_argv(
            b, payload, spec_override_path=samp_p, spec_override_map=samp_map or None
        )
        if argv is None:
            if td is not None:
                td.cleanup()
            return self._json(verr or {"error": "invalid request"}, 400)
        return self._start_job(
            "compare",
            argv,
            meta={"run": run_name},
            cleanup=td,
            on_complete=bridge.make_compare_asset_recorder(b, payload, run_name),
        )

    def _api_patch_inspect(self) -> None:
        payload, err = self._read_json_body()
        if err:
            return self._json(*err)
        res = bridge.inspect_patch_checkpoint(_bridge_cfg(), payload)
        status = 200 if res.get("ok") else 400
        return self._json(res, status)

    def _api_patch_preview(self) -> None:
        payload, err = self._read_json_body()
        if err:
            return self._json(*err)
        res = bridge.preview_patch_plan(_bridge_cfg(), payload)
        status = 200 if res.get("ok") else 400
        return self._json(res, status)

    def _api_patch_run(self) -> None:
        payload, err = self._read_json_body()
        if err:
            return self._json(*err)
        b = _bridge_cfg()
        td = tempfile.TemporaryDirectory(prefix="ditquant-patch-")
        spec_p = Path(td.name) / "patch_spec.json"
        argv, dst_p, dst_norm, verr = bridge.build_patch_argv(b, payload, spec_path=spec_p)
        if argv is None or dst_p is None:
            td.cleanup()
            return self._json(verr or {"error": "invalid patch request"}, 400)
        meta = {
            "dst": dst_norm or dst_p.name,
            "dst_path": str(dst_p),
            "src": str(payload.get("src") or ""),
        }
        return self._start_job("patch", argv, meta=meta, cleanup=td)

    def _api_cancel(self) -> None:
        ok, err = JOBS.cancel()
        if not ok:
            return self._json({"ok": False, "error": err or "no process running"}, 404)
        return self._json({"ok": True})

    def _start_job(
        self,
        kind: str,
        argv: list[str],
        *,
        meta: dict[str, Any] | None = None,
        cleanup: tempfile.TemporaryDirectory | None = None,
        extra: dict[str, Any] | None = None,
        on_complete=None,
    ) -> None:
        b = _bridge_cfg()
        try:
            start_kw: dict[str, Any] = {"meta": meta, "cleanup": cleanup}
            if on_complete is not None:
                start_kw["on_complete"] = on_complete
            with _GPU_OP_LOCK:
                if kind in ("quantize", "plan", "compare") and _LATENT_EXPORT_ACTIVE > 0:
                    return self._json(
                        {"error": "cannot start GPU job while a latent video export is running"},
                        409,
                    )
                job = JOBS.start(
                    kind,
                    argv,
                    b.repo_root,
                    bridge.subprocess_env(b),
                    **start_kw,
                )
        except JobConflictError as exc:
            return self._json({"error": str(exc)}, 409)
        except OSError as exc:
            return self._json({"error": f"spawn failed: {exc}"}, 500)
        body: dict[str, Any] = {"ok": True, "job": job.snapshot()}
        if extra:
            body.update(extra)
        return self._json(body)

    def _stream_job(self, job: JobRecord, *, after_seq: int = 0) -> None:
        backlog, q = JOBS.subscribe(job, after_seq=after_seq)
        self.close_connection = True
        self.send_response(200)
        self.send_header("Content-Type", "text/event-stream; charset=utf-8")
        self.send_header("Cache-Control", "no-cache")
        self.send_header("Connection", "close")
        self.send_header("X-Accel-Buffering", "no")
        self.end_headers()

        def write_sse(seq: int, event: str, data: str) -> bool:
            try:
                self.wfile.write(f"id: {seq}\nevent: {event}\ndata: {data}\n\n".encode())
                self.wfile.flush()
                return True
            except (BrokenPipeError, ConnectionResetError, OSError):
                return False

        try:
            for seq, event, data in backlog:
                if not write_sse(seq, event, data):
                    return
            if q is None:
                return
            while True:
                try:
                    item = q.get(timeout=15.0)
                except queue.Empty:
                    try:
                        self.wfile.write(b": keepalive\n\n")
                        self.wfile.flush()
                        continue
                    except (BrokenPipeError, ConnectionResetError, OSError):
                        return
                if item is None:
                    return
                seq, event, data = item
                if not write_sse(seq, event, data):
                    return
        finally:
            JOBS.unsubscribe(job, q)


_TEXT_BROWSERS = frozenset({"lynx", "w3m", "links", "elinks", "www-browser"})


def _browser_url(host: str, port: int) -> str:
    """Return a browser-navigable URL for a server bound to *(host, port)*."""
    h = (host or "").strip()
    if h in ("", "0.0.0.0"):
        return f"http://127.0.0.1:{port}"
    if h in ("::", "[::]"):
        return f"http://[::1]:{port}"
    if ":" in h and not (h.startswith("[") and h.endswith("]")):
        return f"http://[{h}]:{port}"
    return f"http://{h}:{port}"


def _has_gui_session() -> bool:
    """Return True when launching a desktop web browser looks safe (not headless/SSH/CI)."""
    if any(os.environ.get(k) for k in ("SSH_CONNECTION", "SSH_CLIENT", "SSH_TTY", "CI")):
        return False
    if Path("/.dockerenv").exists():
        return False
    if sys.platform == "win32":
        return os.environ.get("SESSIONNAME", "").strip().lower() != "services"
    if sys.platform == "darwin":
        return True
    if not (os.environ.get("DISPLAY") or os.environ.get("WAYLAND_DISPLAY")):
        return False
    try:
        browser = webbrowser.get()
        bname = Path(str(getattr(browser, "name", "") or "")).name.lower()
        if bname in _TEXT_BROWSERS:
            return False
    except webbrowser.Error:
        return False
    return True


def _schedule_browser_open(host: str, port: int) -> bool:
    """Open the WebUI URL in a daemon timer when a desktop GUI session is available."""
    if not _has_gui_session():
        sys.stderr.write("[webui] note: --auto-launch skipped (headless or SSH session detected)\n")
        return False
    url = _browser_url(host, port)
    print(f"Opening browser at {url}")
    timer = threading.Timer(0.15, webbrowser.open, args=(url,))
    timer.daemon = True
    timer.start()
    return True


# ---------------------------------------------------------------------------
# Entry point
# ---------------------------------------------------------------------------
def main(argv: list[str] | None = None) -> int:
    global CFG, MODEL_DIRS, CLIP_DIRS
    ap = argparse.ArgumentParser(description="Local WebUI for the comfy-dit-quantizer CLI")
    ap.add_argument("--host", default="127.0.0.1", help="bind address (default localhost)")
    ap.add_argument("--port", type=int, default=8239)
    ap.add_argument(
        "--auto-launch",
        action="store_true",
        help="open the WebUI in the default browser on startup (skipped in headless/SSH sessions)",
    )
    ap.add_argument(
        "--comfyui",
        type=Path,
        default=None,
        help="ComfyUI checkout root (overrides COMFYUI_PATH env var if both are set)",
    )
    ap.add_argument(
        "--models-dir",
        type=Path,
        default=None,
        help="models root directory (default: auto-detected from ComfyUI, else ./models)",
    )
    ap.add_argument(
        "--model-dirs",
        default=",".join(MODEL_DIRS),
        help=f"comma-separated model subfolders (default {','.join(MODEL_DIRS)})",
    )
    ap.add_argument(
        "--clip-dirs",
        default=",".join(CLIP_DIRS),
        help=f"comma-separated text-encoder subfolders (default {','.join(CLIP_DIRS)})",
    )
    ap.add_argument(
        "--user-dir",
        type=Path,
        default=None,
        help="directory for user-edited configs/, prompts/, and samples/ (default $DITQUANT_USER_DIR or <repo>/user)",
    )
    ap.add_argument(
        "--work-dir",
        type=Path,
        default=None,
        help="base directory for runtime outputs (results/, hessians/, compare_cache/; default $DITQUANT_WORK_DIR or <repo>/output)",
    )
    ap.add_argument(
        "--results-dir",
        type=Path,
        default=None,
        help="where comparison runs are stored (default <work-dir>/results)",
    )
    ap.add_argument(
        "--hessians-dir",
        type=Path,
        default=None,
        help="where calibration Hessian bundles are cached/reused (default <work-dir>/hessians)",
    )
    ap.add_argument(
        "--compare-cache-dir",
        type=Path,
        default=None,
        help="where shared comparison latents & images are cached/reused (default $DITQUANT_COMPARE_CACHE_DIR or <work-dir>/compare_cache)",
    )
    ap.add_argument("--repo-root", type=Path, default=_WEBUI_DIR.parent)
    args = ap.parse_args(argv)

    args.repo_root = args.repo_root.resolve()
    comfy_path, comfy_src, comfy_notice, comfy_err = bridge.resolve_comfyui_arg(args.comfyui)
    if comfy_notice:
        sys.stderr.write(f"[webui] note: {comfy_notice}\n")
    if comfy_err:
        sys.stderr.write(f"[webui] error: {comfy_err}\n")
        raise SystemExit(2)
    args.comfyui = comfy_path
    args.comfyui_source = comfy_src

    cli_models_dir = args.models_dir
    args.models_dir, models_src = bridge.resolve_models_dir(
        args.repo_root, args.comfyui, cli_models_dir
    )
    args.save_dir = bridge.resolve_save_dir(
        args.models_dir, args.comfyui, cli_models_dir, args.repo_root
    )
    env_user_dir = os.environ.get("DITQUANT_USER_DIR", "").strip()
    args.user_dir = (
        args.user_dir.expanduser()
        if args.user_dir
        else (Path(env_user_dir).expanduser() if env_user_dir else (args.repo_root / "user"))
    ).resolve()
    env_work_dir = os.environ.get("DITQUANT_WORK_DIR", "").strip()
    args.work_dir = (
        args.work_dir.expanduser()
        if args.work_dir
        else (Path(env_work_dir).expanduser() if env_work_dir else (args.repo_root / "output"))
    ).resolve()
    args.results_dir = (
        args.results_dir.expanduser() if args.results_dir else (args.work_dir / "results")
    ).resolve()
    args.hessians_dir = (
        args.hessians_dir.expanduser() if args.hessians_dir else (args.work_dir / "hessians")
    ).resolve()
    env_cc_dir = os.environ.get("DITQUANT_COMPARE_CACHE_DIR", "").strip()
    args.compare_cache_dir = (
        args.compare_cache_dir.expanduser()
        if args.compare_cache_dir
        else (Path(env_cc_dir).expanduser() if env_cc_dir else (args.work_dir / "compare_cache"))
    ).resolve()
    args.results_dir.mkdir(parents=True, exist_ok=True)
    args.hessians_dir.mkdir(parents=True, exist_ok=True)
    args.compare_cache_dir.mkdir(parents=True, exist_ok=True)
    args.gpu = bridge.detect_gpu()
    args.gpu_ids = bridge.detect_gpu_ids()
    MODEL_DIRS = tuple(s.strip() for s in args.model_dirs.split(",") if s.strip())
    CLIP_DIRS = tuple(s.strip() for s in args.clip_dirs.split(",") if s.strip())
    args._bridge = bridge.BridgeConfig(
        repo_root=args.repo_root,
        models_dir=args.models_dir,
        results_dir=args.results_dir,
        comfyui=args.comfyui,
        comfyui_source=comfy_src,
        models_dir_source=models_src,
        save_dir=args.save_dir,
        work_dir=args.work_dir,
        user_dir=args.user_dir,
        hessians_dir=args.hessians_dir,
        compare_cache_dir=args.compare_cache_dir,
        model_dirs=MODEL_DIRS,
        clip_dirs=CLIP_DIRS,
        gpu=args.gpu,
        gpu_ids=args.gpu_ids,
    )
    CFG = args

    if not (args.repo_root / "main.py").is_file():
        sys.stderr.write(f"[webui] warning: {args.repo_root / 'main.py'} not found\n")

    httpd = ThreadingHTTPServer((args.host, args.port), Handler)
    httpd.daemon_threads = True
    addr = getattr(httpd, "server_address", None)
    bound_port = addr[1] if isinstance(addr, tuple) and len(addr) >= 2 else args.port
    comfy_desc = f"{args.comfyui} ({comfy_src})" if args.comfyui else "none (RTN-only mode)"
    mgpu_note = f", multi_gpu={','.join(args.gpu_ids)}" if len(args.gpu_ids) >= 2 else ""
    print(
        f"comfy-dit-quantizer WebUI on http://{args.host}:{bound_port} "
        f"(repo={args.repo_root}, user={args.user_dir}, comfyui={comfy_desc}, "
        f"save={args.save_dir}, hessians={args.hessians_dir}, "
        f"compare_cache={args.compare_cache_dir}, gpu={args.gpu}{mgpu_note})"
    )
    if args.auto_launch:
        _schedule_browser_open(args.host, bound_port)
    print("Ctrl-C to stop.")
    try:
        httpd.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        JOBS.kill_active()
        httpd.server_close()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
