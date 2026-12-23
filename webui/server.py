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
from collections import deque
from dataclasses import dataclass, field
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
from pathlib import Path
import queue
import subprocess
import sys
import tempfile
import threading
import time
from typing import Any
from urllib.parse import parse_qs, urlparse

_WEBUI_DIR = Path(__file__).resolve().parent
if str(_WEBUI_DIR) not in sys.path:
    sys.path.insert(0, str(_WEBUI_DIR))

import bridge  # noqa: E402

# ---------------------------------------------------------------------------
# Reconnectable background JobManager (survives browser reload / disconnect)
# ---------------------------------------------------------------------------
class JobConflictError(RuntimeError):
    """Raised when a caller attempts to launch a job while one is already running."""


@dataclass
class JobRecord:
    id: int
    kind: str  # "quantize" | "compare"
    argv: list[str]
    meta: dict[str, Any]
    proc: subprocess.Popen[str]
    cleanup: tempfile.TemporaryDirectory | None = None
    status: str = "running"  # "running" | "done" | "cancelled" | "error"
    started_at: float = field(default_factory=time.time)
    finished_at: float | None = None
    exit_code: int | None = None
    cancel_requested: bool = False
    progress: dict[str, Any] | None = None
    events: deque[tuple[int, str, str]] = field(default_factory=lambda: deque(maxlen=5000))
    next_seq: int = 1
    subscribers: set[queue.Queue[tuple[int, str, str] | None]] = field(default_factory=set)

    def snapshot(self) -> dict[str, Any]:
        return {
            "active": self.status == "running",
            "id": self.id,
            "kind": self.kind,
            "status": self.status,
            "started_at": self.started_at,
            "finished_at": self.finished_at,
            "exit_code": self.exit_code,
            "argv": self.argv,
            "meta": self.meta,
            "progress": self.progress,
            "last_seq": self.next_seq - 1,
        }


class JobManager:
    """Runs at most one CLI subprocess in the background and fans out SSE events."""

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._next_id = 1
        self._current: JobRecord | None = None

    @property
    def current(self) -> JobRecord | None:
        with self._lock:
            return self._current

    def status_dict(self) -> dict[str, Any]:
        with self._lock:
            if self._current is None:
                return {"active": False, "status": "idle", "id": None, "kind": None}
            return self._current.snapshot()

    def start(
        self,
        kind: str,
        argv: list[str],
        cwd: Path,
        env: dict[str, str],
        *,
        meta: dict[str, Any] | None = None,
        cleanup: tempfile.TemporaryDirectory | None = None,
    ) -> JobRecord:
        with self._lock:
            if self._current is not None and self._current.status == "running":
                if cleanup is not None:
                    cleanup.cleanup()
                raise JobConflictError("a run is already in progress")
            try:
                proc = subprocess.Popen(
                    argv,
                    cwd=cwd,
                    env=env,
                    stdout=subprocess.PIPE,
                    stderr=subprocess.STDOUT,
                    text=True,
                    bufsize=1,
                )
            except OSError:
                if cleanup is not None:
                    cleanup.cleanup()
                raise
            job_id = self._next_id
            self._next_id += 1
            job = JobRecord(
                id=job_id,
                kind=kind,
                argv=list(argv),
                meta=dict(meta or {}),
                proc=proc,
                cleanup=cleanup,
            )
            self._emit_locked(job, "cmd", json.dumps({"argv": job.argv, "kind": job.kind, "id": job.id}))
            if job.meta:
                self._emit_locked(job, "meta", json.dumps(job.meta))
            self._current = job

        t = threading.Thread(target=self._pump, args=(job,), name=f"job-{job.id}", daemon=True)
        t.start()
        return job

    def _emit_locked(self, job: JobRecord, event: str, data: str) -> None:
        seq = job.next_seq
        job.next_seq += 1
        item = (seq, event, data)
        job.events.append(item)
        for q in list(job.subscribers):
            try:
                q.put_nowait(item)
            except queue.Full:
                try:
                    q.get_nowait()
                    q.put_nowait(item)
                except queue.Empty:
                    pass

    def _pump(self, job: JobRecord) -> None:
        exit_code = -1
        try:
            for raw in job.proc.stdout or []:
                line = raw.rstrip("\r\n")
                if line.startswith("PROGRESS "):
                    try:
                        obj = json.loads(line[len("PROGRESS "):])
                        norm = bridge.normalize_progress(obj)
                        with self._lock:
                            job.progress = norm
                            self._emit_locked(job, "progress", json.dumps(norm))
                        continue
                    except json.JSONDecodeError:
                        pass
                with self._lock:
                    self._emit_locked(job, "log", json.dumps(line))
            exit_code = job.proc.wait()
        except Exception as exc:
            with self._lock:
                self._emit_locked(job, "log", json.dumps(f"[webui] reader error: {exc}"))
            try:
                exit_code = job.proc.wait()
            except Exception:
                exit_code = -1
        finally:
            if job.cleanup is not None:
                try:
                    job.cleanup.cleanup()
                except OSError:
                    pass
                job.cleanup = None
            with self._lock:
                job.exit_code = exit_code
                job.finished_at = time.time()
                if job.cancel_requested:
                    job.status = "cancelled"
                elif exit_code == 0:
                    job.status = "done"
                else:
                    job.status = "error"
                done_payload = json.dumps({
                    "exit_code": exit_code,
                    "status": job.status,
                    "kind": job.kind,
                    "id": job.id,
                    **job.meta,
                })
                self._emit_locked(job, "done", done_payload)
                for q in list(job.subscribers):
                    try:
                        q.put_nowait(None)
                    except queue.Full:
                        pass
                job.subscribers.clear()

    def subscribe(
        self, job: JobRecord, after_seq: int = 0
    ) -> tuple[list[tuple[int, str, str]], queue.Queue[tuple[int, str, str] | None] | None]:
        """Atomically snapshot buffered events > *after_seq* and attach a live queue if running."""
        with self._lock:
            backlog = [ev for ev in job.events if ev[0] > after_seq]
            if job.status != "running":
                return backlog, None
            q: queue.Queue[tuple[int, str, str] | None] = queue.Queue(maxsize=4096)
            job.subscribers.add(q)
            return backlog, q

    def unsubscribe(self, job: JobRecord, q: queue.Queue[tuple[int, str, str] | None] | None) -> None:
        if q is None:
            return
        with self._lock:
            job.subscribers.discard(q)

    def cancel(self) -> tuple[bool, str | None]:
        with self._lock:
            job = self._current
            if job is None or job.status != "running" or job.proc.poll() is not None:
                return False, "no process running"
            job.cancel_requested = True
            proc = job.proc
        try:
            proc.terminate()
        except OSError:
            pass

        def _kill() -> None:
            try:
                if proc.poll() is None:
                    proc.kill()
            except Exception:
                pass

        threading.Timer(3.0, _kill).start()
        return True, None

    def kill_active(self) -> None:
        with self._lock:
            job = self._current
            proc = job.proc if (job is not None and job.status == "running") else None
        if proc is not None and proc.poll() is None:
            try:
                proc.kill()
            except Exception:
                pass


# ---------------------------------------------------------------------------
# Global runtime state (JobManager + parsed CLI config)
# ---------------------------------------------------------------------------
JOBS = JobManager()
CFG = argparse.Namespace()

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
        hessians_dir=hessians_dir,
        compare_cache_dir=compare_cache_dir,
        model_dirs=MODEL_DIRS,
        clip_dirs=CLIP_DIRS,
        gpu=getattr(CFG, "gpu", None),
    )
    CFG._bridge = b
    return b


def catalog_names() -> dict | None:
    return bridge.catalog_names(_bridge_cfg().repo_root)


# ---------------------------------------------------------------------------
# HTTP handler (thin transport -> bridge.py & JOBS)
# ---------------------------------------------------------------------------
class Handler(BaseHTTPRequestHandler):
    server_version = "comfy-dit-quantizer-webui/2.1"
    protocol_version = "HTTP/1.0"  # stream SSE until close

    def log_message(self, format: str, *args) -> None:
        sys.stderr.write(f"[webui] {self.address_string()} {format % args}\n")

    def _json(self, obj, status: int = 200) -> None:
        body = json.dumps(obj).encode("utf-8")
        self.send_response(status)
        self.send_header("Content-Type", "application/json; charset=utf-8")
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Cache-Control", "no-store")
        self.end_headers()
        self.wfile.write(body)

    def _bytes(self, body: bytes, content_type: str, cache: str = "no-store") -> None:
        self.send_response(200)
        self.send_header("Content-Type", content_type)
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Cache-Control", cache)
        self.end_headers()
        self.wfile.write(body)

    def _read_json_body(self):
        try:
            length = int(self.headers.get("Content-Length") or 0)
        except ValueError:
            return None, ({"error": "bad Content-Length"}, 400)
        if length <= 0:
            return None, ({"error": "empty body"}, 400)
        if length > MAX_BODY:
            return None, ({"error": "body too large"}, 413)
        try:
            return json.loads(self.rfile.read(length).decode("utf-8")), None
        except (json.JSONDecodeError, UnicodeDecodeError):
            return None, ({"error": "invalid JSON body"}, 400)

    def _preview_argv(self, payload: dict) -> list[str]:
        return bridge.preview_quantize_argv(_bridge_cfg(), payload)

    # ---- GET ---------------------------------------------------------------
    def do_GET(self) -> None:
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
                "results_dir": str(b.results_dir),
                "prompts": bridge.list_prompts(b),
                "samples": bridge.list_samples(b),
                "configs": bridge.list_configs(b),
            })
        if url.path == "/api/schema":
            return self._json(bridge.get_schema(b.repo_root, b.comfyui))
        if url.path == "/api/job/status":
            return self._json(JOBS.status_dict())
        if url.path == "/api/job/stream":
            job = JOBS.current
            if job is None:
                return self._json({"error": "no job recorded"}, 404)
            try:
                after = int(q.get("after", ["0"])[0] or "0")
            except ValueError:
                after = 0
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
            return self._bytes(p.read_bytes(), "image/png", cache="max-age=3600")
        return self._json({"error": "not found"}, 404)

    def _serve_file(self, path: Path) -> None:
        if not path.is_file():
            return self._json({"error": f"{path.name} missing"}, 500)
        ctype = _MIME.get(path.suffix.lower(), "application/octet-stream")
        self._bytes(path.read_bytes(), ctype, cache="no-store")

    # ---- POST --------------------------------------------------------------
    def do_POST(self) -> None:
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
        if url.path == "/api/hessians/check":
            return self._api_hessians_check()
        if url.path == "/api/hessians/delete":
            return self._api_hessians_delete()
        if url.path == "/api/model/layers":
            return self._api_model_layers()
        if url.path == "/api/compare-cache/delete":
            return self._api_compare_cache_delete()
        if url.path == "/api/compare/delete-preview":
            return self._api_compare_delete_preview()
        if url.path == "/api/compare/delete":
            return self._api_compare_delete()
        if url.path == "/api/model-hints":
            return self._api_model_hints()
        if url.path == "/api/preview":
            return self._api_preview()
        if url.path == "/api/validate":
            return self._api_validate()
        if url.path == "/api/run":
            return self._api_run()
        if url.path == "/api/compare/preview":
            return self._api_compare_preview()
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
        if not isinstance(text, str):
            return self._json({"error": "text must be a string"}, 400)
        if Path(name).suffix.lower() not in CONFIG_EXTS:
            return self._json({"error": "config name must end in .json/.yaml/.yml"}, 400)
        path = bridge.resolve_under(b.repo_root / "configs", name)
        if path is None or path.suffix.lower() not in CONFIG_EXTS:
            return self._json({"error": "invalid config name"}, 400)
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(text, encoding="utf-8")
        # Only flush model path cache if custom `calibration.folders` is present.
        raw_cfg, _ = bridge._parse_yaml_or_json(text, path.suffix)
        cal_cfg = raw_cfg.get("calibration") if isinstance(raw_cfg, dict) else None
        folders_changed = bool(isinstance(cal_cfg, dict) and cal_cfg.get("folders"))
        if folders_changed:
            bridge.clear_path_cache(b)
        return self._json({
            "ok": True,
            "path": str(path.relative_to(b.repo_root)),
            "name": str(path.relative_to(b.repo_root / "configs")),
            "folders_changed": folders_changed,
        })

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
        return self._json(bridge.inspect_config_text(b.repo_root, text, suffix, config_path=cfg_path))

    def _api_config_dump(self) -> None:
        payload, err = self._read_json_body()
        if err:
            return self._json(*err)
        raw = payload.get("raw")
        if not isinstance(raw, dict):
            return self._json({"error": "raw must be a JSON object"}, 400)
        fmt = str(payload.get("format") or "yaml")
        return self._json({"text": bridge.dump_config_text(raw, fmt), "format": fmt})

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
        name, text = str(payload.get("name") or "").strip(), payload.get("text")
        if not isinstance(text, str):
            return self._json({"error": "text must be a string"}, 400)
        if name.startswith("prompts/"):
            name = name[len("prompts/"):]
        if not name.lower().endswith(".txt"):
            return self._json({"error": "prompt preset name must end in .txt"}, 400)
        path = bridge.resolve_under(b.repo_root / "prompts", name)
        if path is None:
            return self._json({"error": "invalid prompt preset name"}, 400)
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(text, encoding="utf-8")
        rel = str(path.relative_to(b.repo_root / "prompts"))
        cnt = bridge.count_prompts(b.repo_root, str(path)) or 0
        return self._json({"ok": True, "name": rel, "path": f"prompts/{rel}", "count": cnt})

    def _api_sample_post(self) -> None:
        payload, err = self._read_json_body()
        if err:
            return self._json(*err)
        b = _bridge_cfg()
        name, text = str(payload.get("name") or "").strip(), payload.get("text")
        if not isinstance(text, str):
            return self._json({"error": "text must be a string"}, 400)
        if name.startswith("samples/"):
            name = name[len("samples/"):]
        if not name.lower().endswith(".json"):
            return self._json({"error": "sample spec name must end in .json"}, 400)
        try:
            obj = json.loads(text)
            if not isinstance(obj, dict) or not isinstance(obj.get("samples"), list):
                return self._json({"error": "sample spec must be a JSON object with a 'samples' list"}, 400)
        except json.JSONDecodeError as exc:
            return self._json({"error": f"invalid JSON: {exc}"}, 400)
        path = bridge.resolve_under(b.repo_root / "samples", name)
        if path is None:
            return self._json({"error": "invalid sample spec name"}, 400)
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(text, encoding="utf-8")
        return self._json({"ok": True, "name": str(path.relative_to(b.repo_root / "samples"))})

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
        res = bridge.delete_compare_cache(
            _bridge_cfg(),
            shas=[str(s) for s in (shas or [])] if shas else None,
            prune_unused=prune_unused,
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

    def _api_preview(self) -> None:
        payload, err = self._read_json_body()
        if err:
            return self._json(*err)
        return self._json({"argv": bridge.preview_quantize_argv(_bridge_cfg(), payload)})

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
        if cfg_text is None and prompt_text is None and samp_text is None:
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
            samp_p = root / "unsaved_samples.json"
            samp_p.write_text(samp_text, encoding="utf-8")
        return td, cfg_p, prompt_p, samp_p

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
                    argv, cwd=b.repo_root, capture_output=True, text=True, timeout=300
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
        return self._start_and_stream("quantize", argv, meta=meta, cleanup=td)

    def _api_compare_preview(self) -> None:
        payload, err = self._read_json_body()
        if err:
            return self._json(*err)
        return self._json({"argv": bridge.preview_compare_argv(_bridge_cfg(), payload)})

    def _api_compare(self) -> None:
        payload, err = self._read_json_body()
        if err:
            return self._json(*err)
        b = _bridge_cfg()
        td, _, _, samp_p = self._prepare_temp_overrides(payload)
        argv, run_name, verr = bridge.build_compare_argv(b, payload, spec_override_path=samp_p)
        if argv is None:
            if td is not None:
                td.cleanup()
            return self._json(verr or {"error": "invalid request"}, 400)
        return self._start_and_stream("compare", argv, meta={"run": run_name}, cleanup=td)

    def _api_cancel(self) -> None:
        ok, err = JOBS.cancel()
        if not ok:
            return self._json({"ok": False, "error": err or "no process running"}, 404)
        return self._json({"ok": True})

    def _start_and_stream(
        self,
        kind: str,
        argv: list[str],
        *,
        meta: dict[str, Any] | None = None,
        cleanup: tempfile.TemporaryDirectory | None = None,
    ) -> None:
        b = _bridge_cfg()
        try:
            job = JOBS.start(
                kind,
                argv,
                b.repo_root,
                bridge.subprocess_env(),
                meta=meta,
                cleanup=cleanup,
            )
        except JobConflictError as exc:
            return self._json({"error": str(exc)}, 409)
        except OSError as exc:
            return self._json({"error": f"spawn failed: {exc}"}, 500)
        return self._stream_job(job, after_seq=0)

    def _stream_job(self, job: JobRecord, *, after_seq: int = 0) -> None:
        backlog, q = JOBS.subscribe(job, after_seq=after_seq)
        self.send_response(200)
        self.send_header("Content-Type", "text/event-stream; charset=utf-8")
        self.send_header("Cache-Control", "no-cache")
        self.send_header("Connection", "close")
        self.send_header("X-Accel-Buffering", "no")
        self.end_headers()

        def write_sse(seq: int, event: str, data: str) -> bool:
            try:
                self.wfile.write(f"id: {seq}\nevent: {event}\ndata: {data}\n\n".encode("utf-8"))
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


# ---------------------------------------------------------------------------
# Entry point
# ---------------------------------------------------------------------------
def main() -> None:
    global CFG, MODEL_DIRS, CLIP_DIRS
    ap = argparse.ArgumentParser(description="Local WebUI for the comfy-dit-quantizer CLI")
    ap.add_argument("--host", default="127.0.0.1", help="bind address (default localhost)")
    ap.add_argument("--port", type=int, default=8765)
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
        "--work-dir",
        type=Path,
        default=None,
        help="base directory for runtime outputs (results/, hessians/, compare_cache/; default <repo>/output)",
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
        help="where shared comparison latents & PNGs are cached/reused (default <work-dir>/compare_cache)",
    )
    ap.add_argument("--repo-root", type=Path, default=_WEBUI_DIR.parent)
    args = ap.parse_args()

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
    args.work_dir = (args.work_dir or (args.repo_root / "output")).expanduser().resolve()
    args.results_dir = (
        args.results_dir.expanduser() if args.results_dir else (args.work_dir / "results")
    ).resolve()
    args.hessians_dir = (
        args.hessians_dir.expanduser() if args.hessians_dir else (args.work_dir / "hessians")
    ).resolve()
    args.compare_cache_dir = (
        args.compare_cache_dir.expanduser() if args.compare_cache_dir else (args.work_dir / "compare_cache")
    ).resolve()
    args.results_dir.mkdir(parents=True, exist_ok=True)
    args.hessians_dir.mkdir(parents=True, exist_ok=True)
    args.compare_cache_dir.mkdir(parents=True, exist_ok=True)
    args.gpu = bridge.detect_gpu()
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
        hessians_dir=args.hessians_dir,
        compare_cache_dir=args.compare_cache_dir,
        model_dirs=MODEL_DIRS,
        clip_dirs=CLIP_DIRS,
        gpu=args.gpu,
    )
    CFG = args

    if not (args.repo_root / "main.py").is_file():
        sys.stderr.write(f"[webui] warning: {args.repo_root / 'main.py'} not found\n")

    httpd = ThreadingHTTPServer((args.host, args.port), Handler)
    httpd.daemon_threads = True
    comfy_desc = f"{args.comfyui} ({comfy_src})" if args.comfyui else "none (RTN-only mode)"
    print(
        f"comfy-dit-quantizer WebUI on http://{args.host}:{args.port} "
        f"(repo={args.repo_root}, comfyui={comfy_desc}, "
        f"save={args.save_dir}, hessians={args.hessians_dir}, "
        f"compare_cache={args.compare_cache_dir}, gpu={args.gpu})"
    )
    print("Ctrl-C to stop.")
    try:
        httpd.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        JOBS.kill_active()
        httpd.server_close()


if __name__ == "__main__":
    main()
