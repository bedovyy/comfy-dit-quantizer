#!/usr/bin/env python3
"""Local, dependency-free HTTP/SSE server for the comfy-dit-quantizer WebUI.

Pure transport layer: serves static assets (`index.html`, `static/*`) and routes
HTTP/SSE endpoints to `webui/bridge.py`, which owns the single connection
boundary to `quantize.py` and `tools/compare_latents.py`.

Security: binds 127.0.0.1 by default, argv is always a list (never a shell
string), and every user-supplied path is resolved and contained under allowed
roots by `bridge.resolve_under`.
"""
from __future__ import annotations

import argparse
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
from pathlib import Path
import subprocess
import sys
import threading
from urllib.parse import parse_qs, urlparse

_WEBUI_DIR = Path(__file__).resolve().parent
if str(_WEBUI_DIR) not in sys.path:
    sys.path.insert(0, str(_WEBUI_DIR))

import bridge  # noqa: E402

# ---------------------------------------------------------------------------
# Global runtime state (single active subprocess + parsed CLI config)
# ---------------------------------------------------------------------------
RUN: dict = {"proc": None}
RUN_LOCK = threading.Lock()
CFG = argparse.Namespace()

MODEL_DIRS = bridge.MODEL_DIRS_DEFAULT
CLIP_DIRS = bridge.CLIP_DIRS_DEFAULT
CONFIG_EXTS = bridge.CONFIG_EXTS
MAX_BODY = 8 * 1024 * 1024  # 8 MB request-body cap

_MIME = {
    ".html": "text/html; charset=utf-8",
    ".css": "text/css; charset=utf-8",
    ".js": "application/javascript; charset=utf-8",
    ".svg": "image/svg+xml",
    ".json": "application/json; charset=utf-8",
    ".png": "image/png",
}

# Re-exported thin shims so existing callers/tests importing server.py stay valid.
build_flag_args = bridge.build_flag_args


def _bridge_cfg() -> bridge.BridgeConfig:
    b = getattr(CFG, "_bridge", None)
    if isinstance(b, bridge.BridgeConfig):
        return b
    repo_root = Path(getattr(CFG, "repo_root", _WEBUI_DIR.parent)).resolve()
    models_dir = Path(getattr(CFG, "models_dir", Path("/ai/data/sd/models"))).resolve()
    results_dir = Path(
        getattr(CFG, "results_dir", repo_root / "compare-latents-results")
    ).resolve()
    comfyui = getattr(CFG, "comfyui", None)
    b = bridge.BridgeConfig(
        repo_root=repo_root,
        models_dir=models_dir,
        results_dir=results_dir,
        comfyui=Path(comfyui).resolve() if comfyui else None,
        model_dirs=MODEL_DIRS,
        clip_dirs=CLIP_DIRS,
        gpu=getattr(CFG, "gpu", None),
    )
    CFG._bridge = b
    return b


def catalog_names() -> dict | None:
    return bridge.catalog_names(_bridge_cfg().repo_root)


# ---------------------------------------------------------------------------
# HTTP handler (thin transport -> bridge.py)
# ---------------------------------------------------------------------------
class Handler(BaseHTTPRequestHandler):
    server_version = "comfy-dit-quantizer-webui/2.0"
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

    # Compatibility method tested directly in tests/test_webui.py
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
            schema = bridge.get_schema(b.repo_root)
            return self._json({
                "repo_root": str(b.repo_root),
                "catalog": schema["catalog"],
                "schema": schema,
                "comfyui": str(b.comfyui) if b.comfyui else None,
                "models_dir": str(b.models_dir),
                "python": sys.executable,
                "gpu": b.gpu,
                "results_dir": str(b.results_dir),
                "samples": bridge.list_samples(b),
                "configs": bridge.list_configs(b),
            })
        if url.path == "/api/schema":
            return self._json(bridge.get_schema(b.repo_root))
        if url.path == "/api/files":
            kind = q.get("kind", [""])[0]
            cfg_name = q.get("config", [""])[0] or None
            if kind in ("models", "clip"):
                return self._json(
                    bridge.list_model_items(b, "diffusion" if kind == "models" else "clip", cfg_name)
                )
            if kind == "config":
                return self._json(bridge.list_configs(b))
            if kind == "samples":
                return self._json(bridge.list_samples(b))
            return self._json({"error": "kind must be models|clip|config|samples"}, 400)
        if url.path == "/api/config":
            path = bridge.resolve_config(b, q.get("name", [""])[0])
            if path is None:
                return self._json({"error": "config not found or outside configs dir"}, 400)
            return self._bytes(path.read_bytes(), "text/plain; charset=utf-8")
        if url.path == "/api/sample":
            path = bridge.resolve_sample_spec(b, q.get("name", [""])[0])
            if path is None:
                return self._json({"error": "sample spec not found"}, 404)
            return self._bytes(path.read_bytes(), "text/plain; charset=utf-8")
        if url.path == "/api/t2/runs":
            return self._json(bridge.list_t2_runs(b))
        if url.path == "/api/t2/result":
            data, err = bridge.load_t2_result(b, q.get("name", [""])[0])
            if err is not None:
                return self._json({"error": err}, 404 if "not found" in err else 500)
            return self._json(data)
        if url.path == "/api/t2/image":
            p = bridge.resolve_t2_image(b, q.get("run", [""])[0], q.get("file", [""])[0])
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
        if url.path == "/api/sample":
            return self._api_sample_post()
        if url.path == "/api/preview":
            return self._api_preview()
        if url.path == "/api/validate":
            return self._api_validate()
        if url.path == "/api/run":
            return self._api_run()
        if url.path == "/api/t2/preview":
            return self._api_t2_preview()
        if url.path == "/api/t2":
            return self._api_t2()
        if url.path == "/api/cancel":
            return self._api_cancel()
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
        bridge.clear_path_cache(b)
        return self._json({"ok": True, "path": str(path.relative_to(b.repo_root)), "name": str(path.relative_to(b.repo_root / "configs"))})

    def _api_config_inspect(self) -> None:
        payload, err = self._read_json_body()
        if err:
            return self._json(*err)
        b = _bridge_cfg()
        text = payload.get("text")
        name = str(payload.get("name") or "")
        suffix = Path(name).suffix or ".yaml"
        if not isinstance(text, str):
            path = bridge.resolve_config(b, name)
            if path is None:
                return self._json({"ok": False, "parse_error": "config not found"}, 404)
            text = path.read_text(encoding="utf-8")
            suffix = path.suffix
        return self._json(bridge.inspect_config_text(b.repo_root, text, suffix))

    def _api_sample_post(self) -> None:
        payload, err = self._read_json_body()
        if err:
            return self._json(*err)
        b = _bridge_cfg()
        name, text = str(payload.get("name") or "").strip(), payload.get("text")
        if not isinstance(text, str):
            return self._json({"error": "text must be a string"}, 400)
        if not name.lower().endswith(".json"):
            return self._json({"error": "sample spec name must end in .json"}, 400)
        try:
            obj = json.loads(text)
            if not isinstance(obj, dict) or not isinstance(obj.get("samples"), list):
                return self._json({"error": "sample spec must be a JSON object with a 'samples' list"}, 400)
        except json.JSONDecodeError as exc:
            return self._json({"error": f"invalid JSON: {exc}"}, 400)
        path = bridge.resolve_under(b.repo_root / "webui" / "samples", name)
        if path is None:
            return self._json({"error": "invalid sample spec name"}, 400)
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(text, encoding="utf-8")
        return self._json({"ok": True, "name": str(path.relative_to(b.repo_root / "webui" / "samples"))})

    def _api_preview(self) -> None:
        payload, err = self._read_json_body()
        if err:
            return self._json(*err)
        return self._json({"argv": bridge.preview_quantize_argv(_bridge_cfg(), payload)})

    def _api_validate(self) -> None:
        payload, err = self._read_json_body()
        if err:
            return self._json(*err)
        b = _bridge_cfg()
        argv, verr = bridge.build_validate_argv(b, payload)
        if argv is None:
            return self._json(verr or {"ok": False, "errors": ["invalid request"], "exit_code": 2})
        try:
            proc = subprocess.run(
                argv, cwd=b.repo_root, capture_output=True, text=True, timeout=300
            )
        except (OSError, subprocess.SubprocessError) as exc:
            return self._json({"ok": False, "errors": [f"failed to run CLI: {exc}"], "exit_code": -1})
        return self._json(bridge.extract_validate_json(proc))

    def _api_run(self) -> None:
        payload, err = self._read_json_body()
        if err:
            return self._json(*err)
        argv, verr = bridge.build_quantize_argv(_bridge_cfg(), payload)
        if argv is None:
            return self._json(verr or {"error": "invalid request"}, 400)
        return self._stream_cli(argv)

    def _api_t2_preview(self) -> None:
        payload, err = self._read_json_body()
        if err:
            return self._json(*err)
        return self._json({"argv": bridge.preview_t2_argv(_bridge_cfg(), payload)})

    def _api_t2(self) -> None:
        payload, err = self._read_json_body()
        if err:
            return self._json(*err)
        argv, run_name, verr = bridge.build_t2_argv(_bridge_cfg(), payload)
        if argv is None:
            return self._json(verr or {"error": "invalid request"}, 400)
        return self._stream_cli(argv, meta={"run": run_name})

    def _api_cancel(self) -> None:
        with RUN_LOCK:
            proc = RUN["proc"]
        if proc is None or proc.poll() is not None:
            return self._json({"ok": False, "error": "no process running"}, 404)
        proc.terminate()

        def _kill():
            try:
                if proc.poll() is None:
                    proc.kill()
            except Exception:
                pass

        threading.Timer(3.0, _kill).start()
        return self._json({"ok": True})

    def _stream_cli(self, argv: list[str], meta: dict | None = None) -> None:
        b = _bridge_cfg()
        with RUN_LOCK:
            if RUN["proc"] is not None and RUN["proc"].poll() is None:
                return self._json({"error": "a run is already in progress"}, 409)
            try:
                proc = subprocess.Popen(
                    argv,
                    cwd=b.repo_root,
                    env=bridge.subprocess_env(),
                    stdout=subprocess.PIPE,
                    stderr=subprocess.STDOUT,
                    text=True,
                    bufsize=1,
                )
            except OSError as exc:
                return self._json({"error": f"spawn failed: {exc}"}, 500)
            RUN["proc"] = proc

        self.send_response(200)
        self.send_header("Content-Type", "text/event-stream; charset=utf-8")
        self.send_header("Cache-Control", "no-cache")
        self.send_header("Connection", "close")
        self.send_header("X-Accel-Buffering", "no")
        self.end_headers()

        def sse(event: str, data: str) -> bool:
            try:
                self.wfile.write(f"event: {event}\ndata: {data}\n\n".encode("utf-8"))
                self.wfile.flush()
                return True
            except (BrokenPipeError, ConnectionResetError, OSError):
                return False

        alive = True
        try:
            alive = sse("cmd", json.dumps({"argv": argv}))
            if meta:
                alive = sse("meta", json.dumps(meta)) and alive
            for raw in proc.stdout or []:
                line = raw.rstrip("\r\n")
                if line.startswith("PROGRESS "):
                    try:
                        obj = json.loads(line[len("PROGRESS "):])
                        norm = bridge.normalize_progress(obj)
                        alive = sse("progress", json.dumps(norm)) or alive
                        continue
                    except json.JSONDecodeError:
                        pass
                alive = sse("log", json.dumps(line)) and alive
            exit_code = proc.wait()
        finally:
            with RUN_LOCK:
                RUN["proc"] = None
        if alive:
            sse("done", json.dumps({"exit_code": exit_code, **(meta or {})}))


# ---------------------------------------------------------------------------
# Entry point
# ---------------------------------------------------------------------------
def main() -> None:
    global CFG, MODEL_DIRS, CLIP_DIRS
    ap = argparse.ArgumentParser(description="Local WebUI for the comfy-dit-quantizer CLI")
    ap.add_argument("--host", default="127.0.0.1", help="bind address (default localhost)")
    ap.add_argument("--port", type=int, default=8765)
    ap.add_argument("--comfyui", type=Path, default=None, help="optional ComfyUI root")
    ap.add_argument("--models-dir", type=Path, default=Path("/ai/data/sd/models"))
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
        "--results-dir",
        type=Path,
        default=None,
        help="where comparison runs are stored (default <repo>/compare-latents-results)",
    )
    ap.add_argument("--repo-root", type=Path, default=_WEBUI_DIR.parent)
    args = ap.parse_args()

    args.repo_root = args.repo_root.resolve()
    args.models_dir = args.models_dir.resolve()
    args.results_dir = (
        args.results_dir or (args.repo_root / "compare-latents-results")
    ).resolve()
    args.results_dir.mkdir(parents=True, exist_ok=True)
    args.gpu = bridge.detect_gpu()
    MODEL_DIRS = tuple(s.strip() for s in args.model_dirs.split(",") if s.strip())
    CLIP_DIRS = tuple(s.strip() for s in args.clip_dirs.split(",") if s.strip())
    args._bridge = bridge.BridgeConfig(
        repo_root=args.repo_root,
        models_dir=args.models_dir,
        results_dir=args.results_dir,
        comfyui=args.comfyui.resolve() if args.comfyui else None,
        model_dirs=MODEL_DIRS,
        clip_dirs=CLIP_DIRS,
        gpu=args.gpu,
    )
    CFG = args

    if not (args.repo_root / "quantize.py").is_file():
        sys.stderr.write(f"[webui] warning: {args.repo_root / 'quantize.py'} not found\n")

    httpd = ThreadingHTTPServer((args.host, args.port), Handler)
    httpd.daemon_threads = True
    print(
        f"comfy-dit-quantizer WebUI on http://{args.host}:{args.port} "
        f"(repo={args.repo_root}, models={args.models_dir}, gpu={args.gpu})"
    )
    print("Ctrl-C to stop.")
    try:
        httpd.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        with RUN_LOCK:
            if RUN["proc"] is not None and RUN["proc"].poll() is None:
                RUN["proc"].kill()
        httpd.server_close()


if __name__ == "__main__":
    main()
