#!/usr/bin/env python3
"""Local, dependency-free WebUI for the comfy-dit-quantizer CLI.

Serves webui/index.html and a tiny JSON API. The WebUI never reimplements
quantization logic: it only assembles argv and invokes ``quantize.py`` as a
subprocess, so the CLI stays the single source of truth.

Endpoints:
  GET  /                     -> webui/index.html
  GET  /api/env              -> {repo_root, comfyui, models_dir, python, gpu, configs}
  GET  /api/files?kind=...   -> relative paths (models|clip|config)
  GET  /api/config?name=X    -> raw config text
  POST /api/config           -> {name, text}: write config (configs dir only)
  POST /api/preview          -> {config, src, dst, flags}: the argv a run would use
  POST /api/validate         -> {config, overrides}: CLI --validate-only JSON
  POST /api/run              -> {config, src, dst, flags}: SSE stream
  POST /api/cancel           -> terminate the running CLI process

Security: binds 127.0.0.1 by default, argv is always a list (never a shell
string), and every user-supplied path is resolved and contained under the
allowed roots.
"""
from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import parse_qs, urlparse

# ---------------------------------------------------------------------------
# Global state
# ---------------------------------------------------------------------------
RUN: dict = {"proc": None}          # single global CLI subprocess handle
RUN_LOCK = threading.Lock()
CFG = argparse.Namespace()          # parsed command-line config (see main())

# Folder names are ComfyUI's defaults; --model-dirs / --clip-dirs rename them for
# an install that files models elsewhere, the same override a config gets.
MODEL_DIRS = ("diffusion_models", "unet")
CLIP_DIRS = ("text_encoders", "clip")
CONFIG_EXTS = (".json", ".yaml", ".yml")
MAX_BODY = 8 * 1024 * 1024          # 8 MB request-body cap


def catalog_names() -> dict | None:
    """The CLI's own vocabulary, so this form cannot drift from it.

    ditquant.catalog imports nothing, but the server is started from wherever
    the user is, so the repo root goes on sys.path first. A failure here only
    costs the dropdowns their extra entries; /api/env still answers.
    """
    try:
        root = str(CFG.repo_root)
        if root not in sys.path:
            sys.path.insert(0, root)
        from ditquant.catalog import ALGORITHMS, SCALES

        return {"algorithms": list(ALGORITHMS), "scales": list(SCALES)}
    except Exception:
        return None


def detect_gpu() -> str | None:
    """Best-effort GPU name for the env banner; None if unavailable."""
    try:
        out = subprocess.run(
            ["nvidia-smi", "--query-gpu=name", "--format=csv,noheader"],
            capture_output=True, text=True, timeout=3,
        )
        if out.returncode == 0 and out.stdout.strip():
            names = [ln.strip() for ln in out.stdout.strip().splitlines() if ln.strip()]
            return ", ".join(names) if names else None
    except (OSError, subprocess.SubprocessError):
        pass
    return None


# ---------------------------------------------------------------------------
# Path containment helpers
# ---------------------------------------------------------------------------
def _slug(text: str) -> str:
    """Keep a model name usable inside a file name."""
    keep = "-_."
    return "".join(c if c.isalnum() or c in keep else "-" for c in text)


def resolve_under(root: Path, rel: str) -> Path | None:
    """Resolve *rel* against *root*, or treat it as absolute, and require the
    result to stay under *root*. Returns None on traversal/invalid input."""
    s = str(rel or "")
    if not s or "\x00" in s or len(s) > 4096:
        return None
    candidate = Path(s) if os.path.isabs(s) else (root / s)
    try:
        resolved = candidate.resolve()
    except OSError:
        return None
    try:
        resolved.relative_to(root.resolve())
    except ValueError:
        return None
    return resolved


#: dump-paths answers, keyed by the config that asked ("" = none).
_INDEX: dict[str, dict] = {}


def comfyui_index(config: str | None = None) -> dict | None:
    """Ask the CLI which models ComfyUI resolves, once per config.

    Only ComfyUI knows what extra_model_paths.yaml adds, and only the config
    knows what `calibration.folders` adds on top of it, so the question carries
    the config and the answer is cached under it. An empty dict caches a failed
    ask, so a broken checkout costs one subprocess, not one per request.
    """
    key = config or ""
    if key not in _INDEX:
        _INDEX[key] = {}
        if CFG.comfyui:
            argv = [sys.executable, str(CFG.repo_root / "quantize.py"),
                    "--dump-paths", "--comfyui", str(CFG.comfyui)]
            path = resolve_config(config) if config else None
            if path is not None:
                argv.append(str(path))
            try:
                done = subprocess.run(argv, capture_output=True, text=True, timeout=300)
                if done.returncode == 0:
                    _INDEX[key] = json.loads(done.stdout)
            except (OSError, ValueError, subprocess.SubprocessError):
                pass
    return _INDEX[key] or None


def model_roots(config: str | None = None) -> list[Path]:
    """Every directory a model may live in: --models-dir plus ComfyUI's own.

    With a config, only that config's answer counts: two configs can add folders
    that hold the same file name, and a run must get the one its own folders
    point at. Without one -- T2, the file browser -- every answer we have.
    """
    roots = [CFG.models_dir]
    indexes = (
        [comfyui_index(config) or {}] if config
        else list(_INDEX.values()) + [comfyui_index() or {}]
    )
    for index in indexes:
        for root in index.get("roots", []):
            p = Path(root)
            if p not in roots:
                roots.append(p)
    return roots


def resolve_model_path(value: str, config: str | None = None) -> Path | None:
    for root in model_roots(config):
        found = resolve_under(root, value)
        if found is not None:
            return found
    return None


def resolve_config(rel: str) -> Path | None:
    """Config files live under <repo_root>/configs. Bare names are joined to
    the configs dir; nested paths must still resolve inside it."""
    configs_dir = CFG.repo_root / "configs"
    p = resolve_under(configs_dir, rel)
    if p is None:
        return None
    return p if p.is_file() else None


def iter_matching(base: Path, patterns: tuple[str, ...]) -> list[str]:
    """Relative paths of files under *base* matching any glob pattern."""
    if not base.is_dir():
        return []
    found = set()
    for pat in patterns:
        for p in base.rglob(pat):
            if p.is_file():
                found.add(str(p.relative_to(base)))
    return sorted(found)


def build_flag_args(flags: dict) -> list[str]:
    """Map the UI flag dict onto CLI options (shared by validate and run)."""
    argv: list[str] = []
    f = flags or {}
    simple = (
        ("scale", "--scale"),
        ("algorithm", "--algorithm"),
        ("hessian_dir", "--hessian-dir"),
        ("metrics", "--metrics"),
    )
    for key, opt in simple:
        val = f.get(key)
        if val not in (None, "", False):
            argv += [opt, str(val)]
    fu = f.get("fail_under")
    if fu not in (None, "", False):
        fu = str(fu)
        if "=" not in fu:                      # UI may give a bare number
            fu = "sqnr=" + fu
        argv += ["--fail-under", fu]
    if f.get("requantize"):
        argv.append("--requantize")
    d = f.get("downcast")
    if d in ("bf16", "fp16"):
        argv += ["-d", d]
    if f.get("quiet"):
        argv.append("-q")
    if f.get("test"):
        argv.append("-t")
    if f.get("verbose"):
        argv.append("-v")
    return argv


# ---------------------------------------------------------------------------
# HTTP handler
# ---------------------------------------------------------------------------
class Handler(BaseHTTPRequestHandler):
    server_version = "comfy-dit-quantizer-webui/1.0"
    protocol_version = "HTTP/1.0"              # stream SSE until close

    # ---- low-level helpers -------------------------------------------------
    def log_message(self, format: str, *args) -> None:  # compact logs
        sys.stderr.write(f"[webui] {self.address_string()} {format % args}\n")

    def _json(self, obj, status: int = 200) -> None:
        body = json.dumps(obj).encode("utf-8")
        self.send_response(status)
        self.send_header("Content-Type", "application/json; charset=utf-8")
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Cache-Control", "no-store")
        self.end_headers()
        self.wfile.write(body)

    def _read_json_body(self):
        """Return (payload, error). error is a (obj, status) tuple or None."""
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

    # ---- GET ---------------------------------------------------------------
    def do_GET(self) -> None:
        url = urlparse(self.path)
        q = parse_qs(url.query)
        if url.path == "/":
            return self._serve_index()
        if url.path == "/api/env":
            return self._json({
                "repo_root": str(CFG.repo_root),
                "catalog": catalog_names(),
                "comfyui": str(CFG.comfyui) if CFG.comfyui else None,
                "models_dir": str(CFG.models_dir),
                "python": sys.executable,
                "gpu": CFG.gpu,
                "results_dir": str(CFG.results_dir),
                "samples": iter_matching(CFG.repo_root / "webui" / "samples", ("*.json",)),
                "configs": self._config_names(),
            })
        if url.path == "/api/files":
            return self._api_files(q.get("kind", [""])[0], q.get("config", [""])[0] or None)
        if url.path == "/api/config":
            return self._api_config_get(q.get("name", [""])[0])
        if url.path == "/api/t2/runs":
            return self._api_t2_runs()
        if url.path == "/api/t2/result":
            return self._api_t2_result(q.get("name", [""])[0])
        if url.path == "/api/t2/image":
            return self._api_t2_image(q.get("run", [""])[0], q.get("file", [""])[0])
        return self._json({"error": "not found"}, 404)

    def _serve_index(self) -> None:
        index = Path(__file__).resolve().parent / "index.html"
        if not index.is_file():
            return self._json({"error": "index.html missing"}, 500)
        body = index.read_bytes()
        self.send_response(200)
        self.send_header("Content-Type", "text/html; charset=utf-8")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    @staticmethod
    def _config_names() -> list[str]:
        return iter_matching(CFG.repo_root / "configs", tuple("*" + e for e in CONFIG_EXTS))

    def _api_files(self, kind: str, config: str | None = None) -> None:
        if kind in ("models", "clip"):
            return self._json(
                self._model_items("diffusion" if kind == "models" else "clip", config)
            )
        if kind == "config":
            return self._json(self._config_names())
        return self._json({"error": "kind must be models|clip|config"}, 400)

    def _model_items(self, kind: str, config: str | None = None) -> list[dict]:
        """Names to show, absolute paths to hand back to the CLI."""
        index = comfyui_index(config)
        listed = (index or {}).get("models", {}).get(kind) or []
        if listed:
            return listed
        dirs = MODEL_DIRS if kind == "diffusion" else CLIP_DIRS
        items = []
        for sub in dirs:
            for name in iter_matching(CFG.models_dir / sub, ("*.safetensors",)):
                items.append({
                    "name": name,
                    "path": str((CFG.models_dir / sub / name).resolve()),
                })
        return sorted(items, key=lambda i: i["name"])

    def _api_config_get(self, name: str) -> None:
        path = resolve_config(name)
        if path is None:
            return self._json({"error": "config not found or outside configs dir"}, 400)
        self.send_response(200)
        self.send_header("Content-Type", "text/plain; charset=utf-8")
        body = path.read_bytes()
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    # ---- T2 results --------------------------------------------------------
    def _api_t2_runs(self) -> None:
        base = CFG.results_dir
        runs = []
        if base.is_dir():
            # One flat file per run, named <stamp>-<orig>-<compared> by the CLI.
            for f in sorted(base.glob("*.json"), key=lambda q: q.name, reverse=True):
                try:
                    obj = json.loads(f.read_text(encoding="utf-8"))
                except (OSError, json.JSONDecodeError):
                    continue
                runs.append({
                    "name": f.stem,
                    "created": obj.get("created"),
                    "models": [m.get("name") for m in obj.get("models", [])],
                    "summary": obj.get("summary", []),
                    "has_images": bool(obj.get("images")),
                })
        return self._json(runs)

    def _api_t2_result(self, name: str) -> None:
        p = resolve_under(CFG.results_dir, f"{name}.json") if name else None
        if p is None or not p.is_file():
            return self._json({"error": "result not found"}, 404)
        try:
            return self._json(json.loads(p.read_text(encoding="utf-8")))
        except (OSError, json.JSONDecodeError) as exc:
            return self._json({"error": f"unreadable result: {exc}"}, 500)

    def _api_t2_image(self, run: str, file: str) -> None:
        p = resolve_under(CFG.results_dir, f"{run}.images/{file}") if run and file else None
        if p is None or p.suffix.lower() != ".png" or not p.is_file():
            return self._json({"error": "image not found"}, 404)
        body = p.read_bytes()
        self.send_response(200)
        self.send_header("Content-Type", "image/png")
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Cache-Control", "max-age=3600")
        self.end_headers()
        self.wfile.write(body)

    # ---- POST --------------------------------------------------------------
    def do_POST(self) -> None:
        url = urlparse(self.path)
        if url.path == "/api/config":
            return self._api_config_post()
        if url.path == "/api/preview":
            return self._api_preview()
        if url.path == "/api/validate":
            return self._api_validate()
        if url.path == "/api/run":
            return self._api_run()
        if url.path == "/api/t2":
            return self._api_t2()
        if url.path == "/api/cancel":
            return self._api_cancel()
        return self._json({"error": "not found"}, 404)

    def _api_config_post(self) -> None:
        payload, err = self._read_json_body()
        if err:
            return self._json(*err)
        name, text = str(payload.get("name") or ""), payload.get("text")
        if not isinstance(text, str):
            return self._json({"error": "text must be a string"}, 400)
        if Path(str(name)).suffix.lower() not in CONFIG_EXTS:
            return self._json({"error": "config name must end in .json/.yaml/.yml"}, 400)
        path = resolve_under(CFG.repo_root / "configs", name)  # no '..' escape allowed
        if path is None:
            return self._json({"error": "invalid config name"}, 400)
        if path.suffix.lower() not in CONFIG_EXTS:
            return self._json({"error": "config name must end in .json/.yaml/.yml"}, 400)
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(text, encoding="utf-8")
        # calibration.folders may have changed: every cached answer is suspect.
        _INDEX.clear()
        return self._json({"ok": True, "path": str(path.relative_to(CFG.repo_root))})

    def _api_validate(self) -> None:
        payload, err = self._read_json_body()
        if err:
            return self._json(*err)
        config = resolve_config(str(payload.get("config") or ""))
        if config is None:
            return self._json({"ok": False, "errors": ["config not found"], "exit_code": 2})
        argv = [sys.executable, str(CFG.repo_root / "quantize.py"), str(config),
                "--validate-only"] + build_flag_args(payload.get("overrides") or {})
        try:
            proc = subprocess.run(argv, cwd=CFG.repo_root, capture_output=True,
                                  text=True, timeout=300)
        except (OSError, subprocess.SubprocessError) as exc:
            return self._json({"ok": False, "errors": [f"failed to run CLI: {exc}"],
                               "exit_code": -1})
        return self._json(self._extract_validate_json(proc))

    @staticmethod
    def _extract_validate_json(proc: subprocess.CompletedProcess) -> dict:
        """CLI prints one JSON object on stdout for --validate-only; pass it
        through verbatim, else synthesize an error envelope."""
        for line in (proc.stdout or "").splitlines():
            line = line.strip()
            if line.startswith("{") and line.endswith("}"):
                try:
                    obj = json.loads(line)
                    obj.setdefault("ok", False)
                    obj["exit_code"] = proc.returncode
                    return obj
                except json.JSONDecodeError:
                    continue
        detail = (proc.stderr or proc.stdout or "").strip().splitlines()
        return {"ok": False,
                "errors": ["CLI did not emit validate JSON"] + detail[-8:],
                "exit_code": proc.returncode}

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

    # ---- run / SSE ---------------------------------------------------------
    def _build_run_argv(self, payload) -> tuple[list[str] | None, dict | None]:
        config_name = str(payload.get("config") or "")
        config = resolve_config(config_name)
        if config is None:
            return None, {"error": "config not found or outside configs dir"}
        srcs_raw = payload.get("src") or []
        if isinstance(srcs_raw, str):
            srcs_raw = [srcs_raw]
        srcs: list[str] = []
        for s in srcs_raw:
            p = resolve_model_path(str(s), config_name)
            if p is None or not p.is_file():
                return None, {"error": f"invalid src path: {s}"}
            srcs.append(str(p))
        if not srcs:
            return None, {"error": "src list is empty"}
        dst = resolve_under(CFG.models_dir, str(payload.get("dst") or ""))
        if dst is None:
            return None, {"error": "invalid dst path (must stay under models_dir)"}
        argv = [sys.executable, str(CFG.repo_root / "quantize.py")]
        if CFG.comfyui:
            argv += ["--comfyui", str(CFG.comfyui)]
        argv += [str(config), *srcs, str(dst)] + build_flag_args(payload.get("flags") or {})
        return argv, None

    def _preview_argv(self, payload: dict) -> list[str]:
        """The argv a run would use, with placeholders for what is still empty.

        Built from the same flag mapping as the real run, so the preview cannot
        drift from it; only the positionals are allowed to be missing, so typing
        a destination does not make the preview fail.
        """
        argv = [sys.executable, str(CFG.repo_root / "quantize.py")]
        if CFG.comfyui:
            argv += ["--comfyui", str(CFG.comfyui)]
        argv.append(str(payload.get("config") or "<config>"))
        srcs = payload.get("src") or []
        if isinstance(srcs, str):
            srcs = [srcs]
        argv += [str(s) for s in srcs] or ["<src>"]
        argv.append(str(payload.get("dst") or "<dst.safetensors>"))
        return argv + build_flag_args(payload.get("flags") or {})

    def _api_preview(self) -> None:
        payload, err = self._read_json_body()
        if err:
            return self._json(*err)
        return self._json({"argv": self._preview_argv(payload)})

    def _api_run(self) -> None:
        payload, err = self._read_json_body()
        if err:
            return self._json(*err)
        argv, verr = self._build_run_argv(payload)
        if argv is None:
            return self._json(verr or {"error": "invalid request"}, 400)
        return self._stream_cli(argv)

    # ---- T2 run ------------------------------------------------------------
    def _build_t2_argv(self, payload) -> tuple[list[str] | None, dict | None]:
        if not CFG.comfyui:
            return None, {"error": "start the server with --comfyui to run T2"}
        models = payload.get("models") or []
        if not isinstance(models, list) or len(models) < 2:
            return None, {"error": "models must name the reference and at least one candidate"}
        paths: list[str] = []
        for m in models:
            p = resolve_model_path(str(m))
            if p is None or not p.is_file():
                return None, {"error": f"invalid model path: {m}"}
            paths.append(str(p))
        spec = resolve_under(CFG.repo_root, str(payload.get("input") or ""))
        if spec is None or not spec.is_file():
            return None, {"error": "invalid sample spec path"}
        # One file per run, named so the folder itself says what it holds:
        # <stamp>-<orig>-<compared>.json, with images beside it in <stem>.images/.
        if payload.get("run"):
            run = str(payload["run"])
        else:
            stamp = time.strftime("%Y%m%d-%H%M%S")
            run = f"{stamp}-" + "-".join(_slug(Path(p).stem) for p in paths)
        dest = resolve_under(CFG.results_dir, f"{run}.json")
        if dest is None:
            return None, {"error": "invalid run name"}
        argv = [
            sys.executable, str(CFG.repo_root / "tools" / "compare_latents.py"),
            paths[0], *paths[1:],
            "--input", str(spec),
            "--comfyui", str(CFG.comfyui),
            "--json", str(dest),
        ]
        if payload.get("images", True):
            argv += ["--images", str(dest.parent / f"{dest.stem}.images")]
        return argv, None

    def _api_t2(self) -> None:
        payload, err = self._read_json_body()
        if err:
            return self._json(*err)
        argv, verr = self._build_t2_argv(payload)
        if argv is None:
            return self._json(verr or {"error": "invalid request"}, 400)
        return self._stream_cli(argv)

    def _stream_cli(self, argv: list[str]) -> None:
        with RUN_LOCK:
            if RUN["proc"] is not None and RUN["proc"].poll() is None:
                return self._json({"error": "a run is already in progress"}, 409)
            try:
                env = dict(os.environ, PYTHONUNBUFFERED="1")
                proc = subprocess.Popen(
                    argv, cwd=CFG.repo_root, env=env,
                    stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                    text=True, bufsize=1,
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
                self.wfile.write(f"event: {event}\ndata: {data}\n\n".encode())
                self.wfile.flush()
                return True
            except (BrokenPipeError, ConnectionResetError, OSError):
                return False

        alive = True
        try:
            alive = sse("cmd", json.dumps({"argv": argv}))
            for raw in proc.stdout or []:                  # line-buffered drain
                line = raw.rstrip("\r\n")
                if line.startswith("PROGRESS "):
                    try:
                        obj = json.loads(line[len("PROGRESS "):])
                        alive = sse("progress", json.dumps(obj)) or alive
                        continue
                    except json.JSONDecodeError:
                        pass                              # malformed -> log it
                alive = sse("log", json.dumps(line)) and alive
            exit_code = proc.wait()
        finally:
            with RUN_LOCK:
                RUN["proc"] = None
        if alive:
            sse("done", json.dumps({"exit_code": exit_code}))


# ---------------------------------------------------------------------------
# Entry point
# ---------------------------------------------------------------------------
def main() -> None:
    global CFG, MODEL_DIRS, CLIP_DIRS
    ap = argparse.ArgumentParser(description="Local WebUI for the comfy-dit-quantizer CLI")
    here = Path(__file__).resolve().parent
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
    ap.add_argument("--results-dir", type=Path, default=None,
                    help="where comparison runs are stored "
                         "(default <repo>/compare-latents-results)")
    ap.add_argument("--repo-root", type=Path, default=here.parent)
    args = ap.parse_args()

    args.repo_root = args.repo_root.resolve()
    args.models_dir = args.models_dir.resolve()
    args.results_dir = (
        args.results_dir or (args.repo_root / "compare-latents-results")
    ).resolve()
    args.results_dir.mkdir(parents=True, exist_ok=True)
    args.gpu = detect_gpu()
    CFG = args
    MODEL_DIRS = tuple(s.strip() for s in args.model_dirs.split(",") if s.strip())
    CLIP_DIRS = tuple(s.strip() for s in args.clip_dirs.split(",") if s.strip())

    if not (args.repo_root / "quantize.py").is_file():
        sys.stderr.write(f"[webui] warning: {args.repo_root / 'quantize.py'} not found\n")

    httpd = ThreadingHTTPServer((args.host, args.port), Handler)
    httpd.daemon_threads = True
    print(f"comfy-dit-quantizer WebUI on http://{args.host}:{args.port} "
          f"(repo={args.repo_root}, models={args.models_dir}, gpu={args.gpu})")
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
