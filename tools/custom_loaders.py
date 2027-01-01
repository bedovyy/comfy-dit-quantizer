"""Decoupled, opt-in custom model loader plugins for evaluation tools.

Supports loading third-party ComfyUI quantization checkpoints (FITQ, GGUF,
ComfyUI-INT8-Fast, custom Python plugins, ...) in `compare`, `check-load`, and
`time-inference` without touching `ditquant/` core and without importing any
`custom_nodes` unless explicitly requested via `--loader` or `DITQUANT_LOADERS`.

Spec syntax (repeatable `--loader SPEC`; `;` or newline separated in env/UI):

    [PATTERN=]SPEC

Scoping (`PATTERN=`):
  - Omitted (unscoped): applies to candidate checkpoints (never to the reference
    model in `compare`, unless explicitly matched).
  - `ref=SPEC`: matches only the reference checkpoint.
  - `PATTERN=SPEC`: glob (`*.gguf`, `*fitq*`) or case-insensitive substring
    against the checkpoint filename or path; first match wins.

Three `SPEC` forms:
  1. Type A (import-only custom node):
       `ComfyUI-FITQ`
     Imports `<COMFYUI_PATH>/custom_nodes/<node_dir>` once per process (with a
     minimal no-op `PromptServer` stub and stdout redirected to stderr) and
     delegates to standard `env.load_diffusion_model(resolved)`.
  2. Type B (generic ComfyUI loader node):
       `ComfyUI-GGUF:UnetLoaderGGUF`
       `ComfyUI-GGUF:UnetLoaderGGUFAdvanced:dequant_dtype=float16,patch_on_device=true`
     Imports `<node_dir>`, finds `<NodeClass>` in `NODE_CLASS_MAPPINGS` (with V3
     `comfy_entrypoint` and global `nodes.NODE_CLASS_MAPPINGS` fallbacks),
     fills defaults from `INPUT_TYPES()` + `:key=val` overrides, bridges
     `folder_paths` for external paths, invokes the node, and unwraps the
     returned `ModelPatcher`.
  3. Type C (user Python plugin):
       `my_loader.py`  (resolved as given or under `<user_dir>/loaders/`)
       `/path/to/my_loader.py:key=val`
     Loads the script and calls `mod.load(env, path[, **kwargs])`.
"""
from __future__ import annotations

import argparse
import asyncio
import contextlib
import fnmatch
import importlib.util
import inspect
import json
import os
import re
import struct
import sys
import types
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

ENV_VAR = "DITQUANT_LOADERS"

_WINDOWS_DRIVE_RE = re.compile(r"^[A-Za-z]:[\\/]")
_PY_SPEC_RE = re.compile(r"^(?P<script>.+?\.py)(?::(?P<kv>.*))?$", re.IGNORECASE)
_KW_TOKEN_RE = re.compile(r"^[A-Za-z_][A-Za-z0-9_]*=[^:=]+$")
_INT_RE = re.compile(r"^[+-]?\d+$")
_FLOAT_RE = re.compile(r"^[+-]?(?:\d+\.\d*|\.\d+|\d+[eE][+-]?\d+|\d+\.\d*[eE][+-]?\d+)$")

_MODEL_PARAM_NAMES = (
    "unet_name",
    "model_name",
    "ckpt_name",
    "diffusion_model",
    "transformer",
    "model_path",
    "gguf_name",
    "filename",
    "file_path",
    "path",
    "file",
)

_DIFFUSION_FOLDER_KEYS = ("diffusion_models", "unet", "unet_gguf", "checkpoints")

# Process-wide caches so each custom node / plugin is imported once.
_IMPORTED_NODES: dict[str, types.ModuleType] = {}
_IMPORTED_PLUGINS: dict[tuple[str, int], types.ModuleType] = {}


# ---------------------------------------------------------------------------
# Zero-torch header auto-detection (`--loader auto` & WebUI Auto mode)
# ---------------------------------------------------------------------------
@dataclass(frozen=True)
class DetectedLoader:
    """Result of pure-stdlib checkpoint header inspection (no torch, no imports)."""

    format_label: str  # e.g. "gguf" | "fitq" | <user plugin format>
    spec: str | None  # resolved `--loader` spec, or None when manual spec is needed
    node_dir: str
    reason: str
    installed: bool | None = None
    error: str | None = None

    def scoped_spec_for(self, path: str | Path) -> str | None:
        if not self.spec:
            return None
        if self.format_label == "gguf":
            return f"*.gguf={self.spec}"
        return f"{Path(path).name}={self.spec}"


def _custom_node_installed(comfyui_path: str | Path | None, node_dir: str) -> bool | None:
    if not comfyui_path:
        return None
    cn_root = Path(comfyui_path).expanduser().resolve() / "custom_nodes"
    if not cn_root.is_dir():
        return False
    cand = cn_root / node_dir
    if cand.is_dir() and (cand / "__init__.py").is_file():
        return True
    cand_py = cn_root / f"{node_dir}.py"
    return cand_py.is_file()


def _read_safetensors_header_and_offset(path: Path) -> tuple[dict[str, Any], int] | None:
    from ditquant.safetensors_meta import read_safetensors_header

    try:
        return read_safetensors_header(path)
    except (OSError, struct.error, ValueError):
        return None


def _is_fitq_safetensors(path: Path, header: dict[str, Any], data_start: int) -> bool:
    meta = header.get("__metadata__")
    if isinstance(meta, dict):
        raw_qm = meta.get("_quantization_metadata")
        if isinstance(raw_qm, str) and '"fitq"' in raw_qm:
            try:
                qm = json.loads(raw_qm)
                layers = qm.get("layers") if isinstance(qm, dict) else None
                if isinstance(layers, dict) and any(
                    isinstance(v, dict) and v.get("format") == "fitq" for v in layers.values()
                ):
                    return True
            except ValueError:
                pass

    cq_keys = [k for k in header if k.endswith(".comfy_quant") and isinstance(header.get(k), dict)]
    if not cq_keys:
        return False

    # Prioritize layers carrying FITQ-characteristic sidecars, plus a small sample
    # across start/middle/end so mixed checkpoints are detected in <1 ms.
    probe: list[str] = []
    seen: set[str] = set()
    for suf in (".weight_codebook", ".weight_s_rel", ".weight_s_channel"):
        for k in header:
            if k.endswith(suf):
                cq = k[: -len(suf)] + ".comfy_quant"
                if cq in header and cq not in seen:
                    probe.append(cq)
                    seen.add(cq)
                    break
    n = len(cq_keys)
    sample_idx = sorted({0, 1, 2, n // 2, max(0, n // 2 - 1), n - 1})
    for idx in sample_idx:
        if 0 <= idx < n and cq_keys[idx] not in seen:
            probe.append(cq_keys[idx])
            seen.add(cq_keys[idx])

    try:
        with path.open("rb") as f:
            for key in probe:
                offs = header[key].get("data_offsets")
                if not isinstance(offs, (list, tuple)) or len(offs) != 2:
                    continue
                begin, end = int(offs[0]), int(offs[1])
                size = end - begin
                if size <= 0 or size > 65536:
                    continue
                f.seek(data_start + begin)
                raw = f.read(size)
                try:
                    conf = json.loads(raw.decode("utf-8"))
                except (UnicodeDecodeError, ValueError):
                    continue
                if isinstance(conf, dict) and conf.get("format") == "fitq":
                    return True
    except OSError:
        return False
    return False


def _user_loaders_dir(user_dir: str | Path | None = None) -> Path:
    if user_dir is not None:
        return Path(user_dir).expanduser().resolve() / "loaders"
    from ditquant.sample_input import user_dir as default_user_dir

    return default_user_dir() / "loaders"


def user_loaders_signature(user_dir: str | Path | None = None) -> tuple[tuple[str, int], ...]:
    """Return sorted `(filename, mtime_ns)` for `<user_dir>/loaders/*.py` (cache invalidation)."""
    loaders_dir = _user_loaders_dir(user_dir)
    if not loaders_dir.is_dir():
        return ()
    sig: list[tuple[str, int]] = []
    for script in sorted(loaders_dir.glob("*.py")):
        if script.name.startswith("_") or not script.is_file():
            continue
        try:
            sig.append((script.name, int(script.stat().st_mtime_ns)))
        except OSError:
            continue
    return tuple(sig)


def inspect_header_via_user_plugins(
    path: Path,
    header: dict[str, Any],
    meta: dict[str, Any],
    *,
    comfyui_path: str | Path | None = None,
    user_dir: str | Path | None = None,
) -> dict[str, Any] | None:
    """Ask optional `<user_dir>/loaders/*.py` plugins defining `inspect_header(...)`.

    Pure-header, zero-torch inspection hook so local loader plugins can classify
    external checkpoints cleanly in Phase 1 (`inspect-models`) without putting
    third-party format details in core code.
    """
    loaders_dir = _user_loaders_dir(user_dir)
    if not loaders_dir.is_dir():
        return None
    for script in sorted(loaders_dir.glob("*.py")):
        if script.name.startswith("_") or not script.is_file():
            continue
        try:
            mod = _load_plugin_module(script)
        except Exception:
            continue
        hook = getattr(mod, "inspect_header", None)
        if not callable(hook):
            continue
        try:
            sig = inspect.signature(hook)
            accepts_comfy = (
                "comfyui_path" in sig.parameters
                or any(p.kind == inspect.Parameter.VAR_KEYWORD for p in sig.parameters.values())
            )
            res = (
                hook(path, header, meta, comfyui_path=comfyui_path)
                if accepts_comfy
                else hook(path, header, meta)
            )
        except Exception:
            continue
        if isinstance(res, dict):
            out = dict(res)
            out.setdefault("plugin_name", script.stem)
            return out
    return None


def weight_compare_skip_reason(
    spec: LoaderSpec | None,
    path: str | Path,
    *,
    comfyui_path: str | Path | None = None,
) -> str | None:
    """Return a human-readable skip reason if a plugin declares weight comparison unsupported."""
    if spec is None or spec.kind != "plugin":
        return None
    try:
        script = _resolve_plugin_path(spec.target)
        mod = _load_plugin_module(script)
    except Exception:
        return None

    checker = getattr(mod, "check_weight_compare", None)
    if callable(checker):
        try:
            sig = inspect.signature(checker)
            accepts_comfy = (
                "comfyui_path" in sig.parameters
                or any(p.kind == inspect.Parameter.VAR_KEYWORD for p in sig.parameters.values())
            )
            res = (
                checker(Path(path), comfyui_path=comfyui_path)
                if accepts_comfy
                else checker(Path(path))
            )
            if isinstance(res, str) and res.strip():
                return res.strip()
        except Exception:
            pass

    if getattr(mod, "SUPPORTS_WEIGHT_COMPARE", True) is False:
        reason = getattr(mod, "WEIGHT_COMPARE_REASON", None)
        if isinstance(reason, str) and reason.strip():
            return reason.strip()
        return (
            f"loader plugin {script.name} does not expose per-layer dequantizable weights; "
            "use Compare for inference evaluation"
        )
    return None


def _detect_via_user_plugins(
    path: Path,
    *,
    comfyui_path: str | Path | None = None,
    user_dir: str | Path | None = None,
) -> DetectedLoader | None:
    """Ask optional `<user_dir>/loaders/*.py` plugins defining `detect(...)`."""
    loaders_dir = _user_loaders_dir(user_dir)
    if not loaders_dir.is_dir():
        return None
    for script in sorted(loaders_dir.glob("*.py")):
        if script.name.startswith("_") or not script.is_file():
            continue
        try:
            mod = _load_plugin_module(script)
        except Exception as exc:
            return DetectedLoader(
                format_label=script.stem,
                spec=None,
                node_dir=script.name,
                reason=f"user plugin {script.name} import error",
                installed=True,
                error=str(exc),
            )
        detect_fn = getattr(mod, "detect", None)
        if not callable(detect_fn):
            continue
        try:
            sig = inspect.signature(detect_fn)
            accepts_comfy = (
                "comfyui_path" in sig.parameters
                or any(p.kind == inspect.Parameter.VAR_KEYWORD for p in sig.parameters.values())
            )
            res = (
                detect_fn(path, comfyui_path=comfyui_path)
                if accepts_comfy
                else detect_fn(path)
            )
        except Exception as exc:
            return DetectedLoader(
                format_label=script.stem,
                spec=None,
                node_dir=script.name,
                reason=f"user plugin {script.name} detect error",
                installed=True,
                error=f"user loader plugin {script.name} detect() failed: {type(exc).__name__}: {exc}",
            )
        if not res:
            continue
        if isinstance(res, DetectedLoader):
            return res
        if isinstance(res, str):
            return DetectedLoader(
                format_label=script.stem,
                spec=res,
                node_dir=script.name,
                reason=f"user loader plugin ({script.name})",
                installed=True,
                error=None,
            )
        if isinstance(res, dict):
            err = str(res["error"]) if res.get("error") else None
            spec_raw = res.get("spec") if "spec" in res else (None if err else script.name)
            node_dir = str(res.get("node_dir") or script.name)
            inst = res.get("installed")
            if inst is None and comfyui_path and node_dir != script.name:
                inst = _custom_node_installed(comfyui_path, node_dir)
            elif inst is None:
                inst = True
            return DetectedLoader(
                format_label=str(res.get("format") or res.get("format_label") or script.stem),
                spec=str(spec_raw) if spec_raw else None,
                node_dir=node_dir,
                reason=str(res.get("reason") or f"user loader plugin ({script.name})"),
                installed=inst,
                error=err,
            )
    return None


def detect_loader(
    path: str | Path,
    *,
    comfyui_path: str | Path | None = None,
    user_dir: str | Path | None = None,
) -> DetectedLoader | None:
    """Inspect *path*'s header (zero torch, zero custom-node imports) and detect a loader.

    Checks built-in open formats (GGUF, FITQ) followed by optional user plugins
    under `<user_dir>/loaders/*.py` that define a `detect(path[, comfyui_path=...])`
    function. Returns `None` for standard native ComfyUI / `ditquant` checkpoints
    so no custom node is ever imported for native models.
    """
    p = Path(path).expanduser()
    if not p.is_file():
        return None

    # 1. GGUF container (magic bytes or .gguf suffix)
    is_gguf = p.suffix.lower() == ".gguf"
    if not is_gguf:
        try:
            with p.open("rb") as f:
                is_gguf = f.read(4) == b"GGUF"
        except OSError:
            return None
    if is_gguf:
        inst = _custom_node_installed(comfyui_path, "ComfyUI-GGUF")
        err = (
            f"GGUF checkpoint ({p.name}) requires custom node 'ComfyUI-GGUF' under "
            f"{Path(comfyui_path) / 'custom_nodes'}"
            if inst is False
            else None
        )
        return DetectedLoader(
            format_label="gguf",
            spec="ComfyUI-GGUF:UnetLoaderGGUF",
            node_dir="ComfyUI-GGUF",
            reason="GGUF header",
            installed=inst,
            error=err,
        )

    # 2. Safetensors open format inspection (FITQ)
    parsed = _read_safetensors_header_and_offset(p)
    if parsed is not None:
        header, data_start = parsed
        if _is_fitq_safetensors(p, header, data_start):
            inst = _custom_node_installed(comfyui_path, "ComfyUI-FITQ")
            err = (
                f"FITQ checkpoint ({p.name}) requires custom node 'ComfyUI-FITQ' under "
                f"{Path(comfyui_path) / 'custom_nodes'}"
                if inst is False
                else None
            )
            return DetectedLoader(
                format_label="fitq",
                spec="ComfyUI-FITQ",
                node_dir="ComfyUI-FITQ",
                reason="comfy_quant format='fitq'",
                installed=inst,
                error=err,
            )

    # 3. Optional user plugins under `<user_dir>/loaders/*.py`
    plugin_det = _detect_via_user_plugins(p, comfyui_path=comfyui_path, user_dir=user_dir)
    if plugin_det is not None:
        return plugin_det

    # 4. Native BF16/FP16/FP32 or native ComfyUI / ditquant quantized checkpoint
    return None


# ---------------------------------------------------------------------------
# Spec parsing & scoping
# ---------------------------------------------------------------------------
def _coerce_value(raw: str) -> Any:
    s = raw.strip()
    if len(s) >= 2 and s[0] == s[-1] and s[0] in ("'", '"'):
        return s[1:-1]
    low = s.lower()
    if low == "true":
        return True
    if low == "false":
        return False
    if low in ("none", "null"):
        return None
    if _INT_RE.match(s):
        return int(s)
    if _FLOAT_RE.match(s):
        return float(s)
    return s


def _parse_kwargs(raw: str | None) -> dict[str, Any]:
    if not raw or not raw.strip():
        return {}
    out: dict[str, Any] = {}
    for item in raw.split(","):
        tok = item.strip()
        if not tok:
            continue
        if "=" not in tok:
            raise ValueError(f"invalid loader override {tok!r}: expected key=value")
        k, v = tok.split("=", 1)
        key = k.strip()
        if not key or not re.match(r"^[A-Za-z_][A-Za-z0-9_]*$", key):
            raise ValueError(f"invalid loader override key {key!r}")
        out[key] = _coerce_value(v)
    return out


def _in_kwarg_tail(spec_prefix: str) -> bool:
    """Return True if *spec_prefix* has already entered a `:key=val` override section."""
    s = spec_prefix.strip()
    # Strip optional PATTERN= prefix (only when `=` precedes any `:`).
    if not _WINDOWS_DRIVE_RE.match(s):
        eq = s.find("=")
        colon = s.find(":")
        if eq != -1 and (colon == -1 or eq < colon):
            s = s[eq + 1 :].strip()
    m = _PY_SPEC_RE.match(s)
    if m:
        return m.group("kv") is not None
    # Type B enters kwargs after the 2nd colon (`node:Class:k=v`).
    return s.count(":") >= 2


def split_loader_specs(raw: str | None) -> list[str]:
    """Split a `;`, newline, or `,`-separated string of loader specs.

    Commas inside `:key=val,key2=val2` override lists are preserved.
    """
    if not raw:
        return []
    specs: list[str] = []
    for chunk in re.split(r"[;\r\n]+", str(raw)):
        chunk = chunk.strip()
        if not chunk:
            continue
        if "," not in chunk:
            specs.append(chunk)
            continue
        parts = [p.strip() for p in chunk.split(",")]
        cur = parts[0]
        for nxt in parts[1:]:
            if not nxt:
                continue
            # Treat `nxt` as a continuation of `:k=v,k2=v2` only when `cur` is
            # already in a kwarg tail and `nxt` is a plain `ident=val` override
            # (not `ref=...` or a `.py` spec).
            lhs = nxt.split("=", 1)[0].strip().lower() if "=" in nxt else ""
            rhs = nxt.split("=", 1)[1].strip().lower() if "=" in nxt else ""
            is_kw_cont = (
                _in_kwarg_tail(cur)
                and bool(_KW_TOKEN_RE.match(nxt))
                and lhs != "ref"
                and not rhs.endswith(".py")
            )
            if is_kw_cont:
                cur = f"{cur},{nxt}"
            else:
                if cur:
                    specs.append(cur)
                cur = nxt
        if cur:
            specs.append(cur)
    return specs


@dataclass(frozen=True)
class LoaderSpec:
    """One parsed `--loader` entry."""

    raw: str
    pattern: str | None
    kind: str  # "auto" | "node_import" | "node_class" | "plugin"
    target: str  # "auto", node directory/file name (Type A/B), or script path (Type C)
    node_class: str | None = None
    kwargs: dict[str, Any] = field(default_factory=dict)

    @property
    def canonical_id(self) -> str:
        """Deterministic loader identity for cache keying and result metadata."""
        if self.kind == "auto":
            return "auto"
        kw = ""
        if self.kwargs:
            kw = ":" + ",".join(f"{k}={self.kwargs[k]}" for k in sorted(self.kwargs))
        if self.kind == "node_import":
            return f"node:{self.target}"
        if self.kind == "node_class":
            return f"node:{self.target}:{self.node_class}{kw}"
        return f"plugin:{Path(self.target).name}{kw}"

    def describe(self) -> str:
        prefix = f"{self.pattern}=" if self.pattern else ""
        return f"{prefix}{self.canonical_id}"

    def matches(self, path: str | Path, *, is_ref: bool = False) -> bool:
        """Return True if this spec applies to *path*."""
        if self.pattern is None:
            # Bare `auto` inspects both ref and candidates (native refs resolve to None).
            return True if self.kind == "auto" else (not is_ref)
        pat = self.pattern.strip()
        if pat.lower() == "ref":
            return is_ref
        name = Path(str(path)).name.lower()
        norm = str(path).replace("\\", "/").lower()
        pat_low = pat.lower()
        if any(ch in pat_low for ch in "*?["):
            return fnmatch.fnmatch(name, pat_low) or fnmatch.fnmatch(norm, pat_low)
        return pat_low in name or pat_low in norm

    def load(self, env, resolved_path: Path):
        """Load *resolved_path* inside *env* and return a ComfyUI ModelPatcher."""
        if self.kind == "node_import":
            _import_custom_node(env.path, self.target)
            return env.load_diffusion_model(resolved_path)
        if self.kind == "node_class":
            mod = _import_custom_node(env.path, self.target)
            assert self.node_class is not None
            return _invoke_node_class(mod, self.target, self.node_class, resolved_path, self.kwargs)
        if self.kind == "plugin":
            return _invoke_python_plugin(env, self.target, resolved_path, self.kwargs)
        raise ValueError(f"unknown loader kind: {self.kind!r}")


def parse_loader_spec(raw: str) -> LoaderSpec:
    """Parse one `[PATTERN=]SPEC` string into a validated `LoaderSpec`."""
    s = str(raw or "").strip()
    if not s:
        raise ValueError("empty --loader spec")

    pattern: str | None = None
    body = s
    if not _WINDOWS_DRIVE_RE.match(s):
        eq = s.find("=")
        colon = s.find(":")
        if eq != -1 and (colon == -1 or eq < colon):
            pattern = s[:eq].strip()
            body = s[eq + 1 :].strip()
            if not pattern or not body:
                raise ValueError(f"invalid scoped --loader spec {raw!r}: expected PATTERN=SPEC")

    # Auto-detection sentinel (`auto` or `PATTERN=auto`)
    if body.lower() == "auto":
        return LoaderSpec(raw=s, pattern=pattern, kind="auto", target="auto")

    # Type C: Python plugin script (`foo.py` or `/path/foo.py:k=v`).
    py_match = _PY_SPEC_RE.match(body)
    if py_match:
        script = py_match.group("script").strip()
        kwargs = _parse_kwargs(py_match.group("kv"))
        if not script:
            raise ValueError(f"invalid plugin --loader spec {raw!r}")
        return LoaderSpec(raw=s, pattern=pattern, kind="plugin", target=script, kwargs=kwargs)

    # Type A (`<node_dir>`) or Type B (`<node_dir>:<NodeClass>[:k=v,...]`).
    parts = body.split(":", 2)
    node_dir = parts[0].strip()
    if not node_dir or "/" in node_dir or "\\" in node_dir or node_dir in (".", "..") or ".." in node_dir:
        raise ValueError(
            f"invalid custom node name {node_dir!r} in --loader {raw!r}: "
            "expected a directory/file name under <COMFYUI_PATH>/custom_nodes/"
        )
    if len(parts) == 1:
        return LoaderSpec(raw=s, pattern=pattern, kind="node_import", target=node_dir)

    node_cls = parts[1].strip()
    if not node_cls:
        raise ValueError(f"missing NodeClass after ':' in --loader {raw!r}")
    kwargs = _parse_kwargs(parts[2] if len(parts) == 3 else None)
    return LoaderSpec(
        raw=s,
        pattern=pattern,
        kind="node_class",
        target=node_dir,
        node_class=node_cls,
        kwargs=kwargs,
    )


class LoaderRegistry:
    """Ordered list of parsed `LoaderSpec`s; first matching spec wins."""

    def __init__(self, specs: list[LoaderSpec]):
        self.specs = list(specs)

    def __bool__(self) -> bool:
        return bool(self.specs)

    def match(self, path: str | Path, *, is_ref: bool = False) -> LoaderSpec | None:
        for spec in self.specs:
            if spec.matches(path, is_ref=is_ref):
                return spec
        return None

    def resolve(
        self,
        path: str | Path,
        *,
        is_ref: bool = False,
        comfyui_path: str | Path | None = None,
    ) -> LoaderSpec | None:
        """Return the concrete `LoaderSpec` for *path*, expanding any matching `auto` entry."""
        for spec in self.specs:
            if not spec.matches(path, is_ref=is_ref):
                continue
            if spec.kind != "auto":
                return spec
            det = detect_loader(path, comfyui_path=comfyui_path)
            if det is None:
                continue  # native model: allow any later explicit override, else native
            if det.error:
                raise RuntimeError(det.error)
            if det.spec:
                return parse_loader_spec(det.spec)
        return None

    def cache_id_for(
        self,
        path: str | Path,
        *,
        is_ref: bool = False,
        comfyui_path: str | Path | None = None,
    ) -> str | None:
        spec = self.resolve(path, is_ref=is_ref, comfyui_path=comfyui_path)
        return spec.canonical_id if spec is not None else None


# ---------------------------------------------------------------------------
# Minimal PromptServer stub (lazily installed only when importing custom nodes)
# ---------------------------------------------------------------------------
class _NoopRoutes:
    """Dummy aiohttp RouteTableDef so `@PromptServer.instance.routes.get(...)` succeeds."""

    def _dec(self, *args, **kwargs):
        def _wrap(fn):
            return fn

        return _wrap

    get = post = put = delete = patch = head = options = route = view = static = _dec


class _NoopApp:
    def add_routes(self, *args, **kwargs):
        return None


class _DummyPromptServer:
    def __init__(self):
        self.routes = _NoopRoutes()
        self.app = _NoopApp()
        self.prompt_queue = None
        self.client_id = None
        self.last_node_id = None
        self.last_prompt_id = None

    def send_sync(self, *args, **kwargs):
        return None

    def add_on_prompt_handler(self, *args, **kwargs):
        return None


def _ensure_prompt_server_stub() -> None:
    """Install a no-op `server.PromptServer.instance` if none is active.

    Never starts a server or event loop; only prevents import-time `AttributeError`
    in custom nodes that attach HTTP routes on module import.
    """
    server_mod = sys.modules.get("server")
    if server_mod is None:
        try:
            import server as server_mod  # type: ignore[import-not-found]
        except Exception:
            server_mod = types.ModuleType("server")

            class PromptServer:  # noqa: N801
                instance = None

            server_mod.PromptServer = PromptServer
            sys.modules["server"] = server_mod

    ps = getattr(server_mod, "PromptServer", None)
    if ps is None:
        class PromptServer:  # noqa: N801
            instance = None

        server_mod.PromptServer = PromptServer
        ps = PromptServer

    if getattr(ps, "instance", None) is None:
        ps.instance = _DummyPromptServer()


# ---------------------------------------------------------------------------
# Type A & B: Custom node import + generic NODE_CLASS_MAPPINGS invocation
# ---------------------------------------------------------------------------
def _resolve_custom_node_path(comfyui_path: Path, node_dir: str) -> Path:
    cn_root = (Path(comfyui_path).resolve() / "custom_nodes").resolve()
    if not cn_root.is_dir():
        raise FileNotFoundError(f"ComfyUI custom_nodes directory not found: {cn_root}")

    candidates = [cn_root / node_dir]
    if not node_dir.endswith(".py"):
        candidates.append(cn_root / f"{node_dir}.py")
    for cand in candidates:
        try:
            resolved = cand.resolve()
            resolved.relative_to(cn_root)
        except (OSError, ValueError):
            raise ValueError(
                f"custom node {node_dir!r} escapes {cn_root}"
            ) from None
        if resolved.is_dir() and (resolved / "__init__.py").is_file():
            return resolved
        if resolved.is_file() and resolved.suffix == ".py":
            return resolved

    raise FileNotFoundError(
        f"custom node {node_dir!r} not found under {cn_root} "
        f"(expected {node_dir}/__init__.py or {node_dir}.py)"
    )


def _import_custom_node(comfyui_path: Path, node_dir: str) -> types.ModuleType:
    """Import `<comfyui_path>/custom_nodes/<node_dir>` once per process."""
    target = _resolve_custom_node_path(comfyui_path, node_dir)
    cache_key = str(target)
    cached = _IMPORTED_NODES.get(cache_key)
    if cached is not None:
        return cached

    _ensure_prompt_server_stub()

    safe_name = re.sub(r"[^A-Za-z0-9_]", "_", target.stem if target.is_file() else target.name)
    mod_name = f"_ditquant_cn_{safe_name}"
    if target.is_dir():
        entry_file = target / "__init__.py"
        spec = importlib.util.spec_from_file_location(
            mod_name,
            str(entry_file),
            submodule_search_locations=[str(target)],
        )
    else:
        spec = importlib.util.spec_from_file_location(mod_name, str(target))

    if spec is None or spec.loader is None:
        raise RuntimeError(f"could not construct import spec for custom node {node_dir!r} ({target})")

    module = importlib.util.module_from_spec(spec)
    sys.modules[mod_name] = module
    try:
        with contextlib.redirect_stdout(sys.stderr):
            spec.loader.exec_module(module)
    except Exception as exc:
        sys.modules.pop(mod_name, None)
        raise RuntimeError(
            f"failed to import custom node {node_dir!r} ({target}): {type(exc).__name__}: {exc}"
        ) from exc

    _IMPORTED_NODES[cache_key] = module
    return module


def _lookup_node_class(mod: types.ModuleType, node_dir: str, node_class: str):
    """Find *node_class* in V1 `NODE_CLASS_MAPPINGS`, V3 `comfy_entrypoint`, or global `nodes`."""
    mappings = getattr(mod, "NODE_CLASS_MAPPINGS", None)
    if isinstance(mappings, dict) and node_class in mappings:
        return mappings[node_class]

    # ComfyUI V3 extension fallback (`async def comfy_entrypoint() -> ComfyExtension`)
    entry = getattr(mod, "comfy_entrypoint", None)
    v3_names: list[str] = []
    if callable(entry):
        try:
            ext = entry()
            if inspect.isawaitable(ext):
                ext = asyncio.run(ext)
            get_list = getattr(ext, "get_node_list", None)
            if callable(get_list):
                node_list = get_list()
                if inspect.isawaitable(node_list):
                    node_list = asyncio.run(node_list)
                for cls in node_list or ():
                    cls_name = getattr(cls, "__name__", "")
                    schema_id = ""
                    if callable(getattr(cls, "define_schema", None)):
                        try:
                            schema_id = str(getattr(cls.define_schema(), "node_id", "") or "")
                        except Exception:
                            schema_id = ""
                    for cand_name in (cls_name, schema_id):
                        if cand_name:
                            v3_names.append(cand_name)
                    if node_class in (cls_name, schema_id):
                        return cls
        except Exception:
            pass

    # Fallback: nodes registered directly into ComfyUI's global `nodes.NODE_CLASS_MAPPINGS`.
    global_nodes = sys.modules.get("nodes")
    global_map = getattr(global_nodes, "NODE_CLASS_MAPPINGS", None) if global_nodes is not None else None
    if isinstance(global_map, dict) and node_class in global_map:
        return global_map[node_class]

    avail = sorted(set(list(mappings.keys()) if isinstance(mappings, dict) else []) | set(v3_names))
    hint = f" (available in {node_dir}: {', '.join(avail[:12])})" if avail else ""
    raise ValueError(f"node class {node_class!r} not found in custom node {node_dir!r}{hint}")


def _extract_input_schema(cls) -> tuple[dict[str, Any], dict[str, Any], bool]:
    """Return `(required_spec, optional_spec, is_v3)` for a V1 or V3 ComfyUI node class."""
    input_types_fn = getattr(cls, "INPUT_TYPES", None)
    if callable(input_types_fn):
        raw = input_types_fn() or {}
        return dict(raw.get("required") or {}), dict(raw.get("optional") or {}), False

    define_schema = getattr(cls, "define_schema", None)
    if callable(define_schema):
        schema = define_schema()
        req: dict[str, Any] = {}
        opt: dict[str, Any] = {}
        for inp in getattr(schema, "inputs", ()) or ():
            name = getattr(inp, "id", None) or getattr(inp, "name", None)
            if not name:
                continue
            meta: dict[str, Any] = {}
            if getattr(inp, "default", None) is not None:
                meta["default"] = inp.default
            choices = getattr(inp, "options", None)
            type_spec = list(choices) if choices is not None else str(getattr(inp, "io_type", "STRING")).upper()
            target = opt if getattr(inp, "optional", False) else req
            target[str(name)] = (type_spec, meta) if meta else (type_spec,)
        return req, opt, True

    return {}, {}, False


def _pick_model_param(required: dict[str, Any], optional: dict[str, Any], overrides: dict[str, Any]) -> str | None:
    """Identify which input parameter receives the model filename."""
    for bucket in (required, optional):
        for candidate in _MODEL_PARAM_NAMES:
            if candidate in bucket and candidate not in overrides:
                return candidate
    for name, spec in required.items():
        if name in overrides:
            continue
        first = spec[0] if isinstance(spec, (tuple, list)) and spec else spec
        if isinstance(first, (list, tuple)) or first == "STRING":
            return name
    return None


def _default_for_input(node_class: str, name: str, spec: Any) -> Any:
    """Compute a sensible default value from a ComfyUI `INPUT_TYPES` entry."""
    first = spec[0] if isinstance(spec, (tuple, list)) and spec else spec
    meta = spec[1] if isinstance(spec, (tuple, list)) and len(spec) > 1 and isinstance(spec[1], dict) else {}
    if "default" in meta:
        return meta["default"]
    if isinstance(first, (list, tuple)):
        if len(first) > 0:
            return first[0]
        raise ValueError(
            f"{node_class}: required combo input {name!r} has no choices/default; "
            f"pass :{name}=<value>"
        )
    if first == "BOOLEAN":
        return False
    if first == "INT":
        return 0
    if first == "FLOAT":
        return 0.0
    if first == "STRING":
        return ""
    raise ValueError(
        f"{node_class}: required input {name!r} (type {first!r}) has no default; "
        f"pass :{name}=<value>"
    )


@contextlib.contextmanager
def _bridge_folder_paths(resolved: Path):
    """Temporarily make external *resolved* findable via ComfyUI's `folder_paths`.

    Restores every modified entry and function on exit so there are zero
    lingering global side effects.
    """
    fp = sys.modules.get("folder_paths")
    if fp is None:
        try:
            import folder_paths as fp  # type: ignore[import-not-found]
        except Exception:
            yield
            return

    parent_str = str(resolved.parent)
    resolved_str = str(resolved)
    target_name = resolved.name

    added_to: list[tuple[list[str], str]] = []
    fnp = getattr(fp, "folder_names_and_paths", None)
    if isinstance(fnp, dict):
        for key in _DIFFUSION_FOLDER_KEYS:
            entry = fnp.get(key)
            if isinstance(entry, tuple) and entry and isinstance(entry[0], list):
                if parent_str not in entry[0]:
                    entry[0].insert(0, parent_str)
                    added_to.append((entry[0], parent_str))

    orig_get = getattr(fp, "get_full_path", None)
    orig_get_or_raise = getattr(fp, "get_full_path_or_raise", None)

    def _matches_target(filename: Any) -> bool:
        s = str(filename or "")
        return s == target_name or s == resolved_str

    if callable(orig_get):
        def _wrapped_get(folder_name, filename, *a, **kw):
            if _matches_target(filename):
                return resolved_str
            return orig_get(folder_name, filename, *a, **kw)

        fp.get_full_path = _wrapped_get

    if callable(orig_get_or_raise):
        def _wrapped_get_or_raise(folder_name, filename, *a, **kw):
            if _matches_target(filename):
                return resolved_str
            return orig_get_or_raise(folder_name, filename, *a, **kw)

        fp.get_full_path_or_raise = _wrapped_get_or_raise

    try:
        yield
    finally:
        if callable(orig_get):
            fp.get_full_path = orig_get
        if callable(orig_get_or_raise):
            fp.get_full_path_or_raise = orig_get_or_raise
        for folder_list, item in added_to:
            with contextlib.suppress(ValueError):
                folder_list.remove(item)


def _unwrap_model_patcher(result: Any, desc: str):
    """Unwrap `(model, ...)`, `io.NodeOutput`, or bare `ModelPatcher` and sanity-check."""
    val = result
    # ComfyUI V3 `io.NodeOutput` exposes `.args` or `.result` tuple.
    if not isinstance(val, (tuple, list)):
        for attr in ("result", "args"):
            inner = getattr(val, attr, None)
            if isinstance(inner, (tuple, list)) and inner:
                val = inner
                break
    if isinstance(val, (tuple, list)):
        if not val:
            raise TypeError(f"{desc} returned an empty tuple/list instead of a ModelPatcher")
        # Prefer the first ModelPatcher-like element if multiple outputs exist.
        picked = next((x for x in val if _looks_like_model_patcher(x)), val[0])
        val = picked

    if not _looks_like_model_patcher(val):
        raise TypeError(
            f"{desc} returned {type(val).__name__}, expected a ComfyUI ModelPatcher "
            "(object with `.model` or `.clone()`)"
        )
    return val


def _looks_like_model_patcher(obj: Any) -> bool:
    if obj is None:
        return False
    return hasattr(obj, "model") or callable(getattr(obj, "clone", None))


def _invoke_node_class(
    mod: types.ModuleType,
    node_dir: str,
    node_class: str,
    resolved: Path,
    overrides: dict[str, Any],
):
    cls = _lookup_node_class(mod, node_dir, node_class)
    with _bridge_folder_paths(resolved):
        required, optional, is_v3 = _extract_input_schema(cls)
        model_param = _pick_model_param(required, optional, overrides)
        if model_param is None and not overrides:
            raise ValueError(
                f"{node_class}: could not determine model-file parameter from "
                f"INPUT_TYPES required={sorted(required)}; pass :<param>={resolved.name}"
            )

        if is_v3:
            fn = getattr(cls, "execute", None)
            if not callable(fn):
                raise RuntimeError(f"{node_class}: V3 node has no callable execute()")
        else:
            fn_name = getattr(cls, "FUNCTION", None)
            if not fn_name or not hasattr(cls, fn_name):
                raise RuntimeError(f"{node_class}: missing FUNCTION attribute/method")
            inst = cls()
            fn = getattr(inst, fn_name)

        sig = inspect.signature(fn)
        accepts_var_kw = any(p.kind == inspect.Parameter.VAR_KEYWORD for p in sig.parameters.values())
        known_params = set(required) | set(optional) | set(sig.parameters)
        if not accepts_var_kw:
            unknown = sorted(k for k in overrides if k not in known_params)
            if unknown:
                raise ValueError(
                    f"{node_class}: unknown override(s) {unknown} "
                    f"(accepted: {sorted(known_params)})"
                )

        call_kwargs: dict[str, Any] = {}
        if model_param is not None:
            pspec = required.get(model_param) or optional.get(model_param)
            pfirst = pspec[0] if isinstance(pspec, (tuple, list)) and pspec else pspec
            call_kwargs[model_param] = str(resolved) if pfirst == "STRING" else resolved.name
        for name, spec in required.items():
            if name == model_param:
                continue
            if name in overrides:
                call_kwargs[name] = overrides[name]
            else:
                call_kwargs[name] = _default_for_input(node_class, name, spec)
        for name, val in overrides.items():
            if name not in call_kwargs:
                call_kwargs[name] = val

        with contextlib.redirect_stdout(sys.stderr):
            res = fn(**call_kwargs)
            if inspect.isawaitable(res):
                res = asyncio.run(res)

    return _unwrap_model_patcher(res, f"{node_dir}:{node_class}")


# ---------------------------------------------------------------------------
# Type C: User Python plugin (`user/loaders/<name>.py` or explicit path)
# ---------------------------------------------------------------------------
def _resolve_plugin_path(target: str) -> Path:
    p = Path(target).expanduser()
    if p.is_file():
        return p.resolve()
    from ditquant.sample_input import user_dir

    loaders_dir = user_dir() / "loaders"
    cand = loaders_dir / target
    if cand.is_file():
        return cand.resolve()
    raise FileNotFoundError(
        f"custom loader plugin {target!r} not found (checked {p} and {cand})"
    )


def _load_plugin_module(script: Path) -> types.ModuleType:
    """Import a Type C user loader plugin once per `(path, mtime_ns)`."""
    try:
        mtime_ns = script.stat().st_mtime_ns
    except OSError:
        mtime_ns = 0
    cache_key = (str(script), mtime_ns)
    mod = _IMPORTED_PLUGINS.get(cache_key)
    if mod is not None:
        return mod
    safe_name = re.sub(r"[^A-Za-z0-9_]", "_", script.stem)
    mod_name = f"_ditquant_loader_plugin_{safe_name}"
    spec = importlib.util.spec_from_file_location(mod_name, str(script))
    if spec is None or spec.loader is None:
        raise RuntimeError(f"could not load plugin script: {script}")
    mod = importlib.util.module_from_spec(spec)
    sys.modules[mod_name] = mod
    try:
        with contextlib.redirect_stdout(sys.stderr):
            spec.loader.exec_module(mod)
    except Exception as exc:
        sys.modules.pop(mod_name, None)
        raise RuntimeError(
            f"failed to import loader plugin {script}: {type(exc).__name__}: {exc}"
        ) from exc
    _IMPORTED_PLUGINS[cache_key] = mod
    return mod


def _invoke_python_plugin(env, target: str, resolved_model: Path, kwargs: dict[str, Any]):
    script = _resolve_plugin_path(target)
    mod = _load_plugin_module(script)

    load_fn = getattr(mod, "load", None)
    if not callable(load_fn):
        raise RuntimeError(f"loader plugin {script} must define a callable `load(env, path, ...)`")

    with contextlib.redirect_stdout(sys.stderr):
        res = load_fn(env, resolved_model, **kwargs) if kwargs else load_fn(env, resolved_model)
    return _unwrap_model_patcher(res, f"plugin {script.name}")


# ---------------------------------------------------------------------------
# Public CLI / tool entry points
# ---------------------------------------------------------------------------
def add_loader_args(ap: argparse.ArgumentParser) -> None:
    """Register repeatable `--loader SPEC` flag on an evaluation CLI parser."""
    ap.add_argument(
        "--loader",
        action="append",
        default=[],
        metavar="SPEC",
        help=(
            "opt-in custom model loader: auto | [PATTERN=]NodeDir | NodeDir:NodeClass[:k=v,...] | "
            "plugin.py (repeatable; also reads DITQUANT_LOADERS)"
        ),
    )


def build_registry(
    cli_specs: list[str] | None = None,
    *,
    env_var: str | None = ENV_VAR,
) -> LoaderRegistry | None:
    """Parse CLI `--loader` flags + optional `DITQUANT_LOADERS` env var.

    Returns `None` when no loaders are configured (zero overhead, zero imports).
    """
    raw_items: list[str] = []
    for item in cli_specs or ():
        raw_items.extend(split_loader_specs(item))
    if env_var:
        env_raw = os.environ.get(env_var, "").strip()
        if env_raw:
            raw_items.extend(split_loader_specs(env_raw))
    if not raw_items:
        return None
    return LoaderRegistry([parse_loader_spec(item) for item in raw_items])


def registry_from_args(args: argparse.Namespace, *, env_var: str | None = ENV_VAR) -> LoaderRegistry | None:
    """Convenience wrapper around `build_registry(args.loader)`."""
    return build_registry(getattr(args, "loader", None) or [], env_var=env_var)


def load_model(
    env,
    path: str | Path,
    registry: LoaderRegistry | None = None,
    *,
    is_ref: bool = False,
    log=None,
):
    """Load a diffusion model via a matching custom loader, or native `env.load_diffusion_model`."""
    if registry is None:
        return env.load_diffusion_model(path)
    resolved = env.resolve("diffusion", path)
    spec = registry.resolve(resolved, is_ref=is_ref, comfyui_path=env.path)
    if spec is None:
        return env.load_diffusion_model(path)
    if log is not None:
        log(f"  loader: {spec.describe()}")
    return spec.load(env, resolved)
