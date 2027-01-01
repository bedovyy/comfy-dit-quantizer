#!/usr/bin/env python3
"""Compare quantized checkpoints against the original (weight-space + Hessian metrics).

Weight-space metrics are always computed: SQNR (dB), Rel L2, Max Abs, Cosine
Similarity. With a calibration bundle the Hessian-weighted
NMSE = Tr(dW H dW^T) / Tr(W H W^T) is added -- that is the error GPTQ/LDLQ
actually minimizes; weight-space SQNR is not.

usage:
  python main.py compare-weights ORIG BUNDLE CKPT [CKPT...]            # legacy positional
  python main.py compare-weights --orig ORIG [--bundle BUNDLE] --ckpts CKPT [CKPT...]

Third-party checkpoints without comfy_quant metadata but with a legacy
`.weight_scale` / `.scale_weight` tensor next to a float8 / int8 weight are
dequantized with `weight.float() * scale.float()` (per-tensor or rowwise);
anything that cannot be dequantized is recorded per layer as `dequant_error`
instead of aborting the run.

Optimizations:
- Reads both `ORIG` and every `CKPT` via `Source` (`ColdSafetensorsReader`, zero
  mmap/page-cache bloat) and uses `Source.dequantize()` so AWQ-Lite checkpoints
  with `.pre_quant_scale` are scored on their true effective weights.
- Groups layers by canonical Hessian alias (`q/k/v`, `gate/up`) and unpacks each
  Hessian ONCE directly on GPU (`Bundle.get_on_device`) across all shared-input
  siblings AND across all checkpoints being compared, also reusing `orig` weight
  and `Tr(W H W^T)` across checkpoints.
"""
from __future__ import annotations

import argparse
import gc
import json
import math
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from ditquant.gpu_env import configure_cuda_allocator  # noqa: E402

configure_cuda_allocator()

import torch  # noqa: E402

from ditquant.ptq.hessian import load_bundle  # noqa: E402
from ditquant.ptq.progress import Bar  # noqa: E402
from ditquant.source import Source  # noqa: E402
from tools import custom_loaders  # noqa: E402

_LEGACY_QUANT_DTYPES = ("float8_e4m3fn", "float8_e5m2", "int8")
_FLOAT8_DTYPES = ("float8_e4m3fn", "float8_e5m2")
_FP_DTYPES = frozenset({"bfloat16", "float16", "float32", "float64"})
_TORCH_FP_DTYPES = frozenset({torch.bfloat16, torch.float16, torch.float32, torch.float64})
_LEGACY_SCALE_SUFFIXES = (".weight_scale", ".scale_weight")


def nmse(W: torch.Tensor, Wq: torch.Tensor, H: torch.Tensor, device) -> float:
    """Single-pair Hessian-weighted NMSE helper (also kept for external callers)."""
    with torch.inference_mode():
        w = W.to(device=device, dtype=torch.float32)
        d = w - Wq.to(device=device, dtype=torch.float32)
        h = H.to(device=device, dtype=torch.float32)
        base = float((w @ h * w).sum())
        if base <= 0.0:
            return 0.0
        return float((d @ h * d).sum()) / base


def _group_layers_by_canonical(layers: list[str], H) -> list[tuple[str, list[str]]]:
    """Order layers so shared-input Hessian siblings sit consecutively."""
    if not hasattr(H, "canonical"):
        return [(layer, [layer]) for layer in layers]
    by_canon: dict[str, list[str]] = {}
    order: list[str] = []
    for layer in layers:
        c = H.canonical(layer)
        if c not in by_canon:
            by_canon[c] = []
            order.append(c)
        by_canon[c].append(layer)
    return [(c, by_canon[c]) for c in order]


def _weight_metrics(w_orig: torch.Tensor, wq: torch.Tensor) -> dict:
    """SQNR / Rel L2 / Max Abs / Cosine (exact-match kept layers serialized as null SQNR)."""
    if torch.equal(w_orig, wq):
        return {"exact": True, "sqnr_db": None, "rel_l2": 0.0, "max_abs": 0.0, "cos_sim": 1.0}
    d = w_orig - wq
    sig = float((w_orig * w_orig).sum())
    err2 = float((d * d).sum())
    sqnr = (10.0 * math.log10(sig / err2)) if (sig > 0.0 and err2 > 0.0) else None
    rel = math.sqrt(err2 / sig) if sig > 0.0 else None
    max_abs = float(d.abs().max()) if d.numel() else 0.0
    n1 = float(w_orig.norm())
    n2 = float(wq.norm())
    cos = (float((w_orig * wq).sum()) / (n1 * n2)) if (n1 > 0.0 and n2 > 0.0) else None
    return {"exact": False, "sqnr_db": sqnr, "rel_l2": rel, "max_abs": max_abs, "cos_sim": cos}


def _legacy_scale_key(keys: set[str], layer: str) -> str | None:
    for suf in _LEGACY_SCALE_SUFFIXES:
        key = f"{layer}{suf}"
        if key in keys:
            return key
    return None


def _dequantize_legacy(src: Source, layer: str, scale_key: str, device) -> torch.Tensor:
    """Third-party fallback: weight.float() * scale.float() (per-tensor or rowwise)."""
    w = src.get_on_device(f"{layer}.weight", device).float()
    s = src.get_on_device(scale_key, device).float()
    if s.numel() == 1:
        return w * s.reshape(())
    if s.ndim == 2 and s.shape[1] == 1 and s.shape[0] == w.shape[0]:
        return w * s
    if s.ndim == 1 and s.shape[0] == w.shape[0]:
        return w * s.reshape(-1, 1)
    if tuple(s.shape) == tuple(w.shape):
        return w * s
    raise ValueError(f"unsupported legacy scale shape {tuple(s.shape)} for weight {tuple(w.shape)}")


def _load_candidate(src: Source, keys: set[str], layer: str, device):
    """Dequantize one candidate layer -> (wq_float32 | None, dequant_error | None, kept)."""
    wkey = f"{layer}.weight"
    if layer in src.conf:
        try:
            wq = src.dequantize(layer, device=device)
            return wq.to(device=device, dtype=torch.float32), None, False
        except Exception as exc:  # unsupported format / bad sidecars: record, keep going
            return None, f"{type(exc).__name__}: {exc}", False
    dtype_name = str(src.dtype(wkey)).replace("torch.", "")
    scale_key = _legacy_scale_key(keys, layer)
    if dtype_name in _LEGACY_QUANT_DTYPES:
        if scale_key is not None:
            try:
                return _dequantize_legacy(src, layer, scale_key, device), None, False
            except Exception as exc:
                return None, f"{type(exc).__name__}: {exc}", False
        if dtype_name in _FLOAT8_DTYPES:
            # unscaled FP8 is still quantized: implicit scale 1.0, never "kept"
            return src.get_on_device(wkey, device).float(), None, False
        return None, "int8 weight without legacy .weight_scale / .scale_weight", False
    if dtype_name not in _FP_DTYPES:
        return None, f"packed/integer {dtype_name} weight without comfy_quant metadata", False
    return src.get_on_device(wkey, device).float(), None, True


def _is_gguf_path(path: str | Path) -> bool:
    p = Path(path)
    if p.suffix.lower() == ".gguf":
        return True
    try:
        with p.open("rb") as f:
            return f.read(4) == b"GGUF"
    except OSError:
        return False


def _header_weight_layers(path: str | Path) -> set[str]:
    """Read `.weight` layer names from a safetensors or GGUF header without loading weights."""
    from tools import inspect_models

    p = Path(path)
    try:
        if _is_gguf_path(p):
            tensors, _ = inspect_models.read_gguf_header(p)
            return {k[: -len(".weight")] for k in tensors if k.endswith(".weight")}
        header, _ = inspect_models.read_header(p)
        return {
            k[: -len(".weight")]
            for k, v in header.items()
            if k != "__metadata__" and isinstance(v, dict) and k.endswith(".weight")
        }
    except (OSError, ValueError):
        return set()


def _is_quantized_tensor_obj(w) -> bool:
    """True for comfy_kitchen QuantizedTensor, PyTorch quantized tensors, or subclasses overriding dequantize."""
    if w is None or not isinstance(w, torch.Tensor):
        return False
    if getattr(w, "is_quantized", False):
        return True
    if getattr(w, "layout_cls", None) is not None and callable(getattr(w, "dequantize", None)):
        return True
    w_cls = type(w)
    if w_cls not in (torch.Tensor, torch.nn.Parameter):
        deq = getattr(w_cls, "dequantize", None)
        if deq is not None and deq is not torch.Tensor.dequantize:
            return True
    return False


def _as_plain_float32(t: torch.Tensor, device: torch.device) -> torch.Tensor:
    out = t.detach()
    if type(out) not in (torch.Tensor, torch.nn.Parameter):
        out = out.as_subclass(torch.Tensor)
    elif isinstance(out, torch.nn.Parameter):
        out = out.data
    return out.to(device=device, dtype=torch.float32)


def _extract_module_weight(mod, device: torch.device):
    """Generically extract an effective FP32 weight from a ComfyUI custom-loaded module.

    Supports:
    1. `QuantizedTensor` / tensor subclasses implementing `.dequantize()` (+ optional `pre_quant_scale`).
    2. ComfyUI custom ops modules implementing `get_weight(tensor, dtype)` or `cast_bias_weight(...)`.
    3. Plain floating-point `torch.Tensor` / `nn.Parameter` (kept layers).
    """
    w = getattr(mod, "weight", None)
    if w is None:
        return None, "module has no weight tensor", False

    # 1. QuantizedTensor / comfy_kitchen / torchao / subclass overriding .dequantize()
    if _is_quantized_tensor_obj(w):
        try:
            w_dev = w.to(device)
            wq = _as_plain_float32(w_dev.dequantize(), device)
            del w_dev
            pqs = getattr(mod, "pre_quant_scale", None)
            if isinstance(pqs, torch.Tensor):
                wq = wq * _as_plain_float32(pqs, device).reshape(1, -1)
            return wq, None, False
        except Exception as exc:
            return None, f"{type(exc).__name__}: {exc}", False

    # 2a. GGUF / custom tensor_type layers implementing `get_weight(tensor, dtype)`
    if callable(getattr(mod, "get_weight", None)) and getattr(w, "tensor_type", None) is not None:
        try:
            is_q = True
            is_q_fn = getattr(mod, "is_ggml_quantized", None)
            if callable(is_q_fn):
                is_q = bool(is_q_fn(weight=w))
            w_dev = w.to(device)
            wq = mod.get_weight(w_dev, torch.float32)
            del w_dev
            if wq is None:
                return None, "module.get_weight returned None", False
            return _as_plain_float32(wq, device), None, (not is_q)
        except Exception as exc:
            return None, f"{type(exc).__name__}: {exc}", False

    # 2b. Plain FP tensor (kept layer in mixed-precision custom checkpoints)
    is_plain_tensor = (
        type(w) is torch.Tensor
        or (type(w) is torch.nn.Parameter and type(w.data) is torch.Tensor)
    )
    if is_plain_tensor and w.dtype in _TORCH_FP_DTYPES:
        return _as_plain_float32(w, device), None, True

    # 2c. ComfyUI custom ops implementing `cast_bias_weight(dtype=..., device=...)`
    if callable(getattr(mod, "cast_bias_weight", None)):
        try:
            res = mod.cast_bias_weight(dtype=torch.float32, device=device)
            wq = res[0] if isinstance(res, tuple) else res
            if isinstance(wq, torch.Tensor):
                return _as_plain_float32(wq, device), None, False
        except Exception as exc:
            return None, f"{type(exc).__name__}: {exc}", False

    return (
        None,
        f"cannot dequantize custom module weight ({type(mod).__name__}, {type(w).__name__}, dtype={getattr(w, 'dtype', '?')})",
        False,
    )


def _match_patcher_modules(patcher, canon_to_orig: dict[str, str]) -> dict[str, object]:
    """Map canonical layer names to weight-bearing modules inside a loaded ComfyUI ModelPatcher."""
    from tools.inspect_models import align_wrapper_prefixes

    model_obj = getattr(patcher, "model", None)
    root = getattr(model_obj, "diffusion_model", None)
    if root is None:
        root = model_obj
    if root is None or not hasattr(root, "named_modules"):
        return {}

    mod_map: dict[str, object] = {}
    for name, mod in root.named_modules():
        if not name:
            continue
        if getattr(mod, "weight", None) is not None:
            mod_map[name] = mod
    if not mod_map:
        return {}

    canon_set = set(canon_to_orig)
    prefixes = align_wrapper_prefixes([canon_set, set(mod_map)])
    c_pref, m_pref = prefixes[0], prefixes[1]

    def _strip(s: str, pref: str) -> str:
        return s[len(pref):] if (pref and s.startswith(pref)) else s

    by_stripped_canon = {_strip(c, c_pref): c for c in canon_set}
    matched: dict[str, object] = {}
    for raw_name, mod in mod_map.items():
        key = _strip(raw_name, m_pref)
        canon = by_stripped_canon.get(key)
        if canon is not None and canon not in matched:
            matched[canon] = mod
    return matched


def _score_one_layer(
    w_orig: torch.Tensor,
    wq: torch.Tensor | None,
    deq_err: str | None,
    kept_flag: bool,
    layer: str,
    k_dim: int,
    h_gpu,
    has_h: bool,
    base: float | None,
) -> dict:
    if wq is not None and tuple(wq.shape) != tuple(w_orig.shape):
        deq_err = f"shape mismatch: ckpt {tuple(wq.shape)} vs orig {tuple(w_orig.shape)}"
        wq = None
        kept_flag = False
    row = {
        "layer": layer,
        "k": k_dim,
        "kept": kept_flag,
        "exact": False,
        "sqnr_db": None,
        "rel_l2": None,
        "max_abs": None,
        "cos_sim": None,
        "nmse": None,
        "dequant_error": deq_err,
    }
    if wq is not None:
        row.update(_weight_metrics(w_orig, wq))
        if has_h:
            if base is not None and base > 0.0:
                d = w_orig - wq
                prod_d = h_gpu.matmul_right(d) if hasattr(h_gpu, "matmul_right") else (d @ h_gpu)
                row["nmse"] = float((prod_d * d).sum()) / base
                del d, prod_d
            else:
                row["nmse"] = 0.0
    return row


def _parse_args(argv: list[str] | None):
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("pos", nargs="*", help="ORIG [BUNDLE] CKPT [CKPT...] (legacy positional form)")
    ap.add_argument("--orig", help="original (reference) checkpoint")
    ap.add_argument("--bundle", help="one Hessian bundle file (optional; enables NMSE / w_err)")
    ap.add_argument("--ckpts", nargs="+", help="quantized checkpoints to score")
    ap.add_argument("--comfyui", help="ComfyUI checkout path (needed only when using --loader for custom formats)")
    custom_loaders.add_loader_args(ap)
    ap.add_argument("--worst", type=int, default=5, help="show worst N layers per checkpoint (0 to hide)")
    ap.add_argument("--json", metavar="FILE", help="write full per-layer results JSON here")
    args = ap.parse_args(argv)
    if args.orig is not None or args.ckpts is not None:
        if args.pos:
            ap.error("use either the positional form ORIG BUNDLE CKPT... or --orig/--ckpts")
        if not args.orig:
            ap.error("--orig is required with --ckpts")
        if not args.ckpts:
            ap.error("--ckpts is required with --orig")
        return args.orig, args.bundle, list(args.ckpts), args
    if len(args.pos) < 3:
        ap.error("expected ORIG BUNDLE CKPT [CKPT...] (or --orig ORIG [--bundle BUNDLE] --ckpts CKPT...)")
    return args.pos[0], args.pos[1], args.pos[2:], args


def _stat(vals: list[float], fn) -> float | None:
    if not vals:
        return None
    return float(fn(torch.tensor(vals, dtype=torch.float64)))


def _fmt_sqnr(v) -> str:
    return "–" if v is None else f"{v:.2f}dB"


def _resolve_comfyui_path(explicit: str | None) -> Path | None:
    if explicit:
        return Path(explicit).expanduser().resolve()
    try:
        from ditquant.paths import find_comfyui

        return find_comfyui(None)
    except Exception:
        return None


def main(argv: list[str] | None = None) -> int:
    orig_path, bundle_path, ckpts, args = _parse_args(argv)

    if bundle_path and Path(bundle_path).is_dir():
        raise SystemExit(
            f"{bundle_path}: that is a directory; pass one bundle file from it"
        )
    if _is_gguf_path(orig_path):
        raise SystemExit(f"{orig_path}: reference model (--orig) must be a .safetensors checkpoint")

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    registry = custom_loaders.registry_from_args(args)
    comfy_path = _resolve_comfyui_path(args.comfyui) if (args.comfyui or registry is not None) else None

    H = load_bundle(bundle_path) if bundle_path else None
    orig = Source(orig_path)

    native_srcs: list[tuple[str, Source]] = []
    custom_ckpts: list[tuple[str, custom_loaders.LoaderSpec]] = []
    skipped_ckpts: dict[str, str] = {}
    loader_ids: dict[str, str] = {}

    for ckpt in ckpts:
        spec = None
        if registry is not None:
            try:
                spec = registry.resolve(ckpt, is_ref=False, comfyui_path=comfy_path)
            except Exception as exc:
                skipped_ckpts[ckpt] = str(exc)
                continue
        if spec is not None:
            loader_ids[ckpt] = spec.canonical_id
            skip_reason = custom_loaders.weight_compare_skip_reason(spec, ckpt, comfyui_path=comfy_path)
            if skip_reason:
                skipped_ckpts[ckpt] = skip_reason
            else:
                custom_ckpts.append((ckpt, spec))
        elif _is_gguf_path(ckpt):
            skipped_ckpts[ckpt] = (
                "GGUF checkpoint requires --loader auto (or --loader ComfyUI-GGUF:UnetLoaderGGUF) with --comfyui"
            )
        else:
            native_srcs.append((ckpt, Source(ckpt)))

    per_ckpt: dict[str, list[dict]] = {ckpt: [] for ckpt in ckpts}

    try:
        from tools.inspect_models import align_wrapper_prefixes

        orig_2d_layers: dict[str, str] = {}
        for key in orig.weights():
            if key.endswith(".weight") and len(orig.shape(key)) == 2:
                orig_2d_layers[key[: -len(".weight")]] = key

        ckpt_keys: dict[str, set[str]] = {ckpt: set(src.keys) for ckpt, src in native_srcs}
        native_by_ckpt = dict(native_srcs)
        all_ckpt_raw_layers: list[set[str]] = []
        for ckpt in ckpts:
            if ckpt in native_by_ckpt:
                src = native_by_ckpt[ckpt]
                all_ckpt_raw_layers.append(
                    {k[: -len(".weight")] for k in src.weights() if k.endswith(".weight")}
                )
            else:
                all_ckpt_raw_layers.append(_header_weight_layers(ckpt))

        prefixes = align_wrapper_prefixes([set(orig_2d_layers), *all_ckpt_raw_layers])
        orig_pref = prefixes[0]

        def _strip(layer_name: str, pref: str) -> str:
            return layer_name[len(pref):] if (pref and layer_name.startswith(pref)) else layer_name

        canon_to_orig: dict[str, str] = {}
        for raw_lyr in orig_2d_layers:
            c = _strip(raw_lyr, orig_pref)
            canon_to_orig.setdefault(c, raw_lyr)

        native_ckpt_layers: dict[str, dict[str, str]] = {}
        native_target_layers: list[str] = []
        seen_native: set[str] = set()

        for ckpt, raw_set, pref in zip(ckpts, all_ckpt_raw_layers, prefixes[1:]):
            if ckpt not in native_by_ckpt:
                continue
            mine: dict[str, str] = {}
            for raw_lyr in sorted(raw_set):
                canon = _strip(raw_lyr, pref)
                if canon not in canon_to_orig:
                    continue
                mine.setdefault(canon, raw_lyr)
                if canon not in seen_native:
                    seen_native.add(canon)
                    native_target_layers.append(canon)
            native_ckpt_layers[ckpt] = mine

        def _resolve_h_key(canon: str, ckpt_layer_maps: dict[str, dict[str, str]] | None = None) -> str | None:
            if H is None:
                return None
            orig_l = canon_to_orig.get(canon)
            if orig_l and orig_l in H:
                return orig_l
            if canon in H:
                return canon
            if ckpt_layer_maps:
                for cmap in ckpt_layer_maps.values():
                    cand_l = cmap.get(canon)
                    if cand_l and cand_l in H:
                        return cand_l
            return None

        def _build_groups(target_layers: list[str], ckpt_layer_maps: dict[str, dict[str, str]] | None = None):
            if H is None:
                return {}, [(layer, [layer]) for layer in target_layers]
            h_map = {c: _resolve_h_key(c, ckpt_layer_maps) for c in target_layers}
            h_targets = [h_map[c] or c for c in target_layers]
            canon_by_h: dict[str, list[str]] = {}
            for c, hk in zip(target_layers, h_targets):
                canon_by_h.setdefault(hk, []).append(c)
            raw_groups = _group_layers_by_canonical(list(dict.fromkeys(h_targets)), H)
            groups = [
                (gcanon, [c for hk in g_hkeys for c in canon_by_h[hk]])
                for gcanon, g_hkeys in raw_groups
            ]
            return h_map, groups

        # Pass 1: native streaming checkpoints (zero ComfyUI overhead, shared orig + H)
        if native_srcs:
            h_key_by_canon, groups = _build_groups(native_target_layers, native_ckpt_layers)
            total_work = sum(len(v) for v in native_ckpt_layers.values())
            bar = Bar(total_work, desc="compare_weights")
            try:
                with torch.inference_mode():
                    for _canon, group_layers in groups:
                        h_gpu = None
                        if H is not None:
                            in_h = next(
                                (h_key_by_canon.get(lyr) for lyr in group_layers if h_key_by_canon.get(lyr)),
                                None,
                            )
                            if in_h is not None:
                                h_gpu = H.get_on_device(in_h, device)
                                if h_gpu is not None:
                                    h_gpu = h_gpu.float()
                        for layer in group_layers:
                            orig_layer = canon_to_orig[layer]
                            key = f"{orig_layer}.weight"
                            w_orig = orig.get_on_device(key, device).float()
                            k_dim = int(w_orig.shape[1])
                            has_h = h_gpu is not None and H is not None and h_key_by_canon.get(layer) is not None
                            if has_h:
                                prod_orig = (
                                    h_gpu.matmul_right(w_orig) if hasattr(h_gpu, "matmul_right") else (w_orig @ h_gpu)
                                )
                                base = float((prod_orig * w_orig).sum())
                            else:
                                base = None

                            for ckpt, src in native_srcs:
                                ckpt_layer = native_ckpt_layers[ckpt].get(layer)
                                if ckpt_layer is None:
                                    continue
                                bar.set_desc(f"{Path(ckpt).stem}/{layer}")
                                wq, deq_err, kept_flag = _load_candidate(src, ckpt_keys[ckpt], ckpt_layer, device)
                                row = _score_one_layer(
                                    w_orig, wq, deq_err, kept_flag, layer, k_dim, h_gpu, has_h, base
                                )
                                per_ckpt[ckpt].append(row)
                                if wq is not None:
                                    del wq
                                bar.step()
                            del w_orig
                        if h_gpu is not None:
                            del h_gpu
            finally:
                bar.close()

        # Pass 2: custom-loaded checkpoints (loaded one at a time via ComfyEnv to bound RAM)
        if custom_ckpts:
            if comfy_path is None:
                for ckpt, _spec in custom_ckpts:
                    skipped_ckpts[ckpt] = (
                        "custom loader requires --comfyui PATH (or COMFYUI_PATH environment variable)"
                    )
            else:
                from ditquant.ptq.comfy_env import ComfyEnv

                with ComfyEnv(comfy_path, dynamic=False) as env:
                    for ckpt, spec in custom_ckpts:
                        patcher = None
                        try:
                            print(
                                f"[compare-weights] loading {Path(ckpt).name} via {spec.describe()}...",
                                file=sys.stderr,
                                flush=True,
                            )
                            patcher = custom_loaders.load_model(env, ckpt, registry, is_ref=False)
                            matched_mods = _match_patcher_modules(patcher, canon_to_orig)
                            if not matched_mods:
                                skipped_ckpts[ckpt] = (
                                    "loaded model does not expose per-layer PyTorch weights matching "
                                    "the reference checkpoint; use Compare for inference evaluation"
                                )
                                continue

                            target_layers = sorted(matched_mods.keys())
                            h_key_by_canon, groups = _build_groups(target_layers)
                            bar = Bar(len(target_layers), desc=f"compare_weights:{Path(ckpt).stem}")
                            try:
                                with torch.inference_mode():
                                    for _canon, group_layers in groups:
                                        h_gpu = None
                                        if H is not None:
                                            in_h = next(
                                                (
                                                    h_key_by_canon.get(lyr)
                                                    for lyr in group_layers
                                                    if h_key_by_canon.get(lyr)
                                                ),
                                                None,
                                            )
                                            if in_h is not None:
                                                h_gpu = H.get_on_device(in_h, device)
                                                if h_gpu is not None:
                                                    h_gpu = h_gpu.float()
                                        for layer in group_layers:
                                            mod = matched_mods[layer]
                                            orig_layer = canon_to_orig[layer]
                                            w_orig = orig.get_on_device(f"{orig_layer}.weight", device).float()
                                            k_dim = int(w_orig.shape[1])
                                            has_h = (
                                                h_gpu is not None
                                                and H is not None
                                                and h_key_by_canon.get(layer) is not None
                                            )
                                            if has_h:
                                                prod_orig = (
                                                    h_gpu.matmul_right(w_orig)
                                                    if hasattr(h_gpu, "matmul_right")
                                                    else (w_orig @ h_gpu)
                                                )
                                                base = float((prod_orig * w_orig).sum())
                                            else:
                                                base = None

                                            bar.set_desc(f"{Path(ckpt).stem}/{layer}")
                                            wq, deq_err, kept_flag = _extract_module_weight(mod, device)
                                            row = _score_one_layer(
                                                w_orig, wq, deq_err, kept_flag, layer, k_dim, h_gpu, has_h, base
                                            )
                                            per_ckpt[ckpt].append(row)
                                            if wq is not None:
                                                del wq
                                            del w_orig
                                            bar.step()
                                        if h_gpu is not None:
                                            del h_gpu
                            finally:
                                bar.close()
                        except Exception as exc:
                            skipped_ckpts[ckpt] = f"custom loader failed: {type(exc).__name__}: {exc}"
                        finally:
                            if patcher is not None:
                                del patcher
                            try:
                                env.unload()
                            except Exception:
                                pass
                            gc.collect()
                            if device.type == "cuda":
                                torch.cuda.empty_cache()
    finally:
        orig.close()
        for _, src in native_srcs:
            src.close()
        if H is not None and hasattr(H, "close"):
            H.close()
        if device.type == "cuda":
            torch.cuda.empty_cache()

    json_out: dict = {
        "orig": str(orig_path),
        "bundle": str(bundle_path) if bundle_path else None,
    }
    for ckpt in ckpts:
        if ckpt in skipped_ckpts:
            reason = skipped_ckpts[ckpt]
            print(f"{ckpt}\n  skipped: {reason}")
            entry = {
                "layers": 0,
                "kept": 0,
                "scored": 0,
                "mean_sqnr_db": None,
                "median_sqnr_db": None,
                "min_sqnr_db": None,
                "mean_rel_l2": None,
                "max_abs": None,
                "mean_cos_sim": None,
                "unsupported_reason": reason,
                "per_layer": [],
            }
            if ckpt in loader_ids:
                entry["loader"] = loader_ids[ckpt]
            json_out[ckpt] = entry
            continue
        rows = per_ckpt[ckpt]
        if not rows:
            print(f"{ckpt}: no comparable layers")
            continue
        scored_rows = [r for r in rows if r["dequant_error"] is None]
        kept_n = sum(1 for r in rows if r["kept"])
        sqnrs = [r["sqnr_db"] for r in scored_rows if r["sqnr_db"] is not None]
        rels = [r["rel_l2"] for r in scored_rows if r["rel_l2"] is not None]
        maxabs = [r["max_abs"] for r in scored_rows if r["max_abs"] is not None]
        coss = [r["cos_sim"] for r in scored_rows if r["cos_sim"] is not None]

        entry = {
            "layers": len(rows),
            "kept": kept_n,
            "scored": len(scored_rows),
            "mean_sqnr_db": _stat(sqnrs, lambda t: t.mean()),
            "median_sqnr_db": _stat(sqnrs, lambda t: t.median()),
            "min_sqnr_db": _stat(sqnrs, lambda t: t.min()),
            "mean_rel_l2": _stat(rels, lambda t: t.mean()),
            "max_abs": _stat(maxabs, lambda t: t.max()),
            "mean_cos_sim": _stat(coss, lambda t: t.mean()),
        }
        if ckpt in loader_ids:
            entry["loader"] = loader_ids[ckpt]
        if H is not None:
            nmses = [r["nmse"] for r in rows if r["nmse"] is not None]
            if nmses:
                vals = torch.tensor(nmses, dtype=torch.float64)
                w_errs = vals.clamp_min(0.0).sqrt()
                by_k: dict[int, list[float]] = {}
                for r in rows:
                    if r["nmse"] is not None:
                        by_k.setdefault(r["k"], []).append(r["nmse"])
                entry.update({
                    "mean_nmse": float(vals.mean()),
                    "median_nmse": float(vals.median()),
                    "max_nmse": float(vals.max()),
                    "mean_w_err": float(w_errs.mean()),
                    "by_k": {
                        str(k): float(torch.tensor(v, dtype=torch.float64).mean())
                        for k, v in sorted(by_k.items())
                    },
                })

        parts = [f"layers={len(rows)}", f"kept={kept_n}", f"scored={len(scored_rows)}"]
        if entry["mean_sqnr_db"] is not None:
            parts.append(f"mean_sqnr={entry['mean_sqnr_db']:.2f}dB")
            parts.append(f"min_sqnr={entry['min_sqnr_db']:.2f}dB")
        if entry["mean_rel_l2"] is not None:
            parts.append(f"mean_rel_l2={entry['mean_rel_l2']:.3e}")
        if entry["max_abs"] is not None:
            parts.append(f"max_abs={entry['max_abs']:.3e}")
        if entry["mean_cos_sim"] is not None:
            parts.append(f"mean_cos={entry['mean_cos_sim']:.6f}")
        if "mean_nmse" in entry:
            parts.append(f"mean_nmse={entry['mean_nmse']:.3e}")
            parts.append(f"median={entry['median_nmse']:.3e}")
            parts.append(f"max={entry['max_nmse']:.3e}")
            parts.append(f"mean_w_err={entry['mean_w_err']*100:.2f}%")
        print(f"{ckpt}\n  " + " ".join(parts))
        if "by_k" in entry:
            detail = " ".join(f"K{k}={v:.2e}" for k, v in entry["by_k"].items())
            print(f"  {detail}")
        if args.worst > 0:
            if "mean_nmse" in entry:
                worst = sorted(
                    [r for r in rows if r["nmse"] is not None], key=lambda r: r["nmse"], reverse=True
                )
                for r in worst[: args.worst]:
                    print(
                        f"    worst {r['layer']}: nmse={r['nmse']:.3e} "
                        f"(w_err={math.sqrt(max(0.0, r['nmse']))*100:.2f}%) sqnr={_fmt_sqnr(r['sqnr_db'])}"
                    )
            else:
                worst = sorted(
                    [r for r in rows if r["sqnr_db"] is not None], key=lambda r: r["sqnr_db"]
                )
                for r in worst[: args.worst]:
                    print(
                        f"    worst {r['layer']}: sqnr={r['sqnr_db']:.2f}dB "
                        f"rel_l2={r['rel_l2']:.3e} max_abs={r['max_abs']:.3e}"
                    )
        errs = [r for r in rows if r["dequant_error"]]
        if errs:
            print(
                f"  {len(errs)} layer(s) could not be dequantized "
                f"(e.g. {errs[0]['layer']}: {errs[0]['dequant_error']})"
            )
        entry["per_layer"] = rows
        json_out[ckpt] = entry

    if args.json:
        from ditquant.safetensors_meta import sanitize_json

        Path(args.json).parent.mkdir(parents=True, exist_ok=True)
        Path(args.json).write_text(
            json.dumps(sanitize_json(json_out), indent=2, allow_nan=False), encoding="utf-8"
        )
        print(f"\nwrote {args.json}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
