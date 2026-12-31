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

_LEGACY_QUANT_DTYPES = ("float8_e4m3fn", "float8_e5m2", "int8")
_FLOAT8_DTYPES = ("float8_e4m3fn", "float8_e5m2")
_FP_DTYPES = frozenset({"bfloat16", "float16", "float32", "float64"})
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


def _parse_args(argv: list[str] | None):
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("pos", nargs="*", help="ORIG [BUNDLE] CKPT [CKPT...] (legacy positional form)")
    ap.add_argument("--orig", help="original (reference) checkpoint")
    ap.add_argument("--bundle", help="one Hessian bundle file (optional; enables NMSE / w_err)")
    ap.add_argument("--ckpts", nargs="+", help="quantized checkpoints to score")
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


def main(argv: list[str] | None = None) -> int:
    orig_path, bundle_path, ckpts, args = _parse_args(argv)

    if bundle_path and Path(bundle_path).is_dir():
        raise SystemExit(
            f"{bundle_path}: that is a directory; pass one bundle file from it"
        )

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    H = load_bundle(bundle_path) if bundle_path else None
    orig = Source(orig_path)
    srcs = [(ckpt, Source(ckpt)) for ckpt in ckpts]

    try:
        from tools.inspect_models import align_wrapper_prefixes

        orig_2d_layers: dict[str, str] = {}
        for key in orig.weights():
            if key.endswith(".weight") and len(orig.shape(key)) == 2:
                orig_2d_layers[key[: -len(".weight")]] = key

        ckpt_keys: dict[str, set[str]] = {ckpt: set(src.keys) for ckpt, src in srcs}
        ckpt_raw_layers: list[set[str]] = [
            {k[: -len(".weight")] for k in src.weights() if k.endswith(".weight")}
            for _, src in srcs
        ]
        prefixes = align_wrapper_prefixes([set(orig_2d_layers), *ckpt_raw_layers])
        orig_pref = prefixes[0]

        def _strip(layer_name: str, pref: str) -> str:
            return layer_name[len(pref):] if (pref and layer_name.startswith(pref)) else layer_name

        canon_to_orig: dict[str, str] = {}
        for raw_lyr in orig_2d_layers:
            c = _strip(raw_lyr, orig_pref)
            canon_to_orig.setdefault(c, raw_lyr)

        ckpt_layers: dict[str, dict[str, str]] = {}
        all_target_layers: list[str] = []
        seen_layers: set[str] = set()

        for (ckpt, _src), raw_set, pref in zip(srcs, ckpt_raw_layers, prefixes[1:]):
            mine: dict[str, str] = {}
            for raw_lyr in sorted(raw_set):
                canon = _strip(raw_lyr, pref)
                if canon not in canon_to_orig:
                    continue
                mine.setdefault(canon, raw_lyr)
                if canon not in seen_layers:
                    seen_layers.add(canon)
                    all_target_layers.append(canon)
            ckpt_layers[ckpt] = mine

        def _resolve_h_key(canon: str) -> str | None:
            if H is None:
                return None
            orig_l = canon_to_orig.get(canon)
            if orig_l and orig_l in H:
                return orig_l
            if canon in H:
                return canon
            for ckpt, _ in srcs:
                cand_l = ckpt_layers[ckpt].get(canon)
                if cand_l and cand_l in H:
                    return cand_l
            return None

        if H is not None:
            h_key_by_canon = {c: _resolve_h_key(c) for c in all_target_layers}
            h_targets = [h_key_by_canon[c] or c for c in all_target_layers]
            canon_by_h: dict[str, list[str]] = {}
            for c, hk in zip(all_target_layers, h_targets):
                canon_by_h.setdefault(hk, []).append(c)
            raw_groups = _group_layers_by_canonical(list(dict.fromkeys(h_targets)), H)
            groups = [
                (gcanon, [c for hk in g_hkeys for c in canon_by_h[hk]])
                for gcanon, g_hkeys in raw_groups
            ]
        else:
            h_key_by_canon = {}
            groups = [(layer, [layer]) for layer in all_target_layers]

        per_ckpt: dict[str, list[dict]] = {ckpt: [] for ckpt, _ in srcs}
        total_work = sum(len(v) for v in ckpt_layers.values())
        bar = Bar(total_work, desc="compare_weights")
        try:
            with torch.inference_mode():
                for _canon, group_layers in groups:
                    # Unpack canonical H ONCE directly on GPU for all siblings & checkpoints.
                    h_gpu = None
                    if H is not None:
                        in_h = next((h_key_by_canon.get(lyr) for lyr in group_layers if h_key_by_canon.get(lyr)), None)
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
                            prod_orig = h_gpu.matmul_right(w_orig) if hasattr(h_gpu, "matmul_right") else (w_orig @ h_gpu)
                            base = float((prod_orig * w_orig).sum())
                        else:
                            base = None

                        for ckpt, src in srcs:
                            ckpt_layer = ckpt_layers[ckpt].get(layer)
                            if ckpt_layer is None:
                                continue
                            bar.set_desc(f"{Path(ckpt).stem}/{layer}")
                            wq, deq_err, kept_flag = _load_candidate(src, ckpt_keys[ckpt], ckpt_layer, device)
                            if wq is not None and tuple(wq.shape) != tuple(w_orig.shape):
                                deq_err = f"shape mismatch: ckpt {tuple(wq.shape)} vs orig {tuple(w_orig.shape)}"
                                del wq
                                wq = None
                                kept_flag = False
                            row = {
                                "layer": layer, "k": k_dim, "kept": kept_flag, "exact": False,
                                "sqnr_db": None, "rel_l2": None, "max_abs": None, "cos_sim": None,
                                "nmse": None, "dequant_error": deq_err,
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
                            per_ckpt[ckpt].append(row)
                            if wq is not None:
                                del wq
                            bar.step()
                        del w_orig
                    if h_gpu is not None:
                        del h_gpu
        finally:
            bar.close()
    finally:
        orig.close()
        for _, src in srcs:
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

        entry: dict = {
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
