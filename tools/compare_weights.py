#!/usr/bin/env python3
"""Compare quantized checkpoints against the original with the GPTQ objective.

NMSE = Tr(dW H dW^T) / Tr(W H W^T), computed per layer from the calibration
bundle. This is the error GPTQ/LDLQ actually minimizes; weight-space SQNR is not.

usage: python tools/compare_weights.py ORIG BUNDLE CKPT [CKPT...]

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

from ditquant.cuda_env import configure_cuda_allocator  # noqa: E402

configure_cuda_allocator()

import torch  # noqa: E402

from ditquant.ptq.hessian import load_bundle  # noqa: E402
from ditquant.ptq.progress import Bar  # noqa: E402
from ditquant.source import Source  # noqa: E402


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


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("orig", help="original checkpoint")
    ap.add_argument("bundle", help="one Hessian bundle file from the calibration cache")
    ap.add_argument("ckpts", nargs="+", help="quantized checkpoints to score")
    ap.add_argument("--worst", type=int, default=5, help="show worst N layers per checkpoint (0 to hide)")
    ap.add_argument("--json", metavar="FILE", help="write full per-layer results JSON here")
    args = ap.parse_args(argv)

    if Path(args.bundle).is_dir():
        raise SystemExit(
            f"{args.bundle}: that is a directory; pass one bundle file from it"
        )

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    H = load_bundle(args.bundle)
    orig = Source(args.orig)
    srcs = [(ckpt, Source(ckpt)) for ckpt in args.ckpts]

    try:
        # Union of comparable 2-D weights present in H and in at least one checkpoint.
        orig_weight_keys = {k for k in orig.weights() if k.endswith(".weight")}
        ckpt_layers: dict[str, set[str]] = {}
        kept_counts: dict[str, int] = {}
        all_target_layers: list[str] = []
        seen_layers: set[str] = set()

        for ckpt, src in srcs:
            mine: set[str] = set()
            kept = 0
            for key in src.weights():
                if not key.endswith(".weight") or key not in orig_weight_keys:
                    continue
                layer = key[: -len(".weight")]
                if layer not in src.conf:
                    kept += 1
                if layer in H and len(orig.shape(key)) == 2:
                    mine.add(layer)
                    if layer not in seen_layers:
                        seen_layers.add(layer)
                        all_target_layers.append(layer)
            ckpt_layers[ckpt] = mine
            kept_counts[ckpt] = kept

        groups = _group_layers_by_canonical(all_target_layers, H)
        per_ckpt: dict[str, list[tuple[str, int, float]]] = {ckpt: [] for ckpt, _ in srcs}

        total_work = sum(len(v) for v in ckpt_layers.values())
        bar = Bar(total_work, desc="compare_weights")
        try:
            with torch.inference_mode():
                for _canon, group_layers in groups:
                    # Unpack canonical H ONCE directly on GPU for all siblings & checkpoints.
                    first = group_layers[0]
                    if hasattr(H, "get_on_device"):
                        h_gpu = H.get_on_device(first, device).float()
                    else:
                        h_gpu = H[first].to(device=device, dtype=torch.float32)

                    for layer in group_layers:
                        key = f"{layer}.weight"
                        w_orig = orig.get_on_device(key, device).float()
                        base = float((w_orig @ h_gpu * w_orig).sum())
                        k_dim = int(w_orig.shape[1])

                        for ckpt, src in srcs:
                            if layer not in ckpt_layers[ckpt]:
                                continue
                            bar.set_desc(f"{Path(ckpt).stem}/{layer}")
                            if layer in src.conf:
                                wq = src.dequantize(layer, device=device).to(
                                    device=device, dtype=torch.float32, non_blocking=True
                                )
                            else:
                                wq = src.get_on_device(key, device).float()
                            if base <= 0.0:
                                val = 0.0
                            else:
                                d = w_orig - wq
                                val = float((d @ h_gpu * d).sum()) / base
                                del d
                            per_ckpt[ckpt].append((layer, k_dim, val))
                            del wq
                            bar.step()
                        del w_orig
                    del h_gpu
        finally:
            bar.close()
    finally:
        orig.close()
        for _, src in srcs:
            src.close()
        if hasattr(H, "close"):
            H.close()
        if device.type == "cuda":
            torch.cuda.empty_cache()

    json_out: dict[str, dict] = {}
    for ckpt in args.ckpts:
        rows = per_ckpt[ckpt]
        if not rows:
            print(f"{ckpt}: no comparable layers")
            continue
        vals = torch.tensor([r[2] for r in rows], dtype=torch.float64)
        w_errs = vals.clamp_min(0.0).sqrt()
        by_k: dict[int, list[float]] = {}
        for _, k, v in rows:
            by_k.setdefault(k, []).append(v)
        detail = " ".join(
            f"K{k}={torch.tensor(v).mean():.2e}" for k, v in sorted(by_k.items())
        )
        print(
            f"{ckpt}\n  layers={len(rows)} kept={kept_counts[ckpt]} "
            f"mean_nmse={vals.mean():.3e} median={vals.median():.3e} max={vals.max():.3e} "
            f"mean_w_err={w_errs.mean()*100:.2f}%\n  {detail}"
        )
        worst = sorted(rows, key=lambda r: r[2], reverse=True)
        if args.worst > 0:
            for lname, _, v in worst[: args.worst]:
                print(f"    worst {lname}: nmse={v:.3e} (w_err={math.sqrt(max(0.0, v))*100:.2f}%)")
        json_out[ckpt] = {
            "layers": len(rows),
            "kept": kept_counts[ckpt],
            "mean_nmse": float(vals.mean()),
            "median_nmse": float(vals.median()),
            "max_nmse": float(vals.max()),
            "mean_w_err": float(w_errs.mean()),
            "by_k": {str(k): float(torch.tensor(v).mean()) for k, v in sorted(by_k.items())},
            "per_layer": [{"layer": n, "k": k, "nmse": v} for n, k, v in rows],
        }

    if args.json:
        Path(args.json).parent.mkdir(parents=True, exist_ok=True)
        Path(args.json).write_text(json.dumps(json_out, indent=2), encoding="utf-8")
        print(f"\nwrote {args.json}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
