#!/usr/bin/env python3
"""Per-layer ComfyUI MixedPrecisionOps.Linear microbenchmark across all ditquant formats.

Measures the exact ComfyUI inference path (`comfy.ops.mixed_precision_ops().Linear`,
loaded from `ditquant.quant_type` state dicts) on representative DiT linear shapes
(Anima 1024/1536 and MOSS-Image B=1/CFG=2) so hardware speedups can be compared
apples-to-apples across NVIDIA (Blackwell/Ada/Ampere) and AMD ROCm GPUs.

Example (RTX 3090 / 5090 / R9700):
    python tools/bench_formats.py --comfyui /path/to/ComfyUI --out bench_3090.json --markdown
"""
from __future__ import annotations

import argparse
import json
import logging
import os
import statistics
import sys
from pathlib import Path

_REPO = Path(__file__).resolve().parents[1]
if str(_REPO) not in sys.path:
    sys.path.insert(0, str(_REPO))

import torch

SHAPES: list[tuple[str, int, int, int]] = [
    # Anima Turbo v1.2b (28 blocks)
    ("anima_1024_attn",        4096,  2048, 2048),  # 6/blk (self q,k,v,o + cross q,o)
    ("anima_1024_cross_kv512",  512,  2048, 1024),  # 2/blk (cross k,v @ 512 txt tokens)
    ("anima_1024_cross_kv77",    77,  2048, 1024),  # 2/blk (cross k,v @ 77 txt tokens)
    ("anima_1024_mlp_up",      4096,  8192, 2048),  # 1/blk
    ("anima_1024_mlp_dn",      4096,  2048, 8192),  # 1/blk
    ("anima_adaln_m1",            1,  6144,  256),  # 3/blk (modulation @ M=1)
    ("anima_1536_attn",        9216,  2048, 2048),
    ("anima_1536_mlp_up",      9216,  8192, 2048),
    ("anima_1536_mlp_dn",      9216,  2048, 8192),
    # MossTard / MOSS-Image (42 blocks; B=1 @ 1024 ≈ 4352 tok, B=2 CFG @ 1024 ≈ 8704 tok)
    ("moss_b1_qkv",            4352,  9216, 3072),
    ("moss_b1_o",              4352,  3072, 3072),
    ("moss_b1_up",             4352, 16384, 3072),
    ("moss_b1_dn",             4352,  3072, 8192),
    ("moss_cfg_qkv",           8704,  9216, 3072),
    ("moss_cfg_o",             8704,  3072, 3072),
    ("moss_cfg_up",            8704, 16384, 3072),
    ("moss_cfg_dn",            8704,  3072, 8192),
]

FORMATS: list[tuple[str, str, dict]] = [
    ("bf16",           "bf16",            {}),
    ("fp8_e4m3",       "float8_e4m3fn",   {}),
    ("fp8_e4m3_ins",   "float8_e4m3fn",   {"input_scale": True}),
    ("mxfp8",          "mxfp8",           {}),
    ("int8_convrot",   "int8_tensorwise", {"convrot": True, "convrot_groupsize": 256}),
    ("int8_plain",     "int8_tensorwise", {"convrot": False}),
    ("w6a8_int8",      "w6a8_int8",       {}),
    ("w5a8_int8",      "w5a8_int8",       {}),
    ("asym_w4a8_int8", "asym_w4a8_int8",  {}),
    ("w3a8_int8",      "w3a8_int8",       {}),
    ("convrot_w4a4",   "convrot_w4a4",    {}),
    ("convrot_w4a4_i8","convrot_w4a4",    {"linear_dtype": "int8"}),
    ("nvfp4",          "nvfp4",           {"input_scale": True}),
]

MODELS_SPEC: dict[str, list[tuple[str, int]]] = {
    "anima_1024_28blk": [
        ("anima_1024_attn", 6 * 28),
        ("anima_1024_cross_kv512", 2 * 28),
        ("anima_1024_mlp_up", 1 * 28),
        ("anima_1024_mlp_dn", 1 * 28),
    ],
    "anima_1536_28blk": [
        ("anima_1536_attn", 6 * 28),
        ("anima_1024_cross_kv512", 2 * 28),
        ("anima_1536_mlp_up", 1 * 28),
        ("anima_1536_mlp_dn", 1 * 28),
    ],
    "moss_b1_42blk": [
        ("moss_b1_qkv", 42),
        ("moss_b1_o", 42),
        ("moss_b1_up", 42),
        ("moss_b1_dn", 42),
    ],
    "moss_cfg_42blk": [
        ("moss_cfg_qkv", 42),
        ("moss_cfg_o", 42),
        ("moss_cfg_up", 42),
        ("moss_cfg_dn", 42),
    ],
}


def _build_linear(ops_cls, fmt: str, n: int, k: int, device: torch.device, extra_opts: dict | None = None):
    """Build a ComfyUI MixedPrecisionOps.Linear loaded from ditquant's quantizer."""
    from ditquant.metrics import storage_bits
    from ditquant.quant_type import QuantContext, get as get_qt

    torch.manual_seed(42)
    w = (torch.randn((n, k), device=device, dtype=torch.bfloat16) * 0.04).contiguous()
    lin = ops_cls.Linear(k, n, bias=False, device="cpu", dtype=torch.bfloat16)

    if fmt == "bf16":
        lin.weight = torch.nn.Parameter(w.to(device=device, dtype=torch.bfloat16), requires_grad=False)
        return lin, {"format": "bf16", "bits": 16.0, "layout": "bf16"}

    opts = dict(extra_opts or {})
    qt = get_qt(fmt)
    ctx = QuantContext(scale="amax", algorithm="rtn", options=opts)
    qt.check(ctx)
    if not qt.supports_shape(n, k, ctx):
        raise ValueError(f"shape ({n}, {k}) unsupported for {fmt} ({opts})")

    q = qt.quantize(w, ctx, orig_dtype=torch.bfloat16)
    bits = storage_bits(q, n * k)
    sd = {sk: sv.to(device="cpu") for sk, sv in qt.state_dict(q, "weight").items()}
    if opts.get("input_scale"):
        sd["input_scale"] = torch.tensor(0.05, dtype=torch.float32)
    cq = qt.comfy_conf(q)
    sd["comfy_quant"] = torch.tensor(
        list(json.dumps(cq, separators=(",", ":")).encode("utf-8")),
        dtype=torch.uint8,
    )
    lin.load_state_dict(sd, strict=False)
    lin.to(device=device)
    if hasattr(lin, "weight") and lin.weight is not None and lin.weight.device != device:
        lin.weight = torch.nn.Parameter(lin.weight.to(device), requires_grad=False)
    return lin, {
        "format": fmt,
        "comfy_format": qt.comfy_format,
        "bits": round(bits, 3),
        "layout": str(getattr(lin, "layout_type", None)),
        "opts": opts,
    }


@torch.inference_mode()
def _time_linear(
    lin,
    m: int,
    k: int,
    device: torch.device,
    warmup: int = 8,
    iters: int = 11,
    batch: int = 8,
) -> tuple[float, float]:
    """Return ``(median_ms, iqr_ms)`` for ``lin(x)`` where ``x`` is ``[1, m, k]`` BF16.

    Wraps ``batch`` back-to-back calls inside each CUDA/HIP event pair so
    multi-kernel quantized linears (e.g. ConvRot + GEMM + epilogue) are timed
    in the pipelined regime of real DiT inference rather than paying a
    per-call CPU-sync queue-drain bubble. Pass ``batch=1`` for legacy
    single-sync timing.
    """
    x = (torch.randn((1, m, k), device=device, dtype=torch.bfloat16) * 0.5).contiguous()
    out = lin(x)
    if not torch.isfinite(out).all():
        raise RuntimeError("non-finite output")
    for _ in range(warmup):
        out = lin(x)
    torch.cuda.synchronize(device)

    n_batch = max(1, int(batch))
    times: list[float] = []
    for _ in range(iters):
        ev0 = torch.cuda.Event(enable_timing=True)
        ev1 = torch.cuda.Event(enable_timing=True)
        ev0.record()
        for _ in range(n_batch):
            out = lin(x)
        ev1.record()
        torch.cuda.synchronize(device)
        times.append(ev0.elapsed_time(ev1) / n_batch)
    times.sort()
    med = statistics.median(times)
    q1 = times[len(times) // 4]
    q3 = times[(3 * len(times)) // 4]
    return med, q3 - q1


def _print_markdown(results: dict, active_formats: list[tuple[str, str, dict]]) -> None:
    hdrs = [f[0] for f in active_formats]
    print("\n### Per-Layer Latency (ms, Markdown)\n")
    print("| Shape (`M × K → N`) | " + " | ".join(f"`{h}`" for h in hdrs) + " |")
    print("|---|" + "|".join("---:" for _ in hdrs) + "|")
    for label, entry in results.items():
        m, n, k = entry["M"], entry["N"], entry["K"]
        vals = {h: entry["timings"][h].get("ms") for h in hdrs}
        finite = [v for v in vals.values() if v is not None]
        best = min(finite) if finite else None
        cells = []
        for h in hdrs:
            v = vals[h]
            if v is None:
                cells.append("ERR")
            elif best is not None and abs(v - best) <= 1e-6:
                cells.append(f"**{v:.3f}**")
            else:
                cells.append(f"{v:.3f}")
        print(f"| `{label}` (`{m}×{k}→{n}`) | " + " | ".join(cells) + " |")


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument(
        "--comfyui",
        default=os.environ.get("COMFYUI_PATH", ""),
        help="Path to ComfyUI checkout (default: $COMFYUI_PATH)",
    )
    ap.add_argument("--device", default="cuda:0", help="Target GPU device (default: cuda:0)")
    ap.add_argument("--iters", type=int, default=11, help="Timed batches per shape/format (default: 11)")
    ap.add_argument("--batch", type=int, default=8, help="Back-to-back calls per timed batch (default: 8; 1=single-sync)")
    ap.add_argument("--warmup", type=int, default=8, help="Warmup iterations per shape/format (default: 8)")
    ap.add_argument("--triton", action="store_true", help="Enable comfy_kitchen Triton backend")
    ap.add_argument("--formats", default="", help="Comma-separated subset of format labels to run (default: all)")
    ap.add_argument("--shapes", default="", help="Comma-separated subset of shape labels to run (default: all)")
    ap.add_argument("--markdown", action="store_true", help="Print Markdown latency table at end")
    ap.add_argument("--out", default="", help="Optional JSON output path")
    args = ap.parse_args(argv)

    if not args.comfyui:
        raise SystemExit("error: --comfyui PATH or COMFYUI_PATH is required")
    comfy_path = Path(args.comfyui).expanduser().resolve()
    if not comfy_path.is_dir():
        raise SystemExit(f"error: ComfyUI directory not found: {comfy_path}")

    sys.path.insert(0, str(comfy_path))
    if args.triton:
        import comfy.cli_args

        comfy.cli_args.args.enable_triton_backend = True

    import comfy.ops as comfy_ops
    import comfy.quant_ops as qo
    import comfy_kitchen as ck

    active_formats = FORMATS
    if args.formats.strip():
        want = {x.strip() for x in args.formats.split(",") if x.strip()}
        active_formats = [f for f in FORMATS if f[0] in want]
        if not active_formats:
            raise SystemExit(f"error: no matching formats in {sorted(want)}; valid: {[f[0] for f in FORMATS]}")

    active_shapes = SHAPES
    if args.shapes.strip():
        want_s = {x.strip() for x in args.shapes.split(",") if x.strip()}
        active_shapes = [s for s in SHAPES if s[0] in want_s]
        if not active_shapes:
            raise SystemExit(f"error: no matching shapes in {sorted(want_s)}; valid: {[s[0] for s in SHAPES]}")

    device = torch.device(args.device)
    dev_name = torch.cuda.get_device_name(device)
    dev_cap = torch.cuda.get_device_capability(device)
    hip_ver = getattr(torch.version, "hip", None)
    cuda_ver = getattr(torch.version, "cuda", None)

    backends = {
        k: {"available": v.get("available"), "disabled": v.get("disabled"), "n_caps": len(v.get("capabilities") or ())}
        for k, v in ck.list_backends().items()
    }
    nvfp4_fast = (
        bool(qo.TensorCoreNVFP4Layout.supports_fast_matmul())
        if hasattr(qo.TensorCoreNVFP4Layout, "supports_fast_matmul")
        else None
    )
    mxfp8_fast = (
        bool(qo.TensorCoreMXFP8Layout.supports_fast_matmul())
        if hasattr(qo.TensorCoreMXFP8Layout, "supports_fast_matmul")
        else None
    )
    print(f"GPU: {dev_name} (cap={dev_cap}) | torch={torch.__version__} | cuda={cuda_ver} hip={hip_ver}")
    print(f"Backends: {backends}")
    print(f"fast_matmul: nvfp4={nvfp4_fast}, mxfp8={mxfp8_fast} | timing: iters={args.iters} x batch={args.batch}")

    # Silence repetitive per-call fallback warnings (e.g. FP8/MXFP8 on SM 8.6).
    logging.getLogger("comfy_kitchen.tensor").setLevel(logging.ERROR)

    ops_cls = comfy_ops.mixed_precision_ops()
    results: dict[str, dict] = {}
    meta_bits: dict[str, float] = {}

    for label, m, n, k in active_shapes:
        results[label] = {"M": m, "N": n, "K": k, "timings": {}}
        row_parts = [f"{label:22s} ({m:4d}x{k:4d}->{n:5d})"]
        for fname, fmt, opts in active_formats:
            try:
                lin, info = _build_linear(ops_cls, fmt, n, k, device, opts)
                med, iqr = _time_linear(lin, m, k, device, warmup=args.warmup, iters=args.iters, batch=args.batch)
                results[label]["timings"][fname] = {"ms": round(med, 4), "iqr": round(iqr, 4)}
                if fname not in meta_bits and label == "anima_1024_mlp_up":
                    meta_bits[fname] = info["bits"]
                row_parts.append(f"{fname}={med:.3f}ms")
                del lin
            except Exception as exc:
                results[label]["timings"][fname] = {"error": f"{type(exc).__name__}: {exc}"}
                row_parts.append(f"{fname}=ERR({type(exc).__name__})")
            torch.cuda.empty_cache()
        print(" | ".join(row_parts), flush=True)

    totals: dict[str, dict] = {}
    for mname, items in MODELS_SPEC.items():
        if not all(s in results for s, _ in items):
            continue
        totals[mname] = {}
        bf16_ok = all("ms" in results[s]["timings"].get("bf16", {}) for s, _ in items)
        bf16_tot = sum(results[s]["timings"]["bf16"]["ms"] * cnt for s, cnt in items) if bf16_ok else None
        for fname, _, _ in active_formats:
            if all("ms" in results[s]["timings"].get(fname, {}) for s, _ in items):
                tot = sum(results[s]["timings"][fname]["ms"] * cnt for s, cnt in items)
                totals[mname][fname] = {
                    "ms": round(tot, 2),
                    "vs_bf16": round(bf16_tot / tot, 3) if (bf16_tot and tot > 0) else None,
                }
            else:
                totals[mname][fname] = {"error": "unsupported_shape_or_err"}

    if totals:
        print("\n=== WEIGHTED MODEL GEMM TOTALS (ms/step, speedup vs bf16) ===")
        for mname, d in totals.items():
            print(f"\n[{mname}]")
            for fname, _, _ in active_formats:
                v = d[fname]
                if "ms" in v:
                    sp = f" ({v['vs_bf16']:.2f}x vs bf16)" if v["vs_bf16"] is not None else ""
                    print(f"  {fname:16s}: {v['ms']:7.2f} ms{sp}")
                else:
                    print(f"  {fname:16s}: {v['error']}")

    if args.markdown:
        _print_markdown(results, active_formats)

    if args.out:
        out_obj = {
            "gpu": dev_name,
            "capability": list(dev_cap),
            "torch": torch.__version__,
            "cuda": cuda_ver,
            "hip": hip_ver,
            "backends": backends,
            "fast_matmul": {"nvfp4": nvfp4_fast, "mxfp8": mxfp8_fast},
            "timing": {"iters": args.iters, "batch": args.batch, "warmup": args.warmup},
            "bits_mlp_up": meta_bits,
            "shapes": results,
            "model_totals": totals,
        }
        out_path = Path(args.out)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_text(json.dumps(out_obj, indent=2), encoding="utf-8")
        print(f"\nWrote {out_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
