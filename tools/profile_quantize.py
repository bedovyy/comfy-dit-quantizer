#!/usr/bin/env python
"""Where does quantization time actually go?

Breaks a layer's cost into the four things it does (grid fit, rotation, Hessian
inverse, column loop) and reports GPU utilization during the loop. Run it with
the shapes of the real layers so the answer is about this model, not a toy.

    python tools/profile_quantize.py --sizes 2048x2048 --layers 10
    python tools/profile_quantize.py --config configs/my.yaml --layer blocks.01.q_proj

With `--config` the algorithm, scale, block and the algorithm's knobs come from
the config. The format and the scale are per-rule, so a config that overrides
them per rule needs `--layer`: without it only the top-level values are known,
and the format is inferred when the whole config quantizes one.

On CUDA the column loop dispatches fused Triton block kernels (set
`DITQUANT_DISABLE_TRITON=1` to profile the PyTorch per-column fallback);
the utilization number distinguishes dispatch-bound from compute-bound runs.
"""
from __future__ import annotations

import argparse
import subprocess
import sys
import time
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from ditquant.ptq.progress import Bar  # noqa: E402


def gpu_util() -> str:
    try:
        out = subprocess.run(
            ["nvidia-smi", "--query-gpu=utilization.gpu,memory.used", "--format=csv,noheader"],
            capture_output=True,
            text=True,
            timeout=5,
        )
        return out.stdout.strip().splitlines()[0]
    except Exception:
        return "n/a"


def timeit(fn, *, sync=True):
    if sync and torch.cuda.is_available():
        torch.cuda.synchronize()
    t0 = time.perf_counter()
    out = fn()
    if sync and torch.cuda.is_available():
        torch.cuda.synchronize()
    return time.perf_counter() - t0, out


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--sizes", default="2048x2048", help="out x in, e.g. 2048x2048")
    ap.add_argument("--layers", type=int, default=1, help="how many layers to time")
    ap.add_argument("--config", help="take the settings from this config")
    ap.add_argument(
        "--layer",
        help="resolve this layer's format, scale and algorithm from --config; "
             "needed when the rules override them",
    )
    ap.add_argument("--algorithm", help="override the config's algorithm (default gptq)")
    ap.add_argument("--scale", help="override the config's scale (default amax)")
    ap.add_argument("--block", type=int, help="override the config's block (default 128)")
    ap.add_argument("--policy", help="quant format to time (default int8_tensorwise)")
    args = ap.parse_args(argv)

    # Profiling the wrong path is worse than not profiling, so the settings come
    # from the same config the build reads -- including the format and the
    # algorithm knobs, which change both the cost and the code that runs.
    policy, algo, scale = "int8_tensorwise", "gptq", "amax"
    options: dict = {}
    knobs = {"block": 128, "damp": 0.01, "alpha": 0.25,
             "carry": True, "actorder": False, "trust": True}
    if args.layer and not args.config:
        ap.error("--layer names a layer of --config; give both or neither")
    if args.config:
        from ditquant.config import calibration_settings
        from ditquant.config import load as load_config

        loaded = load_config(args.config)
        cal = calibration_settings(loaded)
        algo, scale = loaded.algorithm, loaded.scale
        knobs = {
            "block": int(cal["block"]), "damp": float(cal["damp"]),
            "alpha": float(cal["alpha"]), "carry": bool(cal["carry"]),
            "actorder": bool(cal["actorder"]), "trust": bool(cal["trust"]),
        }
        if args.layer:
            from ditquant.policy import Plan

            qtype, resolved, _ = Plan(loaded).resolve(args.layer)
            if qtype is None or resolved is None:
                raise SystemExit(f"{args.layer}: this config keeps the layer as it is")
            policy, algo, scale = qtype.name, resolved.algorithm, resolved.scale
            options = dict(resolved.options)
        elif not args.policy:
            # One format in the whole config means there is no ambiguity about
            # what to time; more than one -- or rules that override the scale,
            # the algorithm or its options -- and the caller has to name a layer.
            if any(r.scale or r.algorithm or r.options for r in loaded.rules):
                raise SystemExit(
                    f"{args.config} overrides scale/algorithm per rule; "
                    "name --layer so the profile matches the layer you mean"
                )
            formats = {r.policy for r in loaded.rules if r.policy} | {loaded.default}
            formats -= {"keep", "drop", "error"}
            if len(formats) == 1:
                policy = formats.pop()
            elif formats:
                raise SystemExit(
                    f"{args.config} quantizes {', '.join(sorted(formats))}; "
                    "name --layer (or --policy) so the profile matches one of them"
                )
    policy = args.policy or policy
    algo = args.algorithm or algo
    scale = args.scale or scale
    if args.block is not None:
        knobs["block"] = args.block
    if algo == "rtn":
        raise SystemExit("rtn has no algorithm loop to time; name gptq or ldlq")
    if algo == "gptaq":
        raise SystemExit(
            "gptaq needs the delta cross-product (needs = hessian + delta), which "
            "comes from full-precision activations; this tool only has w and H. "
            "Time gptq or ldlq instead, or run a real build."
        )

    from ditquant.ptq import algo as algos
    from ditquant.quant_type import get as get_type
    from ditquant.quant_type.base import QuantContext

    out_dim, in_dim = (int(v) for v in args.sizes.split("x"))
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    qt = get_type(policy)
    if qt.algo_block:
        # Same clamp as the pipeline: the error feedback stays inside one group.
        knobs["block"] = min(knobs["block"], qt.algo_block)
    print(
        f"device={device} shape={out_dim}x{in_dim} layers={args.layers} "
        f"policy={policy} algo={algo} scale={scale} " +
        " ".join(f"{k}={v}" for k, v in knobs.items())
    )
    print(f"gpu at start: {gpu_util()}")

    ctx = QuantContext(scale=scale, algorithm=algo, options=options)
    has_rot = qt.rotation_block_size(ctx) is not None or qt.rotation(in_dim, ctx) is not None

    totals = {"freeze": 0.0, "rotation": 0.0, "inverse": 0.0, "loop": 0.0}
    bar = Bar(args.layers, desc="layers")
    try:
        for i in range(args.layers):
            bar.set_desc(f"layer {i} {out_dim}x{in_dim}")
            g = torch.Generator(device="cpu").manual_seed(i)
            w = (torch.randn(out_dim, in_dim, generator=g) * 0.02).to(device, torch.bfloat16)
            x = torch.randn(4096, in_dim, generator=g).to(device, torch.bfloat16)
            # Keep H on the device: the pipeline hands `algorithm.prepare` a
            # tensor that is already there, and the round trip to the host only
            # makes the profile slower than the real build.
            H = x.T.float() @ x.float()

            if qt.freeze_needs_unrotated:
                dt, grid = timeit(lambda w=w: qt.freeze(w, ctx))
                totals["freeze"] += dt
                dt, (wr, Hr) = timeit(
                    lambda w=w, H=H: (
                        (qt.rotate_weight(w, ctx), qt.rotate_matrix(H, ctx))
                        if has_rot
                        else (w, H)
                    )
                )
                totals["rotation"] += dt
            else:
                dt, (wr, Hr) = timeit(
                    lambda w=w, H=H: (
                        (qt.rotate_weight(w, ctx), qt.rotate_matrix(H, ctx))
                        if has_rot
                        else (w, H)
                    )
                )
                totals["rotation"] += dt
                dt, grid = timeit(lambda wr=wr: qt.freeze(wr, ctx, rotated=True))
                totals["freeze"] += dt

            algorithm = algos.get(algo, **knobs)
            dt, state = timeit(lambda algorithm=algorithm, wr=wr, Hr=Hr: algorithm.prepare(wr, Hr))
            totals["inverse"] += dt

            dt, _ = timeit(
                lambda algorithm=algorithm, wr=wr, grid=grid, state=state: algorithm.run(
                    wr, grid, qt, state
                )
            )
            totals["loop"] += dt
            bar.write(f"  layer {i}: loop {dt:6.2f}s   gpu {gpu_util()}")
            bar.step()
    finally:
        bar.close()

    print("\nper layer (s):")
    for k, v in totals.items():
        print(f"  {k:9s} {v / args.layers:6.3f}")
    print(f"  {'total':9s} {sum(totals.values()) / args.layers:6.3f}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
