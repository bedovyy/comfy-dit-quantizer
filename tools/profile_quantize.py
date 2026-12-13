#!/usr/bin/env python
"""Where does quantization time actually go?

Breaks a layer's cost into the four things it does (grid fit, rotation, Hessian
inverse, column loop) and reports GPU utilization during the loop. Run it with
the shapes of the real layers so the answer is about this model, not a toy.

    python tools/profile_quantize.py --sizes 2048x2048 --layers 10

The loop is the one that looks suspicious: it is a Python `for` over columns,
each column a handful of separate torch calls, so it can be dispatch-bound while
the GPU sits idle. The utilization number is what tells them apart.
"""
from __future__ import annotations

import argparse
import subprocess
import time

import torch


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


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--sizes", default="2048x2048", help="out x in, e.g. 2048x2048")
    ap.add_argument("--layers", type=int, default=1, help="how many layers to time")
    ap.add_argument("--block", type=int, default=128)
    ap.add_argument("--algo", default="gptq")
    args = ap.parse_args()

    from ditquant.ptq import algo as algos
    from ditquant.quant_type import get as get_type
    from ditquant.quant_type.base import QuantContext

    out_dim, in_dim = (int(v) for v in args.sizes.split("x"))
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"device={device} shape={out_dim}x{in_dim} layers={args.layers} algo={args.algo}")
    print(f"gpu at start: {gpu_util()}")

    ctx = QuantContext(scale="amax", algorithm=args.algo)
    qt = get_type("int8_convrot")
    a = qt.rotation(in_dim, ctx).to(device)

    totals = {"freeze": 0.0, "rotation": 0.0, "inverse": 0.0, "loop": 0.0}
    for i in range(args.layers):
        g = torch.Generator(device="cpu").manual_seed(i)
        w = (torch.randn(out_dim, in_dim, generator=g) * 0.02).to(device, torch.bfloat16)
        x = torch.randn(4096, in_dim, generator=g).to(device, torch.bfloat16)
        H = (x.T.float() @ x.float()).cpu()

        dt, _ = timeit(lambda w=w: qt.freeze(w, ctx))
        totals["freeze"] += dt

        dt, _ = timeit(lambda: qt.rotation(in_dim, ctx))
        totals["rotation"] += dt

        wr = w @ a.to(w.dtype)
        Hr = (a.T.float() @ H.to(device) @ a.float()).cpu()

        algorithm = algos.get(args.algo, block=args.block)
        dt, state = timeit(lambda algorithm=algorithm, wr=wr, Hr=Hr: algorithm.prepare(wr, Hr.to(device)))
        totals["inverse"] += dt

        dt, _ = timeit(
            lambda algorithm=algorithm, wr=wr, w=w, state=state: algorithm.run(
                wr, qt.freeze(w, ctx), qt, state
            )
        )
        totals["loop"] += dt
        print(f"  layer {i}: loop {dt:6.2f}s   gpu {gpu_util()}")

    print("\nper layer (s):")
    for k, v in totals.items():
        print(f"  {k:9s} {v / args.layers:6.3f}")
    print(f"  {'total':9s} {sum(totals.values()) / args.layers:6.3f}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
