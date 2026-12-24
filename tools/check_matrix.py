#!/usr/bin/env python
"""Cross-check every quant format against every algorithm, scale and rotation.

Small tensors, no model, no calibration: the point is to see that each
(format, algorithm, scale) triple runs, that the packed form round-trips, and
what error it lands at. Anything left unset means "all".

    python tools/check_matrix.py --help
    python tools/check_matrix.py                       # everything
    python tools/check_matrix.py --type int8           # algorithm/scale/rot all
    python tools/check_matrix.py --type w4a4,asym_w4a8_int8 --algo gptq,ldlq --scale amax

Calibration knobs default to the pipeline's own (`config.CALIBRATION_DEFAULTS`);
--no-carry, --actorder, --refit-channel and --alpha compare the variants.
"""
from __future__ import annotations

import argparse
import json
import pathlib
import sys
import types

import torch

# Run as a script from anywhere: the package lives one level up.
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))

from ditquant.pipeline import _quantize  # noqa: E402
from ditquant.quant_type import get as get_type  # noqa: E402
from ditquant.quant_type import names  # noqa: E402
from ditquant.quant_type.base import QuantContext, UnsupportedError  # noqa: E402

ALGOS = ["rtn", "gptq", "ldlq", "gptaq"]
SCALES = ["amax", "percentile", "mse"]
ROTS = ["none", "convrot"]
DEFAULT_SHAPE = (64, 512)


def _our_types() -> list[str]:
    """Formats this repo can produce. Offline-only layouts are loadable but not
    writable, so they are not part of the matrix."""
    out = []
    for n in names():
        t = get_type(n)
        if type(t).__module__.startswith("ditquant.quant_type") and not getattr(t, "offline", False):
            out.append(n)
    return sorted(out)


def _rot_of(qtype) -> str:
    try:
        a = qtype.rotation(512, QuantContext())
    except Exception:
        return "convrot"  # declares a rotation but needs its own size; still rotated
    return "none" if a is None else "convrot"


def _matches(value: str, wanted: list[str] | None) -> bool:
    if not wanted:
        return True
    v = value.lower()
    return any(w.lower() in v for w in wanted)


def _case(shape, seed=0):
    n, k = shape
    g = torch.Generator().manual_seed(seed)
    w = (torch.randn(n, k, generator=g) * 0.05).to(torch.bfloat16)
    x = torch.randn(4 * k, k, generator=g)
    xt = x + torch.randn(4 * k, k, generator=g) * 0.05
    return w, xt.T @ xt, (x - xt).T @ xt


def _cfg(args) -> types.SimpleNamespace:
    """The pipeline's calibration defaults, with the matrix flags on top."""
    return types.SimpleNamespace(
        calibration={
            "ptq": {
                "carry": bool(args.carry),
                "actorder": bool(args.actorder),
                "refit_channel": bool(args.refit_channel),
            },
            "gptaq": {
                "alpha": float(args.alpha),
            },
        }
    )


def _metrics(w, wq):
    wf, qf = w.float(), wq.float()
    err = (wf - qf).norm()
    rel = float(err / wf.norm())
    sqnr = float(20.0 * torch.log10(wf.norm() / err.clamp_min(1e-30)))
    cos = float(torch.nn.functional.cosine_similarity(wf.flatten(), qf.flatten(), dim=0))
    return rel, sqnr, cos


def _h_rel(w, wq, H):
    """Relative error in the calibration metric.

    This is the objective the GPTQ family actually minimises, so it is the only
    column in which a loop can be seen to help: the plain L2 error usually gets
    worse, because the loop spends it to cancel the output error.
    """
    wf, qf = w.float().cuda(), wq.float().cuda()
    d = qf - wf
    Hc = H.float()
    num = torch.einsum("ij,jk,ik->", d, Hc, d)
    den = torch.einsum("ij,jk,ik->", wf, Hc, wf)
    return float((num / den.clamp_min(1e-30)).sqrt())


def _format_ok(qtype, qt) -> str:
    """The packed form must be describable and reloadable as the same thing."""
    try:
        conf = qtype.comfy_conf(qt)
        sd = qtype.state_dict(qt) if hasattr(qtype, "state_dict") else {}
        if not conf.get("format"):
            return "no format"
        if not sd:
            return "no tensors"
        return "ok"
    except Exception as exc:  # noqa: BLE001 - reported, not raised
        return f"{type(exc).__name__}"


def run(args) -> dict:
    shape = tuple(int(v) for v in args.shape.split(","))
    types_wanted = args.type.split(",") if args.type else None
    algos = [a for a in ALGOS if _matches(a, args.algo.split(",") if args.algo else None)]
    scales = [s for s in SCALES if _matches(s, args.scale.split(",") if args.scale else None)]
    rots = [r for r in ROTS if _matches(r, args.rot.split(",") if args.rot else None)]

    rows, errors = [], []
    for name in _our_types():
        if not _matches(name, types_wanted):
            continue
        qtype = get_type(name)
        rot = _rot_of(qtype)
        if rot not in rots:
            continue
        w, H, dXXT = _case(shape)
        wc, Hc, dc = w.cuda(), H.cuda(), dXXT.cuda()
        for scale in scales:
            if scale not in getattr(qtype, "scales", set()):
                continue
            for algo in algos:
                ctx = QuantContext(scale=scale, algorithm=algo)
                key = f"{name}/{algo}/{scale}/{rot}"
                try:
                    extra = {"dXXT": dc} if algo == "gptaq" else None
                    if algo == "rtn":
                        qt = qtype.quantize(wc, ctx)
                    else:
                        qt = _quantize(wc, qtype, ctx, "layer", {"layer": Hc}, _cfg(args), "cuda", True, extra)
                    wq = qt.dequantize().float().cpu()
                    if not torch.isfinite(wq).all():
                        raise RuntimeError("non-finite weights")
                    rel, sqnr, cos = _metrics(w, wq)
                    rows.append(
                        {
                            "key": key,
                            # The objective is in the original basis: the rotated
                            # loop's tr(E_rot H_rot E_rot^T) equals tr(E H E^T).
                            "h_rel": _h_rel(w, wq, Hc),
                            "type": name,
                            "algo": algo,
                            "scale": scale,
                            "rot": rot,
                            "rel": rel,
                            "sqnr": sqnr,
                            "cos": cos,
                            "format": _format_ok(qtype, qt),
                        }
                    )
                except UnsupportedError as exc:
                    rows.append({"key": key, "type": name, "algo": algo, "scale": scale,
                                 "rot": rot, "refused": str(exc)})
                except Exception as exc:  # noqa: BLE001 - collected for the report
                    errors.append({"key": key, "error": f"{type(exc).__name__}: {exc}"})
    return {"shape": list(shape), "rows": rows, "errors": errors}


def _print(result, verbose: bool) -> None:
    rows, errors = result["rows"], result["errors"]
    ok = [r for r in rows if "sqnr" in r]
    refused = [r for r in rows if "refused" in r]

    print(f"\ntensors {result['shape']}  ·  {len(ok)} ran, {len(refused)} refused, {len(errors)} errored\n")
    head = (f"{'format':22s} {'algo':6s} {'scale':11s} {'rot':8s} {'sqnr':>7s} {'rel':>8s} "
            f"{'H-rel':>7s} {'cos':>8s}  fmt")
    print(head)
    print("-" * len(head))
    last = None
    for r in sorted(rows, key=lambda r: (r["type"], r["scale"], r["algo"])):
        if r["type"] != last and last is not None:
            print()
        last = r["type"]
        if "refused" in r:
            print(f"{r['type']:22s} {r['algo']:6s} {r['scale']:11s} {r['rot']:8s} {'--':>7s} "
                  f"{'refused':>8s} {'--':>7s} {'--':>8s}  {r['refused'][:38]}")
            continue
        if r["format"] != "ok" or verbose:
            flag = r["format"] if r["format"] != "ok" else ""
        else:
            flag = ""
        print(f"{r['type']:22s} {r['algo']:6s} {r['scale']:11s} {r['rot']:8s} "
              f"{r['sqnr']:7.2f} {r['rel'] * 100:7.2f}% {r['h_rel'] * 100:6.2f}% "
              f"{r['cos']:8.5f}  {flag}")

    if errors:
        print(f"\n{len(errors)} errors")
        for e in errors:
            print(f"  {e['key']}: {e['error']}")


def main(argv=None) -> int:
    p = argparse.ArgumentParser(
        description="Quantize a small tensor through every format/algorithm/scale.",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog=(
            "supported quant types:\n  " + ", ".join(_our_types()) + "\n\n"
            "supported algorithms:\n  " + ", ".join(ALGOS) + "\n\n"
            "supported scales:\n  amax, percentile (p from the format, 0.99999 or 0.999995), mse\n\n"
            "supported rotations:\n  none, convrot (a property of the format, not a switch)\n\n"
            "Anything omitted means all. Filters match as substrings, comma separated."
        ),
    )
    p.add_argument("--type", help="quant types to include (default all)")
    p.add_argument("--algo", help="algorithms to include (default all)")
    p.add_argument("--scale", help="scales to include (default all)")
    p.add_argument("--rot", help="none|convrot (default all)")
    p.add_argument("--shape", default=f"{DEFAULT_SHAPE[0]},{DEFAULT_SHAPE[1]}", help="N,K")
    p.add_argument("--carry", action=argparse.BooleanOptionalAction, default=True,
                   help="carry the block error into later columns (calibration.ptq.carry; default on)")
    p.add_argument("--actorder", action=argparse.BooleanOptionalAction, default=False,
                   help="Hessian-ordered columns (calibration.ptq.actorder; default off)")
    p.add_argument("--refit-channel", dest="refit_channel",
                   action=argparse.BooleanOptionalAction, default=False,
                   help="refit the per-channel scale after the loop (calibration.ptq.refit_channel; default off)")
    p.add_argument("--alpha", type=float, default=0.25,
                   help="GPTAQ correction strength (calibration.gptaq.alpha; default 0.25)")
    p.add_argument("--json", help="write the full result here")
    p.add_argument("-v", "--verbose", action="store_true")
    args = p.parse_args(argv)

    if not torch.cuda.is_available():
        print("needs cuda: comfy_kitchen's kernels are CUDA only", file=sys.stderr)
        return 2
    result = run(args)
    _print(result, args.verbose)
    if args.json:
        with open(args.json, "w") as f:
            json.dump(result, f, indent=1)
        print(f"\nwrote {args.json}")
    return 1 if result["errors"] else 0


if __name__ == "__main__":
    raise SystemExit(main())
