"""Command line entry point."""
from __future__ import annotations

import argparse
import dataclasses
import json
import sys

from . import __version__
from . import config as cfgmod
from . import paths as pathsmod
from .config import ConfigError
from .quant_type import UnsupportedError
from .quant_type import get as get_type
from .quant_type import names as type_names


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        prog="quantize.py",
        description="Quantize a ComfyUI diffusion model for comfy_kitchen kernels.",
    )
    p.add_argument("paths", nargs="+", metavar="[CONFIG] SRC... DST")
    p.add_argument("--policy", help=f"quantize everything with one policy ({', '.join(type_names())})")
    p.add_argument("-m", "--scale", "--method", dest="scale", help="amax|mse|percentile|none")
    p.add_argument("-a", "--algorithm", help="rtn|gptq")
    p.add_argument("-d", "--downcast-fp32", dest="downcast", help="bf16|fp16")
    p.add_argument("--requantize", action="store_true", help="source is already quantized")
    p.add_argument("--calibrate-only", action="store_true", help="collect Hessians and exit")
    p.add_argument(
        "--sequential",
        action="store_true",
        help="quantize block by block, calibrating each on the blocks already quantized",
    )
    p.add_argument(
        "--per-block",
        type=int,
        default=2,
        metavar="N",
        help="prompts per block for --sequential (default 2)",
    )
    p.add_argument("--hessian-load", metavar="DIR", help="reuse a calibration bundle")
    p.add_argument(
        "--actorder",
        action=argparse.BooleanOptionalAction,
        default=None,
        help="Hessian-ordered columns (overrides calibration.actorder)",
    )
    p.add_argument("--prompts", metavar="FILE", help="calibration prompts (overrides calibration.prompts)")
    p.add_argument("--calib-steps", type=int, metavar="N", help="calibration sampling steps")
    p.add_argument("--calib-resolution", type=int, metavar="N", help="calibration resolution in px")
    p.add_argument("--clip", metavar="FILE", help="text encoder (overrides calibration.clip.path)")
    p.add_argument("--clip-type", metavar="TYPE", help="ComfyUI CLIP type, e.g. flux2")
    p.add_argument("--comfyui", metavar="DIR", help="ComfyUI checkout (overrides calibration.comfyui_path)")
    p.add_argument(
        "--hessian-dtype",
        choices=["fp32", "fp16"],
        help="bundle storage for --calibrate-only; fp16 halves the file (default)",
    )
    p.add_argument(
        "-g",
        "--calibration-groups",
        type=int,
        metavar="N",
        help="split calibration into N passes; default auto when the Hessians do not fit in RAM",
    )
    p.add_argument("--metrics", default="summary", choices=["summary", "layer", "off"])
    p.add_argument("--fail-under", metavar="KEY=VALUE", help="e.g. sqnr=30")
    p.add_argument("--dump-resolved-config", metavar="FILE")
    p.add_argument(
        "--metrics-json", metavar="FILE",
        help="per-layer metrics as JSON; the input to a keep-list decision",
    )
    p.add_argument("--validate-only", action="store_true")
    p.add_argument("--verify", action="store_true")
    p.add_argument("-q", "--quiet", action="store_true")
    p.add_argument("-v", "--verbose", action="store_true")
    p.add_argument("-t", "--test", action="store_true", help="quantize a synthetic tensor")
    p.add_argument("--version", action="version", version=f"%(prog)s {__version__}")
    return p


def _calibration_overrides(cfg, args):
    """Merge command-line calibration flags over the config's own block."""
    cal = dict(cfg.calibration or {})
    before = dict(cal)
    if args.calib_steps is not None:
        cal["steps"] = args.calib_steps
    if args.calib_resolution is not None:
        cal["resolution"] = args.calib_resolution
    if args.prompts:
        cal["prompts"] = args.prompts
    if args.comfyui:
        cal["comfyui_path"] = args.comfyui
    if args.actorder is not None:
        cal["actorder"] = args.actorder
    if args.clip or args.clip_type:
        clip = dict(cal.get("clip") or {})
        if args.clip:
            clip["path"] = args.clip
        if args.clip_type:
            clip["type"] = args.clip_type
        cal["clip"] = clip
    return cal if cal != before else None


def _overrides(cfg, args):
    changes = {}
    if args.scale:
        changes["scale"] = args.scale
    if args.algorithm:
        changes["algorithm"] = args.algorithm
    if args.downcast:
        if args.downcast not in cfgmod.DTYPES:
            raise ConfigError(f"--downcast-fp32: {args.downcast!r} not in bf16/fp16")
        changes["downcast_fp32"] = cfgmod.DTYPES[args.downcast]
    cal = _calibration_overrides(cfg, args)
    if cal is not None:
        changes["calibration"] = cal
    if not changes:
        return cfg
    cfg = dataclasses.replace(cfg, **changes)
    for rule in cfg.rules:
        if rule.policy not in cfgmod.DEFAULT:
            get_type(rule.policy).check(cfg.context(rule))
    return cfg


def _load(args):
    paths = list(args.paths)
    if args.policy:
        cfg = cfgmod.single_policy(
            args.policy, args.scale or "amax", args.algorithm or "rtn"
        )
    else:
        cfg = cfgmod.load(paths[0])
        paths = paths[1:]
    cfg = _overrides(cfg, args)
    if len(paths) < 2:
        if args.test or args.validate_only:
            return cfg, [], None
        raise ConfigError("need at least one SRC and one DST")
    comfyui = (cfg.calibration or {}).get("comfyui_path")
    folders = (cfg.calibration or {}).get("folders")
    # Only sources are looked up: the destination does not exist yet.
    srcs = [str(pathsmod.resolve_model(p, comfyui, "diffusion", folders))
            for p in paths[:-1]]
    return cfg, srcs, paths[-1]


def _fail_under(text: str) -> tuple[str, float]:
    key, _, value = text.partition("=")
    if key not in ("sqnr", "cos", "rel_fro", "rel_max"):
        raise ConfigError(f"--fail-under: unknown metric {key!r}")
    return key, float(value)


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    metrics_mode = "layer" if args.verbose else args.metrics
    try:
        cfg, srcs, dst = _load(args)
        fail_under = _fail_under(args.fail_under) if args.fail_under else None
    except (ConfigError, UnsupportedError) as exc:
        if args.validate_only:
            print(json.dumps({"ok": False, "errors": [str(exc)]}))
        else:
            print(f"error: {exc}", file=sys.stderr)
        return 2

    if args.validate_only:
        print(json.dumps({"ok": True, "config": cfg.as_dict()}))
        return 0

    if args.dump_resolved_config and not args.calibrate_only:
        pass  # written by the pipeline once layers are resolved

    try:
        if args.test:
            from .pipeline import self_test

            return self_test(cfg, quiet=args.quiet)
        from .pipeline import run

        return run(
            cfg,
            srcs,
            dst,
            requantize=args.requantize,
            hessian_dir=args.hessian_load,
            hessian_dtype=args.hessian_dtype,
            groups=args.calibration_groups,
            calibrate_only=args.calibrate_only,
            sequential=args.sequential,
            per_block=args.per_block,
            metrics_mode=metrics_mode,
            fail_under=fail_under,
            dump=args.dump_resolved_config,
            metrics_json=args.metrics_json,
            verify=args.verify,
            quiet=args.quiet,
        )
    except (ConfigError, UnsupportedError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2
    except KeyboardInterrupt:
        print("interrupted", file=sys.stderr)
        return 130


if __name__ == "__main__":
    raise SystemExit(main())
