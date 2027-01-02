"""Command line entry point.

Only `argparse`, the version string and `catalog` are imported at module level:
`--help` and `--version` must work on a machine that has no torch, which is
exactly the machine someone reads the help on before installing anything. The
model stack is imported inside the functions that actually quantize.
"""
from __future__ import annotations

import argparse
import dataclasses
import json
import os
import sys
import textwrap
from pathlib import Path

from . import __version__
from .catalog import ALGORITHMS, DTYPES, POLICIES, SCALES


class _Help(argparse.HelpFormatter):
    """Keep an explicit newline in a help string instead of collapsing it.

    The policy list is the reason: a dozen names on one line wraps into an
    unreadable block, and a line break the author asked for should survive.
    """

    def _split_lines(self, text, width):
        lines = []
        for part in text.split("\n"):
            lines.extend(textwrap.wrap(part, width) or [""])
        return lines


def _choices(names, shown=4):
    """`a | b | c | d | ...` plus a count, so a long list stays one readable line."""
    head = " | ".join(names[:shown])
    if len(names) > shown:
        return f"{head} | ... ({len(names)} total)"
    return head


def _parse_hessian_dtype(value: str) -> str:
    if value == "fp16":
        return "corr16"
    if value in ("fp32", "corr16"):
        return value
    raise argparse.ArgumentTypeError(
        f"invalid choice: {value!r} (choose from 'fp32', 'corr16')"
    )


def _parse_hessian_block(value: str) -> int | str | None:
    from .safetensors_meta import normalize_hessian_block

    try:
        return normalize_hessian_block(value)
    except ValueError as exc:
        raise argparse.ArgumentTypeError(str(exc)) from None


def _parse_hessian_shrinkage(value: str) -> float | str:
    s = value.strip().lower()
    if s == "auto":
        return "auto"
    if s in ("off", "none", "false"):
        return 0.0
    try:
        f = float(s)
    except ValueError:
        raise argparse.ArgumentTypeError(
            f"expected a float in [0, 1] or 'auto', got {value!r}"
        ) from None
    import math

    if not math.isfinite(f) or not (0.0 <= f <= 1.0):
        raise argparse.ArgumentTypeError(
            f"expected a float in [0, 1] or 'auto', got {value!r}"
        )
    return f


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        prog="main.py quantize",
        description="Quantize a ComfyUI diffusion model for comfy_kitchen kernels.",
        formatter_class=_Help,
    )
    p.add_argument(
        "paths",
        nargs="*",
        metavar="[CONFIG] SRC... DST",
        help="config first, then one or more checkpoints to merge and the file "
             "to write; --policy replaces the config, --calibrate-only stops "
             "after SRC",
    )
    p.add_argument(
        "--policy",
        help="quantize everything with one policy, no config needed\n"
             + _choices(POLICIES)
             + "\nsee docs/formats.md for what each one is",
    )
    p.add_argument("-s", "--scale", dest="scale",
                   help=_choices(SCALES, shown=4))
    p.add_argument("-a", "--algorithm", help=_choices(ALGORITHMS, shown=4))
    p.add_argument("-d", "--downcast-fp32", dest="downcast",
                   help=f"cast fp32 weights on the way out ({' | '.join(DTYPES)})")
    p.add_argument("--requantize", action="store_true",
                   help="source is already quantized; rewrite it anyway")
    p.add_argument("--calibrate-only", action="store_true",
                   help="collect Hessians and exit; nothing is written")
    p.add_argument(
        "-m",
        "--mode",
        choices=["sequential", "global"],
        help="how the Hessians are measured: one pass over the clean model, or "
             "block by block on the blocks already quantized (calibration.mode)",
    )
    p.add_argument(
        "--per-block",
        type=int,
        metavar="N",
        help="prompts per block in sequential mode (calibration.sequential.per_block; default: 4; "
             "set null in config for all prompts in the resolved prompt file)",
    )
    p.add_argument(
        "--hessian-dtype",
        type=_parse_hessian_dtype,
        metavar="{fp32,corr16}",
        help="bundle storage dtype: fp32 (default) or corr16 (50%% size, FP32 diag + INT16 corr; legacy 'fp16' maps to corr16)",
    )
    p.add_argument(
        "--hessian-block",
        type=_parse_hessian_block,
        default=argparse.SUPPRESS,
        metavar="N|diag|full",
        help="Hessian structure: 'full' (exact KxK), multiple of 32 >= 32 (e.g. 256 for fast low-VRAM block-diagonal), or 'diag' (1D channel energy only, 0 SYRK, <3 MiB VRAM/disk)",
    )
    p.add_argument(
        "--hessian-shrinkage",
        type=_parse_hessian_shrinkage,
        metavar="F|auto",
        help="off-diagonal Hessian correlation shrinkage in [0, 1] or 'auto' (analytic per-block OAS; default: 0.0; overrides calibration.ptq.hessian_shrinkage)",
    )
    p.add_argument(
        "--compute-dtype",
        choices=["auto", "fp32", "bf16"],
        help="compute precision for FP32 layers and Hessian math (auto | fp32 | bf16; "
             "auto keeps FP32 layers in FP32/FP64 and uses fast FP32 Cholesky for BF16/FP16; "
             "bf16 downcasts FP32 layers with a warning)",
    )
    p.add_argument(
        "--hessian-dir",
        metavar="DIR",
        help="directory of calibration bundles: reuse the one this run's settings "
             "name, measure it when it is missing (calibration.global.hessian_dir)",
    )
    p.add_argument(
        "--actorder",
        dest="actorder",
        action="store_const",
        const=True,
        default=None,
        help="global Hessian-ordered columns (overrides calibration.ptq.actorder)",
    )
    p.add_argument(
        "--no-actorder",
        dest="actorder",
        action="store_const",
        const=False,
        help="disable actorder (overrides calibration.ptq.actorder)",
    )
    p.add_argument(
        "--actorder-group",
        dest="actorder",
        action="store_const",
        const="group",
        help="group-preserving Hessian order: sorts scale groups while keeping on-the-fly fit_group active",
    )
    p.add_argument("--prompts", metavar="FILE",
                   help="calibration prompts, one per line (overrides calibration.prompts)")
    p.add_argument("--clip", metavar="FILE",
                   help="text encoder checkpoint for calibration (overrides calibration.clip.path)")
    p.add_argument("--clip-type", metavar="TYPE",
                   help="ComfyUI CLIP type for calibration, e.g. qwen_image, flux2 (overrides calibration.clip.type)")
    p.add_argument("--vae", metavar="FILE",
                   help="VAE checkpoint recorded in provenance metadata for Compare reuse (overrides calibration.vae.path)")
    p.add_argument("--calib-steps", type=int, metavar="N",
                   help="calibration sampling steps")
    p.add_argument("--calib-resolution", type=str, metavar="N[,N...]",
                   help="calibration resolution(s) in px, e.g. 1024 or 1024,1536")
    p.add_argument("--calib-ratios", type=str, metavar="W:H[,W:H...]",
                   help="calibration aspect ratios, e.g. 1:1,2:3,3:2 (default: 1:1)")
    p.add_argument("--calib-multiple", type=int, choices=(16, 32, 64), metavar="N",
                   help="pixel alignment multiple for non-square calibration buckets (16, 32, or 64; default: 64)")
    p.add_argument("--calib-frames", type=int, metavar="N",
                   help="video frame count for video/AV models, e.g. 21 for Wan or 22/39 for MiniMax H3 (omit for images)")
    p.add_argument("--comfyui", metavar="DIR",
                   help="ComfyUI checkout for this run (default: $COMFYUI_PATH)")
    p.add_argument(
        "-g",
        "--calibration-groups",
        type=int,
        metavar="N",
        help="split calibration into N passes (overrides calibration.global.groups); "
             "default auto when the Hessians do not fit in VRAM or RAM",
    )
    p.add_argument(
        "--gpus",
        metavar="SPEC",
        default=None,
        help="GPU ID(s) to use, e.g. '0,1,2,3', '0,2', '1', or 'all' "
             "(>=2 GPUs shards global Hessian calibration across parallel workers)",
    )
    p.add_argument("--metrics", default="summary", choices=["summary", "layer", "off"],
                   help="summary prints totals (incl. w_err when calibrated) and worst layers; layer prints every layer; off skips measurement")
    p.add_argument("--fail-under", metavar="KEY=VALUE",
                   help="exit 3 if any layer is below it, e.g. sqnr=30")
    p.add_argument("--dump-resolved-config", metavar="FILE",
                   help="write the config with every layer's resolved policy")
    p.add_argument(
        "--metrics-json", metavar="FILE",
        help="per-layer metrics and peak memory as JSON, for inspecting a build",
    )
    p.add_argument("--validate-only", action="store_true",
                   help="parse and check the config, print JSON, quantize nothing")
    p.add_argument(
        "--dump-paths",
        action="store_true",
        help="print the models ComfyUI resolves (extra_model_paths.yaml included) "
             "as JSON, with absolute paths, and exit; give a CONFIG to include "
             "its calibration.folders",
    )
    p.add_argument("--verify", action="store_true",
                   help="re-read the output and check it before reporting success")
    p.add_argument("--no-metadata", action="store_true",
                   help="omit ditquant provenance and config YAML from safetensors __metadata__ (source custom metadata is still preserved)")
    p.add_argument("-q", "--quiet", action="store_true", help="only errors and progress")
    p.add_argument("-v", "--verbose", action="store_true",
                   help="same as --metrics layer")
    p.add_argument("-t", "--test", action="store_true",
                   help="quantize a synthetic tensor with every policy in the config")
    p.add_argument("--version", action="version", version=f"%(prog)s {__version__}")
    return p


def _calibration_overrides(cfg, args):
    """Merge command-line calibration flags over the config's own block."""
    cal = dict(cfg.calibration or {})
    before = dict(cal)
    if args.calib_steps is not None:
        cal["steps"] = args.calib_steps
    if args.calib_resolution is not None:
        from .config import ConfigError
        from .safetensors_meta import parse_resolutions_arg

        try:
            cal["resolution"] = parse_resolutions_arg(args.calib_resolution)
        except ValueError as exc:
            raise ConfigError(str(exc)) from None
    if getattr(args, "calib_ratios", None) is not None:
        from .config import ConfigError
        from .safetensors_meta import parse_aspect_ratios_arg

        try:
            cal["aspect_ratios"] = parse_aspect_ratios_arg(args.calib_ratios)
        except ValueError as exc:
            raise ConfigError(str(exc)) from None
    if getattr(args, "calib_multiple", None) is not None:
        from .config import ConfigError
        from .safetensors_meta import normalize_resolution_multiple

        try:
            cal["resolution_multiple"] = normalize_resolution_multiple(args.calib_multiple)
        except ValueError as exc:
            raise ConfigError(str(exc)) from None
    if getattr(args, "calib_frames", None) is not None:
        from .config import ConfigError
        from .safetensors_meta import normalize_frames

        try:
            cal["frames"] = normalize_frames(args.calib_frames)
        except ValueError as exc:
            raise ConfigError(str(exc)) from None
    if args.prompts is not None:
        from pathlib import Path

        from .sample_input import resolve_prompts_path

        p_arg = str(args.prompts)
        if p_arg.strip() and not Path(p_arg).expanduser().is_absolute():
            resolved = resolve_prompts_path(p_arg)
            if resolved.is_file():
                p_arg = str(resolved)
        cal["prompts"] = p_arg
    if args.clip or args.clip_type:
        clip = dict(cal.get("clip") or {})
        if args.clip:
            clip["path"] = args.clip
        if args.clip_type:
            clip["type"] = args.clip_type
        cal["clip"] = clip
    if getattr(args, "vae", None):
        vae = dict(cal.get("vae") or {})
        vae["path"] = args.vae
        cal["vae"] = vae
    if args.mode:
        cal["mode"] = args.mode
    if args.per_block is not None:
        seq = dict(cal.get("sequential") or {})
        seq["per_block"] = args.per_block
        cal["sequential"] = seq
    if args.actorder is not None:
        ptq = dict(cal.get("ptq") or {})
        ptq["actorder"] = args.actorder
        cal["ptq"] = ptq
    if args.hessian_shrinkage is not None:
        ptq = dict(cal.get("ptq") or {})
        ptq["hessian_shrinkage"] = args.hessian_shrinkage
        cal["ptq"] = ptq
    if args.hessian_dir is not None:
        glob = dict(cal.get("global") or {})
        glob["hessian_dir"] = args.hessian_dir
        cal["global"] = glob
    if args.hessian_dtype:
        glob = dict(cal.get("global") or {})
        glob["hessian_dtype"] = args.hessian_dtype
        cal["global"] = glob
    if hasattr(args, "hessian_block"):
        glob = dict(cal.get("global") or {})
        glob["hessian_block"] = args.hessian_block
        cal["global"] = glob
    if args.compute_dtype:
        cal["compute_dtype"] = args.compute_dtype
    if args.calibration_groups is not None:
        glob = dict(cal.get("global") or {})
        glob["groups"] = args.calibration_groups
        cal["global"] = glob
    return cal if cal != before else None


def _overrides(cfg, args):
    from . import config as cfgmod
    from .config import ConfigError
    from .quant_type import get as get_type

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
        # CLI values go through the same schema check as the file's, so
        # `--calib-steps 0` or `--per-block 0` fail before --validate-only says ok.
        cfgmod._check_calibration(cal)
        changes["calibration"] = cal
    if not changes:
        return cfg
    cfg = dataclasses.replace(cfg, **changes)
    if cfg.default not in cfgmod.SPECIAL_POLICIES:
        get_type(cfg.default).check(cfg.context(cfgmod.Rule(("",), cfg.default)))
    for rule in cfg.rules:
        if rule.policy not in cfgmod.SPECIAL_POLICIES:
            get_type(rule.policy).check(cfg.context(rule))
    return cfg


def _load(args):
    from . import config as cfgmod
    from . import memory as memmod
    from . import paths as pathsmod
    from .config import ConfigError

    paths = list(args.paths)
    if args.policy:
        cfg = cfgmod.single_policy(
            args.policy, args.scale or "amax", args.algorithm or "rtn"
        )
    else:
        if not paths:
            raise ConfigError(
                "need a CONFIG (or --policy), one or more SRC and one DST"
            )
        cfg = cfgmod.load(paths[0])
        paths = paths[1:]
    cfg = _overrides(cfg, args)
    comfyui = os.environ.get("COMFYUI_PATH")
    folders = (cfg.calibration or {}).get("folders")
    if args.calibrate_only:
        # Nothing is written to a DST here, so demanding one only forced users
        # to invent a placeholder name.
        if len(paths) != 1:
            raise ConfigError(
                "--calibrate-only takes exactly one SRC checkpoint and writes no DST"
            )
        src = pathsmod.resolve_model(paths[0], comfyui, "diffusion", folders)
        return cfg, [str(src)], None
    if args.validate_only:
        # No DST is needed here: every positional after the config is a SRC.
        # The DST slot of a normal invocation is still tolerated as the last
        # positional: it is skipped when it does not exist, repeats an earlier
        # source, or is a previous output of this tool (it carries the
        # `ditquant` record) -- an existing DST would otherwise be counted as
        # another source in the memory estimate.
        srcs = []
        last = len(paths) - 1
        for i, p in enumerate(paths):
            try:
                resolved = str(pathsmod.resolve_model(p, comfyui, "diffusion", folders))
            except FileNotFoundError as exc:
                if i == last and last > 0:
                    continue
                raise ConfigError(str(exc)) from None
            if i == last and last > 0 and srcs:
                same = any(os.path.realpath(resolved) == os.path.realpath(s) for s in srcs)
                if same or "ditquant" in memmod.safetensors_metadata(resolved):
                    continue
            srcs.append(resolved)
        return cfg, srcs, None
    if len(paths) < 2:
        if args.test:
            return cfg, [], None
        raise ConfigError("need at least one SRC and one DST")
    # Only sources are looked up: the destination does not exist yet.
    srcs = [str(pathsmod.resolve_model(p, comfyui, "diffusion", folders))
            for p in paths[:-1]]
    return cfg, srcs, paths[-1]


def _fail_under(text: str) -> tuple[str, float]:
    from .config import ConfigError

    key, _, value = text.partition("=")
    if key not in ("sqnr", "cos", "rel_fro", "rel_max"):
        raise ConfigError(f"--fail-under: unknown metric {key!r}")
    try:
        return key, float(value)
    except ValueError:
        raise ConfigError(f"--fail-under: {text!r} is not KEY=NUMBER") from None


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    from .gpu_env import configure_cuda_allocator, resolve_gpu_list

    try:
        gpu_ids = resolve_gpu_list(args.gpus)
    except ValueError as exc:
        if args.validate_only:
            print(json.dumps({"ok": False, "errors": [str(exc)]}))
        else:
            print(f"error: {exc}", file=sys.stderr)
        return 2
    if len(gpu_ids) == 1 and "torch" not in sys.modules:
        os.environ["CUDA_VISIBLE_DEVICES"] = gpu_ids[0]
        os.environ["HIP_VISIBLE_DEVICES"] = gpu_ids[0]
        os.environ.pop("ROCR_VISIBLE_DEVICES", None)

    configure_cuda_allocator()
    from .config import ConfigError
    from .quant_type import UnsupportedError

    # One ComfyUI for the whole process: the tools, the calibration and the
    # WebUI all read this, so a run cannot calibrate against one checkout and
    # compare against another.
    if args.comfyui:
        os.environ["COMFYUI_PATH"] = str(Path(args.comfyui).expanduser())

    if args.dump_paths:
        from . import config as cfgmod
        from . import paths as pathsmod

        # A CONFIG here is optional and only adds calibration.folders: the
        # folders a build uses are the folders the pickers must show.
        folders = None
        if args.paths:
            # A missing file or broken YAML must read as a config error here,
            # not as a traceback: this branch is also the WebUI's model lookup.
            # yaml.YAMLError is not a ValueError, so the catch is deliberately
            # broad -- the only thing this block does is read a config.
            try:
                folders = (cfgmod.load(args.paths[0]).calibration or {}).get("folders")
            except Exception as exc:  # noqa: BLE001
                print(f"error: {exc}", file=sys.stderr)
                return 2
        try:
            from .ptq.comfy_env import model_index

            print(json.dumps(model_index(pathsmod.comfyui_root(), folders), indent=2))
        except Exception as exc:  # ComfyUI import errors are the common case
            print(f"error: {exc}", file=sys.stderr)
            return 2
        return 0

    metrics_mode = "layer" if args.verbose else args.metrics
    try:
        cfg, srcs, dst = _load(args)
        fail_under = _fail_under(args.fail_under) if args.fail_under else None
        if fail_under and metrics_mode == "off":
            raise ConfigError("--fail-under requires metrics (cannot combine with --metrics off)")
    except (ConfigError, UnsupportedError) as exc:
        if args.validate_only:
            print(json.dumps({"ok": False, "errors": [str(exc)]}))
        else:
            print(f"error: {exc}", file=sys.stderr)
        return 2

    if args.validate_only:
        from .catalog import analyze_config_fallbacks
        from .config import calibration_settings
        from .pipeline import validate_plan

        try:
            validate_plan(cfg, calibrate_only=args.calibrate_only)
        except ConfigError as exc:
            print(json.dumps({"ok": False, "errors": [str(exc)]}))
            return 2
        out: dict = {
            "ok": True,
            "config": cfg.as_dict(),
            "fallbacks": analyze_config_fallbacks(cfg.as_dict(), calibration_settings(cfg)),
        }
        if srcs:
            from .memory import check_memory, estimate_memory, estimate_time, probe_hardware
            from .policy import Plan

            plan = Plan(cfg)
            hdir = calibration_settings(cfg).get("hessian_dir")
            try:
                est = estimate_memory(cfg, srcs, plan, hessian_dir=hdir)
            except ValueError as exc:
                print(json.dumps({"ok": False, "errors": [str(exc)]}))
                return 2
            hw = probe_hardware()
            out["memory"] = {
                "estimate": est.as_dict(),
                "hardware": hw.as_dict(),
                "warnings": check_memory(est, hw),
            }
            try:
                t_est = estimate_time(
                    cfg,
                    srcs,
                    plan,
                    mem_est=est,
                    hw=hw,
                    hessian_dir=hdir,
                    calibrate_only=args.calibrate_only,
                )
                out["timing"] = t_est.as_dict()
            except Exception:
                pass
        print(json.dumps(out))
        return 0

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
            calibrate_only=args.calibrate_only,
            metrics_mode=metrics_mode,
            fail_under=fail_under,
            dump=args.dump_resolved_config,
            metrics_json=args.metrics_json,
            verify=args.verify,
            quiet=args.quiet,
            save_metadata=not args.no_metadata,
            gpus=gpu_ids or None,
        )
    except (ConfigError, UnsupportedError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2
    except KeyboardInterrupt:
        print("interrupted", file=sys.stderr)
        return 130


if __name__ == "__main__":
    raise SystemExit(main())
