"""Unified CLI entry point for comfy-dit-quantizer.

Run via `python main.py <command> ...`, `python -m ditquant <command> ...`,
or `ditquant <command> ...` (when installed).
"""
from __future__ import annotations

import importlib
import sys
from pathlib import Path

from . import __version__

# (module, attr, pass_argv, needs_gpu_env, summary)
_COMMANDS: dict[str, tuple[str, str, bool, bool, str]] = {
    "quantize": ("ditquant.cli", "main", True, True, "Quantize a ComfyUI diffusion model"),
    "webui": ("webui.server", "main", True, False, "Launch the local Studio WebUI server"),
    "compare": ("tools.compare_latents", "main", True, True, "Compare latent & pixel quality across checkpoints"),
    "compare-weights": ("tools.compare_weights", "main", True, True, "Compare weight-space SQNR / Hessian error"),
    "inspect-models": ("tools.inspect_models", "main", True, False, "Inspect & compare checkpoint quantization metadata (zero-torch)"),
    "patch": ("tools.patch_checkpoint", "main", True, False, "Inspect modifiability & patch safetensors checkpoints without re-quantizing"),
    "compare-images": ("tools.compare_images", "main", True, True, "Compare already-rendered PNG directories"),
    "contact-sheet": ("tools.contact_sheet", "main", True, False, "Build side-by-side contact sheets from a compare run"),
    "inspect-bundle": ("tools.inspect_bundle", "main", True, False, "Inspect a saved Hessian calibration bundle"),
    "fetch-captions": ("tools.fetch_captions", "main", True, False, "Fetch Danbooru tag calibration/eval prompt sets"),
    "check-load": ("tools.check_comfy_load", "main", True, True, "Verify ComfyUI can load a quantized checkpoint"),
    "time-inference": ("tools.time_inference", "main", True, True, "Benchmark end-to-end denoising throughput"),
    "plan": ("tools.plan_mixed", "main", True, True, "Auto-plan mixed-precision YAML from Fisher sensitivity & GPU latency"),
    "profile": ("tools.profile_quantize", "main", True, True, "Profile quantization kernels on synthetic layers"),
}

_ALIASES: dict[str, str] = {
    "server": "webui",
    "compare-latents": "compare",
    "compare_latents": "compare",
}


def _print_help(prog: str) -> None:
    print(f"usage: {prog} <command> [args...]\n")
    print("comfy-dit-quantizer — quantize, calibrate, and evaluate ComfyUI diffusion models.\n")
    print("commands:")
    width = max(len(k) for k in _COMMANDS) + 2
    for name, (_, _, _, _, desc) in _COMMANDS.items():
        aliases = [a for a, target in _ALIASES.items() if target == name]
        alias_str = f" (aliases: {', '.join(aliases)})" if aliases else ""
        print(f"  {name:<{width}}{desc}{alias_str}")
    print(f"\nRun `{prog} <command> --help` for command-specific options.")


def main(argv: list[str] | None = None) -> int:
    raw = list(sys.argv[1:] if argv is None else argv)
    prog = Path(sys.argv[0]).name if sys.argv else "ditquant"
    if prog == "__main__.py":
        prog = "python -m ditquant"

    if not raw or raw[0] in ("-h", "--help"):
        _print_help(prog)
        return 0
    if raw[0] in ("-V", "--version"):
        print(f"comfy-dit-quantizer {__version__}")
        return 0

    cmd_in = raw[0]
    cmd = _ALIASES.get(cmd_in, cmd_in)
    if cmd not in _COMMANDS:
        print(f"error: unknown command {cmd_in!r}\n", file=sys.stderr)
        _print_help(prog)
        return 2

    mod_name, attr, pass_argv, needs_gpu_env, _ = _COMMANDS[cmd]
    rest = raw[1:]

    # Ensure repo root is importable for `tools.*` and `webui.*` even when launched from another cwd.
    repo_root = str(Path(__file__).resolve().parent.parent)
    if repo_root not in sys.path:
        sys.path.insert(0, repo_root)

    if needs_gpu_env:
        from .gpu_env import configure_cuda_allocator

        configure_cuda_allocator()

    try:
        mod = importlib.import_module(mod_name)
    except ModuleNotFoundError as exc:
        top = mod_name.split(".", 1)[0]
        if top in ("tools", "webui") and (exc.name == top or exc.name == mod_name):
            print(
                f"error: could not import {mod_name!r} for subcommand {cmd!r}.\n"
                "comfy-dit-quantizer is designed to run from a repository checkout: "
                "use `python main.py ...` or an editable install (`pip install --no-build-isolation --no-deps -e .`).",
                file=sys.stderr,
            )
            return 2
        raise
    fn = getattr(mod, attr)
    prev_argv = sys.argv
    sys.argv = [f"{prog} {cmd}", *rest]
    try:
        rc = fn(rest) if pass_argv else fn()
    except KeyboardInterrupt:
        print("interrupted", file=sys.stderr)
        return 130
    finally:
        sys.argv = prev_argv
    return 0 if rc is None else int(rc)


if __name__ == "__main__":
    raise SystemExit(main())
