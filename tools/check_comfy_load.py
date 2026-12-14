"""Load a quantized checkpoint through ComfyUI to prove the key contract.

usage: python tools/check_comfy_load.py CKPT [CKPT...]

ComfyUI comes from --comfyui or COMFYUI_PATH, like every other tool here.
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))


def main(argv: list[str]) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("ckpts", nargs="+", help="quantized checkpoints to load")
    ap.add_argument("--comfyui", help="ComfyUI checkout (default: COMFYUI_PATH)")
    args = ap.parse_args(argv)

    from ditquant import paths as pathsmod

    try:
        root = pathsmod.comfyui_root(args.comfyui)
    except FileNotFoundError as exc:
        raise SystemExit(f"error: {exc}") from exc
    sys.path.insert(0, str(root))
    import comfy.options

    comfy.options.args_parsing = False
    import comfy.sd

    failed = 0
    for ckpt in args.ckpts:
        try:
            model = comfy.sd.load_diffusion_model(ckpt)
            modules = dict(model.model.named_modules())
            quant = {n: m for n, m in modules.items() if getattr(m, "quant_format", None)}
            sample = next(iter(quant.items())) if quant else ("-", None)
            weight = getattr(sample[1], "weight", None)
            kind = type(weight).__name__
            print(f"OK   {ckpt}: {len(quant)} quantized modules, {sample[0]} -> {kind}")
            del model
            torch.cuda.empty_cache()
        except Exception as exc:  # noqa: BLE001
            failed += 1
            print(f"FAIL {ckpt}: {type(exc).__name__}: {exc}")
    return 1 if failed else 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
