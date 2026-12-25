"""Load a quantized checkpoint through ComfyUI to prove the key contract.

usage: python tools/check_comfy_load.py CKPT [CKPT...]

ComfyUI comes from --comfyui or COMFYUI_PATH, like every other tool here.
Loading goes through `ComfyEnv` like the rest of the tools: comfy-aimdo's
DynamicVRAM holds the weights and `env.unload()` releases them between
checkpoints instead of pinning every file until the process exits.
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from ditquant.cuda_env import configure_cuda_allocator  # noqa: E402

configure_cuda_allocator()


def _is_quantized_module(m) -> bool:
    if getattr(m, "quant_format", None):
        return True
    w = getattr(m, "weight", None)
    if w is None:
        return False
    if getattr(w, "tensor_type", None) is not None:
        return True
    inner = getattr(w, "data", w)
    return (
        type(w).__name__ not in ("Parameter", "Tensor")
        or type(inner).__name__ not in ("Parameter", "Tensor")
    )


def main(argv: list[str]) -> int:
    from tools import custom_loaders as cl

    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("ckpts", nargs="+", help="quantized checkpoints to load")
    ap.add_argument("--comfyui", help="ComfyUI checkout (default: COMFYUI_PATH)")
    cl.add_loader_args(ap)
    args = ap.parse_args(argv)

    try:
        loader_registry = cl.registry_from_args(args)
    except ValueError as exc:
        raise SystemExit(f"error: {exc}") from exc

    from ditquant import paths as pathsmod
    from ditquant.ptq.comfy_env import ComfyEnv
    from ditquant.ptq.progress import Bar

    try:
        root = pathsmod.comfyui_root(args.comfyui)
    except FileNotFoundError as exc:
        raise SystemExit(f"error: {exc}") from exc

    failed = 0
    with ComfyEnv(root) as env:
        bar = Bar(len(args.ckpts), desc="load")
        try:
            for ckpt in args.ckpts:
                bar.set_desc(Path(ckpt).stem)
                try:
                    model = cl.load_model(env, ckpt, loader_registry, is_ref=False, log=bar.write)
                    inner = getattr(model, "model", None)
                    named_fn = getattr(inner, "named_modules", None)
                    modules = dict(named_fn()) if callable(named_fn) else {}
                    quant = {n: m for n, m in modules.items() if _is_quantized_module(m)}
                    if quant:
                        sample = next(iter(quant.items()))
                        weight = getattr(sample[1], "weight", None)
                        raw_w = getattr(weight, "data", weight) if type(weight).__name__ == "Parameter" else weight
                        kind = type(raw_w).__name__
                        detail = f"{sample[0]} -> {kind}"
                    else:
                        detail = type(model).__name__
                    bar.write(f"OK   {ckpt}: {len(quant)} quantized modules, {detail}")
                    del model
                except Exception as exc:  # noqa: BLE001
                    failed += 1
                    bar.write(f"FAIL {ckpt}: {type(exc).__name__}: {exc}")
                finally:
                    env.unload()
                bar.step()
        finally:
            bar.close()
    return 1 if failed else 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
