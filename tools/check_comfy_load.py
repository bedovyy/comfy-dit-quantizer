"""Load a quantized checkpoint through ComfyUI to prove the key contract.

usage: python tests/check_comfy_load.py COMFYUI_PATH CKPT [CKPT...]
"""
import sys

import torch


def main(argv: list[str]) -> int:
    comfyui, ckpts = argv[0], argv[1:]
    sys.path.insert(0, comfyui)
    import comfy.options

    comfy.options.args_parsing = False
    import comfy.sd

    failed = 0
    for ckpt in ckpts:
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
