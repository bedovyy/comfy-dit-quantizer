"""Compare quantized checkpoints against the original with the GPTQ objective.

NMSE = Tr(dW H dW^T) / Tr(W H W^T), computed per layer from the calibration
bundle. This is the error GPTQ actually minimizes; weight-space SQNR is not.

usage: python tools/compare_weights.py ORIG BUNDLE CKPT [CKPT...]

BUNDLE is one file from the calibration cache (`<model>-<key>.safetensors`),
not the directory that holds it.
"""
from __future__ import annotations

import sys
from pathlib import Path

import torch
from safetensors import safe_open

sys.path.insert(0, ".")
from ditquant.ptq.hessian import load_bundle  # noqa: E402
from ditquant.quant_type import by_format  # noqa: E402
from ditquant.source import Source  # noqa: E402


def nmse(W: torch.Tensor, Wq: torch.Tensor, H: torch.Tensor) -> float:
    d = (W - Wq).float()
    base = (W.float() @ H.float() * W.float()).sum()
    return float((d @ H.float() * d).sum() / base)


def main(argv: list[str]) -> int:
    orig_path, bundle_path, ckpts = argv[0], argv[1], argv[2:]
    if Path(bundle_path).is_dir():
        raise SystemExit(
            f"{bundle_path}: that is a directory; pass one bundle file from it"
        )
    H = load_bundle(bundle_path)
    orig = safe_open(orig_path, framework="pt", device="cpu")

    for ckpt in ckpts:
        src = Source(ckpt)
        rows, kept = [], 0
        for key in src.weights():
            if not key.endswith(".weight"):
                continue
            layer = key[: -len(".weight")]
            if layer in src.conf:
                w = by_format(src.conf[layer].get("format")).load(key, src.get, src.conf[layer])
            else:
                w = src.get(key)
                kept += 1
            if layer not in H or w.ndim != 2:
                continue
            rows.append((layer, w.shape[1], nmse(orig.get_tensor(key), w, H[layer])))
        if not rows:
            print(f"{ckpt}: no comparable layers")
            continue
        vals = torch.tensor([r[2] for r in rows])
        by_k: dict[int, list[float]] = {}
        for _, k, v in rows:
            by_k.setdefault(k, []).append(v)
        detail = " ".join(
            f"K{k}={torch.tensor(v).mean():.2e}" for k, v in sorted(by_k.items())
        )
        print(
            f"{ckpt}\n  layers={len(rows)} kept={kept} "
            f"mean={vals.mean():.3e} median={vals.median():.3e} max={vals.max():.3e}\n  {detail}"
        )
        src.close()
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
