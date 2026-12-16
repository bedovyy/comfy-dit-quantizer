"""Compare quantized checkpoints against the original with the GPTQ objective.

NMSE = Tr(dW H dW^T) / Tr(W H W^T), computed per layer from the calibration
bundle. This is the error GPTQ actually minimizes; weight-space SQNR is not.

usage: python tools/compare_weights.py ORIG BUNDLE CKPT [CKPT...]

BUNDLE is one file from the calibration cache (`<model>-<key>.safetensors`),
not the directory that holds it.

The per-layer products run on the GPU when there is one (a 2048x2048 layer is
two 17 GFLOP matmuls; on the host that is seconds per layer), and one bar
counts the layers of the checkpoint being scored.
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import torch
from safetensors import safe_open

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from ditquant.ptq.hessian import load_bundle  # noqa: E402
from ditquant.ptq.progress import Bar  # noqa: E402
from ditquant.quant_type import by_format  # noqa: E402
from ditquant.source import Source  # noqa: E402


def nmse(W: torch.Tensor, Wq: torch.Tensor, H: torch.Tensor, device) -> float:
    w = W.to(device).float()
    d = w - Wq.to(device).float()
    h = H.to(device).float()
    base = (w @ h * w).sum()
    return float((d @ h * d).sum() / base)


def main(argv: list[str]) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("orig", help="original checkpoint")
    ap.add_argument("bundle", help="one Hessian bundle file from the calibration cache")
    ap.add_argument("ckpts", nargs="+", help="quantized checkpoints to score")
    args = ap.parse_args(argv)
    orig_path, bundle_path, ckpts = args.orig, args.bundle, args.ckpts
    if Path(bundle_path).is_dir():
        raise SystemExit(
            f"{bundle_path}: that is a directory; pass one bundle file from it"
        )
    H = load_bundle(bundle_path)
    orig = safe_open(orig_path, framework="pt", device="cpu")
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    for ckpt in ckpts:
        src = Source(ckpt)
        keys = [k for k in src.weights() if k.endswith(".weight")]
        rows, kept = [], 0
        bar = Bar(len(keys), desc=Path(ckpt).stem)
        try:
            for key in keys:
                layer = key[: -len(".weight")]
                bar.set_desc(layer)
                if layer in src.conf:
                    w = by_format(src.conf[layer].get("format")).load(key, src.get, src.conf[layer])
                else:
                    w = src.get(key)
                    kept += 1
                if layer not in H or w.ndim != 2:
                    bar.step()
                    continue
                rows.append((layer, w.shape[1], nmse(orig.get_tensor(key), w, H[layer], device)))
                del w
                bar.step()
        finally:
            bar.close()
        if not rows:
            print(f"{ckpt}: no comparable layers")
            src.close()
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
        if device.type == "cuda":
            torch.cuda.empty_cache()
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
