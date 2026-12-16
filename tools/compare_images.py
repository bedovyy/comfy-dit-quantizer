"""Image-space metrics from a compare_latents run, without regenerating anything.

`compare_latents.py --images` writes every denoising step of every model, so the
paired pixel comparison is already on disk. This reads that directory and scores
each model against the reference, per step.

Latent SNR answers "how far did the trajectory move"; these answer "does it look
different", which the question a latent number cannot answer. PSNR is pure numpy
and always runs. SSIM and LPIPS are optional: when their modules are missing, or
the LPIPS weights cannot be fetched, the run says so once and reports the rest.
Neither is a dependency of the package, so `pip install .` pulls no model zoo.

FID is deliberately not here. It scores two *distributions*, so it needs many
unpaired samples (1e3+), it is biased upward at small N, and against a bf16 base
it would mostly measure sampling noise. The paired metrics below are far more
sensitive for "did this checkpoint get worse".
"""
from __future__ import annotations

import argparse
import json
import re
import statistics
import sys
from pathlib import Path

import numpy as np
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from ditquant.ptq.progress import Bar  # noqa: E402

NAME = re.compile(r"^(?P<model>.+?)__(?P<sample>.+?)__s(?P<step>\d+)\.png$")


def load(path: Path) -> np.ndarray:
    return np.asarray(Image.open(path).convert("RGB"), dtype=np.float32) / 255.0


def psnr(a: np.ndarray, b: np.ndarray) -> float:
    mse = float(((a - b) ** 2).mean())
    return 99.0 if mse <= 0 else 10.0 * np.log10(1.0 / mse)


def make_ssim():
    try:
        from skimage.metrics import structural_similarity
    except ImportError:
        print("ssim: scikit-image not installed, skipping", file=sys.stderr)
        return None

    def ssim(a: np.ndarray, b: np.ndarray) -> float:
        return float(structural_similarity(a, b, channel_axis=2, data_range=1.0))

    return ssim


def make_lpips():
    try:
        import torch
        from torchmetrics.image.lpip import LearnedPerceptualImagePatchSimilarity
    except ImportError:
        print("lpips: torchmetrics not installed, skipping", file=sys.stderr)
        return None
    try:
        metric = LearnedPerceptualImagePatchSimilarity(net_type="alex", normalize=True).cuda()

        def lpips(a: np.ndarray, b: np.ndarray) -> float:
            t = torch.from_numpy(np.stack([a, b])).permute(0, 3, 1, 2).cuda()
            return float(metric(t[0:1], t[1:2]))

        return lpips
    except Exception as exc:  # no CUDA, or the AlexNet weights cannot be downloaded
        print(f"lpips: unavailable ({type(exc).__name__}: {exc}), skipping", file=sys.stderr)
        return None


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("images", help="directory written by compare_latents.py --images")
    ap.add_argument("--ref", default="orig", help="reference model prefix (default: orig)")
    ap.add_argument("--at", default="", metavar="I,J",
                    help="step indices to report, not sampling steps (default: all)")
    ap.add_argument("--lpips", action="store_true", help="also compute LPIPS")
    ap.add_argument("--no-ssim", action="store_true", help="skip SSIM")
    ap.add_argument("--json", help="write the full table here")
    args = ap.parse_args()

    files: dict[tuple[str, str, int], Path] = {}
    for p in sorted(Path(args.images).glob("*.png")):
        m = NAME.match(p.name)
        if m:
            files[(m["model"], m["sample"], int(m["step"]))] = p
    if not files:
        raise SystemExit(f"no compare_latents images in {args.images}")

    models = sorted({k[0] for k in files})
    samples = sorted({k[1] for k in files})
    steps = sorted({k[2] for k in files})
    if args.ref not in models:
        raise SystemExit(f"reference {args.ref!r} not among {models}")
    want = [int(s) for s in args.at.split(",") if s.strip()] or steps

    ssim = None if args.no_ssim else make_ssim()
    lpips = make_lpips() if args.lpips else None

    pairs = [
        (model, step, s)
        for model in models if model != args.ref
        for step in want
        for s in samples
        if (args.ref, s, step) in files and (model, s, step) in files
    ]
    rows = []
    bar = Bar(len(pairs), desc="pairs")
    try:
        for model in models:
            if model == args.ref:
                continue
            for step in want:
                mine = [s for (m, st, s) in pairs if m == model and st == step]
                if not mine:
                    continue
                vals, ssims, lps = [], [], []
                for s in mine:
                    bar.set_desc(f"{model} s{step}")
                    x = load(files[(args.ref, s, step)])
                    y = load(files[(model, s, step)])
                    vals.append(psnr(x, y))
                    if ssim is not None:
                        ssims.append(ssim(x, y))
                    if lpips is not None:
                        lps.append(lpips(x, y))
                    bar.step()
                rows.append({
                    "model": model,
                    "step": step,
                    "n": len(vals),
                    "psnr": statistics.mean(vals),
                    "ssim": statistics.mean(ssims) if ssims else None,
                    "lpips": statistics.mean(lps) if lps else None,
                    "psnr_values": vals,
                    "ssim_values": ssims,
                    "lpips_values": lps or None,
                    "samples": mine,
                })
    finally:
        bar.close()

    final = max(steps)
    print(f"{len(samples)} samples, {len(steps)} steps, reference {args.ref!r}\n")
    head = f"{'model':46s} {'psnr':>7s}"
    if ssim is not None:
        head += f" {'ssim':>7s}"
    if lpips is not None:
        head += f" {'lpips':>7s}"
    print(f"{head}   (final step {final})")
    print("-" * len(head))
    for r in sorted(rows, key=lambda r: -r["psnr"]):
        if r["step"] != final:
            continue
        line = f"{r['model'][:46]:46s} {r['psnr']:7.2f}"
        if ssim is not None:
            line += f" {r['ssim']:7.4f}" if r["ssim"] is not None else f" {'-':>7s}"
        if lpips is not None:
            line += f" {r['lpips']:7.4f}" if r["lpips"] is not None else f" {'-':>7s}"
        print(line)

    print(f"\nper-step PSNR (where the error appears)")
    pick = [s for s in (0, 5, 10, 15, 20, 25, final) if s in steps] or steps
    print(f"{'model':46s} " + " ".join(f"{s:>6d}" for s in pick))
    for model in sorted({r['model'] for r in rows}):
        by = {r["step"]: r["psnr"] for r in rows if r["model"] == model}
        print(f"{model[:46]:46s} " + " ".join(f"{by.get(s, float('nan')):6.2f}" for s in pick))

    if args.json:
        Path(args.json).write_text(json.dumps(rows, indent=2))
        print(f"\nwrote {args.json}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
