#!/usr/bin/env python3
"""Image-space metrics from a `main.py compare --images` directory, on GPU.

Reads PNGs already written by `main.py compare --images` and scores every
model against the reference using the shared persistent GPU metric engine
(`tools/_pixel_metrics.py`: PSNR, MS-SSIM, LPIPS, localized patch_lpips, DISTS)
with reference-feature caching and threaded PNG prefetch.

FID is deliberately not here: paired full-reference perceptual & local metrics
are far more sensitive for small-N quantization comparisons against a BF16 base.
"""
from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor
import json
import re
import sys
from pathlib import Path

import numpy as np
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from ditquant.gpu_env import configure_cuda_allocator  # noqa: E402

configure_cuda_allocator()

import torch  # noqa: E402

from ditquant.ptq.progress import Bar  # noqa: E402
from tools._pixel_metrics import (  # noqa: E402
    ALL_PIXEL_METRICS,
    PERCEPTUAL_METRICS,
    build_engine_with_fallback,
)
from tools.compare_latents import (  # noqa: E402
    aggregate_pixels,
    compute_pairwise,
    print_pairwise,
    print_pixel_table,
)

NAME = re.compile(r"^(?P<model>.+?)__(?P<sample>.+?)__s(?P<step>\d+)\.(?:png|webp)$", re.IGNORECASE)


def load_tensor(path: Path) -> torch.Tensor:
    """Load an RGB image (PNG or WebP) as `[1, 3, H, W]` float32 CPU tensor in `[0, 1]`."""
    arr = np.asarray(Image.open(path).convert("RGB"), dtype=np.float32) * (1.0 / 255.0)
    return torch.from_numpy(arr).permute(2, 0, 1).unsqueeze(0).contiguous()


def _parse_steps(at: str, available: list[int]) -> list[int]:
    spec = (at or "final").strip().lower()
    if spec == "final":
        return [max(available)]
    if spec == "all":
        return list(available)
    out = []
    for part in spec.split(","):
        part = part.strip()
        if not part:
            continue
        idx = int(part)
        if idx in available and idx not in out:
            out.append(idx)
    return sorted(out)


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("images", help="directory written by `main.py compare --images`")
    ap.add_argument("--ref", default="orig", help="reference model prefix (default: orig)")
    ap.add_argument(
        "--at",
        default="final",
        metavar="SPEC",
        help="step indices to score: 'final' (default), 'all', or comma-separated indices e.g. 0,3,7",
    )
    ap.add_argument(
        "--no-perceptual",
        action="store_true",
        help="skip AlexNet/VGG perceptual metrics (lpips, patch_lpips, dists)",
    )
    ap.add_argument("--no-ssim", action="store_true", help="skip SSIM / MS-SSIM")
    ap.add_argument(
        "--lpips",
        action="store_true",
        help=argparse.SUPPRESS,  # kept so existing invocations stay valid (enabled by default)
    )
    ap.add_argument("--json", help="write full per-image and summary metrics JSON here")
    args = ap.parse_args(argv)

    files: dict[tuple[str, str, int], Path] = {}
    img_root = Path(args.images)
    if img_root.is_dir():
        for p in sorted(img_root.iterdir()):
            if not p.is_file():
                continue
            m = NAME.match(p.name)
            if m:
                files[(m["model"], m["sample"], int(m["step"]))] = p
    if not files:
        raise SystemExit(f"no compare_latents images in {args.images}")

    all_models = sorted({k[0] for k in files})
    samples = sorted({k[1] for k in files})
    steps = sorted({k[2] for k in files})
    if args.ref not in all_models:
        raise SystemExit(f"reference {args.ref!r} not among {all_models}")
    candidates = [m for m in all_models if m != args.ref]
    want_steps = _parse_steps(args.at, steps)
    if not want_steps:
        raise SystemExit(f"--at {args.at!r} matched none of the available steps {steps}")

    keys = list(ALL_PIXEL_METRICS)
    if args.no_ssim:
        keys = [k for k in keys if k not in ("px_ssim", "px_ms_ssim")]
    if args.no_perceptual:
        keys = [k for k in keys if k not in PERCEPTUAL_METRICS]

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    active_keys, engine = build_engine_with_fallback(keys, device)

    # Plan grouped by (step, sample) so each reference PNG is loaded and encoded
    # ONCE across all candidate models, with threaded PNG prefetch overlapping GPU compute.
    plans: list[tuple[int, str, list[str]]] = []
    total_pairs = 0
    for step in want_steps:
        for s in samples:
            if (args.ref, s, step) not in files:
                continue
            ms = [m for m in candidates if (m, s, step) in files]
            if ms:
                plans.append((step, s, ms))
                total_pairs += len(ms)

    pixel_rows: list[dict] = []
    bar = Bar(total_pairs, desc="images")
    try:
        with ThreadPoolExecutor(max_workers=4) as pool:
            # Prefetch all paths for each (step, sample) group one step ahead.
            def _submit_group(step: int, s: str, ms: list[str]):
                f_ref = pool.submit(load_tensor, files[(args.ref, s, step)])
                f_cands = [(m, pool.submit(load_tensor, files[(m, s, step)])) for m in ms]
                return f_ref, f_cands

            pending = [_submit_group(*plans[0])] if plans else []
            for idx, (step, s, ms) in enumerate(plans):
                if idx + 1 < len(plans):
                    pending.append(_submit_group(*plans[idx + 1]))
                f_ref, f_cands = pending.pop(0)
                a = f_ref.result().to(device, non_blocking=True)
                ref_feats = engine.encode_ref(a)
                for m, fut in f_cands:
                    bar.set_desc(f"{m}/{s} s{step}")
                    b = fut.result().to(device, non_blocking=True)
                    scores = engine.score(a, b, ref=ref_feats)
                    pixel_rows.append({"model": m, "sample": s, "step": step, **scores})
                    del b
                    bar.step()
                del a, ref_feats
    finally:
        bar.close()

    names = [args.ref] + candidates
    final = max(want_steps)
    final_px_rows = [r for r in pixel_rows if int(r["step"]) == final]
    summary = aggregate_pixels(final_px_rows, names, active_keys)

    print(f"{len(samples)} sample(s), step(s) {want_steps}, reference {args.ref!r}, device={device}")
    print_pixel_table(summary, active_keys, f"{args.ref} (pixels, step {final})")

    # Paired head-to-head vs first candidate model (using final step pixel rows)
    pairwise = compute_pairwise([], final_px_rows, names) if len(names) >= 3 else []
    print_pairwise(pairwise)

    if len(want_steps) > 1 and "px_psnr" in active_keys:
        import math

        print("\nper-step PSNR (where the error appears)")
        print(f"{'model':36s} " + " ".join(f"{st:>7d}" for st in want_steps))
        for m in candidates:
            vals = []
            for st in want_steps:
                mine = [
                    float(r["px_psnr"])
                    for r in pixel_rows
                    if r["model"] == m and int(r["step"]) == st
                ]
                fin = [v for v in mine if math.isfinite(v)]
                vals.append(f"{sum(fin)/len(fin):7.2f}" if fin else (f"{mine[0]:7.2f}" if mine else f"{'nan':>7s}"))
            print(f"{m[:36]:36s} " + " ".join(vals))

    if args.json:
        from ditquant.safetensors_meta import sanitize_json

        payload = {
            "reference": args.ref,
            "models": candidates,
            "samples": samples,
            "steps": want_steps,
            "pixel_metrics": active_keys,
            "pixel_summary": summary,
            "pixel_rows": pixel_rows,
            **({"pairwise": pairwise} if pairwise else {}),
        }
        Path(args.json).parent.mkdir(parents=True, exist_ok=True)
        Path(args.json).write_text(
            json.dumps(sanitize_json(payload), indent=2, allow_nan=False), encoding="utf-8"
        )
        print(f"\nwrote {args.json}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
