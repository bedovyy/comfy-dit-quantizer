#!/usr/bin/env python3
"""T2 — compare the sampling trajectory of the original and quantized models.

The first model on the command line is the reference. Every later model runs
the same prompt, seed, step count and resolution; the latents are compared
step by step and, with --images, decoded through the VAE so the numbers can be
checked by eye. --pixels adds the pixel-domain metrics (psnr, ssim, ms-ssim,
lpips, dists) on the decoded frames, and --latents caches the sampled tensors so
a second pass with different metrics does not resample.

Input file (JSON):

    {
      "clip": {"path": "/path/text_encoder.safetensors", "type": "qwen_image"},
      "vae":  {"path": "/path/vae.safetensors"},
      "samples": [
        {"name": "s0", "prompt": "a red fox", "negative": "", "seed": 0,
         "steps": 4, "width": 512, "height": 512}
      ]
    }

Prints a summary table on stdout and, with --json, the full per-step rows.
On a terminal sampling and the pixel pass draw tqdm bars (ComfyUI's own
per-call bar is off); piped output (the WebUI) gets the same progress as
single-line PROGRESS / PIXELS JSON instead.
"""
from __future__ import annotations

import argparse
import gc
import json
import math
import os
import re
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from ditquant.cuda_env import configure_cuda_allocator  # noqa: E402

configure_cuda_allocator()

import torch  # noqa: E402

from ditquant.ptq import inputs, progress  # noqa: E402
from ditquant.ptq.comfy_env import ComfyEnv  # noqa: E402
from ditquant.ptq.progress import Bar, Bars  # noqa: E402
from tools._pixel_metrics import (  # noqa: E402
    ALL_PIXEL_METRICS,
    AsyncPngWriter,
    PixelMetricEngine,
    build_engine_with_fallback,
    tensor_to_uint8_hwc,
)
from tools.sampling import add_sampling_overrides, apply_overrides  # noqa: E402

METRICS = ("mse", "mae", "max", "rel_rmse", "snr_db", "cos", "var_ratio", "outlier_pct")

# Pixel-space metrics, computed only with --pixels: the latent numbers above are
# the ranking metric (they separate arms by tenths of a dB, which pixel PSNR
# compresses away), these are the ones that answer "does it look worse".
# lpips / lpips_patch / dists need pretrained weights on first use, so they are
# dropped cleanly on offline boxes -- see build_engine_with_fallback().
PIXEL_METRICS = ALL_PIXEL_METRICS
# Focused stdout columns (px_ssim & px_cos remain in the JSON, omitted from stdout to avoid clutter).
STDOUT_PIXEL_METRICS = ("px_psnr", "px_ms_ssim", "px_lpips", "px_dists", "px_lpips_patch")


def checkpoint_metadata(path: str | Path) -> dict:
    """The `ditquant` block a quantized checkpoint carries, or {} if it has none.

    Only the header is read, so this costs a few milliseconds even on a 20 GB
    file.
    """
    try:
        from safetensors import safe_open

        with safe_open(str(path), framework="pt") as f:
            raw = (f.metadata() or {}).get("ditquant")
    except Exception:
        return {}
    if not raw:
        return {}
    try:
        return json.loads(raw)
    except json.JSONDecodeError:
        return {}


def inherited_model_facts(models: list[tuple[str, str]]) -> tuple[dict, dict]:
    """Clip and VAE settings recorded by the quantizer, for a spec that omits them.

    The text encoder is a property of the model, not of the test. Keeping a copy
    in the sample spec is how one run ended up feeding Anima's encoder to Flux;
    the checkpoint already knows, so the spec only needs to override.
    """
    for _, path in models:
        cal = checkpoint_metadata(path).get("calibration") or {}
        clip = cal.get("clip") or {}
        if clip.get("name"):
            vae = (cal.get("vae") or {}).get("name")
            return (
                {"path": clip["name"], "type": cal.get("clip_type") or "stable_diffusion"},
                {"path": vae} if vae else {},
            )
    return {}, {}


def load_spec(path: str) -> tuple[dict, list[dict]]:
    spec = json.loads(Path(path).read_text(encoding="utf-8"))
    raw_samples = spec.get("samples")
    if not isinstance(raw_samples, list) or not raw_samples:
        raise SystemExit("input: 'samples' must be a non-empty list")
    samples = []
    for i, raw in enumerate(raw_samples):
        if not isinstance(raw, dict) or not raw.get("prompt"):
            raise SystemExit(f"input: samples[{i}] needs a prompt")
        samples.append({
            "name": str(raw.get("name") or f"s{i}"),
            "prompt": str(raw["prompt"]),
            "negative": str(raw.get("negative", "")),
            "seed": int(raw.get("seed", i)),
            "steps": int(raw.get("steps", spec.get("steps", 8))),
            "cfg": float(raw.get("cfg", spec.get("cfg", 1.0))),
            "sampler": str(raw.get("sampler", spec.get("sampler", "euler"))),
            "width": int(raw.get("width", spec.get("width", 512))),
            "height": int(raw.get("height", spec.get("height", 512))),
        })
    return spec, samples


def check_leak(samples: list[dict], calib_path: str) -> None:
    """Warn when the eval set draws prompts from the calibration set.

    Calibrating and evaluating on the same prompts measures how well the
    quantizer fit those prompts, not how well it generalises, and the number
    comes out quietly optimistic. Worth a warning, not an error: a deliberate
    overlap is a legitimate thing to study.
    """
    calib = {
        line.strip() for line in Path(calib_path).read_text(encoding="utf-8").splitlines()
        if line.strip() and not line.lstrip().startswith("#")
    }
    shared = [s["name"] for s in samples if s["prompt"].strip() in calib]
    if shared:
        print(
            f"warning: {len(shared)} of {len(samples)} eval prompt(s) also appear in "
            f"{Path(calib_path).name}: {', '.join(shared[:5])}"
            + (" ..." if len(shared) > 5 else ""),
            file=sys.stderr,
        )


def ensure_writable(dest: Path, force: bool) -> None:
    if dest.exists() and not force:
        raise SystemExit(
            f"{dest} already exists; pass --force to overwrite it, or "
            f"--json with a different name to keep both"
        )


def result_path(args) -> Path | None:
    """The file to write, or None when the caller only wants the screen table.

    Naming is the caller's business: the WebUI stamps the time and the models
    into a path under its own results root, and a bare CLI run keeps nothing.
    """
    return Path(args.json) if args.json else None


def metrics(a: torch.Tensor, b: torch.Tensor, device: torch.device | str | None = None) -> dict:
    """Latent-space error of *b* against *a* (both flattened, fp64)."""
    if device is not None:
        a = a.to(device=device, dtype=torch.float64, non_blocking=True).flatten()
        b = b.to(device=device, dtype=torch.float64, non_blocking=True).flatten()
    else:
        a = a.double().flatten()
        b = b.double().flatten()
    d = a - b
    mse = float((d * d).mean())
    power = float((a * a).mean())
    var_a = float(a.var(unbiased=False))
    peak = float(a.abs().max())
    return {
        "mse": mse,
        "mae": float(d.abs().mean()),
        "max": float(d.abs().max()),
        "rel_rmse": math.sqrt(mse / power) if power else 0.0,
        "snr_db": math.inf if mse == 0 else 10.0 * math.log10(power / mse),
        "cos": float(torch.dot(a, b) / (a.norm() * b.norm() + 1e-30)),
        "var_ratio": float(b.var(unbiased=False)) / var_a if var_a else 1.0,
        "outlier_pct": 100.0 * float((d.abs() > 0.05 * peak).double().mean()),
    }


def run_sample(model, positive, negative, s: dict, bars=None) -> dict[int, torch.Tensor]:
    """Sample one prompt and keep the latent after every step.

    Intermediate steps stay on device during the sampling loop and move to CPU
    once after `inputs.sample()` returns, avoiding blocking per-step GPU->CPU
    synchronizations.
    """
    latent = inputs.empty_latent(model, (s["width"], s["height"]))
    steps_dev: dict[int, torch.Tensor] = {}

    def callback(step, x0, x, total):
        steps_dev[int(step)] = x.detach().clone()
        if bars is not None:
            bars.callback(step, x0, x, total)

    final = inputs.sample(
        model,
        positive,
        negative,
        latent,
        s["steps"],
        s["seed"],
        callback=callback,
        cfg=s["cfg"],
        sampler=s["sampler"],
        disable_pbar=True,
    )
    # The callback reports the state *before* the last denoise, which is still
    # noisy; the sampler's return value is the finished latent. Keep the latter
    # for the last step or every image ends up looking like grain.
    if steps_dev:
        steps_dev[max(steps_dev)] = final.detach().clone()
    if not steps_dev:
        raise SystemExit(f"{s['name']}: the sampler reported no steps")
    return {st: t.to("cpu", dtype=torch.float32) for st, t in steps_dev.items()}


def safe(name: str) -> str:
    return re.sub(r"[^A-Za-z0-9._-]+", "_", name).strip("_") or "x"


def _decode(vae, latent: torch.Tensor, device) -> torch.Tensor:
    """VAE-decode one latent, falling back to tiled decode on OOM.

    The fused decoder allocates its whole upsample buffer at once: ~30 GB for
    flux2's 512-channel decoder at 1024 px, which OOMs on a 32 GB card even
    with nothing else loaded. ComfyUI's own tiled retry inside VAE.decode()
    fails there because the failed attempt's tensors are still alive inside the
    exception; let the frame go first, then decode in tiles.

    Once a given `(vae, latent.shape)` hits OOM, tiled mode is latched on the
    VAE instance so subsequent images skip the doomed untiled attempt.
    """
    shape = tuple(latent.shape)
    tiled_shapes = getattr(vae, "_ditquant_tiled_shapes", None)
    if tiled_shapes is None:
        tiled_shapes = set()
        try:
            setattr(vae, "_ditquant_tiled_shapes", tiled_shapes)
        except Exception:
            pass
    with torch.inference_mode():
        lat = latent.to(device)
        if shape in tiled_shapes:
            return vae.decode_tiled(lat, tile_x=64, tile_y=64, overlap=16)
        try:
            pixels = vae.decode(lat)
        except torch.OutOfMemoryError:
            pixels = None
        if pixels is None:
            tiled_shapes.add(shape)
            gc.collect()
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
            pixels = vae.decode_tiled(lat, tile_x=64, tile_y=64, overlap=16)
        return pixels


def _save_pixels_png(
    pixels: torch.Tensor, path: Path, writer: AsyncPngWriter | None = None
) -> None:
    """Write a decoded [1, 3, H, W] (or BHWC) float tensor in [0, 1] to PNG."""
    if writer is not None:
        writer.submit(pixels, path)
        return
    from PIL import Image

    Image.fromarray(tensor_to_uint8_hwc(pixels)).save(path, compress_level=1)


def save_png(
    vae, latent: torch.Tensor, path: Path, device, writer: AsyncPngWriter | None = None
) -> None:
    pixels = _decode(vae, latent, device)
    _save_pixels_png(pixels, path, writer=writer)


def decode_pixels(vae, latent: torch.Tensor, device) -> torch.Tensor:
    """VAE-decode one latent to [1, 3, H, W] in [0, 1] on *device*.

    ComfyUI's VAE decodes to channels-last on `vae.output_device` (CPU), which
    is what save_png hands to PIL; the metrics below want channels-first on
    *device* (GPU when available), and a silent [1, 1024, 1024, 3] reads as
    1024 channels of three pixels.
    """
    with torch.inference_mode():
        pixels = _decode(vae, latent, device)
        if pixels.ndim == 5:  # [B, T, H, W, C]: the first frame, as save_png keeps
            pixels = pixels[:, 0]
        if pixels.ndim == 3:  # [H, W, C]
            pixels = pixels[None]
        if pixels.shape[-1] in (3, 4) and pixels.shape[1] not in (3, 4):
            pixels = pixels[..., :3].permute(0, 3, 1, 2)
        return pixels.to(device=device, dtype=torch.float32, non_blocking=True).clamp_(0, 1)


def perceptual_available() -> tuple[bool, str]:
    """Whether lpips/dists can run here -- both fetch weights on first use."""
    try:
        from torchmetrics.functional.image import (
            deep_image_structure_and_texture_similarity as dists,
            learned_perceptual_image_patch_similarity as lpips,
        )

        probe = torch.zeros(1, 3, 128, 128)
        with torch.no_grad():
            lpips(probe, probe, net_type="alex", normalize=True)
            dists(probe, probe)
        return True, ""
    except Exception as exc:  # noqa: BLE001 - anything here means "not usable"
        return False, f"{type(exc).__name__}: {exc}"


def build_pixel_metrics(keys, device) -> PixelMetricEngine:
    """Build persistent GPU/CPU pixel metrics (`PixelMetricEngine`) for `keys`."""
    return PixelMetricEngine(keys, device)


def _build_pixel_metrics_with_fallback(
    keys: list[str], device
) -> tuple[list[str], PixelMetricEngine]:
    """Build pixel metrics once on *device*, dropping lpips/dists if unavailable."""
    return build_engine_with_fallback(keys, device)


def pixel_metrics(a: torch.Tensor, b: torch.Tensor, fns, ref_feats=None) -> dict:
    """Pixel error of *b* against *a*, both [1, 3, H, W] in [0, 1]."""
    if isinstance(fns, PixelMetricEngine):
        return fns.score(a, b, ref=ref_feats)
    out: dict[str, float] = {}
    with torch.inference_mode():
        for key, fn in fns.items():
            fn.update(b, a)
            out[key] = float(fn.compute())
            fn.reset()
        if "px_cos" in PIXEL_METRICS:
            fa, fb = a.double().flatten(), b.double().flatten()
            out["px_cos"] = float(torch.dot(fa, fb) / (fa.norm() * fb.norm() + 1e-30))
    return out


def _quantile(values: list[float], q: float) -> float:
    s = sorted(values)
    if not s:
        return 0.0
    if len(s) == 1:
        return s[0]
    pos = max(0.0, min(1.0, q)) * (len(s) - 1)
    lo = int(math.floor(pos))
    hi = min(len(s) - 1, lo + 1)
    return s[lo] + (pos - lo) * (s[hi] - s[lo])


def aggregate_latents(rows: list[dict], names: list[str]) -> list[dict]:
    out = []
    for name in names[1:]:
        mine = [r for r in rows if r["model"] == name]
        if not mine:
            continue
        row: dict[str, float | str] = {"model": name}
        for m in METRICS:
            values = [float(r[m]) for r in mine]
            row[m] = sum(values) / len(values)
        snrs = [float(r["snr_db"]) for r in mine]
        row["snr_p10"] = _quantile(snrs, 0.10)
        row["snr_min"] = min(snrs)
        out.append(row)
    return out


def aggregate_pixels(rows: list[dict], names: list[str], keys: list[str]) -> list[dict]:
    out = []
    for name in names[1:]:
        mine = [r for r in rows if r["model"] == name]
        if not mine:
            continue
        row: dict[str, float | str] = {"model": name}
        for k in keys:
            values = [float(r[k]) for r in mine if k in r]
            if values:
                row[k] = sum(values) / len(values)
        if "px_lpips" in keys and all("px_lpips" in r for r in mine):
            row["px_lpips_max"] = max(float(r["px_lpips"]) for r in mine)
        if "px_dists" in keys and all("px_dists" in r for r in mine):
            row["px_dists_max"] = max(float(r["px_dists"]) for r in mine)
        if "px_ms_ssim" in keys and all("px_ms_ssim" in r for r in mine):
            row["px_ms_ssim_min"] = min(float(r["px_ms_ssim"]) for r in mine)
        if "px_lpips_patch" in keys and all("px_lpips_patch" in r for r in mine):
            row["px_lpips_patch_max"] = max(float(r["px_lpips_patch"]) for r in mine)
        out.append(row)
    return out


_PIXEL_LABELS = {
    "px_psnr": "psnr",
    "px_ssim": "ssim",
    "px_ms_ssim": "ms_ssim",
    "px_lpips": "lpips",
    "px_dists": "dists",
    "px_lpips_patch": "patch_lp",
    "px_cos": "cos",
}


def print_pixel_table(summary: list[dict], keys: list[str], ref: str) -> None:
    if not summary or not keys:
        return
    # Keep stdout focused on distinct visual dimensions; px_ssim/px_cos remain in JSON.
    shown = [k for k in STDOUT_PIXEL_METRICS if k in keys and k in summary[0]]
    if not shown:
        shown = [k for k in keys if k in summary[0]]
    extra_cols = []
    if "px_lpips" in shown and "px_lpips_max" in summary[0]:
        extra_cols.append(("px_lpips_max", "lpips_max"))
    if "px_dists" in shown and "px_dists_max" in summary[0]:
        extra_cols.append(("px_dists_max", "dists_max"))
    if "px_ms_ssim" in shown and "px_ms_ssim_min" in summary[0]:
        extra_cols.append(("px_ms_ssim_min", "ms_min"))
    head = (
        f"{'model':<24}"
        + "".join(f"{_PIXEL_LABELS.get(k, k[3:]):>11}" for k in shown)
        + "".join(f"{label:>11}" for _, label in extra_cols)
    )
    print(f"\nvs {ref}")
    print(head)
    print("-" * len(head))
    for row in summary:
        cells = "".join(
            f"{row[k]:>11.2f}" if k == "px_psnr" else f"{row[k]:>11.4f}" for k in shown
        ) + "".join(f"{row[k]:>11.4f}" for k, _ in extra_cols)
        print(f"{row['model']:<24}{cells}")


def print_table(summary: list[dict], ref: str) -> None:
    if not summary:
        return
    has_tail = "snr_p10" in summary[0]
    if has_tail:
        head = (
            f"{'model':<24}{'snr_db':>9}{'snr_p10':>9}{'snr_min':>9}"
            f"{'cos':>10}{'var_rat':>9}{'rel_rmse':>11}{'mse':>12}"
        )
    else:
        head = f"{'model':<24}{'mse':>12}{'rel_rmse':>12}{'snr_db':>9}{'cos':>10}{'max':>12}"
    print(f"\nvs {ref}")
    print(head)
    print("-" * len(head))
    for row in summary:
        if has_tail:
            print(
                f"{row['model']:<24}{row['snr_db']:>9.2f}{row['snr_p10']:>9.2f}"
                f"{row['snr_min']:>9.2f}{row['cos']:>10.6f}{row['var_ratio']:>9.4f}"
                f"{row['rel_rmse']:>11.4e}{row['mse']:>12.4e}"
            )
        else:
            print(
                f"{row['model']:<24}{row['mse']:>12.4e}{row['rel_rmse']:>12.4e}"
                f"{row['snr_db']:>9.2f}{row['cos']:>10.6f}{row['max']:>12.4e}"
            )


def compute_pairwise(
    final_rows: list[dict], pixel_rows: list[dict], names: list[str]
) -> list[dict]:
    """Paired win-rates and mean deltas of each quantized model vs `names[1]`."""
    if len(names) < 3:
        return []
    base_name = names[1]
    lat_by = {(r["model"], r["sample"]): r for r in final_rows}
    # Use final step per (model, sample) for pixel rows
    px_by: dict[tuple[str, str], dict] = {}
    for r in pixel_rows:
        key = (r["model"], r["sample"])
        if key not in px_by or int(r["step"]) >= int(px_by[key]["step"]):
            px_by[key] = r
    samples = sorted(
        {r["sample"] for r in final_rows if r["model"] == base_name}
        | {r["sample"] for r in pixel_rows if r["model"] == base_name}
    )
    specs = [
        ("snr_db", True, lat_by),
        ("px_lpips", False, px_by),
        ("px_lpips_patch", False, px_by),
        ("px_dists", False, px_by),
        ("px_ms_ssim", True, px_by),
    ]
    out = []
    for name in names[2:]:
        entry: dict[str, object] = {"model": name, "baseline": base_name, "metrics": {}}
        for metric, higher_better, table in specs:
            deltas = []
            wins = 0
            for s in samples:
                a = table.get((base_name, s))
                b = table.get((name, s))
                if a is None or b is None or metric not in a or metric not in b:
                    continue
                d = float(b[metric]) - float(a[metric])
                deltas.append(d)
                if (d > 0) if higher_better else (d < 0):
                    wins += 1
            if deltas:
                entry["metrics"][metric] = {
                    "wins": wins,
                    "n": len(deltas),
                    "mean_delta": sum(deltas) / len(deltas),
                }
        out.append(entry)
    return out


def print_pairwise(pairwise: list[dict]) -> None:
    if not pairwise:
        return
    base = pairwise[0]["baseline"]
    print(f"\npaired head-to-head vs {base} (wins/n, mean delta)")
    for item in pairwise:
        parts = []
        m = item["metrics"]
        if "snr_db" in m:
            s = m["snr_db"]
            parts.append(f"snr {s['wins']}/{s['n']} ({s['mean_delta']:+.2f} dB)")
        if "px_lpips" in m:
            s = m["px_lpips"]
            parts.append(f"lpips {s['wins']}/{s['n']} ({s['mean_delta']:+.4f})")
        if "px_lpips_patch" in m:
            s = m["px_lpips_patch"]
            parts.append(f"patch {s['wins']}/{s['n']} ({s['mean_delta']:+.4f})")
        if "px_dists" in m:
            s = m["px_dists"]
            parts.append(f"dists {s['wins']}/{s['n']} ({s['mean_delta']:+.4f})")
        if "px_ms_ssim" in m:
            s = m["px_ms_ssim"]
            parts.append(f"ms_ssim {s['wins']}/{s['n']} ({s['mean_delta']:+.4f})")
        if parts:
            print(f"  {item['model']:<22} " + " | ".join(parts))


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(
        description="T2: compare latent and pixel fidelity of original vs quantized models "
                    "(SNR/p10/min, var_ratio, LPIPS/DISTS/MS-SSIM tails, paired win-rates)"
    )
    ap.add_argument("orig", help="reference model")
    ap.add_argument("quant", nargs="+", help="models to compare against the reference")
    ap.add_argument("--input", required=True, metavar="FILE", help="sample spec JSON")
    ap.add_argument("--comfyui", required=True, help="ComfyUI checkout to import")
    ap.add_argument("--json", metavar="FILE", help="also write the result table to this file")
    ap.add_argument("--force", action="store_true", help="overwrite an existing result file")
    ap.add_argument("--images", metavar="DIR", help="decode latents to PNG here (needs 'vae')")
    ap.add_argument(
        "--images-steps",
        choices=("auto", "final", "all"),
        default="auto",
        help="which denoising steps to save as PNGs with --images (auto: 'all' when --pixels all, else 'final')",
    )
    ap.add_argument(
        "--pixels",
        choices=("none", "final", "all"),
        default="none",
        help="also compare decoded pixels (needs 'vae'): psnr, ms-ssim (mean/min), "
             "lpips/dists (mean/max), localized patch_lpips, and paired head-to-head win-rates",
    )
    add_sampling_overrides(ap)
    ap.add_argument(
        "--calib-prompts",
        metavar="FILE",
        help="warn when an eval prompt also appears in this calibration set",
    )
    ap.add_argument(
        "--latents",
        metavar="FILE",
        help="cache the sampled latents here; reuse them when the file exists",
    )
    ap.add_argument("-q", "--quiet", action="store_true")
    args = ap.parse_args(argv)

    # Checked before the first forward pass: a comparison takes minutes to an
    # hour, and discovering an unwritable target at the end wastes all of it.
    dest = result_path(args)
    if dest is not None:
        ensure_writable(dest, args.force)

    spec, samples = load_spec(args.input)
    samples = apply_overrides(samples, args)
    if args.calib_prompts:
        check_leak(samples, args.calib_prompts)
    models = [("orig", args.orig)] + [(Path(p).stem, p) for p in args.quant]
    names = [n for n, _ in models]
    if len(set(names)) != len(names):
        raise SystemExit("model names collide; rename the files")

    # A spec may leave these out: the checkpoint records which encoder and VAE
    # built it, and inheriting them is what keeps a comparison honest.
    inherited_clip, inherited_vae = inherited_model_facts(models)
    clip_spec = spec.get("clip") or inherited_clip
    vae_spec = spec.get("vae") or inherited_vae
    if (args.images or args.pixels != "none") and not vae_spec.get("path"):
        flag = "--images" if args.images else "--pixels"
        raise SystemExit(
            f"{flag} needs a VAE: name one in the input file, or point at a "
            "checkpoint whose metadata records it"
        )

    log = (lambda *a: None) if args.quiet else progress.write
    captured: dict[tuple[str, str], dict[int, torch.Tensor]] = {}
    if args.latents and Path(args.latents).is_file():
        # Sampling is the expensive half; a second pass over the same latents
        # with different metrics should not repeat it.
        captured.update(torch.load(args.latents, map_location="cpu", weights_only=False))
    pixel_rows: list[dict] = []
    pixel_summary: list[dict] = []
    pixel_keys: list[str] = []
    done = 0
    runs = [
        (name, s) for name, _ in models for s in samples
        if (name, s["name"]) not in captured
    ]
    total = len(runs)

    with ComfyEnv(args.comfyui) as env:
        positive: dict[str, object] = {}
        negative: dict[str, object] = {}
        needed = {s["name"] for _, s in runs}
        if needed and clip_spec:
            clip = env.load_clip(
                clip_spec["path"], clip_spec.get("type", "stable_diffusion")
            )
            log(f"[clip] {clip_spec['path']} ({clip_spec.get('type')})")
            # Encode every unique prompt up front, then let the text encoder go:
            # it is several GiB of VRAM the diffusion models can use while
            # sampling. Caching by text avoids re-encoding identical negative
            # prompts (usually "") for every sample.
            encoded_cache: dict[str, object] = {}

            def _encode_cached(text: str):
                if text not in encoded_cache:
                    encoded_cache[text] = inputs.encode(clip, text)
                return encoded_cache[text]

            for s in samples:
                if s["name"] in needed:
                    positive[s["name"]] = _encode_cached(s["prompt"])
                    negative[s["name"]] = _encode_cached(s["negative"])
            env.unload_clip(clip)
            clip = None
        def _save_latents_cache() -> None:
            if not args.latents:
                return
            dest_lat = Path(args.latents)
            dest_lat.parent.mkdir(parents=True, exist_ok=True)
            tmp_lat = dest_lat.with_name(f".{dest_lat.name}.tmp.{os.getpid()}")
            torch.save(captured, tmp_lat)
            os.replace(tmp_lat, dest_lat)

        sampling_sec: dict[str, float] = {}
        # ComfyUI's own per-call bar is off: one bar over sample runs, one over
        # the steps of the run that is going, both reused in place.
        bars = Bars(total, max((s["steps"] for _, s in runs), default=1), desc="samples")
        try:
            for name, path in models:
                missing = [s for s in samples if (name, s["name"]) not in captured]
                if not missing:
                    log(f"[{name}] cached")
                    continue
                log(f"[{name}] {path}")
                model = env.load_diffusion_model(path)
                m_t0 = time.perf_counter()
                for s in missing:
                    t0 = time.time()
                    bars.set_desc(f"{name}/{s['name']}")
                    bars.reset_inner(s["steps"])
                    bars.begin()
                    captured[(name, s["name"])] = run_sample(
                        model, positive.get(s["name"]), negative.get(s["name"]), s, bars
                    )
                    bars.end()
                    bars.outer()
                    done += 1
                    if not bars.enabled and not bars.json_progress:
                        print("PROGRESS " + json.dumps({
                            "done": done, "total": total, "model": name,
                            "sample": s["name"], "seconds": round(time.time() - t0, 1),
                        }), flush=True)
                elapsed = time.perf_counter() - m_t0
                sampling_sec[name] = round(elapsed / max(1, len(missing)), 3)
                log(f"  [{name}] {len(missing)} sample(s) in {elapsed:.1f}s ({sampling_sec[name]:.2f} s/img)")
                del model
                env.unload()
                # Incremental cache save after each model protects long sweeps.
                _save_latents_cache()
        finally:
            bars.close()

        ref = names[0]
        metric_dev = torch.device("cuda") if torch.cuda.is_available() else None
        rows = []
        identical = 0
        for name in names[1:]:
            for s in samples:
                a = captured[(ref, s["name"])]
                b = captured[(name, s["name"])]
                for step in sorted(set(a) & set(b)):
                    m = metrics(a[step], b[step], device=metric_dev)
                    if m["mse"] == 0.0:
                        identical += 1  # the pre-denoise latent is the same noise
                        continue
                    rows.append({"model": name, "sample": s["name"], "step": step, **m})

        # The per-step rows average to a number that looks near-lossless because
        # most of the trajectory is easy: early steps are all 60+ dB. The step
        # that decides the image is the last one, where the sampler's finished
        # latent sits. Report that as the headline and keep the trajectory mean
        # as a second table, since every number recorded before this split was a
        # trajectory mean.
        last = max(int(r["step"]) for r in rows) if rows else None
        final_rows = [r for r in rows if int(r["step"]) == last]

        summary = aggregate_latents(final_rows, names)
        trajectory = aggregate_latents(rows, names)

        vae = None
        # Decode where the weights are. `env.device()` answers for ComfyUI's
        # model management, which can report cpu while everything it loaded sits
        # on the GPU -- decoding through that path quietly ran the whole pixel
        # pass on the CPU, eight times slower.
        pixel_device = torch.device("cuda") if torch.cuda.is_available() else torch.device("cpu")
        if args.pixels != "none" or args.images:
            # Free what the sampler left behind (clip included) before the VAE
            # goes on the card: the untiled decoder is a 30 GB customer at
            # 1024 px on flux2.
            env.unload()
            vae = env.load_vae(vae_spec["path"])

        images_out = Path(args.images) if args.images else None
        images_steps = (
            ("all" if args.pixels == "all" else "final")
            if args.images_steps == "auto"
            else args.images_steps
        )
        if images_out is not None:
            images_out.mkdir(parents=True, exist_ok=True)
        saved_images: set[tuple[str, str, int]] = set()
        png_writer = AsyncPngWriter() if images_out is not None else None

        try:
            if args.pixels != "none":
                # Build persistent GPU pixel metrics once (caching DISTS VGG16 &
                # AlexNet ref features across all models for each sample).
                pixel_keys, fns = _build_pixel_metrics_with_fallback(list(PIXEL_METRICS), pixel_device)
                sample_plans: list[tuple[dict, list[tuple[int, list[str]]]]] = []
                total_pixel_pairs = 0
                for s in samples:
                    ref_steps = captured[(ref, s["name"])]
                    step_models: dict[int, list[str]] = {}
                    for name in names[1:]:
                        mine = captured[(name, s["name"])]
                        steps = sorted(set(ref_steps) & set(mine))
                        if args.pixels == "final":
                            steps = steps[-1:]  # the step that decides the image
                        for step in steps:
                            step_models.setdefault(step, []).append(name)
                    ordered = sorted(step_models.items())
                    total_pixel_pairs += sum(len(ms) for _, ms in ordered)
                    sample_plans.append((s, ordered))

                pbar = Bar(total_pixel_pairs, desc="pixels")
                try:
                    for s, ordered in sample_plans:
                        sname = s["name"]
                        ref_steps = captured[(ref, sname)]
                        last_step = max(ref_steps) if ref_steps else -1
                        for step, model_names in ordered:
                            save_this_step = images_out is not None and (
                                images_steps == "all" or step == last_step
                            )
                            a = decode_pixels(vae, ref_steps[step], pixel_device)
                            if save_this_step and (ref, sname, step) not in saved_images:
                                fn = f"{safe(ref)}__{safe(sname)}__s{step:03d}.png"
                                _save_pixels_png(a, images_out / fn, writer=png_writer)
                                saved_images.add((ref, sname, step))
                            ref_feats = (
                                fns.encode_ref(a) if isinstance(fns, PixelMetricEngine) else None
                            )
                            for name in model_names:
                                pbar.set_desc(f"{name}/{sname} s{step}")
                                b = decode_pixels(vae, captured[(name, sname)][step], pixel_device)
                                if save_this_step and (name, sname, step) not in saved_images:
                                    fn = f"{safe(name)}__{safe(sname)}__s{step:03d}.png"
                                    _save_pixels_png(b, images_out / fn, writer=png_writer)
                                    saved_images.add((name, sname, step))
                                if torch.equal(a, b):
                                    del b
                                    pbar.step()
                                    continue
                                row = pixel_metrics(a, b, fns, ref_feats=ref_feats)
                                pixel_rows.append(
                                    {"model": name, "sample": sname, "step": step, **row}
                                )
                                del b
                                if not pbar.enabled:
                                    print("PIXELS " + json.dumps({
                                        "done": len(pixel_rows), "sample": sname, "model": name,
                                    }), flush=True)
                                pbar.step()
                            del a, ref_feats
                finally:
                    pbar.close()
                    del fns
                pixel_summary = aggregate_pixels(pixel_rows, names, pixel_keys)

            images: dict[str, dict[str, list[str]]] = {}
            if images_out is not None:
                img_plan: list[tuple[str, str, int, torch.Tensor]] = []
                for name, _ in models:
                    for s in samples:
                        sname = s["name"]
                        steps = captured.get((name, sname)) or {}
                        wanted_steps = sorted(steps)
                        if images_steps == "final" and wanted_steps:
                            wanted_steps = wanted_steps[-1:]
                        files = images.setdefault(name, {}).setdefault(sname, [])
                        for step in wanted_steps:
                            fn = f"{safe(name)}__{safe(sname)}__s{step:03d}.png"
                            files.append(fn)
                            if (name, sname, step) not in saved_images:
                                img_plan.append((name, sname, step, steps[step]))
                if img_plan:
                    ibar = Bar(len(img_plan), desc="images")
                    try:
                        for name, sname, step, lat in img_plan:
                            fn = f"{safe(name)}__{safe(sname)}__s{step:03d}.png"
                            ibar.set_desc(f"{name}/{sname} s{step}")
                            save_png(vae, lat, images_out / fn, pixel_device, writer=png_writer)
                            saved_images.add((name, sname, step))
                            ibar.step()
                    finally:
                        ibar.close()
        finally:
            if png_writer is not None:
                png_writer.close()
        if vae is not None:
            del vae
            env.unload()

    result = {
        "created": time.strftime("%Y-%m-%dT%H:%M:%S"),
        "comfyui": str(args.comfyui),
        "reference": ref,
        "models": [{"name": n, "path": str(p)} for n, p in models],
        "samples": samples,
        "metrics": list(METRICS),
        "rows": rows,
        "final_rows": final_rows,
        "identical_steps": identical,
        "summary": summary,
        "trajectory_summary": trajectory,
    }
    if sampling_sec:
        result["sampling_sec_per_img"] = sampling_sec
    if pixel_summary:
        result["pixels"] = args.pixels
        result["pixel_metrics"] = pixel_keys
        result["pixel_rows"] = pixel_rows
        result["pixel_summary"] = pixel_summary
    pairwise = compute_pairwise(final_rows, pixel_rows, names)
    if pairwise:
        result["pairwise"] = pairwise
    if images:
        result["images"] = images
        result["images_dir"] = str(args.images)
    if dest is not None:
        dest.parent.mkdir(parents=True, exist_ok=True)
        dest.write_text(json.dumps(result, indent=2), encoding="utf-8")
        log(f"results: {dest}")

    print_table(summary, f"{ref} (final step {last})")
    print_table(trajectory, f"{ref} (trajectory mean over every step)")
    if pixel_summary:
        label = "final step" if args.pixels == "final" else "mean over every step"
        print_pixel_table(pixel_summary, pixel_keys, f"{ref} (pixels, {label})")
    print_pairwise(pairwise)
    if len(samples) < 32:
        print(
            f"\nwarning: {len(samples)} samples. The per-prompt spread of paired SNR is "
            f"about 3 dB, so {len(samples)} samples resolves roughly "
            f"{3.0 * 2.8 / math.sqrt(len(samples)):.1f} dB and anything smaller is noise.",
            file=sys.stderr,
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
