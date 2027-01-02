#!/usr/bin/env python3
"""Compare the sampling trajectory of original and quantized models.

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
import random
import re
import shutil
import sys
import time
from contextlib import ExitStack
from pathlib import Path
from typing import Any

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from ditquant.gpu_env import configure_cuda_allocator  # noqa: E402
from ditquant.safetensors_meta import sanitize_json as _sanitize_json  # noqa: E402

configure_cuda_allocator()

import torch  # noqa: E402

from ditquant.ptq import inputs, progress  # noqa: E402
from ditquant.ptq.comfy_env import ComfyEnv, release_host_memory  # noqa: E402
from ditquant.ptq.progress import Bar, Bars  # noqa: E402
from tools import compare_cache as cc  # noqa: E402
from tools import custom_loaders as cl  # noqa: E402
from tools._pixel_metrics import (  # noqa: E402
    ALL_PIXEL_METRICS,
    AsyncPngWriter,
    PixelMetricEngine,
    build_engine_with_fallback,
    save_png_atomic,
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
STDOUT_PIXEL_METRICS = (
    "px_psnr",
    "px_ms_ssim",
    "px_lpips",
    "px_dists",
    "px_lpips_patch",
    "px_temp_psnr",
    "px_temp_err",
    "aud_snr_db",
    "aud_stft_l1",
)
EXTRA_MEDIA_METRICS = ("px_temp_psnr", "px_temp_err", "aud_snr_db", "aud_stft_l1", "aud_cos")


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


def _source_labels(paths: list[str | Path]) -> list[str]:
    """Short unique source labels (no `/`) for sample specs, disambiguating colliding stems."""
    stems = [Path(str(p)).stem for p in paths]
    if len(set(stems)) == len(stems):
        return stems
    counts: dict[str, int] = {}
    for st in stems:
        counts[st] = counts.get(st, 0) + 1
    out: list[str] = []
    used: set[str] = set()
    for p, st in zip(paths, stems):
        if counts[st] == 1:
            lbl = st
        else:
            parts = [seg for seg in str(p).replace("\\", "/").split("/") if seg]
            if len(parts) >= 3 and parts[-2] == "samples" and parts[-3] == "user":
                cand = f"user-{st}"
            elif len(parts) >= 2:
                cand = f"{parts[-2]}-{st}"
            else:
                cand = st
            lbl = cand
            idx = 2
            while lbl in used:
                lbl = f"{cand}-{idx}"
                idx += 1
        used.add(lbl)
        out.append(lbl)
    return out


def balanced_quotas(counts: list[int], total: int) -> list[int]:
    """Distribute *total* samples as evenly as possible across files (water-filling)."""
    if total <= 0:
        return [0] * len(counts)
    caps = [max(0, int(c)) for c in counts]
    if total >= sum(caps):
        return list(caps)
    alloc = [0] * len(caps)
    rem = int(total)
    active = [i for i, c in enumerate(caps) if c > 0]
    while rem > 0 and active:
        q, extra = divmod(rem, len(active))
        progressed = False
        next_active: list[int] = []
        for i in active:
            spare = caps[i] - alloc[i]
            if spare <= q:
                alloc[i] += spare
                rem -= spare
                progressed = True
            else:
                next_active.append(i)
        if not progressed:
            for idx_pos, i in enumerate(active):
                want = q + (1 if idx_pos < extra else 0)
                take = min(want, caps[i] - alloc[i])
                alloc[i] += take
                rem -= take
            break
        active = next_active
    return alloc


def load_spec(path: str) -> tuple[dict, list[dict]]:
    from ditquant.safetensors_meta import normalize_frames
    from ditquant.sample_input import resolve_sample_path

    spec_path = resolve_sample_path(path)
    spec = json.loads(spec_path.read_text(encoding="utf-8"))
    raw_samples = spec.get("samples")
    if not isinstance(raw_samples, list) or not raw_samples:
        raise SystemExit("input: 'samples' must be a non-empty list")
    src_label = spec_path.stem
    samples = []
    for i, raw in enumerate(raw_samples):
        if not isinstance(raw, dict) or not raw.get("prompt"):
            raise SystemExit(f"input: samples[{i}] needs a prompt")
        raw_fr = raw.get("frames", spec.get("frames"))
        try:
            nf = normalize_frames(raw_fr) if raw_fr is not None else None
        except ValueError as exc:
            raise SystemExit(f"input: samples[{i}]: {exc}") from None
        entry = {
            "name": str(raw.get("name") or f"s{i}"),
            "source": src_label,
            "prompt": str(raw["prompt"]),
            "negative": str(raw.get("negative", spec.get("negative", ""))),
            "seed": int(raw.get("seed", i)),
            "steps": int(raw.get("steps", spec.get("steps", 8))),
            "cfg": float(raw.get("cfg", spec.get("cfg", 1.0))),
            "sampler": str(raw.get("sampler", spec.get("sampler", "euler"))),
            "scheduler": str(raw.get("scheduler", spec.get("scheduler", "simple"))),
            "width": int(raw.get("width", spec.get("width", 512))),
            "height": int(raw.get("height", spec.get("height", 512))),
        }
        if nf is not None:
            entry["frames"] = nf
        samples.append(entry)
    return spec, samples


def load_specs(paths: list[str] | str) -> tuple[dict, list[dict], dict[str, int]]:
    """Load one or more sample spec JSONs, preserving per-file indices for bucket cache hits.

    Single-file inputs keep sample names untouched for 100% backwards compatibility.
    Multi-file inputs namespace each sample as ``<source>/<name>`` and attach ``source``
    while recording each sample's original per-file index in *spec_indices* so
    ``--resolution`` / ``--aspect-ratios`` buckets match single-file runs identically.
    """
    from ditquant.sample_input import resolve_sample_path

    plist = [paths] if isinstance(paths, str) else [str(p) for p in paths if str(p).strip()]
    if not plist:
        raise SystemExit("input: at least one --input spec file is required")
    if len(plist) == 1:
        spec, samples = load_spec(plist[0])
        spec_indices = {s["name"]: i for i, s in enumerate(samples)}
        return spec, samples, spec_indices

    resolved = [resolve_sample_path(p) for p in plist]
    labels = _source_labels(resolved)
    first_spec: dict = {}
    merged: list[dict] = []
    spec_indices: dict[str, int] = {}
    seen_names: set[str] = set()
    for idx_f, (raw_p, lbl) in enumerate(zip(plist, labels)):
        spec_i, samps_i = load_spec(raw_p)
        if idx_f == 0:
            first_spec = dict(spec_i)
        else:
            # Fill missing top-level clip/vae fallbacks from later specs if first omitted them.
            for k in ("clip", "vae"):
                if not first_spec.get(k) and spec_i.get(k):
                    first_spec[k] = spec_i[k]
        for orig_idx, s in enumerate(samps_i):
            orig_name = s["name"]
            full_name = f"{lbl}/{orig_name}"
            if full_name in seen_names:
                n = 2
                while f"{full_name}_{n}" in seen_names:
                    n += 1
                full_name = f"{full_name}_{n}"
            seen_names.add(full_name)
            s = dict(s)
            s["name"] = full_name
            s["source"] = lbl
            merged.append(s)
            spec_indices[full_name] = orig_idx
    return first_spec, merged, spec_indices


def select_samples(
    samples: list[dict],
    max_samples: int | None = None,
    order: str = "sequential",
    seed: int = 0,
    only_names: list[str] | None = None,
) -> list[dict]:
    """Select samples by explicit names, or evenly slice across sources up to *max_samples*."""
    if only_names:
        wanted = [n.strip() for n in only_names if n.strip()]
        by_name = {s["name"]: s for s in samples}
        # Also allow unambiguous bare suffix lookup when multi-source names are `<source>/<name>`.
        bare_hits: dict[str, list[dict]] = {}
        for s in samples:
            nm = s["name"]
            if "/" in nm:
                bare_hits.setdefault(nm.split("/", 1)[1], []).append(s)
        missing: list[str] = []
        seen: set[str] = set()
        picked: list[dict] = []
        for n in wanted:
            hit = by_name.get(n)
            if hit is None and n in bare_hits and len(bare_hits[n]) == 1:
                hit = bare_hits[n][0]
            if hit is None:
                missing.append(n)
                continue
            if hit["name"] not in seen:
                seen.add(hit["name"])
                picked.append(hit)
        if missing:
            raise SystemExit(
                f"--samples: unknown sample name(s): {', '.join(missing[:5])}"
                + (" ..." if len(missing) > 5 else "")
            )
        if not picked:
            raise SystemExit("--samples: no samples selected")
        return picked
    if max_samples is None or max_samples <= 0 or max_samples >= len(samples):
        return list(samples)

    # Group by source preserving file order; balanced water-filling when >= 2 sources.
    groups: list[list[dict]] = []
    group_idx: dict[str, int] = {}
    for s in samples:
        src = str(s.get("source") or "")
        gi = group_idx.get(src)
        if gi is None:
            group_idx[src] = len(groups)
            groups.append([s])
        else:
            groups[gi].append(s)

    if len(groups) <= 1:
        if order == "random":
            return random.Random(seed).sample(list(samples), max_samples)
        return list(samples[:max_samples])

    quotas = balanced_quotas([len(g) for g in groups], max_samples)
    rng = random.Random(seed) if order == "random" else None
    out: list[dict] = []
    for g, q in zip(groups, quotas):
        if q <= 0:
            continue
        if q >= len(g):
            out.extend(g)
        elif rng is not None:
            out.extend(rng.sample(g, q))
        else:
            out.extend(g[:q])
    return out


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


def _tensor_metrics(a: torch.Tensor, b: torch.Tensor, device: torch.device | str | None = None) -> dict:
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
        "snr_db": (
            math.inf
            if mse == 0
            else (-math.inf if power <= 0 else 10.0 * math.log10(power / mse))
        ),
        "cos": float(torch.dot(a, b) / (a.norm() * b.norm() + 1e-30)),
        "var_ratio": float(b.var(unbiased=False)) / var_a if var_a else 1.0,
        "outlier_pct": 100.0 * float((d.abs() > 0.05 * peak).double().mean()),
    }


def metrics(a, b, device: torch.device | str | None = None) -> dict:
    """Latent-space error of *b* against *a* (plain tensor or multi-stream `NestedTensor`)."""
    from ditquant.ptq import latents as latmod

    sa = latmod.streams(a)
    sb = latmod.streams(b)
    out = _tensor_metrics(sa[0], sb[0], device=device)
    if len(sa) >= 2 and len(sb) >= 2:
        aux = _tensor_metrics(sa[1], sb[1], device=device)
        out["audio_snr_db"] = aux["snr_db"]
        out["audio_rel_rmse"] = aux["rel_rmse"]
    return out


def run_sample(model, positive, negative, s: dict, bars=None) -> dict[int, Any]:
    """Sample one prompt and keep the latent after every step.

    Intermediate steps stay on device during the sampling loop and move to CPU
    once after `inputs.sample()` returns, avoiding blocking per-step GPU->CPU
    synchronizations. Handles plain 4D/5D tensors and `NestedTensor` AV latents.
    """
    from ditquant.ptq import latents as latmod

    fr = s.get("frames")
    latent = (
        inputs.empty_latent(model, (s["width"], s["height"]), frames=fr)
        if fr is not None
        else inputs.empty_latent(model, (s["width"], s["height"]))
    )
    steps_dev: dict[int, Any] = {}

    def callback(step, x0, x, total):
        # ComfyUI's sampler callback passes 0-based indices (0..steps-1);
        # record 1-based step numbers (1..steps) so 8 steps ends at step 8.
        steps_dev[int(step) + 1] = latmod.detach_clone(x)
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
        scheduler=s.get("scheduler", "simple"),
        disable_pbar=True,
    )
    # The callback reports the state *before* the last denoise, which is still
    # noisy; the sampler's return value is the finished latent. Keep the latter
    # for the last step or every image ends up looking like grain.
    if steps_dev:
        steps_dev[max(steps_dev)] = latmod.detach_clone(final)
    if not steps_dev:
        raise SystemExit(f"{s['name']}: the sampler reported no steps")
    return {st: latmod.to_cpu_fp32(t) for st, t in steps_dev.items()}


def safe(name: str) -> str:
    return re.sub(r"[^A-Za-z0-9._-]+", "_", name).strip("_") or "x"


def _decode(vae, latent, device) -> torch.Tensor:
    """VAE-decode one latent, falling back to tiled decode on OOM.

    The fused decoder allocates its whole upsample buffer at once: ~30 GB for
    flux2's 512-channel decoder at 1024 px, which OOMs on a 32 GB card even
    with nothing else loaded. ComfyUI's own tiled retry inside VAE.decode()
    fails there because the failed attempt's tensors are still alive inside the
    exception; let the frame go first, then decode in tiles.

    Once a given `(vae, latent.shape)` hits OOM, tiled mode is latched on the
    VAE instance so subsequent images skip the doomed untiled attempt.
    """
    from ditquant.ptq import latents as latmod

    latent = latmod.primary(latent)
    shape = tuple(latent.shape)
    tiled_shapes = getattr(vae, "_ditquant_tiled_shapes", None)
    if tiled_shapes is None:
        tiled_shapes = set()
        try:
            vae._ditquant_tiled_shapes = tiled_shapes
        except Exception:
            pass
    with torch.inference_mode():
        lat = latent.to(device)
        if shape in tiled_shapes:
            return vae.decode_tiled(lat, tile_x=64, tile_y=64, overlap=16)
        try:
            pixels = vae.decode(lat)
        except (torch.OutOfMemoryError, SystemError) as exc:
            # comfy_aimdo's ctypes _native_log callback can turn a C++ CUDA OOM
            # during tensor unwind into SystemError("error return without exception set").
            if isinstance(exc, SystemError) and "exception" not in str(exc).lower():
                raise
            pixels = None
        if pixels is None:
            tiled_shapes.add(shape)
            gc.collect()
            try:
                import comfy.model_management as mm

                if hasattr(mm, "soft_empty_cache"):
                    mm.soft_empty_cache()
            except Exception:
                pass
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
    save_png_atomic(tensor_to_uint8_hwc(pixels), path, compress_level=4)


def save_png(
    vae, latent: torch.Tensor, path: Path, device, writer: AsyncPngWriter | None = None
) -> None:
    pixels = _decode(vae, latent, device)
    _save_pixels_png(pixels, path, writer=writer)


def decode_pixel_frames(
    vae,
    latent,
    device,
    *,
    max_frames: int | None = None,
) -> tuple[torch.Tensor, list[int]]:
    """VAE-decode one latent to `([K, 3, H, W], frame_indices)` in `[0, 1]` on *device*.

    Images return `([1, 3, H, W], [])`. Multi-frame videos return up to
    `max_frames` evenly spaced generated frames skipping frame 0
    (`([K, 3, H, W], [f1, ...])`).
    """
    from ditquant.ptq import latents as latmod

    mf = None if max_frames is None else int(max_frames)
    with torch.inference_mode():
        pixels = _decode(vae, latent, device)
        frames, indices = latmod.extract_decoded_frames(pixels, max_frames=mf, skip_first=True)
        return frames.to(device=device, dtype=torch.float32, non_blocking=True).clamp_(0, 1), indices


def decode_pixels(vae, latent: torch.Tensor, device) -> torch.Tensor:
    """VAE-decode one latent to a single `[1, 3, H, W]` frame in `[0, 1]` on *device*."""
    frames, _ = decode_pixel_frames(vae, latent, device, max_frames=1)
    return frames


def perceptual_available() -> tuple[bool, str]:
    """Whether lpips/dists can run here -- both fetch weights on first use."""
    try:
        from torchmetrics.functional.image import (
            deep_image_structure_and_texture_similarity as dists,
        )
        from torchmetrics.functional.image import (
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
    if not values:
        return 0.0
    if any(math.isnan(v) for v in values):
        return float("nan")
    s = sorted(values)
    if len(s) == 1:
        return s[0]
    pos = max(0.0, min(1.0, q)) * (len(s) - 1)
    lo = int(math.floor(pos))
    hi = min(len(s) - 1, lo + 1)
    if s[lo] == s[hi]:
        return s[lo]
    return s[lo] + (pos - lo) * (s[hi] - s[lo])


def _std_err(values: list[float]) -> float | None:
    """Sample standard error of the mean (ddof=1), or None when fewer than 2 values."""
    n = len(values)
    if n < 2:
        return None
    mean = sum(values) / n
    var = sum((v - mean) ** 2 for v in values) / (n - 1)
    return math.sqrt(var / n)


def aggregate_latents(rows: list[dict], names: list[str]) -> list[dict]:
    out = []
    for name in names[1:]:
        mine = [r for r in rows if r["model"] == name]
        if not mine:
            continue
        row: dict[str, float | int | str] = {"model": name}
        for m in METRICS:
            values = [float(r[m]) for r in mine]
            fin = [v for v in values if math.isfinite(v)]
            row[m] = (sum(fin) / len(fin)) if fin else values[0]
        snrs = [float(r["snr_db"]) for r in mine]
        fin_snrs = [v for v in snrs if math.isfinite(v)]
        snr_se = _std_err(fin_snrs)
        if snr_se is not None:
            row["snr_se"] = snr_se
        # Exclude only exact-match +inf from tail SNR; keep -inf and NaN so collapsed
        # samples surface in snr_min/snr_p10 instead of being silently hidden.
        nonfinite_bad = sum(
            1 for v in snrs if math.isnan(v) or (math.isinf(v) and v < 0.0)
        )
        non_pos_inf = [v for v in snrs if not (math.isinf(v) and v > 0.0)]
        snr_pool = non_pos_inf if non_pos_inf else snrs
        row["snr_p10"] = _quantile(snr_pool, 0.10)
        row["snr_min"] = float("nan") if any(math.isnan(v) for v in snr_pool) else min(snr_pool)
        if nonfinite_bad:
            row["nonfinite_samples"] = nonfinite_bad
        for aux_k in ("audio_snr_db", "audio_rel_rmse"):
            aux_vals = [float(r[aux_k]) for r in mine if aux_k in r and r[aux_k] is not None]
            if aux_vals:
                fin_aux = [v for v in aux_vals if math.isfinite(v)]
                row[aux_k] = (sum(fin_aux) / len(fin_aux)) if fin_aux else aux_vals[0]
        out.append(row)
    return out


def aggregate_pixels(rows: list[dict], names: list[str], keys: list[str]) -> list[dict]:
    out = []
    all_keys = list(keys)
    for ek in EXTRA_MEDIA_METRICS:
        if ek not in all_keys and any(ek in r for r in rows):
            all_keys.append(ek)
    for name in names[1:]:
        mine = [r for r in rows if r["model"] == name]
        if not mine:
            continue
        row: dict[str, float | str] = {"model": name}
        for k in all_keys:
            values = [float(r[k]) for r in mine if k in r]
            if values:
                fin = [v for v in values if math.isfinite(v)]
                row[k] = (sum(fin) / len(fin)) if fin else values[0]
                if k in ("px_lpips", "px_psnr"):
                    se = _std_err(fin)
                    if se is not None:
                        row[f"{k}_se"] = se
        if "px_lpips" in all_keys and all("px_lpips" in r for r in mine):
            row["px_lpips_max"] = max(float(r["px_lpips"]) for r in mine)
        if "px_dists" in all_keys and all("px_dists" in r for r in mine):
            row["px_dists_max"] = max(float(r["px_dists"]) for r in mine)
        if "px_ms_ssim" in all_keys and all("px_ms_ssim" in r for r in mine):
            row["px_ms_ssim_min"] = min(float(r["px_ms_ssim"]) for r in mine)
        if "px_lpips_patch" in all_keys and all("px_lpips_patch" in r for r in mine):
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
    "px_temp_psnr": "t_psnr",
    "px_temp_err": "t_err",
    "aud_snr_db": "aud_snr",
    "aud_stft_l1": "aud_stft",
    "aud_cos": "aud_cos",
}


def print_pixel_table(summary: list[dict], keys: list[str], ref: str) -> None:
    if not summary or not keys:
        return
    # Keep stdout focused on distinct visual dimensions; px_ssim/px_cos remain in JSON.
    shown = [k for k in STDOUT_PIXEL_METRICS if k in summary[0]]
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
            f"{row[k]:>11.2f}" if k in ("px_psnr", "px_temp_psnr", "aud_snr_db") else f"{row[k]:>11.4f}"
            for k in shown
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
    final_rows: list[dict],
    pixel_rows: list[dict],
    names: list[str],
    *,
    baseline: str | None = None,
) -> list[dict]:
    """Paired win-rates, mean deltas, standard errors, and t-stats vs `baseline` (default `names[1]`)."""
    if len(names) < 3:
        return []
    quant_names = names[1:]
    base_name = baseline if (baseline and baseline in quant_names) else quant_names[0]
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
        ("px_psnr", True, px_by),
    ]
    out = []
    for name in [n for n in quant_names if n != base_name]:
        entry: dict[str, object] = {"model": name, "baseline": base_name, "metrics": {}}
        for metric, higher_better, table in specs:
            deltas = []
            n_pairs = 0
            wins = 0
            for s in samples:
                a = table.get((base_name, s))
                b = table.get((name, s))
                if a is None or b is None or metric not in a or metric not in b:
                    continue
                va = float(a[metric])
                vb = float(b[metric])
                if math.isnan(va) or math.isnan(vb):
                    continue
                n_pairs += 1
                if (vb > va) if higher_better else (vb < va):
                    wins += 1
                if math.isfinite(va) and math.isfinite(vb):
                    deltas.append(vb - va)
            if n_pairs:
                mean_delta = (sum(deltas) / len(deltas)) if deltas else 0.0
                stat: dict[str, float | int] = {
                    "wins": wins,
                    "n": n_pairs,
                    "mean_delta": mean_delta,
                }
                se_delta = _std_err(deltas)
                if se_delta is not None:
                    stat["se_delta"] = se_delta
                    if se_delta > 1e-15:
                        t_stat = mean_delta / se_delta
                        if math.isfinite(t_stat):
                            stat["t_stat"] = t_stat
                entry["metrics"][metric] = stat
        out.append(entry)
    return out


def _fmt_pairwise_metric(label: str, s: dict, dec: int, unit: str = "") -> str:
    se = s.get("se_delta")
    t_stat = s.get("t_stat")
    sig = "*" if (t_stat is not None and abs(float(t_stat)) >= 2.0) else ""
    if se is not None:
        return f"{label} {s['wins']}/{s['n']} ({s['mean_delta']:+.{dec}f}±{se:.{dec}f}{unit}{sig})"
    return f"{label} {s['wins']}/{s['n']} ({s['mean_delta']:+.{dec}f}{unit})"


def print_pairwise(pairwise: list[dict]) -> None:
    if not pairwise:
        return
    base = pairwise[0]["baseline"]
    has_se = any(
        "se_delta" in s
        for item in pairwise
        for s in (item.get("metrics") or {}).values()
    )
    suffix = "wins/n, mean delta ± SE; * |t|>=2" if has_se else "wins/n, mean delta"
    print(f"\npaired head-to-head vs {base} ({suffix})")
    for item in pairwise:
        parts = []
        m = item["metrics"]
        if "snr_db" in m:
            parts.append(_fmt_pairwise_metric("snr", m["snr_db"], 2, " dB"))
        if "px_lpips" in m:
            parts.append(_fmt_pairwise_metric("lpips", m["px_lpips"], 4))
        if "px_lpips_patch" in m:
            parts.append(_fmt_pairwise_metric("patch", m["px_lpips_patch"], 4))
        if "px_dists" in m:
            parts.append(_fmt_pairwise_metric("dists", m["px_dists"], 4))
        if "px_ms_ssim" in m:
            parts.append(_fmt_pairwise_metric("ms_ssim", m["px_ms_ssim"], 4))
        if "px_psnr" in m:
            parts.append(_fmt_pairwise_metric("psnr", m["px_psnr"], 2, " dB"))
        if parts:
            print(f"  {item['model']:<22} " + " | ".join(parts))


def _build_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(
        description="Compare latent and pixel fidelity of original vs quantized models "
                    "(SNR/p10/min, var_ratio, LPIPS/DISTS/MS-SSIM tails, paired win-rates)"
    )
    ap.add_argument("orig", help="reference model")
    ap.add_argument("quant", nargs="+", help="models to compare against the reference")
    ap.add_argument(
        "--input",
        action="append",
        required=True,
        metavar="FILE",
        help="sample spec JSON (repeat --input to combine multiple sample sets evenly)",
    )
    ap.add_argument("--comfyui", default=None, help="ComfyUI checkout to import (default: COMFYUI_PATH)")
    ap.add_argument("--clip", metavar="FILE", help="override CLIP / text encoder filename or path")
    ap.add_argument("--clip-type", metavar="TYPE", help="override ComfyUI CLIP type (e.g. qwen_image, flux2)")
    ap.add_argument("--vae", metavar="FILE", help="override VAE filename or path")
    ap.add_argument(
        "--audio-vae",
        metavar="FILE",
        help="override audio VAE filename or path for audio-video models (auto-detected when omitted)",
    )
    ap.add_argument("--json", metavar="FILE", help="also write the result table to this file")
    ap.add_argument("--force", action="store_true", help="overwrite an existing result file")
    ap.add_argument(
        "--images",
        metavar="DIR",
        help="decode latents to images here (needs 'vae'; PNG by default or lossless WebP with DITQUANT_COMPARE_WEBP=1; pass 'cache' with --cache-dir to store in shared cache)",
    )
    ap.add_argument(
        "--images-steps",
        choices=("auto", "final", "all"),
        default="auto",
        help="which denoising steps to save as images with --images (auto: 'all' when --pixels all, else 'final')",
    )
    ap.add_argument(
        "--pixels",
        choices=("none", "final", "all"),
        default="none",
        help="also compare decoded pixels (needs 'vae'): psnr, ms-ssim (mean/min), "
             "lpips/dists (mean/max), localized patch_lpips, and paired head-to-head win-rates",
    )
    ap.add_argument(
        "--video-frames",
        type=int,
        default=None,
        metavar="N",
        help="number of evenly spaced lossless PNG frames to extract per video clip for pixel metrics & Visual A/B "
             "(default: auto — 8 for <=32f clips, 16 for 33..160f clips, 24 for >160f)",
    )
    add_sampling_overrides(ap)
    ap.add_argument(
        "--max-samples",
        type=int,
        default=None,
        metavar="N",
        help="run only the first N (or N randomly chosen) samples from the input spec",
    )
    ap.add_argument(
        "--sample-order",
        choices=("sequential", "random"),
        default="sequential",
        help="how --max-samples selects from the spec (default: sequential; random uses --seed or 0)",
    )
    ap.add_argument(
        "--samples",
        metavar="NAMES",
        help="comma-separated sample names to run from the spec (overrides --max-samples/--sample-order)",
    )
    ap.add_argument(
        "--calib-prompts",
        metavar="FILE",
        help="warn when an eval prompt also appears in this calibration set",
    )
    ap.add_argument(
        "--cache-dir",
        metavar="DIR",
        help="shared content-addressed per-model cache directory (reuses latents & images across runs)",
    )
    ap.add_argument(
        "--no-cache",
        action="store_true",
        help="bypass reading existing --cache-dir entries and re-sample / re-decode fresh",
    )
    ap.add_argument(
        "--latents",
        metavar="FILE",
        help="legacy single-file latent cache; reuse sampled tensors when the file exists",
    )
    cl.add_loader_args(ap)
    ap.add_argument(
        "--attention",
        choices=("default", "sdpa", "flash", "ck", "sage"),
        default="default",
        help="ComfyUI attention backend: default/sdpa (PyTorch SDPA), "
             "ck (--use-ck-attention, comfy_kitchen INT8), "
             "flash (--use-flash-attention), sage (--use-sage-attention)",
    )
    ap.add_argument(
        "--gpus",
        metavar="SPEC",
        default=None,
        help="GPU ID(s) to run on, e.g. '0,1,2,3', '0,2', '1', or 'all' "
             "(>=2 GPUs shards models/samples across parallel worker processes)",
    )
    ap.add_argument("-q", "--quiet", action="store_true")
    return ap


def _file_size(p: str) -> int | None:
    try:
        return Path(p).stat().st_size if Path(p).is_file() else None
    except OSError:
        return None


def _resolve_run_inputs(args):
    """Resolve sample list, models, CLIP/VAE specs, and cache flags from CLI args."""
    spec, all_samples, spec_indices = load_specs(args.input)
    seed_val = getattr(args, "seed", None)
    only_names = [s.strip() for s in args.samples.split(",") if s.strip()] if args.samples else None
    samples = select_samples(
        all_samples,
        max_samples=args.max_samples,
        order=args.sample_order,
        seed=int(seed_val) if seed_val is not None else 0,
        only_names=only_names,
    )
    samples = apply_overrides(samples, args, spec_indices=spec_indices)
    if args.calib_prompts:
        check_leak(samples, args.calib_prompts)
    quant_names = cc.disambiguate_model_names(args.quant, reserved={"orig"})
    models = [("orig", args.orig)] + list(zip(quant_names, args.quant))
    names = [n for n, _ in models]

    # Precedence: CLI flags > sample spec JSON > quantized checkpoint metadata.
    inherited_clip, inherited_vae = inherited_model_facts(models)
    clip_spec = dict(spec.get("clip") or inherited_clip or {})
    if args.clip:
        clip_spec["path"] = args.clip
    if args.clip_type:
        clip_spec["type"] = args.clip_type
    vae_spec = dict(spec.get("vae") or inherited_vae or {})
    if args.vae:
        vae_spec["path"] = args.vae
    raw_avae = spec.get("audio_vae")
    audio_vae_spec: dict[str, Any] = (
        dict(raw_avae)
        if isinstance(raw_avae, dict)
        else ({"path": str(raw_avae)} if isinstance(raw_avae, str) and raw_avae.strip() else {})
    )
    if getattr(args, "audio_vae", None):
        audio_vae_spec["path"] = args.audio_vae
    if (args.images or args.pixels != "none") and not vae_spec.get("path"):
        flag = "--images" if args.images else "--pixels"
        raise SystemExit(
            f"{flag} needs a VAE: pass --vae, set one in the input file, or point at a "
            "checkpoint whose metadata records it"
        )

    cache_dir = Path(args.cache_dir).expanduser().resolve() if args.cache_dir else None
    use_cache_read = cache_dir is not None and not args.no_cache
    images_in_cache = bool(args.images and str(args.images).strip().lower() == "cache")
    if images_in_cache and cache_dir is None:
        raise SystemExit("--images cache requires --cache-dir")
    images_steps = (
        ("all" if args.pixels == "all" else "final")
        if args.images_steps == "auto"
        else args.images_steps
    )
    need_all_steps = args.pixels == "all" or (bool(args.images) and images_steps == "all")
    return (
        samples, models, names, clip_spec, vae_spec, audio_vae_spec,
        cache_dir, use_cache_read, images_in_cache, images_steps, need_all_steps,
    )


def _write_and_print_results(
    args,
    dest: Path | None,
    ref: str,
    names: list[str],
    models: list[tuple[str, str]],
    model_ids: dict[str, str],
    loader_ids: dict[str, str],
    samples: list[dict],
    clip_spec: dict,
    vae_spec: dict,
    vae_id: str,
    rows: list[dict],
    final_rows: list[dict],
    identical: int,
    summary: list[dict],
    trajectory: list[dict],
    last: int | None,
    sampling_sec: dict[str, float],
    timing: dict[str, dict],
    pixel_keys: list[str],
    pixel_rows: list[dict],
    pixel_summary: list[dict],
    images: dict[str, dict[str, list[str]]],
    images_in_cache: bool,
    cache_dir: Path | None,
    cache_refs: set[str],
    log,
    attention_backend: str | None = None,
    videos: dict[str, dict[str, dict[str, Any]]] | None = None,
    audio_vae_spec: dict[str, Any] | None = None,
) -> None:
    result = {
        "created": time.strftime("%Y-%m-%dT%H:%M:%S"),
        "comfyui": str(args.comfyui),
        "reference": ref,
        **({"attention": attention_backend} if attention_backend else {}),
        "models": [
            {
                "name": n,
                "path": str(p),
                "size_bytes": _file_size(p),
                **({"sha16": model_ids[n]} if n in model_ids else {}),
                **({"loader": loader_ids[n]} if n in loader_ids else {}),
            }
            for n, p in models
        ],
        "samples": samples,
        "metrics": list(METRICS),
        "rows": rows,
        "final_rows": final_rows,
        "identical_steps": identical,
        "summary": summary,
        "trajectory_summary": trajectory,
    }
    if clip_spec.get("path"):
        cname, ctype = cc.clip_cache_identity(clip_spec)
        result["clip"] = {"path": cname, "type": ctype}
    if vae_spec.get("path"):
        result["vae"] = {"path": Path(str(vae_spec["path"])).name, "id": vae_id}
    if audio_vae_spec and audio_vae_spec.get("path"):
        result["audio_vae"] = {"path": Path(str(audio_vae_spec["path"])).name}
    if sampling_sec:
        result["sampling_sec_per_img"] = sampling_sec
    if timing:
        result["timing"] = timing
    if pixel_summary:
        result["pixels"] = args.pixels
        result["pixel_metrics"] = pixel_keys
        result["pixel_rows"] = pixel_rows
        result["pixel_summary"] = pixel_summary
    raw_inputs = args.input if isinstance(args.input, list) else ([args.input] if args.input else [])
    if raw_inputs:
        result["inputs"] = [Path(str(p)).name for p in raw_inputs]
    cmp_cfg: dict[str, object] = {}
    if raw_inputs:
        norm_inputs: list[str] = []
        for raw_in in raw_inputs:
            p_in = Path(str(raw_in))
            parts = p_in.parts
            if len(parts) >= 3 and parts[-2] == "samples" and parts[-3] == "user":
                norm_inputs.append(f"user/{p_in.name}")
            else:
                norm_inputs.append(p_in.name)
        cmp_cfg["inputs"] = norm_inputs
    if getattr(args, "max_samples", None) is not None:
        cmp_cfg["max_samples"] = int(args.max_samples)
    if getattr(args, "sample_order", None):
        cmp_cfg["sample_order"] = str(args.sample_order)
    if getattr(args, "samples", None):
        sel_names = [s.strip() for s in str(args.samples).split(",") if s.strip()]
        if sel_names:
            cmp_cfg["samples"] = sel_names
    if getattr(args, "steps", None) is not None:
        cmp_cfg["steps"] = int(args.steps)
    if getattr(args, "cfg", None) is not None:
        cmp_cfg["cfg"] = float(args.cfg)
    if getattr(args, "sampler", None):
        cmp_cfg["sampler"] = str(args.sampler)
    if getattr(args, "scheduler", None):
        cmp_cfg["scheduler"] = str(args.scheduler)
    if getattr(args, "resolution", None):
        cmp_cfg["resolution"] = str(args.resolution)
    if getattr(args, "aspect_ratios", None):
        cmp_cfg["aspect_ratios"] = str(args.aspect_ratios)
    if getattr(args, "resolution_multiple", None) is not None and int(args.resolution_multiple) != 64:
        cmp_cfg["resolution_multiple"] = int(args.resolution_multiple)
    if getattr(args, "size", None) is not None:
        cmp_cfg["width"] = int(args.size)
        cmp_cfg["height"] = int(args.size)
    else:
        if getattr(args, "width", None) is not None:
            cmp_cfg["width"] = int(args.width)
        if getattr(args, "height", None) is not None:
            cmp_cfg["height"] = int(args.height)
    if getattr(args, "seed", None) is not None:
        cmp_cfg["seed"] = int(args.seed)
    if getattr(args, "frames", None) is not None:
        cmp_cfg["frames"] = int(args.frames)
    if audio_vae_spec and audio_vae_spec.get("path"):
        cmp_cfg["audio_vae"] = Path(str(audio_vae_spec["path"])).name
    if getattr(args, "images", None) and getattr(args, "images_steps", None):
        cmp_cfg["images_steps"] = str(args.images_steps)
    raw_loaders = getattr(args, "loader", None) or []
    if raw_loaders:
        cmp_cfg["loader"] = [str(x) for x in raw_loaders]
    if cmp_cfg:
        result["compare_config"] = cmp_cfg
    # Per-domain breakdown when >= 2 sample sources are combined
    source_order: list[str] = []
    source_samples: dict[str, set[str]] = {}
    for s in samples:
        src_lbl = str(s.get("source") or "")
        if not src_lbl:
            continue
        if src_lbl not in source_samples:
            source_order.append(src_lbl)
            source_samples[src_lbl] = set()
        source_samples[src_lbl].add(s["name"])
    if len(source_order) >= 2:
        domain_summary = []
        for src_lbl in source_order:
            snames = source_samples[src_lbl]
            d_fin = [r for r in final_rows if r.get("sample") in snames]
            d_px = [r for r in pixel_rows if r.get("sample") in snames]
            entry: dict[str, object] = {
                "source": src_lbl,
                "n_samples": len(snames),
                "summary": aggregate_latents(d_fin, names),
            }
            if pixel_keys and d_px:
                entry["pixel_summary"] = aggregate_pixels(d_px, names, pixel_keys)
            domain_summary.append(entry)
        result["domain_summary"] = domain_summary
    pairwise = compute_pairwise(final_rows, pixel_rows, names)
    if pairwise:
        result["pairwise"] = pairwise
    if images:
        result["images"] = images
        result["images_dir"] = str(cache_dir) if images_in_cache else str(args.images)
        if images_in_cache:
            result["images_storage"] = "cache"
    if videos:
        result["videos"] = videos
        if "images_dir" not in result:
            result["images_dir"] = str(cache_dir) if images_in_cache else str(args.images)
            if images_in_cache:
                result["images_storage"] = "cache"
    if cache_dir is not None and cache_refs:
        result["cache_refs"] = sorted(cache_refs)
    if dest is not None:
        dest.parent.mkdir(parents=True, exist_ok=True)
        dest.write_text(json.dumps(_sanitize_json(result), indent=2, allow_nan=False), encoding="utf-8")
        log(f"results: {dest}")

    non_default_attn = (
        attention_backend
        if attention_backend and attention_backend not in ("pytorch", "default", "sdpa")
        else None
    )
    attn_suffix = f", attn={non_default_attn}" if non_default_attn else ""
    if non_default_attn:
        print(f"\n[attention] non-default attention backend: {non_default_attn}")
    print_table(summary, f"{ref} (final step {last}{attn_suffix})")
    print_table(trajectory, f"{ref} (trajectory mean over every step{attn_suffix})")
    if pixel_summary:
        label = "final step" if args.pixels == "final" else "mean over every step"
        print_pixel_table(pixel_summary, pixel_keys, f"{ref} (pixels, {label}{attn_suffix})")
    print_pairwise(pairwise)
    if len(samples) < 32:
        print(
            f"\nwarning: {len(samples)} samples. The per-prompt spread of paired SNR is "
            f"about 3 dB, so {len(samples)} samples resolves roughly "
            f"{3.0 * 2.8 / math.sqrt(len(samples)):.1f} dB and anything smaller is noise.",
            file=sys.stderr,
        )


def main(argv=None) -> int:
    from ditquant import gpu_env as gpuenv
    from ditquant import paths as pathsmod

    args = _build_parser().parse_args(argv)
    try:
        gpu_ids = gpuenv.resolve_gpu_list(args.gpus)
    except ValueError as exc:
        raise SystemExit(f"error: {exc}") from exc
    if gpu_ids and torch.cuda.is_available():
        try:
            idx = gpuenv.local_cuda_device_index(gpu_ids[0], torch.cuda.device_count())
        except ValueError as exc:
            raise SystemExit(f"error: {exc}") from exc
        if idx is not None:
            torch.cuda.set_device(idx)
    if not args.comfyui:
        args.comfyui = os.environ.get("COMFYUI_PATH") or None
    if not args.comfyui and not args.cache_dir:
        raise SystemExit("error: --comfyui or COMFYUI_PATH is required")

    # Checked before the first forward pass: a comparison takes minutes to an
    # hour, and discovering an unwritable target at the end wastes all of it.
    dest = result_path(args)
    if dest is not None:
        ensure_writable(dest, args.force)

    try:
        loader_registry = cl.registry_from_args(args)
    except ValueError as exc:
        raise SystemExit(f"error: {exc}") from exc

    (
        samples, models, names, clip_spec, vae_spec, audio_vae_spec, cache_dir,
        use_cache_read, images_in_cache, images_steps, need_all_steps,
    ) = _resolve_run_inputs(args)
    log = (lambda *a: None) if args.quiet else progress.write
    if args.attention not in ("default", "sdpa"):
        log(
            f"[attention] non-default attention backend selected: --attention {args.attention} "
            "(cache keys isolated from default/sdpa)"
        )

    loader_ids: dict[str, str] = {}
    if loader_registry is not None:
        from ditquant import paths as pathsmod

        for i, (name, path) in enumerate(models):
            probe_path = Path(path)
            if not probe_path.is_file() and args.comfyui:
                try:
                    probe_path = pathsmod.resolve_model(path, args.comfyui, "diffusion")
                except Exception:
                    probe_path = Path(path)
            try:
                lid = loader_registry.cache_id_for(
                    probe_path, is_ref=(i == 0), comfyui_path=args.comfyui
                )
            except RuntimeError as exc:
                raise SystemExit(f"error: {exc}") from exc
            if lid:
                loader_ids[name] = lid

    model_ids: dict[str, str] = {}
    sample_keys: dict[str, str] = {}
    vae_id = cc.vae_cache_id(vae_spec)
    cache_refs: set[str] = set()
    tmp_mgpu_cache: Path | None = None
    work_cache_dir: Path | None = cache_dir
    if len(gpu_ids) >= 2 and work_cache_dir is None:
        import tempfile as _tempfile

        tmp_mgpu_cache = Path(_tempfile.mkdtemp(prefix="ditquant-cmp-cache-"))
        work_cache_dir = tmp_mgpu_cache
    if work_cache_dir is not None:
        work_cache_dir.mkdir(parents=True, exist_ok=True)
        model_ids = cc.resolve_model_cache_ids(
            work_cache_dir, models, loader_ids=loader_ids, log=log
        )
        for s in samples:
            sample_keys[s["name"]] = cc.sample_cache_key(
                s, clip_spec, attention=args.attention
            )

    captured: dict[tuple[str, str], dict[int, torch.Tensor]] = {}
    if args.latents and Path(args.latents).is_file():
        # Sampling is the expensive half; a second pass over the same latents
        # with different metrics should not repeat it.
        captured.update(torch.load(args.latents, map_location="cpu", weights_only=True))

    if use_cache_read and cache_dir is not None:
        for name, _ in models:
            mid = model_ids[name]
            hits = 0
            for s in samples:
                sname = s["name"]
                if (name, sname) in captured:
                    continue
                skey = sample_keys[sname]
                loaded = cc.load_cached_latents(
                    cache_dir,
                    mid,
                    skey,
                    need_all_steps=need_all_steps,
                    expected_steps=int(s["steps"]),
                )
                if loaded is not None:
                    captured[(name, sname)] = loaded
                    cache_refs.add(cc.latent_rel_path(mid, skey))
                    hits += 1
            if hits:
                log(f"[{name}] latent cache hit: {hits}/{len(samples)} (sha16={mid})")

    pixel_rows: list[dict] = []
    pixel_summary: list[dict] = []
    pixel_keys: list[str] = []
    done = 0
    runs = [
        (name, s) for name, _ in models for s in samples
        if (name, s["name"]) not in captured
    ]
    total = len(runs)

    with ExitStack() as env_stack:
        if tmp_mgpu_cache is not None:
            env_stack.callback(shutil.rmtree, tmp_mgpu_cache, True)
        _env_box: list[ComfyEnv | None] = [None]

        def ensure_env() -> ComfyEnv:
            if _env_box[0] is None:
                try:
                    root = pathsmod.comfyui_root(args.comfyui)
                except FileNotFoundError as exc:
                    raise SystemExit(f"error: {exc}") from exc
                args.comfyui = str(root)
                attn_note = f", attention={args.attention}" if args.attention != "default" else ""
                log(f"[comfy] initializing ComfyUI ({args.comfyui}{attn_note})...")
                try:
                    _env_box[0] = env_stack.enter_context(
                        ComfyEnv(root, attention=args.attention)
                    )
                except (RuntimeError, ValueError) as exc:
                    raise SystemExit(f"error: {exc}") from exc
                actual_attn = getattr(_env_box[0], "attention_backend", None)
                if actual_attn:
                    if args.attention not in ("default", "sdpa") or actual_attn != "pytorch":
                        log(
                            f"[comfy] attention backend: {actual_attn} "
                            f"(non-default: --attention {args.attention})"
                        )
                    else:
                        log(f"[comfy] attention backend: {actual_attn}")
            return _env_box[0]

        positive: dict[str, object] = {}
        negative: dict[str, object] = {}
        needed = {s["name"] for _, s in runs}
        use_multigpu = len(gpu_ids) >= 2 and len(runs) >= 2 and work_cache_dir is not None
        worker_decoded_pngs: set[tuple[str, str, int]] = set()
        worker_attn_backend: str | None = None
        if needed and clip_spec and not use_multigpu:
            env = ensure_env()
            clip_type = clip_spec.get("type", "stable_diffusion")
            log(f"[clip] loading {clip_spec['path']} ({clip_type})...")
            t_clip = time.perf_counter()
            clip = env.load_clip(clip_spec["path"], clip_type)
            # Encode every unique prompt up front, then let the text encoder go:
            # it is several GiB of VRAM the diffusion models can use while
            # sampling. Caching by text avoids re-encoding identical negative
            # prompts (usually "") for every sample.
            encoded_cache: dict[str, object] = {}
            for s in samples:
                if s["name"] in needed:
                    pt = s["prompt"]
                    if pt not in encoded_cache:
                        encoded_cache[pt] = inputs.encode(clip, pt)
                    positive[s["name"]] = encoded_cache[pt]
                    nt = s["negative"]
                    if nt not in encoded_cache:
                        encoded_cache[nt] = inputs.encode(clip, nt)
                    negative[s["name"]] = encoded_cache[nt]
            encoded_cache.clear()
            env.unload_clip(clip)
            clip = None
            log(f"[clip] ready ({len(needed)} prompt(s) encoded in {time.perf_counter() - t_clip:.1f}s)")

        def _save_latents_cache() -> None:
            if not args.latents:
                return
            dest_lat = Path(args.latents)
            dest_lat.parent.mkdir(parents=True, exist_ok=True)
            tmp_lat = dest_lat.with_name(f".{dest_lat.name}.tmp.{os.getpid()}")
            torch.save(captured, tmp_lat)
            os.replace(tmp_lat, dest_lat)

        ref = names[0]
        metric_dev = torch.device("cuda") if torch.cuda.is_available() else None
        prune_steps = (not args.latents) and (not need_all_steps)
        keep_final_after_score = bool(args.pixels != "none" or args.images)
        rows_by_pair: dict[tuple[str, str], list[dict]] = {}
        identical = 0

        def _score_pair_and_prune(cand_name: str, sname: str, *, allow_prune_cand: bool) -> None:
            nonlocal identical
            if cand_name == ref or (cand_name, sname) in rows_by_pair:
                return
            a = captured.get((ref, sname))
            b = captured.get((cand_name, sname))
            if not a or not b:
                return
            pair_rows: list[dict] = []
            for step in sorted(set(a) & set(b)):
                m = metrics(a[step], b[step], device=metric_dev)
                if m["mse"] == 0.0:
                    identical += 1  # the pre-denoise latent is the same noise
                    continue
                pair_rows.append({"model": cand_name, "sample": sname, "step": step, **m})
            rows_by_pair[(cand_name, sname)] = pair_rows
            if allow_prune_cand:
                if keep_final_after_score:
                    last_st = max(b)
                    captured[(cand_name, sname)] = {last_st: b[last_st]}
                else:
                    captured[(cand_name, sname)] = {}

        sampling_sec: dict[str, float] = {}
        timing: dict[str, dict] = {}
        # ComfyUI's own per-call bar is off: one bar over sample runs, one over
        # the steps of the run that is going, both reused in place.
        bars = Bars(total, max((s["steps"] for _, s in runs), default=1), desc="samples")
        try:
            if use_multigpu:
                from tools._compare_multigpu import run_compare_multigpu

                try:
                    root = pathsmod.comfyui_root(args.comfyui)
                except FileNotFoundError as exc:
                    raise SystemExit(f"error: {exc}") from exc
                args.comfyui = str(root)
                missing_by_model: dict[int, list[int]] = {}
                for m_idx, (name, _) in enumerate(models):
                    m_sidxs = [
                        s_idx for s_idx, s in enumerate(samples)
                        if (name, s["name"]) not in captured
                    ]
                    if m_sidxs:
                        missing_by_model[m_idx] = m_sidxs

                raw_loader_args = list(getattr(args, "loader", None) or [])
                decode_pngs = bool((args.pixels != "none" or args.images) and vae_spec.get("path"))
                decode_all_steps = bool(args.pixels == "all" or (args.images and images_steps == "all"))
                # Skip redundant final-step 3D video VAE decode on workers when the parent must
                # perform full-video decode anyway (for MP4 preview export or temporal metrics).
                skip_video_final_decode = bool(args.pixels != "none" or args.images)
                assert work_cache_dir is not None
                t_mgpu0 = time.perf_counter()
                w_timings, w_refs, worker_decoded_pngs, worker_attn_backend = run_compare_multigpu(
                    gpu_ids=gpu_ids,
                    models=models,
                    model_ids=model_ids,
                    loader_ids=loader_ids,
                    samples=samples,
                    sample_keys=sample_keys,
                    missing_by_model=missing_by_model,
                    clip_spec=clip_spec,
                    vae_spec=vae_spec,
                    vae_id=vae_id,
                    work_cache_dir=work_cache_dir,
                    need_all_steps=need_all_steps,
                    decode_pngs=decode_pngs,
                    decode_all_steps=decode_all_steps,
                    skip_video_final_decode=skip_video_final_decode,
                    video_frames=getattr(args, "video_frames", None),
                    use_cache_read=use_cache_read,
                    attention=args.attention,
                    comfyui=args.comfyui,
                    loader_args=raw_loader_args,
                    quiet=args.quiet,
                    bars=bars,
                    done_start=done,
                    total=total,
                    log=log,
                )
                if cache_dir is not None:
                    cache_refs.update(w_refs)
                mgpu_elapsed = time.perf_counter() - t_mgpu0
                log(f"[multi-gpu] finished sampling in {mgpu_elapsed:.1f}s")

                # Merge worker outputs into parent state and update meta.json once per model.
                for m_idx, (name, path) in enumerate(models):
                    mid = model_ids[name]
                    m_new_t = w_timings.get(name) or {}
                    cached_samples = [s for s in samples if (name, s["name"]) in captured]
                    cached_records = (
                        cc.lookup_cached_timing_records(
                            cc.read_model_meta(cache_dir, mid),
                            [(s, sample_keys[s["name"]]) for s in cached_samples],
                        )
                        if cache_dir is not None and cached_samples
                        else []
                    )
                    missing_sidxs = missing_by_model.get(m_idx) or []
                    if not missing_sidxs:
                        t_sum, s_sec = cc.build_timing_summary(cached_records, cached=True)
                        if t_sum is not None and s_sec is not None:
                            timing[name] = t_sum
                            sampling_sec[name] = s_sec
                            log(
                                f"[{name}] cached ({len(samples)}/{len(samples)}; "
                                f"recorded steady {s_sec:.2f} s/img, {t_sum['steady_it_per_sec']:.2f} it/s)"
                            )
                        else:
                            log(f"[{name}] cached ({len(samples)}/{len(samples)})")
                        continue

                    new_records: list[tuple[str, float, int, bool]] = []
                    for s_idx in missing_sidxs:
                        s = samples[s_idx]
                        skey = sample_keys[s["name"]]
                        loaded = cc.load_cached_latents(
                            work_cache_dir,
                            mid,
                            skey,
                            need_all_steps=need_all_steps,
                            expected_steps=int(s["steps"]),
                        )
                        if loaded is None:
                            raise SystemExit(
                                f"error: worker output latent missing for {name}/{s['name']}"
                            )
                        captured[(name, s["name"])] = loaded
                        if m_idx >= 1 and prune_steps:
                            _score_pair_and_prune(name, s["name"], allow_prune_cand=True)
                        t_entry = m_new_t.get(skey)
                        if isinstance(t_entry, dict) and t_entry.get("sec"):
                            new_records.append((
                                s["name"],
                                float(t_entry["sec"]),
                                int(t_entry.get("steps") or s["steps"]),
                                bool(t_entry.get("warmup")),
                            ))
                    if cache_dir is not None and m_new_t:
                        cc.update_model_meta(
                            cache_dir,
                            mid,
                            name=Path(path).stem,
                            size_bytes=_file_size(path),
                            loader=loader_ids.get(name),
                            sample_timings=m_new_t,
                        )
                    t_sum, s_sec = cc.build_timing_summary(
                        cached_records + new_records, cached=False
                    )
                    if t_sum is not None and s_sec is not None:
                        timing[name] = t_sum
                        sampling_sec[name] = s_sec
                        log(
                            f"  [{name}] {len(missing_sidxs)} sample(s) "
                            f"(steady {s_sec:.2f} s/img, {t_sum['steady_it_per_sec']:.2f} it/s)"
                        )
                _save_latents_cache()
            else:
                use_cuda_sync = torch.cuda.is_available()
                for m_idx, (name, path) in enumerate(models):
                    missing = [s for s in samples if (name, s["name"]) not in captured]
                    cached_samples = [s for s in samples if (name, s["name"]) in captured]
                    cached_records = (
                        cc.lookup_cached_timing_records(
                            cc.read_model_meta(cache_dir, model_ids[name]),
                            [(s, sample_keys[s["name"]]) for s in cached_samples],
                        )
                        if cache_dir is not None and cached_samples
                        else []
                    )
                    if not missing:
                        t_sum, s_sec = cc.build_timing_summary(cached_records, cached=True)
                        if t_sum is not None and s_sec is not None:
                            timing[name] = t_sum
                            sampling_sec[name] = s_sec
                            log(
                                f"[{name}] cached ({len(samples)}/{len(samples)}; "
                                f"recorded steady {s_sec:.2f} s/img, {t_sum['steady_it_per_sec']:.2f} it/s)"
                            )
                        else:
                            log(f"[{name}] cached ({len(samples)}/{len(samples)})")
                        continue
                    env = ensure_env()
                    log(f"[{name}] {path}")
                    model = cl.load_model(env, path, loader_registry, is_ref=(m_idx == 0), log=log)
                    new_records = []
                    model_stem = Path(path).stem
                    model_size_bytes = _file_size(path)
                    m_t0 = time.perf_counter()
                    for idx, s in enumerate(missing):
                        if use_cuda_sync:
                            torch.cuda.synchronize()
                        t0 = time.perf_counter()
                        bars.set_desc(f"{name}/{s['name']}")
                        bars.reset_inner(s["steps"])
                        bars.begin()
                        lat_dict = run_sample(
                            model, positive.get(s["name"]), negative.get(s["name"]), s, bars
                        )
                        captured[(name, s["name"])] = lat_dict
                        if use_cuda_sync:
                            torch.cuda.synchronize()
                        dt = time.perf_counter() - t0
                        is_warmup = idx == 0 and len(missing) >= 2
                        new_records.append((s["name"], dt, int(s["steps"]), is_warmup))
                        if cache_dir is not None:
                            mid = model_ids[name]
                            skey = sample_keys[s["name"]]
                            rel_lat, _ = cc.save_cached_latents(
                                cache_dir, mid, skey, lat_dict, keep_all_steps=need_all_steps
                            )
                            cache_refs.add(rel_lat)
                            # Persist timing incrementally per sample (<1 ms atomic replace) so
                            # cancelled runs keep both latent files and accurate speed metadata.
                            cc.update_model_meta(
                                cache_dir,
                                mid,
                                name=model_stem,
                                size_bytes=model_size_bytes,
                                loader=loader_ids.get(name),
                                sample_timings={
                                    skey: {
                                        "name": s["name"],
                                        "sec": round(dt, 3),
                                        "warmup": is_warmup,
                                        "steps": int(s["steps"]),
                                    }
                                },
                            )
                        if m_idx >= 1 and prune_steps:
                            _score_pair_and_prune(name, s["name"], allow_prune_cand=True)
                        bars.end()
                        bars.outer()
                        done += 1
                        if not bars.enabled and not bars.json_progress:
                            print("PROGRESS " + json.dumps({
                                "done": done, "total": total, "model": name,
                                "sample": s["name"], "seconds": round(dt, 2),
                            }), flush=True)
                    elapsed = time.perf_counter() - m_t0
                    t_sum, s_sec = cc.build_timing_summary(
                        cached_records + new_records, cached=False
                    )
                    if t_sum is not None and s_sec is not None:
                        timing[name] = t_sum
                        sampling_sec[name] = s_sec
                        wu = (
                            f"; warmup {t_sum['warmup_sec']:.2f}s"
                            if t_sum.get("warmup_sec") is not None and len(new_records) >= 2
                            else ""
                        )
                        log(
                            f"  [{name}] {len(missing)} sample(s) in {elapsed:.1f}s "
                            f"(steady {s_sec:.2f} s/img, {t_sum['steady_it_per_sec']:.2f} it/s{wu})"
                        )
                        try:
                            from ditquant.timing import record_compare_model

                            measured_s = missing if missing else samples
                            s0 = measured_s[0]
                            mean_area = sum(
                                int(x.get("width") or 1024) * int(x.get("height") or 1024)
                                for x in measured_s
                            ) / max(1, len(measured_s))
                            distinct_wh = {
                                (int(x.get("width") or 1024), int(x.get("height") or 1024))
                                for x in measured_s
                            }
                            if len(distinct_wh) == 1:
                                rec_w, rec_h = next(iter(distinct_wh))
                            else:
                                rec_w = rec_h = max(64, int(round(math.sqrt(mean_area))))
                            vram_tot = (
                                int(torch.cuda.get_device_properties(0).total_memory)
                                if torch.cuda.is_available()
                                else None
                            )
                            sz_b = _file_size(path)
                            off = bool(vram_tot and sz_b and sz_b * 1.08 > vram_tot * 0.90)
                            record_compare_model(
                                model_name=name,
                                model_bytes=sz_b,
                                steady_sec_per_img=float(s_sec),
                                steps=int(s0.get("steps") or 8),
                                width=rec_w,
                                height=rec_h,
                                frames=s0.get("frames"),
                                cfg=float(s0.get("cfg") if s0.get("cfg") is not None else 1.0),
                                model_sha=model_ids.get(name),
                                offload=off,
                            )
                        except Exception:
                            pass
                    if m_idx >= 1 and prune_steps:
                        for s in cached_samples:
                            _score_pair_and_prune(name, s["name"], allow_prune_cand=True)
                    if hasattr(env, "discard_model"):
                        env.discard_model(model)
                    del model
                    env.unload()
                    # Incremental cache save after each model protects long sweeps.
                    _save_latents_cache()
        finally:
            bars.close()

        # Prompt conditioning tensors are no longer needed once sampling ends.
        positive.clear()
        negative.clear()

        for name in names[1:]:
            for s in samples:
                _score_pair_and_prune(name, s["name"], allow_prune_cand=prune_steps)
        rows = [
            r
            for name in names[1:]
            for s in samples
            for r in rows_by_pair.get((name, s["name"]), ())
        ]

        # The per-step rows average to a number that looks near-lossless because
        # most of the trajectory is easy: early steps are all 60+ dB. The step
        # that decides the image is the last one, where the sampler's finished
        # latent sits. Report that as the headline and keep the trajectory mean
        # as a second table, since every number recorded before this split was a
        # trajectory mean.
        last_by_pair: dict[tuple[str, str], int] = {}
        for r in rows:
            pair = (str(r["model"]), str(r["sample"]))
            st = int(r["step"])
            if pair not in last_by_pair or st > last_by_pair[pair]:
                last_by_pair[pair] = st
        last = max(last_by_pair.values()) if last_by_pair else None
        final_rows = [
            r for r in rows if int(r["step"]) == last_by_pair[(str(r["model"]), str(r["sample"]))]
        ]

        summary = aggregate_latents(final_rows, names)
        trajectory = aggregate_latents(rows, names)

        images_out = Path(args.images) if (args.images and not images_in_cache) else None
        if images_out is not None:
            images_out.mkdir(parents=True, exist_ok=True)

        sample_by_name: dict[str, dict] = {s["name"]: s for s in samples}
        sample_is_video: dict[str, bool] = {
            s["name"]: bool(s.get("frames") is not None and int(s["frames"]) >= 2)
            for s in samples
        }
        sample_final_step: dict[str, int] = {
            s["name"]: int(s["steps"]) for s in samples
        }
        has_any_video = any(sample_is_video.values())
        has_any_av = False
        if has_any_video:
            from ditquant.ptq import latents as _latmod

            for _smap in captured.values():
                for _lat in _smap.values():
                    if len(_latmod.streams(_lat)) >= 2:
                        has_any_av = True
                        break
                if has_any_av:
                    break
        if has_any_av and not audio_vae_spec.get("path") and args.comfyui:
            from tools import video_media as _vmed

            _auto_avae = _vmed.auto_detect_audio_vae(args.comfyui, vae_spec.get("path"))
            if _auto_avae:
                audio_vae_spec["path"] = _auto_avae
                log(f"[audio_vae] auto-detected {Path(_auto_avae).name}")
        vid_vae_id = (
            cc.vae_cache_id({"path": f"{vae_spec.get('path', '')}+{audio_vae_spec['path']}"})
            if audio_vae_spec.get("path")
            else vae_id
        )

        def _is_multi_frame_step(sample_name: str, step: int) -> bool:
            return bool(sample_is_video.get(sample_name) and int(step) == sample_final_step.get(sample_name))

        def _target_cache_img(
            model_name: str, sample_name: str, step: int, frame_idx: int | None = None
        ) -> tuple[Path | None, str | None]:
            if work_cache_dir is None:
                return None, None
            rel = cc.image_rel_path(
                model_ids[model_name], vae_id, sample_keys[sample_name], step, frame_idx=frame_idx
            )
            return work_cache_dir / rel, rel

        def _target_cache_video(
            model_name: str, sample_name: str, step: int
        ) -> tuple[Path | None, str | None]:
            if work_cache_dir is None:
                return None, None
            rel = cc.video_rel_path(
                model_ids[model_name], vid_vae_id, sample_keys[sample_name], step
            )
            return work_cache_dir / rel, rel

        def _find_cached_video(
            model_name: str, sample_name: str, step: int
        ) -> tuple[str | None, Path | None]:
            if work_cache_dir is None or not use_cache_read:
                return None, None
            return cc.find_cached_video_rel(
                work_cache_dir, model_ids[model_name], vid_vae_id, sample_keys[sample_name], step
            )

        def _has_cached_video(model_name: str, sample_name: str, step: int) -> bool:
            rel, path = _find_cached_video(model_name, sample_name, step)
            return bool(rel and path)

        def _find_cached_imgs(
            model_name: str, sample_name: str, step: int
        ) -> tuple[list[Path], list[str]]:
            if work_cache_dir is None:
                return [], []
            if _is_multi_frame_step(sample_name, step):
                hits = cc.find_cached_image_frames(
                    work_cache_dir, model_ids[model_name], vae_id, sample_keys[sample_name], step
                )
                return ([p for _, _, p in hits], [rel for _, rel, _ in hits])
            rel, cpath = cc.find_cached_image_rel(
                work_cache_dir, model_ids[model_name], vae_id, sample_keys[sample_name], step
            )
            return ([cpath], [rel]) if (cpath is not None and rel is not None) else ([], [])

        req_video_frames = getattr(args, "video_frames", None)

        def _expected_min_cached_frames(sample_name: str) -> int:
            from ditquant.ptq import latents as _latmod

            s_obj = sample_by_name.get(sample_name) or {}
            fr = s_obj.get("frames")
            if fr is not None and int(fr) >= 16:
                target = (
                    max(1, int(req_video_frames))
                    if req_video_frames is not None
                    else _latmod.auto_compare_frame_count(int(fr))
                )
                return min(target, max(1, int(fr) - 1))
            return 1

        def _has_cached_img(model_name: str, sample_name: str, step: int) -> bool:
            if work_cache_dir is None:
                return False
            from_worker = (model_name, sample_name, step) in worker_decoded_pngs
            if not use_cache_read and not from_worker:
                return False
            cpaths, _ = _find_cached_imgs(model_name, sample_name, step)
            if not cpaths:
                return False
            if not from_worker and _is_multi_frame_step(sample_name, step):
                return len(cpaths) >= _expected_min_cached_frames(sample_name)
            return True

        # Plan pixel pairs & image exports first so we can skip loading the VAE
        # entirely when every required image is already present in compare_cache.
        sample_plans: list[tuple[dict, list[tuple[int, list[str]]]]] = []
        total_pixel_pairs = 0
        needed_image_triples: set[tuple[str, str, int]] = set()
        if args.pixels != "none":
            for s in samples:
                sname = s["name"]
                ref_steps = captured[(ref, sname)]
                step_models: dict[int, list[str]] = {}
                for name in names[1:]:
                    mine = captured[(name, sname)]
                    steps = sorted(set(ref_steps) & set(mine))
                    if args.pixels == "final":
                        steps = steps[-1:]  # the step that decides the image
                    for step in steps:
                        step_models.setdefault(step, []).append(name)
                ordered = sorted(step_models.items())
                total_pixel_pairs += sum(len(ms) for _, ms in ordered)
                sample_plans.append((s, ordered))
                for step, model_names in ordered:
                    needed_image_triples.add((ref, sname, step))
                    for name in model_names:
                        needed_image_triples.add((name, sname, step))

        export_image_triples: list[tuple[str, str, int]] = []
        if args.images:
            for name, _ in models:
                for s in samples:
                    sname = s["name"]
                    steps = captured.get((name, sname)) or {}
                    wanted_steps = sorted(steps)
                    if images_steps == "final" and wanted_steps:
                        wanted_steps = wanted_steps[-1:]
                    for step in wanted_steps:
                        export_image_triples.append((name, sname, step))
                        needed_image_triples.add((name, sname, step))

        def _triple_needs_decode(triple: tuple[str, str, int]) -> bool:
            m_n, s_n, st_n = triple
            if not _has_cached_img(m_n, s_n, st_n):
                return True
            if _is_multi_frame_step(s_n, st_n):
                # Video final step needs decoded full frames/audio for MP4 export or temporal/audio metrics.
                if args.images and not _has_cached_video(m_n, s_n, st_n):
                    return True
                if args.pixels != "none":
                    return True
            return False

        # Prune every latent tensor that will not be decoded (intermediate steps
        # already scored above, plus steps whose decoded image is already cached)
        # before loading the VAE and perceptual metric backbones.
        decode_needed_triples = {
            triple for triple in needed_image_triples if _triple_needs_decode(triple)
        }
        for (m_name, s_name), step_map in list(captured.items()):
            keep_map = {
                st: lat
                for st, lat in step_map.items()
                if (m_name, s_name, st) in decode_needed_triples
            }
            if keep_map:
                captured[(m_name, s_name)] = keep_map
            else:
                captured.pop((m_name, s_name), None)
        release_host_memory()

        vae_box: list[object | None] = [None]
        audio_vae_box: list[object | None] = [None]
        audio_vae_failed = False
        # Decode where the weights are. `env.device()` answers for ComfyUI's
        # model management, which can report cpu while everything it loaded sits
        # on the GPU -- decoding through that path quietly ran the whole pixel
        # pass on the CPU, eight times slower.
        pixel_device = torch.device("cuda") if torch.cuda.is_available() else torch.device("cpu")

        def ensure_vae():
            if vae_box[0] is None:
                # Free what the sampler left behind (clip included) before the VAE
                # goes on the card: the untiled decoder is a 30 GB customer at
                # 1024 px on flux2.
                env = ensure_env()
                env.unload()
                loaded_vae = env.load_vae(vae_spec["path"])
                # Avoid GPU -> CPU -> GPU roundtrip when pixel metrics run on GPU.
                if pixel_device.type == "cuda" and hasattr(loaded_vae, "output_device"):
                    loaded_vae.output_device = pixel_device
                vae_box[0] = loaded_vae
            return vae_box[0]

        def ensure_audio_vae():
            nonlocal audio_vae_failed
            if audio_vae_box[0] is not None:
                return audio_vae_box[0]
            if audio_vae_failed or not audio_vae_spec.get("path"):
                return None
            try:
                env = ensure_env()
                loaded = env.load_vae(audio_vae_spec["path"])
                audio_vae_box[0] = loaded
                return loaded
            except Exception as exc:
                audio_vae_failed = True
                log(f"[audio_vae] warning: could not load {audio_vae_spec['path']}: {exc}")
                return None

        if args.pixels != "none" or args.images:
            cached_img_hits = sum(
                1 for (m, sn, st) in needed_image_triples if _has_cached_img(m, sn, st)
            )
            missing_decodes = len(decode_needed_triples)
            if cc.use_webp_images() and needed_image_triples:
                log(f"[images] encoding new images as lossless WebP ({cc.WEBP_ENV}=1)")
            if cached_img_hits:
                log(f"[images] image cache hit: {cached_img_hits}/{len(needed_image_triples)}")
            if missing_decodes > 0:
                ensure_vae()
            elif needed_image_triples:
                log("[vae] all required images cached — skipping VAE load")

        saved_cache_rels: dict[tuple[str, str, int], list[str]] = {}
        saved_out_names: dict[tuple[str, str, int], list[str]] = {}
        saved_video_meta: dict[tuple[str, str, int], dict[str, Any]] = {}
        img_writer = AsyncPngWriter() if (images_out is not None or cache_dir is not None) else None

        def _out_frame_name(
            model_name: str, sample_name: str, step: int, frame_idx: int | None, ext: str
        ) -> str:
            ftag = f"__f{int(frame_idx):03d}" if frame_idx is not None else ""
            return f"{safe(model_name)}__{safe(sample_name)}__s{step:03d}{ftag}{ext}"

        def _save_decoded_stack(
            model_name: str,
            sample_name: str,
            step: int,
            pix: torch.Tensor,
            frame_indices: list[int],
            *,
            save_to_out: bool,
        ) -> None:
            key = (model_name, sample_name, step)
            use_multi = bool(frame_indices) and _is_multi_frame_step(sample_name, step)
            items: list[tuple[torch.Tensor, int | None]] = (
                [(pix[i : i + 1], fidx) for i, fidx in enumerate(frame_indices)]
                if use_multi
                else [(pix[:1], None)]
            )
            if cache_dir is not None and work_cache_dir is not None and key not in saved_cache_rels:
                rels: list[str] = []
                for frame_t, fidx in items:
                    cpath, crel = _target_cache_img(model_name, sample_name, step, frame_idx=fidx)
                    if cpath is not None and crel is not None:
                        cpath.parent.mkdir(parents=True, exist_ok=True)
                        _save_pixels_png(frame_t, cpath, writer=img_writer)
                        rels.append(crel)
                        cache_refs.add(crel)
                if rels:
                    saved_cache_rels[key] = rels
            if save_to_out and images_out is not None and key not in saved_out_names:
                ext = cc.compare_image_ext()
                fns: list[str] = []
                for frame_t, fidx in items:
                    fn = _out_frame_name(model_name, sample_name, step, fidx, ext)
                    _save_pixels_png(frame_t, images_out / fn, writer=img_writer)
                    fns.append(fn)
                if fns:
                    saved_out_names[key] = fns

        def _copy_cached_to_out(
            model_name: str, sample_name: str, step: int, cpaths: list[Path]
        ) -> list[str]:
            assert images_out is not None
            fns: list[str] = []
            for cp in cpaths:
                m_f = re.search(r"__f(\d+)\.(?:png|webp)$", cp.name, re.IGNORECASE)
                fidx = int(m_f.group(1)) if m_f else None
                fn = _out_frame_name(model_name, sample_name, step, fidx, cp.suffix.lower())
                shutil.copy2(cp, images_out / fn)
                fns.append(fn)
            return fns

        def _save_video_mp4(
            model_name: str,
            sample_name: str,
            step: int,
            all_frames: torch.Tensor,
            *,
            fps: float,
            audio_wav: torch.Tensor | None,
            audio_sr: int,
            save_to_out: bool,
        ) -> dict[str, Any] | None:
            from tools import video_media as _vmed

            key = (model_name, sample_name, step)
            if key in saved_video_meta:
                return saved_video_meta[key]
            n_frames, _, vh, vw = (int(d) for d in all_frames.shape)
            has_aud = bool(audio_wav is not None and audio_wav.numel() > 0)
            base_meta: dict[str, Any] = {
                "fps": round(float(fps), 3),
                "frames": n_frames,
                "width": vw,
                "height": vh,
                "duration": round(n_frames / max(1e-3, float(fps)), 3),
                "has_audio": has_aud,
            }
            crel, cpath = _find_cached_video(model_name, sample_name, step)
            if crel and cpath is not None:
                if cache_dir is not None:
                    cache_refs.add(crel)
                out_ref = crel
                if save_to_out and images_out is not None:
                    fn = _out_frame_name(model_name, sample_name, step, None, ".mp4")
                    shutil.copy2(cpath, images_out / fn)
                    out_ref = fn
                meta = {"file": out_ref, **base_meta}
                saved_video_meta[key] = meta
                return meta

            target_path: Path | None = None
            target_ref: str | None = None
            if cache_dir is not None and work_cache_dir is not None:
                target_path, target_ref = _target_cache_video(model_name, sample_name, step)
            elif save_to_out and images_out is not None:
                target_ref = _out_frame_name(model_name, sample_name, step, None, ".mp4")
                target_path = images_out / target_ref
            if target_path is None or target_ref is None:
                return None
            try:
                enc_meta = _vmed.encode_video_mp4(
                    all_frames,
                    target_path,
                    fps=fps,
                    audio_wav=audio_wav,
                    audio_sr=audio_sr,
                )
            except Exception as exc:
                log(f"[video] warning: MP4 encode failed for {model_name}/{sample_name}: {exc}")
                return None
            if cache_dir is not None and work_cache_dir is not None:
                cache_refs.add(target_ref)
                if save_to_out and images_out is not None:
                    fn = _out_frame_name(model_name, sample_name, step, None, ".mp4")
                    shutil.copy2(target_path, images_out / fn)
                    target_ref = fn
            meta = {"file": target_ref, **enc_meta}
            saved_video_meta[key] = meta
            return meta

        def _obtain_video_bundle(
            model_name: str,
            sample_name: str,
            step: int,
            latent: Any,
            *,
            save_to_out: bool,
            want_video: bool,
        ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor | None]:
            """Decode full video frames (+ optional audio), save PNGs/MP4, and return `(pix_k, all_cpu_fp16, wav_cpu)`."""
            from ditquant.ptq import latents as _latmod
            from tools import video_media as _vmed

            key = (model_name, sample_name, step)
            if latent is None and work_cache_dir is not None:
                reloaded = cc.load_cached_latents(
                    work_cache_dir,
                    model_ids[model_name],
                    sample_keys[sample_name],
                    need_all_steps=False,
                )
                if reloaded is not None:
                    latent = reloaded.get(step)
            assert latent is not None, f"missing latent for {model_name}/{sample_name} step {step}"

            vae = ensure_vae()
            raw_pixels = _decode(vae, latent, pixel_device)
            all_frames = _vmed.all_decoded_frames_nchw(raw_pixels, as_float=False)
            del raw_pixels
            pix, frame_indices = _latmod.extract_decoded_frames(
                all_frames, max_frames=req_video_frames, skip_first=True
            )
            pix = pix.to(device=pixel_device, dtype=torch.float32, non_blocking=True).clamp_(0, 1)

            # Reuse already-cached extracted PNGs only when cached indices match the
            # target `frame_indices` (e.g. seamlessly upgrading 4-frame caches to 8 frames).
            can_read_img = use_cache_read or key in worker_decoded_pngs
            hits = (
                cc.find_cached_image_frames(
                    work_cache_dir, model_ids[model_name], vae_id, sample_keys[sample_name], step
                )
                if (can_read_img and work_cache_dir is not None)
                else []
            )
            cached_indices = [f for f, _, _ in hits]
            if hits and cached_indices == frame_indices:
                cpaths = [p for _, _, p in hits]
                crels = [rel for _, rel, _ in hits]
                if cache_dir is not None:
                    cache_refs.update(crels)
                saved_cache_rels[key] = crels
                if save_to_out and images_out is not None and key not in saved_out_names:
                    saved_out_names[key] = _copy_cached_to_out(model_name, sample_name, step, cpaths)
            else:
                wanted_set = set(frame_indices)
                for fidx, _rel, cp in hits:
                    if fidx not in wanted_set:
                        try:
                            cp.unlink(missing_ok=True)
                        except OSError:
                            pass
                _save_decoded_stack(
                    model_name, sample_name, step, pix, frame_indices, save_to_out=save_to_out
                )

            audio_wav: torch.Tensor | None = None
            audio_sr = 32000
            lat_streams = _latmod.streams(latent)
            if len(lat_streams) >= 2:
                avae = ensure_audio_vae()
                if avae is not None:
                    try:
                        audio_wav, audio_sr = _vmed.decode_audio_waveform(
                            avae, lat_streams[1], pixel_device
                        )
                    except Exception as exc:
                        log(f"[audio_vae] warning: decode failed for {model_name}/{sample_name}: {exc}")
                        audio_wav = None

            if want_video:
                fps = _vmed.infer_video_fps(
                    vae, sample_by_name.get(sample_name), has_audio=(audio_wav is not None)
                )
                _save_video_mp4(
                    model_name,
                    sample_name,
                    step,
                    all_frames,
                    fps=fps,
                    audio_wav=audio_wav,
                    audio_sr=audio_sr,
                    save_to_out=save_to_out,
                )

            all_cpu_fp16 = all_frames.to(device="cpu", dtype=torch.float16).clamp_(0.0, 1.0)
            del all_frames
            return pix, all_cpu_fp16, audio_wav

        def _obtain_pixels(
            model_name: str,
            sample_name: str,
            step: int,
            latent: torch.Tensor,
            save_to_out: bool,
        ) -> torch.Tensor:
            key = (model_name, sample_name, step)
            can_read_img = use_cache_read or key in worker_decoded_pngs
            if can_read_img:
                cpaths, crels = _find_cached_imgs(model_name, sample_name, step)
                if cpaths and crels:
                    try:
                        pix_cached = cc.load_image_stack(cpaths, pixel_device)
                    except Exception:
                        # Corrupted image payload despite intact container header: drop and re-decode.
                        for cp in cpaths:
                            try:
                                cp.unlink(missing_ok=True)
                            except OSError:
                                pass
                    else:
                        if cache_dir is not None:
                            cache_refs.update(crels)
                        saved_cache_rels[key] = crels
                        if save_to_out and images_out is not None and key not in saved_out_names:
                            saved_out_names[key] = _copy_cached_to_out(
                                model_name, sample_name, step, cpaths
                            )
                        return pix_cached

            if latent is None and work_cache_dir is not None:
                reloaded = cc.load_cached_latents(
                    work_cache_dir,
                    model_ids[model_name],
                    sample_keys[sample_name],
                    need_all_steps=False,
                )
                if reloaded is not None:
                    latent = reloaded.get(step)
            assert latent is not None, f"missing latent for {model_name}/{sample_name} step {step}"
            is_multi = _is_multi_frame_step(sample_name, step)
            pix, frame_indices = decode_pixel_frames(
                ensure_vae(), latent, pixel_device, max_frames=req_video_frames if is_multi else 1
            )
            _save_decoded_stack(
                model_name, sample_name, step, pix, frame_indices, save_to_out=save_to_out
            )
            return pix

        try:
            if args.pixels != "none":
                # Build persistent GPU pixel metrics once (caching DISTS VGG16 &
                # AlexNet ref features across all models for each sample).
                pixel_keys, fns = _build_pixel_metrics_with_fallback(list(PIXEL_METRICS), pixel_device)
                pbar = Bar(total_pixel_pairs, desc="pixels")
                try:
                    for s, ordered in sample_plans:
                        sname = s["name"]
                        ref_steps = captured.get((ref, sname), {})
                        last_step = max(
                            (st for st, _ in ordered),
                            default=(max(ref_steps) if ref_steps else -1),
                        )
                        for step, model_names in ordered:
                            save_this_step = images_out is not None and (
                                images_steps == "all" or step == last_step
                            )
                            is_vid_step = _is_multi_frame_step(sname, step)
                            ref_all_vid: torch.Tensor | None = None
                            ref_wav: torch.Tensor | None = None
                            if is_vid_step:
                                a, ref_all_vid, ref_wav = _obtain_video_bundle(
                                    ref,
                                    sname,
                                    step,
                                    ref_steps.get(step),
                                    save_to_out=save_this_step,
                                    want_video=bool(args.images),
                                )
                            else:
                                a = _obtain_pixels(ref, sname, step, ref_steps.get(step), save_this_step)
                            if (not args.images) or (ref, sname, step) in saved_cache_rels or (ref, sname, step) in saved_out_names:
                                ref_steps.pop(step, None)
                            ref_feats = (
                                fns.encode_ref(a) if isinstance(fns, PixelMetricEngine) else None
                            )
                            for name in model_names:
                                pbar.set_desc(f"{name}/{sname} s{step}")
                                cand_steps = captured.get((name, sname))
                                cand_all_vid: torch.Tensor | None = None
                                cand_wav: torch.Tensor | None = None
                                if is_vid_step:
                                    b, cand_all_vid, cand_wav = _obtain_video_bundle(
                                        name,
                                        sname,
                                        step,
                                        cand_steps.get(step) if cand_steps else None,
                                        save_to_out=save_this_step,
                                        want_video=bool(args.images),
                                    )
                                else:
                                    b = _obtain_pixels(
                                        name,
                                        sname,
                                        step,
                                        cand_steps.get(step) if cand_steps else None,
                                        save_this_step,
                                    )
                                if cand_steps is not None and (
                                    (not args.images)
                                    or (name, sname, step) in saved_cache_rels
                                    or (name, sname, step) in saved_out_names
                                ):
                                    cand_steps.pop(step, None)
                                if torch.equal(a, b) and (
                                    ref_wav is None or cand_wav is None or torch.equal(ref_wav, cand_wav)
                                ):
                                    del b, cand_all_vid, cand_wav
                                    pbar.step()
                                    continue
                                row = pixel_metrics(a, b, fns, ref_feats=ref_feats)
                                if is_vid_step and ref_all_vid is not None and cand_all_vid is not None:
                                    from tools import video_media as _vmed

                                    row.update(_vmed.temporal_video_metrics(ref_all_vid, cand_all_vid))
                                if ref_wav is not None and cand_wav is not None:
                                    from tools import video_media as _vmed

                                    row.update(
                                        _vmed.audio_waveform_metrics(
                                            ref_wav, cand_wav, device=pixel_device
                                        )
                                    )
                                pixel_rows.append(
                                    {"model": name, "sample": sname, "step": step, **row}
                                )
                                del b, cand_all_vid, cand_wav
                                if not pbar.enabled and not pbar.json_progress:
                                    print("PIXELS " + json.dumps({
                                        "done": len(pixel_rows), "sample": sname, "model": name,
                                    }), flush=True)
                                pbar.step()
                            del a, ref_feats, ref_all_vid, ref_wav
                finally:
                    pbar.close()
                    del fns
                for ek in EXTRA_MEDIA_METRICS:
                    if ek not in pixel_keys and any(ek in r for r in pixel_rows):
                        pixel_keys.append(ek)
                pixel_summary = aggregate_pixels(pixel_rows, names, pixel_keys)

            images: dict[str, dict[str, list[str]]] = {}
            videos: dict[str, dict[str, dict[str, Any]]] = {}
            if args.images:
                img_plan: list[tuple[str, str, int, Any]] = []
                for name, sname, step in export_image_triples:
                    key = (name, sname, step)
                    files = images.setdefault(name, {}).setdefault(sname, [])
                    is_vid_step = _is_multi_frame_step(sname, step)
                    need_vid = is_vid_step and key not in saved_video_meta and not _has_cached_video(name, sname, step)
                    if images_in_cache and work_cache_dir is not None:
                        existing_rels = saved_cache_rels.get(key)
                        if existing_rels and not need_vid:
                            files.extend(existing_rels)
                            cache_refs.update(existing_rels)
                            continue
                        can_read_img = _has_cached_img(name, sname, step)
                        hit_paths, hit_rels = _find_cached_imgs(name, sname, step) if can_read_img else ([], [])
                        if hit_paths and hit_rels and not need_vid:
                            files.extend(hit_rels)
                            cache_refs.update(hit_rels)
                            saved_cache_rels[key] = hit_rels
                        else:
                            lat_opt = (captured.get((name, sname)) or {}).get(step)
                            img_plan.append((name, sname, step, lat_opt))
                    elif images_out is not None:
                        existing_fns = saved_out_names.get(key)
                        if existing_fns and not need_vid:
                            files.extend(existing_fns)
                            continue
                        can_copy = _has_cached_img(name, sname, step)
                        hit_paths, hit_rels = _find_cached_imgs(name, sname, step) if can_copy else ([], [])
                        if hit_paths and not need_vid:
                            fns = _copy_cached_to_out(name, sname, step, hit_paths)
                            saved_out_names[key] = fns
                            files.extend(fns)
                            if cache_dir is not None and hit_rels:
                                cache_refs.update(hit_rels)
                        else:
                            lat_opt = (captured.get((name, sname)) or {}).get(step)
                            img_plan.append((name, sname, step, lat_opt))
                if img_plan:
                    ibar = Bar(len(img_plan), desc="images")
                    try:
                        for name, sname, step, lat in img_plan:
                            key = (name, sname, step)
                            ibar.set_desc(f"{name}/{sname} s{step}")
                            if _is_multi_frame_step(sname, step):
                                _pix, _all_v, _wav = _obtain_video_bundle(
                                    name,
                                    sname,
                                    step,
                                    lat,
                                    save_to_out=images_out is not None,
                                    want_video=True,
                                )
                                del _pix, _all_v, _wav
                            else:
                                pix, frame_indices = decode_pixel_frames(
                                    ensure_vae(), lat, pixel_device, max_frames=1
                                )
                                _save_decoded_stack(
                                    name,
                                    sname,
                                    step,
                                    pix,
                                    frame_indices,
                                    save_to_out=images_out is not None,
                                )
                            files = images.setdefault(name, {}).setdefault(sname, [])
                            if images_in_cache and key in saved_cache_rels:
                                files.extend(saved_cache_rels[key])
                            elif images_out is not None and key in saved_out_names:
                                files.extend(saved_out_names[key])
                            ibar.step()
                    finally:
                        ibar.close()

                # Populate `videos` map for all video final steps (including cached hits when pixels==none).
                for name, sname, step in export_image_triples:
                    if not _is_multi_frame_step(sname, step):
                        continue
                    key = (name, sname, step)
                    vmeta = saved_video_meta.get(key)
                    if vmeta is None:
                        crel, cpath = _find_cached_video(name, sname, step)
                        if crel and cpath is not None:
                            if cache_dir is not None:
                                cache_refs.add(crel)
                            out_ref = crel
                            if images_out is not None:
                                fn = _out_frame_name(name, sname, step, None, ".mp4")
                                shutil.copy2(cpath, images_out / fn)
                                out_ref = fn
                            s_obj = sample_by_name.get(sname) or {}
                            fps_est = float(s_obj.get("fps") or (24.0 if has_any_av else 16.0))
                            fr_est = int(s_obj.get("frames") or 22)
                            vmeta = {
                                "file": out_ref,
                                "fps": fps_est,
                                "frames": fr_est,
                                "width": int(s_obj.get("width") or 0),
                                "height": int(s_obj.get("height") or 0),
                                "duration": round(fr_est / max(1e-3, fps_est), 3),
                                "has_audio": bool(has_any_av and audio_vae_spec.get("path")),
                            }
                            saved_video_meta[key] = vmeta
                    if vmeta is not None:
                        videos.setdefault(name, {})[sname] = vmeta
        finally:
            if img_writer is not None:
                img_writer.close()
        for _vbox in (audio_vae_box, vae_box):
            if _vbox[0] is not None:
                vae_obj = _vbox[0]
                _vbox[0] = None
                if _env_box[0] is not None:
                    if hasattr(_env_box[0], "discard_model"):
                        _env_box[0].discard_model(getattr(vae_obj, "patcher", None))
                    del vae_obj
                    _env_box[0].unload()
                else:
                    del vae_obj
        captured.clear()
        release_host_memory()

        active_attention: str | None = None
        if _env_box[0] is not None:
            active_attention = getattr(_env_box[0], "attention_backend", None)
        elif worker_attn_backend is not None:
            active_attention = worker_attn_backend
        elif args.attention != "default":
            active_attention = {"ck": "ck_int8", "sdpa": "pytorch"}.get(args.attention, args.attention)

    # Keep model meta.json fresh even when only PNGs were added for cached models.
    if cache_dir is not None:
        for name, path in models:
            mid = model_ids[name]
            if not cc.meta_file_path(cache_dir, mid).is_file():
                cc.update_model_meta(
                    cache_dir,
                    mid,
                    name=Path(path).stem,
                    size_bytes=_file_size(path),
                    loader=loader_ids.get(name),
                )

    _write_and_print_results(
        args, dest, ref, names, models, model_ids, loader_ids, samples, clip_spec, vae_spec, vae_id,
        rows, final_rows, identical, summary, trajectory, last, sampling_sec, timing,
        pixel_keys, pixel_rows, pixel_summary, images, images_in_cache, cache_dir,
        cache_refs, log,
        attention_backend=active_attention,
        videos=videos,
        audio_vae_spec=audio_vae_spec,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
