"""Calibration inputs built the way ComfyUI builds them."""
from __future__ import annotations

import torch

from ..sample_input import load_prompts
from . import latents as latmod


def empty_latent(
    model,
    size: int | tuple[int, int],
    batch: int = 1,
    *,
    frames: int | None = None,
):
    """Empty latent at the model's native spatial (and optional video/AV temporal) scale.

    For images (`frames is None` or `<= 1`), builds `[B, 4, h // 8, w // 8]` and
    passes downscale ratio 8 to `fix_empty_latent_channels`. For 3D video / AV
    models with `frames >= 2`, delegates to `latents.build_video_latent`.
    """
    import comfy.sample

    w, h = (size, size) if isinstance(size, int) else size
    if frames is not None and int(frames) >= 2:
        latent_format = None
        get_obj = getattr(model, "get_model_object", None)
        if callable(get_obj):
            try:
                latent_format = get_obj("latent_format")
            except Exception:
                latent_format = None
        if latent_format is not None and int(getattr(latent_format, "latent_dimensions", 2) or 2) == 3:
            return latmod.build_video_latent(model, latent_format, w, h, int(frames), batch=batch)

    x = torch.zeros([batch, 4, h // 8, w // 8])
    return comfy.sample.fix_empty_latent_channels(model, x, 8)


def cleanup_aimdo_sampling() -> None:
    """Mirror ComfyUI's post-node prefetch/malloc_graph cleanup after `sample()`.

    ComfyUI's `comfy.sample.sample()` relies on `execution.py` to invoke
    `comfy.model_prefetch.cleanup_prefetch_queues()` after each sampler node.
    Without it, `malloc_graph_scope()` architectures (Krea2, Qwen-Image-2.1,
    etc.) retain stale `MallocGraph` physical VRAM across prompt/bucket changes
    and accumulate `PREFETCH_QUEUES` entries (plus pinned VBAR blocks if
    sampling aborts). Resident VBAR weight pages stay warm in VRAM.
    """
    try:
        import comfy.memory_management as cmm
    except Exception:
        return
    if not getattr(cmm, "aimdo_enabled", False):
        return
    try:
        import comfy.model_prefetch as mp_pref

        fn = getattr(mp_pref, "cleanup_prefetch_queues", None)
        if callable(fn):
            fn()
    except Exception:
        pass


def sample(
    model,
    positive,
    negative,
    latent,
    steps: int,
    seed: int = 0,
    callback=None,
    cfg: float = 1.0,
    sampler: str = "euler",
    scheduler: str = "simple",
    disable_pbar: bool = False,
) -> torch.Tensor:
    """One denoising pass through ComfyUI's own sampler.

    `cfg=1` keeps it single-pass and ignores `negative`; above 1 the batch also
    carries the unconditional pass, so every step costs a second model
    evaluation. The calibration block's `cfg`, `sampler` and `scheduler` decide
    these, so the Hessians describe the settings the model is really run with.

    `disable_pbar` turns off ComfyUI's per-call progress bar; calibration does
    that and draws its own (`progress.Bars`), driven by `callback`.
    """
    import comfy.sample

    try:
        with torch.inference_mode():
            noise = comfy.sample.prepare_noise(latent, seed)
            return comfy.sample.sample(
                model,
                noise,
                steps,
                cfg,
                sampler,
                scheduler,
                positive,
                negative,
                latent,
                denoise=1.0,
                callback=callback,
                disable_pbar=disable_pbar,
                seed=seed,
            )
    finally:
        cleanup_aimdo_sampling()


def encode(clip, prompt: str):
    with torch.inference_mode():
        return clip.encode_from_tokens_scheduled(clip.tokenize(prompt))


def prompts(path: str | None) -> list[str]:
    return load_prompts(path)


def calibration_prompts(cal: dict) -> list[str]:
    """The run's prompt list: the prompt file, sliced to `max_prompts` if set."""
    out = load_prompts(cal.get("prompts"))
    cap = cal.get("max_prompts")
    if cap is not None:
        out = out[: int(cap)]
    return out


def sampling(cal: dict) -> dict:
    """The sampling settings of a calibration run, as one small dict.

    One place reads them, so the global and the sequential path cannot drift
    apart and the bundle key cannot name settings a run did not use.
    """
    from ..config import CALIBRATION_DEFAULTS as D
    from ..safetensors_meta import (
        DEFAULT_RESOLUTION_MULTIPLE,
        normalize_aspect_ratios,
        normalize_frames,
        normalize_resolution_multiple,
        normalize_resolutions,
    )

    res_list = normalize_resolutions(cal.get("resolution", D["resolution"]))
    res_val: int | list[int] = res_list[0] if len(res_list) == 1 else res_list
    ratios = normalize_aspect_ratios(cal.get("aspect_ratios", D["aspect_ratios"]))
    res_mult = normalize_resolution_multiple(cal.get("resolution_multiple", D["resolution_multiple"]))
    nf = normalize_frames(cal.get("frames", D["frames"]))
    out = {
        "steps": int(cal.get("steps", D["steps"])),
        "resolution": res_val,
        "aspect_ratios": ratios,
        "cfg": float(cal.get("cfg", D["cfg"])),
        "sampler": str(cal.get("sampler", D["sampler"])),
        "scheduler": str(cal.get("scheduler", D["scheduler"])),
        "negative": str(cal.get("negative", D["negative"]) or ""),
        "seed": int(cal.get("seed", D["seed"])),
    }
    if res_mult != DEFAULT_RESOLUTION_MULTIPLE:
        out["resolution_multiple"] = res_mult
    if nf is not None:
        out["frames"] = nf
    return out
