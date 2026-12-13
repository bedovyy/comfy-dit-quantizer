"""Calibration inputs built the way ComfyUI builds them."""
from __future__ import annotations

import torch

from ..sample_input import load_prompts


def empty_latent(model, size: int | tuple[int, int], batch: int = 1) -> torch.Tensor:
    import comfy.sample

    w, h = (size, size) if isinstance(size, int) else size
    x = torch.zeros([batch, 4, h // 8, w // 8])
    return comfy.sample.fix_empty_latent_channels(model, x)


def sample(
    model, positive, negative, latent, steps: int, seed: int = 0, callback=None
) -> torch.Tensor:
    """One denoising pass through ComfyUI's own sampler (cfg=1 keeps it single-pass)."""
    import comfy.sample

    noise = comfy.sample.prepare_noise(latent, seed)
    return comfy.sample.sample(
        model,
        noise,
        steps,
        1.0,
        "euler",
        "simple",
        positive,
        negative,
        latent,
        denoise=1.0,
        callback=callback,
    )


def encode(clip, prompt: str):
    return clip.encode_from_tokens_scheduled(clip.tokenize(prompt))


def prompts(path: str | None) -> list[str]:
    return load_prompts(path)
