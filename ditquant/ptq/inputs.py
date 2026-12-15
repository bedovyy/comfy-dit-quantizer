"""Calibration inputs built the way ComfyUI builds them."""
from __future__ import annotations

import torch

from ..sample_input import load_prompts


def empty_latent(model, size: int | tuple[int, int], batch: int = 1) -> torch.Tensor:
    """Empty latent at the model's native spatial scale.

    ComfyUI's EmptyLatentImage node builds [1, 4, h // 8, w // 8] and passes
    its downscale ratio to fix_empty_latent_channels, which rescales the tensor
    when the model's latent format is not 8x. flux2 is 16x: without the ratio a
    1024 request silently becomes a 128x128 latent, i.e. 2048 px.
    """
    import comfy.sample

    w, h = (size, size) if isinstance(size, int) else size
    x = torch.zeros([batch, 4, h // 8, w // 8])
    return comfy.sample.fix_empty_latent_channels(model, x, 8)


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
) -> torch.Tensor:
    """One denoising pass through ComfyUI's own sampler.

    `cfg=1` keeps it single-pass, which is what the turbo checkpoints want. The
    base and aesthetic checkpoints are not distilled and need cfg around 5 with
    30 steps, so both are arguments rather than constants.
    """
    import comfy.sample

    noise = comfy.sample.prepare_noise(latent, seed)
    return comfy.sample.sample(
        model,
        noise,
        steps,
        cfg,
        sampler,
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
