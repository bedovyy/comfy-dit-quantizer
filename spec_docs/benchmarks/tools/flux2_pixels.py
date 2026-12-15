"""Decode the cached flux2 latents through the VAE and compute pixel metrics.

Only the VAE is loaded (no diffusion model, no text encoder): the latents are
already in flux2-klein-latents.pt from the latent-only evaluation.
Tiled decode is used because the untiled fused decoder needs ~30 GB at 1024 px.
"""
import importlib.util
import json
import sys
from pathlib import Path

import torch

ROOT = Path.home() / "Projects/cdq-htest"
sys.path.insert(0, str(ROOT))

spec = importlib.util.spec_from_file_location("cl", ROOT / "tools" / "compare_latents.py")
cl = importlib.util.module_from_spec(spec)
spec.loader.exec_module(cl)

from ditquant.ptq.comfy_env import ComfyEnv  # noqa: E402

B = Path("/ai/ditquant/bench/eval")
cache = torch.load(B / "flux2-klein-latents.pt", map_location="cpu", weights_only=False)
spec_json = json.load(open("/ai/ditquant/prompts/flux2-eval16.json"))
names = sorted({k[0] for k in cache})
print("models:", names, flush=True)
ref = "orig"
arms = [n for n in names if n != ref]
samples = [s["name"] for s in spec_json["samples"]]


def decode_tiled_pixels(vae, latent, device, tile=64, overlap=16):
    pixels = vae.decode_tiled(latent.to(device), tile_x=tile, tile_y=tile, overlap=overlap)
    if pixels.ndim == 5:
        pixels = pixels[:, 0]
    if pixels.ndim == 3:
        pixels = pixels[None]
    if pixels.shape[-1] in (3, 4) and pixels.shape[1] not in (3, 4):
        pixels = pixels[..., :3].permute(0, 3, 1, 2)
    return pixels.clamp(0, 1).float()


device = torch.device("cuda")
keys = list(cl.PIXEL_METRICS)
rows = []
with ComfyEnv("/home/bedovyy/Servers/ComfyUI") as env:
    vae = env.load_vae(spec_json["vae"]["path"])
    fns = None
    for s in samples:
        a_steps = cache[(ref, s)]
        a = decode_tiled_pixels(vae, a_steps[max(a_steps)], device).to(device)
        if fns is None:
            fns = cl.build_pixel_metrics(keys, device)
            print("metrics on", device, flush=True)
        for name in arms:
            b_steps = cache[(name, s)]
            b = decode_tiled_pixels(vae, b_steps[max(b_steps)], device).to(device)
            with torch.no_grad():
                row = cl.pixel_metrics(a, b, fns)
            rows.append({"model": name, "sample": s, "step": max(b_steps), **row})
            del b
        del a
        torch.cuda.empty_cache()
        json.dump(rows, open(B / "flux2-pixels.partial.json", "w"))
        print("PX", s, flush=True)
    summary = cl.aggregate_pixels(rows, [ref] + arms, keys)
    cl.print_pixel_table(summary, keys, ref)
    json.dump({"pixel_rows": rows, "pixel_summary": summary},
              open(B / "flux2-pixels.json", "w"), indent=1)
print("FLUX2_PIXELS_DONE")
