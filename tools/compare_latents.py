#!/usr/bin/env python3
"""T2 — compare the sampling trajectory of the original and quantized models.

The first model on the command line is the reference. Every later model runs
the same prompt, seed, step count and resolution; the latents are compared
step by step and, with --images, decoded through the VAE so the numbers can be
checked by eye.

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
PROGRESS lines are single-line JSON so the WebUI can follow along.
"""
from __future__ import annotations

import argparse
import json
import math
import re
import sys
import time
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from ditquant.ptq import inputs  # noqa: E402
from ditquant.ptq.comfy_env import ComfyEnv  # noqa: E402

METRICS = ("mse", "mae", "max", "rel_rmse", "snr_db", "cos", "var_ratio", "outlier_pct")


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


def metrics(a: torch.Tensor, b: torch.Tensor) -> dict:
    """Latent-space error of *b* against *a* (both flattened, fp64)."""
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


def run_sample(model, clip, s: dict) -> dict[int, torch.Tensor]:
    """Sample one prompt and keep the latent after every step."""
    latent = inputs.empty_latent(model, (s["width"], s["height"]))
    positive = inputs.encode(clip, s["prompt"]) if clip else None
    negative = inputs.encode(clip, s["negative"]) if clip else None
    steps: dict[int, torch.Tensor] = {}

    def callback(step, x0, x, total):
        steps[int(step)] = x.detach().to("cpu", dtype=torch.float32).clone()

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
    )
    # The callback reports the state *before* the last denoise, which is still
    # noisy; the sampler's return value is the finished latent. Keep the latter
    # for the last step or every image ends up looking like grain.
    if steps:
        steps[max(steps)] = final.detach().to("cpu", dtype=torch.float32).clone()
    if not steps:
        raise SystemExit(f"{s['name']}: the sampler reported no steps")
    return steps


def safe(name: str) -> str:
    return re.sub(r"[^A-Za-z0-9._-]+", "_", name).strip("_") or "x"


def save_png(vae, latent: torch.Tensor, path: Path, device) -> None:
    from PIL import Image

    pixels = vae.decode(latent.to(device))
    array = (pixels.clamp(0, 1).cpu() * 255.0).round().to(torch.uint8).numpy()
    while array.ndim > 3:  # video latents decode to [B, T, H, W, C]; keep the first frame
        array = array[0]
    Image.fromarray(array).save(path)


def print_table(summary: list[dict], ref: str) -> None:
    if not summary:
        return
    head = f"{'model':<24}{'mse':>12}{'rel_rmse':>12}{'snr_db':>9}{'cos':>10}{'max':>12}"
    print(f"\nvs {ref}")
    print(head)
    print("-" * len(head))
    for row in summary:
        print(
            f"{row['model']:<24}{row['mse']:>12.4e}{row['rel_rmse']:>12.4e}"
            f"{row['snr_db']:>9.2f}{row['cos']:>10.6f}{row['max']:>12.4e}"
        )


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description="T2: compare latents of original vs quantized models")
    ap.add_argument("orig", help="reference model")
    ap.add_argument("quant", nargs="+", help="models to compare against the reference")
    ap.add_argument("--input", required=True, metavar="FILE", help="sample spec JSON")
    ap.add_argument("--comfyui", required=True, help="ComfyUI checkout to import")
    ap.add_argument("--json", metavar="FILE", help="write the full result table here")
    ap.add_argument("--images", metavar="DIR", help="decode latents to PNG here (needs 'vae')")
    ap.add_argument("-q", "--quiet", action="store_true")
    args = ap.parse_args(argv)

    spec, samples = load_spec(args.input)
    models = [("orig", args.orig)] + [(Path(p).stem, p) for p in args.quant]
    names = [n for n, _ in models]
    if len(set(names)) != len(names):
        raise SystemExit("model names collide; rename the files")

    vae_spec = spec.get("vae") or {}
    if args.images and not vae_spec.get("path"):
        raise SystemExit("--images needs a 'vae' entry in the input file")

    log = (lambda *a: None) if args.quiet else print
    total = len(models) * len(samples)
    captured: dict[tuple[str, str], dict[int, torch.Tensor]] = {}
    done = 0

    with ComfyEnv(args.comfyui) as env:
        clip = None
        if spec.get("clip"):
            clip = env.load_clip(spec["clip"]["path"], spec["clip"].get("type", "stable_diffusion"))
        for name, path in models:
            log(f"[{name}] {path}")
            model = env.load_diffusion_model(path)
            for s in samples:
                t0 = time.time()
                captured[(name, s["name"])] = run_sample(model, clip, s)
                done += 1
                print("PROGRESS " + json.dumps({
                    "done": done, "total": total, "model": name,
                    "sample": s["name"], "seconds": round(time.time() - t0, 1),
                }), flush=True)
            del model
            env.unload()

        ref = names[0]
        rows = []
        identical = 0
        for name in names[1:]:
            for s in samples:
                a = captured[(ref, s["name"])]
                b = captured[(name, s["name"])]
                for step in sorted(set(a) & set(b)):
                    m = metrics(a[step], b[step])
                    if m["mse"] == 0.0:
                        identical += 1  # the pre-denoise latent is the same noise
                        continue
                    rows.append({"model": name, "sample": s["name"], "step": step, **m})

        summary = []
        for name in names[1:]:
            mine = [r for r in rows if r["model"] == name]
            if not mine:
                continue
            row = {"model": name}
            for m in METRICS:
                values = [float(r[m]) for r in mine]
                row[m] = sum(values) / len(values)
            summary.append(row)

        images: dict[str, dict[str, list[str]]] = {}
        if args.images:
            out = Path(args.images)
            out.mkdir(parents=True, exist_ok=True)
            vae = env.load_vae(vae_spec["path"])
            for (name, sname), steps in captured.items():
                files = images.setdefault(name, {}).setdefault(sname, [])
                for step in sorted(steps):
                    fn = f"{safe(name)}__{safe(sname)}__s{step:03d}.png"
                    save_png(vae, steps[step], out / fn, env.device())
                    files.append(fn)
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
        "identical_steps": identical,
        "summary": summary,
    }
    if images:
        result["images"] = images
        result["images_dir"] = str(args.images)
    if args.json:
        dest = Path(args.json)
        dest.parent.mkdir(parents=True, exist_ok=True)
        dest.write_text(json.dumps(result, indent=2), encoding="utf-8")
        log(f"results: {dest}")

    print_table(summary, ref)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
