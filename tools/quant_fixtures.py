#!/usr/bin/env python
"""Golden fixtures for quantization, so a speed change can be proven harmless.

A faster loop is only acceptable if it lands on the same weights. Saving the
inputs (w, H) and the output the current code produces for a spread of real
layers gives that check without re-running a 30-minute calibration and a
32-prompt comparison every time.

    # once, on the current code
    python tools/quant_fixtures.py --write --model M --hessian BUNDLE --out DIR2 \
        --config configs/my.yaml \
        --layers blocks.01.self_attn.q_proj,blocks.09.self_attn.q_proj

    # after the change
    python tools/quant_fixtures.py --check --out DIR2

With `--config` each layer takes the format and the algorithm knobs a build
would give it -- `Plan.resolve()` is the same call the pipeline makes -- and the
settings are recorded per layer, so `--check` replays that build rather than a
lookalike. Tensors live outside the repo (~34 MB per layer); the manifest that
records their hashes and settings is small enough to commit.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import torch
from safetensors.torch import load_file, save_file
from ditquant.ptq.progress import Bar  # noqa: E402

#: What a layer gets when neither the config nor a flag says otherwise.
DEFAULTS = {
    "policy": "int8_tensorwise",
    "algo": "gptq",
    "scale": "amax",
    "block": 128,
    "damp": 0.01,
    "alpha": 0.25,
    "carry": True,
    "actorder": False,
    "trust": True,
    "options": {},
}

KNOBS = ("policy", "algo", "scale", "block", "damp", "alpha",
         "carry", "actorder", "trust", "options")


def _sha(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def settings_for(layer: str, config_path: str | None, overrides: dict) -> dict:
    """The settings a build would use for one layer, plus any explicit override."""
    s = dict(DEFAULTS)
    if config_path:
        from ditquant.config import calibration_settings, load as load_config
        from ditquant.policy import Plan

        cfg = load_config(config_path)
        cal = calibration_settings(cfg)
        qtype, ctx, _ = Plan(cfg).resolve(layer)
        if qtype is None or ctx is None:
            raise SystemExit(f"{layer}: this config keeps the layer as it is")
        s.update(
            policy=qtype.name,
            algo=ctx.algorithm,
            scale=ctx.scale,
            block=int(cal["block"]),
            damp=float(cal["damp"]),
            alpha=float(cal["alpha"]),
            carry=bool(cal["carry"]),
            actorder=bool(cal["actorder"]),
            trust=bool(cal["trust"]),
            options=dict(ctx.options),
        )
    s.update({k: v for k, v in overrides.items() if v is not None})
    if s["algo"] == "rtn":
        raise SystemExit(f"{layer}: rtn has no algorithm to pin; name gptq or ldlq")
    if s["algo"] == "gptaq":
        raise SystemExit(
            f"{layer}: gptaq needs the delta cross-product (needs = hessian + delta), "
            "which comes from full-precision activations; a fixture holds w and H only. "
            "Pin gptq or ldlq instead."
        )
    return s


def _run(w, H, *, policy, algo, scale, block, damp, alpha, carry, actorder, trust,
         options=None):
    from ditquant.ptq import algo as algos
    from ditquant.quant_type import get as get_type
    from ditquant.quant_type.base import QuantContext

    ctx = QuantContext(scale=scale, algorithm=algo, options=options or {})
    qtype = get_type(policy)
    if qtype.algo_block:
        # Keep the error feedback inside one scale group, as the pipeline does.
        block = min(block, qtype.algo_block)
    has_rot = qtype.rotation_block_size(ctx) is not None or qtype.rotation(w.shape[1], ctx) is not None
    if qtype.freeze_needs_unrotated:
        grid = qtype.freeze(w, ctx)
        wr = qtype.rotate_weight(w, ctx) if has_rot else w
    else:
        wr = qtype.rotate_weight(w, ctx) if has_rot else w
        grid = qtype.freeze(wr, ctx, rotated=True)
    Hr = qtype.rotate_matrix(H.float(), ctx) if has_rot else H.float()
    algorithm = algos.get(
        algo, block=block, damp=damp, alpha=alpha,
        carry=carry, actorder=actorder, trust=trust,
    )
    state = algorithm.prepare(wr, Hr, None)
    out = algorithm.run(wr, grid, qtype, state)
    if has_rot:
        # ConvRot is symmetric orthogonal (A = A^T = A^-1), so rotate_weight maps back.
        out = qtype.rotate_weight(out.float(), ctx).to(w.dtype)
    return out


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--model", help="checkpoint to pull weights from")
    ap.add_argument("--hessian", help="one bundle file from the calibration cache")
    ap.add_argument("--layers", default="", help="comma separated layer names")
    ap.add_argument("--out", required=True)
    ap.add_argument("--config", help="resolve each layer's format and knobs from this config (--write only)")
    ap.add_argument("--policy", help="override the format for every layer")
    ap.add_argument("--algorithm", help="override the algorithm for every layer")
    ap.add_argument("--scale", help="override the scale for every layer")
    # None means "not given": --write falls back to the config or the default,
    # --check keeps whatever the fixture was written with.
    ap.add_argument("--block", type=int, default=None, help="default 128")
    ap.add_argument("--damp", type=float, default=None, help="default 0.01")
    ap.add_argument("--alpha", type=float, default=None, help="default 0.25")
    ap.add_argument("--tol", type=float, default=0.0, help="allowed max abs diff when checking")
    ap.add_argument("--write", action="store_true")
    ap.add_argument("--check", action="store_true")
    args = ap.parse_args()
    if not (args.write or args.check):
        ap.error("pass --write or --check")

    out = Path(args.out)
    manifest_path = out / "manifest.json"
    overrides = {
        "policy": args.policy, "algo": args.algorithm, "scale": args.scale,
        "block": args.block, "damp": args.damp, "alpha": args.alpha,
    }

    if args.write:
        from safetensors import safe_open

        from ditquant.ptq.hessian import load_bundle

        if not args.model or not args.hessian:
            ap.error("--write needs --model and --hessian")
        bundle = load_bundle(args.hessian)
        names = [n.strip() for n in args.layers.split(",") if n.strip()] or sorted(bundle.keys())[:4]
        out.mkdir(parents=True, exist_ok=True)
        entries = {}
        bar = Bar(len(names), desc="write")
        try:
            with safe_open(args.model, framework="pt", device="cpu") as f:
                keys = set(f.keys())
                for layer in names:
                    bar.set_desc(layer)
                    key = f"{layer}.weight"
                    if key not in keys:
                        bar.write(f"  skip {layer}: no weight in checkpoint")
                        bar.step()
                        continue
                    w = f.get_tensor(key)
                    H = bundle[layer]
                    settings = settings_for(layer, args.config, overrides)
                    save_file({"w": w}, str(out / f"{layer}.w.safetensors"))
                    save_file({"H": H.float()}, str(out / f"{layer}.H.safetensors"))
                    qt = _run(w, H, **settings)
                    save_file({"qt": qt}, str(out / f"{layer}.qt.safetensors"))
                    entries[layer] = {
                        "shape": list(w.shape),
                        "settings": settings,
                        "sha": {
                            part: _sha(out / f"{layer}.{part}.safetensors")
                            for part in ("w", "H", "qt")
                        },
                    }
                    bar.write(
                        f"  wrote {layer} {tuple(w.shape)} {settings['policy']}/{settings['algo']}"
                    )
                    bar.step()
        finally:
            bar.close()
        manifest_path.write_text(json.dumps({"layers": entries}, indent=2))
        print(f"manifest: {manifest_path} ({len(entries)} layers)")
        return 0

    if args.config:
        ap.error("--config describes what to write; --check replays the manifest")

    manifest = json.loads(manifest_path.read_text())
    if not manifest["layers"]:
        raise SystemExit(f"{manifest_path}: no layers recorded, nothing to check")
    # Manifests written before the settings were recorded per layer kept one
    # config for the whole fixture; use it, or say how to get a usable one.
    legacy = manifest.get("config") or {}
    ok = True
    bar = Bar(len(manifest["layers"]), desc="check")
    try:
        for layer, entry in manifest["layers"].items():
            bar.set_desc(layer)
            w = load_file(str(out / f"{layer}.w.safetensors"))["w"]
            H = load_file(str(out / f"{layer}.H.safetensors"))["H"]
            want = load_file(str(out / f"{layer}.qt.safetensors"))["qt"]
            # The manifest is the fixture; a flag on the command line overrides it,
            # silence does not.
            saved = entry.get("settings") or legacy
            if not saved:
                raise SystemExit(
                    f"{manifest_path}: {layer} records no settings; "
                    "regenerate the fixture with --write"
                )
            settings = {k: saved.get(k, DEFAULTS[k]) for k in KNOBS}
            settings.update({k: v for k, v in overrides.items() if v is not None})
            got = _run(w, H, **settings)
            diff = (got.float() - want.float()).abs()
            exact = torch.equal(got, want)
            scale = want.float().abs().max().clamp_min(1e-8)
            worst = float(diff.max())
            rel = worst / float(scale)
            verdict = "identical" if exact else ("within tol" if worst <= args.tol else "CHANGED")
            if not exact and worst > args.tol:
                ok = False
            bar.write(
                f"  {layer:44s} {verdict:11s} max|d|={worst:.3e} rel={rel:.3e} "
                f"differing={(diff > 0).sum().item()}/{diff.numel()}"
            )
            bar.step()
    finally:
        bar.close()
    print("PASS" if ok else "FAIL")
    return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
