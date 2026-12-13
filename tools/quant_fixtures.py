#!/usr/bin/env python
"""Golden fixtures for quantization, so a speed change can be proven harmless.

A faster loop is only acceptable if it lands on the same weights. Saving the
inputs (w, H) and the output the current code produces for a spread of real
layers gives that check without re-running a 30-minute calibration and a
32-prompt comparison every time.

    # once, on the current code
    python tools/quant_fixtures.py --write --model M --hessian DIR --out DIR2 \
        --layers blocks.01.self_attn.q_proj,blocks.09.self_attn.q_proj

    # after the change
    python tools/quant_fixtures.py --check --out DIR2

Tensors live outside the repo (they are ~34 MB per layer); the manifest that
records their hashes is small enough to commit.
"""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import torch
from safetensors.torch import load_file, save_file


def _sha(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def _run(layer: str, w, H, *, algo: str, scale: str, block: int, damp: float, alpha: float):
    from ditquant.ptq import algo as algos
    from ditquant.quant_type import get as get_type
    from ditquant.quant_type.base import QuantContext

    ctx = QuantContext(scale=scale, algorithm=algo)
    qtype = get_type("int8_convrot")
    device = w.device
    grid = qtype.freeze(w, ctx)
    a = qtype.rotation(w.shape[1], ctx)
    wr = w
    Hr = H.float()
    if a is not None:
        a = a.to(device)
        wr = w @ a.to(w.dtype)
        Hr = a.T.float() @ Hr @ a.float()
    algorithm = algos.get(algo, block=block, damp=damp, alpha=alpha)
    state = algorithm.prepare(wr, Hr, None)
    out = algorithm.run(wr, grid, qtype, state)
    if a is not None:
        out = (out.float() @ a.T.float()).to(w.dtype)
    return out


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--model", help="checkpoint to pull weights from")
    ap.add_argument("--hessian", help="calibration bundle directory")
    ap.add_argument("--layers", default="", help="comma separated layer names")
    ap.add_argument("--out", required=True)
    ap.add_argument("--algo", default="gptq")
    ap.add_argument("--scale", default="amax")
    ap.add_argument("--block", type=int, default=128)
    ap.add_argument("--damp", type=float, default=0.01)
    ap.add_argument("--alpha", type=float, default=1.0)
    ap.add_argument("--tol", type=float, default=0.0, help="allowed max abs diff when checking")
    ap.add_argument("--write", action="store_true")
    ap.add_argument("--check", action="store_true")
    args = ap.parse_args()
    if not (args.write or args.check):
        ap.error("pass --write or --check")

    out = Path(args.out)
    manifest_path = out / "manifest.json"
    cfg = {
        "algo": args.algo,
        "scale": args.scale,
        "policy": "int8_convrot",
        "block": args.block,
        "damp": args.damp,
        "alpha": args.alpha,
    }
    # `_run` takes the algorithm knobs only; `policy` is recorded for the record.
    run_cfg = {k: cfg[k] for k in ("algo", "scale", "block", "damp", "alpha")}

    if args.write:
        from safetensors import safe_open

        from ditquant.ptq.hessian import load_bundle

        if not args.model or not args.hessian:
            ap.error("--write needs --model and --hessian")
        bundle = load_bundle(args.hessian)
        names = [n.strip() for n in args.layers.split(",") if n.strip()] or sorted(bundle.keys())[:4]
        out.mkdir(parents=True, exist_ok=True)
        entries = {}
        with safe_open(args.model, framework="pt", device="cpu") as f:
            keys = set(f.keys())
            for layer in names:
                key = f"{layer}.weight"
                if key not in keys:
                    print(f"  skip {layer}: no weight in checkpoint")
                    continue
                w = f.get_tensor(key)
                H = bundle[layer]
                save_file({"w": w}, str(out / f"{layer}.w.safetensors"))
                save_file({"H": H.float()}, str(out / f"{layer}.H.safetensors"))
                qt = _run(layer, w, H, **run_cfg)
                save_file({"qt": qt}, str(out / f"{layer}.qt.safetensors"))
                entries[layer] = {
                    "shape": list(w.shape),
                    "sha": {
                        part: _sha(out / f"{layer}.{part}.safetensors")
                        for part in ("w", "H", "qt")
                    },
                }
                print(f"  wrote {layer} {tuple(w.shape)}")
        manifest_path.write_text(json.dumps({"config": cfg, "layers": entries}, indent=2))
        print(f"manifest: {manifest_path} ({len(entries)} layers)")
        return 0

    manifest = json.loads(manifest_path.read_text())
    if not manifest["layers"]:
        raise SystemExit(f"{manifest_path}: no layers recorded, nothing to check")
    saved = manifest["config"]
    ok = True
    for layer, entry in manifest["layers"].items():
        w = load_file(str(out / f"{layer}.w.safetensors"))["w"]
        H = load_file(str(out / f"{layer}.H.safetensors"))["H"]
        want = load_file(str(out / f"{layer}.qt.safetensors"))["qt"]
        check_cfg = {k: saved[k] for k in ("algo", "scale", "block", "damp", "alpha")}
        check_cfg.update({k: cfg[k] for k in ("block", "damp", "alpha")})
        got = _run(layer, w, H, **check_cfg)
        diff = (got.float() - want.float()).abs()
        exact = torch.equal(got, want)
        scale = want.float().abs().max().clamp_min(1e-8)
        worst = float(diff.max())
        rel = worst / float(scale)
        verdict = "identical" if exact else ("within tol" if worst <= args.tol else "CHANGED")
        if not exact and worst > args.tol:
            ok = False
        print(
            f"  {layer:44s} {verdict:11s} max|d|={worst:.3e} rel={rel:.3e} "
            f"differing={(diff > 0).sum().item()}/{diff.numel()}"
        )
    print("PASS" if ok else "FAIL")
    return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
