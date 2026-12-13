#!/usr/bin/env python3
"""Print what a calibration bundle contains: prompts, settings, layer coverage.

A bundle is a directory written by ditquant.ptq.hessian: manifest.json plus
h.safetensors ("<layer>.H" lower triangles, fp16 adds "<layer>.H_scale").
This reads those files directly with stdlib only -- no torch, no ditquant --
so it runs on any box that holds a bundle.

Keys missing from older bundles never crash the report: algorithm defaults
to "gptq" (bundles predating that field were all plain GPTQ), anything else
displays as "-" (null in JSON).
"""
from __future__ import annotations

import argparse
import json
import struct
import sys
from pathlib import Path

MANIFEST = "manifest.json"
DEFAULT_ALGORITHM = "gptq"

# A per-layer tensor with one of these names is a GPTAQ-style correction
# matrix. Plain bundles only ever carry ".H"/".H_scale", so unknown extras
# are ignored rather than misreported as corrections.
CORRECTION_SUFFIXES = (".C", ".corr", ".correction")


class BundleError(Exception):
    """The directory is not a readable calibration bundle."""


def tensor_names(path: Path) -> list[str]:
    """Tensor names from a safetensors header: 8-byte LE length, then JSON.

    Parsed by hand so the tool keeps its no-dependency promise. Unreadable
    files (wrong format, truncated copy) yield no names instead of failing
    the whole report -- the manifest still describes the bundle.
    """
    try:
        with path.open("rb") as f:
            (length,) = struct.unpack("<Q", f.read(8))
            header = json.loads(f.read(length))
        return [name for name in header if name != ""]
    except Exception:
        return []


def collect(bundle: Path) -> dict:
    """Gather the report fields, oldest-key-first. Raises BundleError."""
    if not bundle.is_dir():
        raise BundleError(f"{bundle}: no such directory")
    manifest = bundle / MANIFEST
    if not manifest.is_file():
        raise BundleError(f"{manifest}: missing; not a calibration bundle dir")
    meta = json.loads(manifest.read_text(encoding="utf-8"))
    if not isinstance(meta, dict):
        raise BundleError(f"{manifest}: expected a JSON object")

    names = [n for f in sorted(bundle.rglob("*.safetensors")) for n in tensor_names(f)]
    layers = meta.get("layers")
    count = len(layers) if isinstance(layers, list) else sum(n.endswith(".H") for n in names)

    return {
        "bundle": str(bundle),
        "source": meta.get("source"),
        "fingerprint": meta.get("fingerprint"),
        "prompts_hash": meta.get("prompts"),
        "n_prompts": meta.get("n_prompts"),
        "steps": meta.get("steps"),
        "resolution": meta.get("resolution"),
        "damp": meta.get("damp"),
        "algorithm": meta.get("algorithm") or DEFAULT_ALGORITHM,
        "dtype": meta.get("dtype"),
        "layout": meta.get("layout"),
        "created": meta.get("created"),
        "layers": count,
        "size_bytes": sum(f.stat().st_size for f in bundle.rglob("*") if f.is_file()),
        "corrections": any(n.endswith(CORRECTION_SUFFIXES) for n in names),
    }


def human_size(n: int) -> str:
    size = float(n)
    for unit in ("B", "KiB", "MiB", "GiB", "TiB"):
        if size < 1024 or unit == "TiB":
            return f"{size:.0f} {unit}" if unit == "B" else f"{size:.1f} {unit}"
        size /= 1024
    raise AssertionError("unreachable")


def render(info: dict) -> str:
    """One aligned block of key/value lines."""
    width = max(len(k) for k in info)
    rows = []
    for key, value in info.items():
        if key == "size_bytes":
            text = human_size(value)
        elif key == "corrections":
            text = "present" if value else "absent"
        else:
            text = "-" if value is None else str(value)
        rows.append(f"{key:<{width}}  {text}")
    return "\n".join(rows)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("bundle", type=Path, help="calibration bundle directory")
    parser.add_argument("--json", action="store_true", help="print the same info as JSON")
    args = parser.parse_args(argv)

    try:
        info = collect(args.bundle)
    except (BundleError, OSError, ValueError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 1
    print(json.dumps(info, indent=2) if args.json else render(info))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
