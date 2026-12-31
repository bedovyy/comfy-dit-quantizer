#!/usr/bin/env python3
"""Print what a calibration bundle contains: prompts, settings, layer coverage.

A bundle is one safetensors file written by ditquant.ptq.hessian: the lower
triangles of the Hessians as tensors, and the manifest as a JSON string in
`__metadata__["ditquant"]`. This reads that header directly with stdlib only --
no torch, no ditquant -- so it runs on any box that holds a bundle.

Keys missing from older bundles never crash the report: anything absent
displays as "-" (null in JSON).
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

MANIFEST_KEY = "ditquant"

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
    return [name for name in _header(path) if name != "__metadata__"]


def _header(path: Path) -> dict:
    from ditquant.safetensors_meta import read_safetensors_header_safe

    return read_safetensors_header_safe(path)


def collect(bundle: Path) -> dict:
    """Gather the report fields. Raises BundleError."""
    if not bundle.is_file():
        raise BundleError(f"{bundle}: not a file")
    header = _header(bundle)
    raw = (header.get("__metadata__") or {}).get(MANIFEST_KEY)
    if not raw:
        raise BundleError(f"{bundle}: no {MANIFEST_KEY} metadata; not a calibration bundle")
    try:
        meta = json.loads(raw)
    except ValueError as exc:
        raise BundleError(f"{bundle}: metadata is not JSON ({exc})") from exc
    if not isinstance(meta, dict):
        raise BundleError(f"{bundle}: metadata is not an object")

    names = tensor_names(bundle)
    layers = meta.get("layers")
    count = len(layers) if isinstance(layers, list) else sum(n.endswith(".H") for n in names)

    return {
        "bundle": str(bundle),
        "source": (meta.get("source") or {}).get("name"),
        "source_sha": (meta.get("source") or {}).get("sha256_16"),
        "arch": meta.get("arch"),
        "base_key": meta.get("base_key"),
        "extras": meta.get("extras"),
        "mode": meta.get("mode"),
        "clip": (meta.get("clip") or {}).get("name"),
        "attention": meta.get("attention"),
        "prompts_hash": meta.get("prompts"),
        "n_prompts": meta.get("n_prompts"),
        "steps": meta.get("steps"),
        "resolution": meta.get("resolution"),
        "cfg": meta.get("cfg"),
        "sampler": meta.get("sampler"),
        "scheduler": meta.get("scheduler"),
        "negative": meta.get("negative"),
        "damp": meta.get("damp"),
        "dtype": meta.get("dtype"),
        "layout": meta.get("layout"),
        "hessian_block": meta.get("hessian_block"),
        "created": meta.get("created"),
        "layers": count,
        "nonlinear": meta.get("nonlinear"),
        "size_bytes": bundle.stat().st_size,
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
    parser.add_argument("bundle", type=Path, help="calibration bundle file")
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
