"""Cumulative bundles: a growing file extended with only the missing prompts."""
import json
import struct
import sys
from pathlib import Path

import pytest
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from ditquant.config import ConfigError, parse
from ditquant.ptq import calibration as cal
from ditquant.ptq import cumulative
from ditquant.ptq.hessian import load_bundle, save_bundle

LAYERS = [
    "net.blocks.0.self_attn.q_proj",
    "net.blocks.0.mlp.layer1",
    "net.blocks.1.self_attn.q_proj",
]
DENIED = "net.blocks.0.adaln_modulation.1"
SHAPE = (256, 256)


def _checkpoint(path: Path, layers=LAYERS) -> Path:
    n = SHAPE[0] * SHAPE[1] * 2  # F16
    header, offset = {}, 0
    for layer in layers:
        header[f"{layer}.weight"] = {
            "dtype": "F16",
            "shape": list(SHAPE),
            "data_offsets": [offset, offset + n],
        }
        offset += n
    blob = json.dumps(header).encode("utf-8")
    path.write_bytes(struct.pack("<Q", len(blob)) + blob + b"\x00" * offset)
    return path


def _prompts(tmp_path: Path, name: str, lines: list[str]) -> Path:
    p = tmp_path / name
    p.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return p


def _cfg(prompts: Path, **extra):
    return parse(
        {
            "algorithm": "ldlq",
            "rules": [{"match": ["q_proj", ".mlp"], "policy": "int8_tensorwise"}],
            "calibration": {
                "prompts": str(prompts),
                "steps": 2,
                "resolution": 64,
                "cfg": 1.0,
                **extra,
            },
        },
        "t",
    )


def _cfg_extras(prompts: Path):
    return parse(
        {
            "algorithm": "ldlq",
            "rules": [{"match": ["adaln_modulation"], "policy": "int8_tensorwise"}],
            "calibration": {
                "prompts": str(prompts),
                "steps": 2,
                "resolution": 64,
                "cfg": 1.0,
            },
        },
        "t",
    )


class FakeCollect:
    """Stands in for the sampler: every H entry is a constant `value`."""

    def __init__(self, value: float = 1.0):
        self.value = value
        self.calls: list[dict] = []

    def __call__(self, cfg, src, shapes, identity, *, quiet=False, groups=None,
                 extra=False, prompts=None):
        from ditquant.config import calibration_settings

        self.calls.append({
            "prompts": list(prompts),
            "shapes": dict(shapes),
            "extra": extra,
            "hessian_dtype": calibration_settings(cfg).get("hessian_dtype", "fp16"),
        })
        H = {
            layer: torch.full((dims[-1], dims[-1]), self.value, dtype=torch.float32)
            for layer, dims in shapes.items()
        }
        meta = {
            "version": "t",
            "mode": "global",
            "source": identity["source"],
            "layers": sorted(H),
            "arch": identity["arch"],
            "clip": identity["clip"],
            "attention": "sdpa",
            "prompts": identity["prompts"],
            "n_prompts": len(prompts),
            "steps": identity["steps"],
            "resolution": identity["resolution"],
            "cfg": identity["cfg"],
            "seed": identity["seed"],
            "sampler": identity["sampler"],
            "scheduler": identity["scheduler"],
            "negative": identity["negative"],
            "damp": 0.01,
            "created": "t",
        }
        if extra:
            meta["base_key"] = identity["key"]
            meta["extras"] = identity["extras"]
        return H, meta


def _hashes(lines):
    return [cumulative.prompt_hash(p) for p in lines]


# --- keys and paths -------------------------------------------------------

def test_settings_key_ignores_prompts_but_the_exact_key_does_not(tmp_path):
    src = _checkpoint(tmp_path / "m.safetensors")
    two = cal.bundle_identity(_cfg(_prompts(tmp_path, "p2.txt", ["a", "b"])), str(src))
    four = cal.bundle_identity(_cfg(_prompts(tmp_path, "p4.txt", ["a", "b", "c", "d"])), str(src))
    assert two["settings_key"] == four["settings_key"]
    assert two["key"] != four["key"]
    assert four["prompt_hashes"] == _hashes(["a", "b", "c", "d"])
    # Still not in the key: tuning how the numbers are used.
    other = cal.bundle_identity(
        _cfg(
            _prompts(tmp_path, "p4.txt", ["a", "b", "c", "d"]),
            ptq={"damp": 0.05},
            **{"global": {"hessian_dtype": "fp32"}},
        ),
        str(src),
    )
    assert other["settings_key"] == four["settings_key"]


def test_seed_is_in_the_key_and_defaults_to_39(tmp_path):
    src = _checkpoint(tmp_path / "m.safetensors")
    prompts = _prompts(tmp_path, "p.txt", ["a"])
    default = cal.bundle_identity(_cfg(prompts), str(src))
    assert default["seed"] == 39
    other = cal.bundle_identity(_cfg(prompts, seed=7), str(src))
    assert other["seed"] == 7
    assert other["key"] != default["key"]
    assert other["settings_key"] != default["settings_key"]


def test_cumulative_path_is_prompt_free_and_marked(tmp_path):
    src = _checkpoint(tmp_path / "m.safetensors")
    ident = cal.bundle_identity(_cfg(_prompts(tmp_path, "p.txt", ["a", "b"])), str(src))
    exact = cal.bundle_path(tmp_path / "cache", ident)
    cum = cumulative.cumulative_path(tmp_path / "cache", ident)
    assert cum.name == f"{ident['source']['sha256_16']}-{ident['settings_key']}-cum.safetensors"
    assert cum != exact
    assert cum.parent == exact.parent


def test_missing_indices_is_a_multiset_subset_check():
    a, b, c = _hashes(["a", "b", "c"])
    assert cumulative.missing_indices([a, b], [a, b]) == []
    assert cumulative.missing_indices([a, b], [a, b, c]) == [2]
    assert cumulative.missing_indices([a, a], [a, a]) == []
    assert cumulative.missing_indices([a], [a, a]) == [1]
    # The bundle covers a prompt the run does not ask for: cannot subtract it.
    assert cumulative.missing_indices([a, b], [a]) is None
    assert cumulative.missing_indices([a, b], [b, a]) == []
    assert cumulative.missing_indices([a, b], [a, c]) is None


# --- prepare_bundle -------------------------------------------------------

def test_first_measurement_writes_the_cumulative_bundle(tmp_path, monkeypatch, capsys):
    src = _checkpoint(tmp_path / "m.safetensors")
    lines = ["a", "b"]
    cfg = _cfg(_prompts(tmp_path, "p.txt", lines))
    ident = cal.bundle_identity(cfg, str(src))
    fake = FakeCollect(1.0)
    monkeypatch.setattr(cal, "_collect", fake)

    out = tmp_path / "hessians"
    path = cal.prepare_bundle(cfg, str(src), ident, out)
    assert path == cumulative.cumulative_path(out, ident)
    assert not cal.bundle_path(out, ident).exists()
    assert len(fake.calls) == 1
    assert fake.calls[0]["prompts"] == lines
    meta = load_bundle(path).meta
    assert meta["prompt_hashes"] == _hashes(lines)
    assert meta["prompts"] == cumulative.hashes_hash(_hashes(lines))
    assert meta["n_prompts"] == 2
    printed = capsys.readouterr().out
    assert "calibrating ->" in printed and "hessians:" in printed


def test_same_prompts_reuse_the_cumulative_bundle(tmp_path, monkeypatch):
    src = _checkpoint(tmp_path / "m.safetensors")
    lines = ["a", "b"]
    cfg = _cfg(_prompts(tmp_path, "p.txt", lines))
    ident = cal.bundle_identity(cfg, str(src))
    fake = FakeCollect(1.0)
    monkeypatch.setattr(cal, "_collect", fake)
    out = tmp_path / "hessians"
    first = cal.prepare_bundle(cfg, str(src), ident, out)

    def boom(*a, **k):
        raise AssertionError("must not measure again")

    monkeypatch.setattr(cal, "_collect", boom)
    assert cal.prepare_bundle(cfg, str(src), ident, out) == first
    assert len(fake.calls) == 1


def test_extension_measures_only_the_missing_prompts(tmp_path, monkeypatch):
    src = _checkpoint(tmp_path / "m.safetensors")
    out = tmp_path / "hessians"
    two = ["a", "b"]
    four = ["a", "b", "c", "d"]
    cfg2 = _cfg(_prompts(tmp_path, "p2.txt", two))
    cfg4 = _cfg(_prompts(tmp_path, "p4.txt", four))
    ident2 = cal.bundle_identity(cfg2, str(src))
    ident4 = cal.bundle_identity(cfg4, str(src))
    fake = FakeCollect(1.0)
    monkeypatch.setattr(cal, "_collect", fake)
    cum = cal.prepare_bundle(cfg2, str(src), ident2, out)

    fake.value = 2.0
    path = cal.prepare_bundle(cfg4, str(src), ident4, out)
    assert path == cum == cumulative.cumulative_path(out, ident4)
    assert fake.calls[-1]["prompts"] == ["c", "d"]
    bundle = load_bundle(path)
    for layer in ident4["shapes"]:
        assert torch.allclose(bundle[layer], torch.full(SHAPE, 3.0))
    assert bundle.meta["n_prompts"] == 4
    assert bundle.meta["prompt_hashes"] == _hashes(four)
    assert bundle.meta["prompts"] == cumulative.hashes_hash(_hashes(four))


def test_a_cumulative_bundle_covering_other_prompts_is_left_alone(tmp_path, monkeypatch):
    src = _checkpoint(tmp_path / "m.safetensors")
    out = tmp_path / "hessians"
    four = ["a", "b", "c", "d"]
    two = ["a", "b"]
    cfg4 = _cfg(_prompts(tmp_path, "p4.txt", four))
    cfg2 = _cfg(_prompts(tmp_path, "p2.txt", two))
    ident4 = cal.bundle_identity(cfg4, str(src))
    ident2 = cal.bundle_identity(cfg2, str(src))
    fake = FakeCollect(1.0)
    monkeypatch.setattr(cal, "_collect", fake)
    cum = cal.prepare_bundle(cfg4, str(src), ident4, out)
    before = cum.read_bytes()

    fake2 = FakeCollect(5.0)
    monkeypatch.setattr(cal, "_collect", fake2)
    path = cal.prepare_bundle(cfg2, str(src), ident2, out)
    assert path == cal.bundle_path(out, ident2)
    assert fake2.calls[-1]["prompts"] == two
    assert cum.read_bytes() == before
    meta = load_bundle(path).meta
    assert meta["prompt_hashes"] == _hashes(two)
    assert meta["n_prompts"] == 2
    assert torch.allclose(load_bundle(path)[LAYERS[0]], torch.full(SHAPE, 5.0))


def test_an_exact_prefix_bundle_seeds_the_cumulative_bundle(tmp_path, monkeypatch):
    src = _checkpoint(tmp_path / "m.safetensors")
    out = tmp_path / "hessians"
    two = ["a", "b"]
    four = ["a", "b", "c", "d"]
    cfg2 = _cfg(_prompts(tmp_path, "p2.txt", two))
    cfg4 = _cfg(_prompts(tmp_path, "p4.txt", four))
    ident2 = cal.bundle_identity(cfg2, str(src))
    ident4 = cal.bundle_identity(cfg4, str(src))

    # A legacy prompt-keyed bundle (no prompt_hashes) for the first two prompts.
    exact2 = cal.bundle_path(out, ident2)
    seed_H = {layer: torch.full(SHAPE, 5.0) for layer in ident2["shapes"]}
    seed_meta = {
        "mode": "global",
        "source": ident2["source"],
        "arch": ident2["arch"],
        "clip": ident2["clip"],
        "layers": sorted(seed_H),
        "prompts": ident2["prompts"],
        "n_prompts": 2,
        "steps": ident2["steps"],
        "resolution": ident2["resolution"],
        "cfg": ident2["cfg"],
        "sampler": ident2["sampler"],
        "scheduler": ident2["scheduler"],
        "negative": ident2["negative"],
    }
    save_bundle(exact2, seed_H, seed_meta, dtype="fp32")
    before = exact2.read_bytes()

    fake = FakeCollect(2.0)
    monkeypatch.setattr(cal, "_collect", fake)
    path = cal.prepare_bundle(cfg4, str(src), ident4, out)
    assert path == cumulative.cumulative_path(out, ident4)
    assert fake.calls[-1]["prompts"] == ["c", "d"]
    bundle = load_bundle(path)
    for layer in ident4["shapes"]:
        assert torch.allclose(bundle[layer], torch.full(SHAPE, 7.0))
    assert bundle.meta["n_prompts"] == 4
    assert exact2.read_bytes() == before


def test_a_cumulative_overlay_names_the_settings_key(tmp_path, monkeypatch):
    src = _checkpoint(tmp_path / "m.safetensors", LAYERS + [DENIED])
    out = tmp_path / "hessians"
    prompts = _prompts(tmp_path, "p.txt", ["a", "b"])
    extra = cal.overlay_identity(_cfg_extras(prompts), str(src))
    assert extra is not None
    fake = FakeCollect(1.0)
    monkeypatch.setattr(cal, "_collect", fake)
    path = cal.prepare_bundle(_cfg_extras(prompts), str(src), extra, out, extra=True)
    assert path.name.endswith(f"-x{extra['extras']}-cum.safetensors")
    meta = load_bundle(path).meta
    assert meta["base_key"] == extra["settings_key"]
    assert meta["extras"] == extra["extras"]
    cal.verify_bundle(meta, extra)
    with pytest.raises(ConfigError, match="another base bundle"):
        cal.verify_bundle({**meta, "base_key": extra["key"]}, extra)


# --- verify_bundle --------------------------------------------------------

def _cum_meta(tmp_path, monkeypatch, lines, src):
    out = tmp_path / "hessians"
    cfg = _cfg(_prompts(tmp_path, "p.txt", lines))
    ident = cal.bundle_identity(cfg, str(src))
    fake = FakeCollect(1.0)
    monkeypatch.setattr(cal, "_collect", fake)
    path = cal.prepare_bundle(cfg, str(src), ident, out)
    return load_bundle(path).meta, ident


def test_verify_accepts_a_cumulative_bundle_for_a_superset_run(tmp_path, monkeypatch, capsys):
    src = _checkpoint(tmp_path / "m.safetensors")
    meta, ident4 = _cum_meta(tmp_path, monkeypatch, ["a", "b", "c", "d"], src)
    cal.verify_bundle(meta, ident4)
    assert capsys.readouterr().err == ""
    # A run with extra prompts is fine too: the bundle covers a subset.
    ident6 = cal.bundle_identity(
        _cfg(_prompts(tmp_path, "p6.txt", ["a", "b", "c", "d", "e", "f"])), str(src)
    )
    cal.verify_bundle(meta, ident6)


def test_verify_refuses_a_cumulative_bundle_covering_other_prompts(tmp_path, monkeypatch):
    src = _checkpoint(tmp_path / "m.safetensors")
    meta, _ = _cum_meta(tmp_path, monkeypatch, ["a", "b", "c", "d"], src)
    ident2 = cal.bundle_identity(_cfg(_prompts(tmp_path, "p2.txt", ["a", "b"])), str(src))
    with pytest.raises(ConfigError, match="does not ask for"):
        cal.verify_bundle(meta, ident2)


def test_verify_notes_a_tampered_cumulative_manifest(tmp_path, monkeypatch, capsys):
    src = _checkpoint(tmp_path / "m.safetensors")
    meta, ident4 = _cum_meta(tmp_path, monkeypatch, ["a", "b", "c", "d"], src)
    # `prompts` no longer hashes prompt_hashes: not a cumulative manifest any
    # more, so the ordinary prompts check reports it instead.
    cal.verify_bundle({**meta, "prompts": "0" * 16}, ident4)
    assert "prompts=" in capsys.readouterr().err
    cal.verify_bundle({**meta, "steps": 99}, ident4)
    assert "steps=" in capsys.readouterr().err


def test_a_tampered_cumulative_bundle_is_not_reused(tmp_path, monkeypatch):
    src = _checkpoint(tmp_path / "m.safetensors")
    out = tmp_path / "hessians"
    lines = ["a", "b"]
    cfg = _cfg(_prompts(tmp_path, "p.txt", lines))
    ident = cal.bundle_identity(cfg, str(src))
    fake = FakeCollect(1.0)
    monkeypatch.setattr(cal, "_collect", fake)
    cum = cal.prepare_bundle(cfg, str(src), ident, out)
    meta = load_bundle(cum).meta
    H = {layer: torch.full(SHAPE, 1.0) for layer in ident["shapes"]}
    save_bundle(cum, H, {**meta, "prompts": "0" * 16}, dtype="fp32")
    before = cum.read_bytes()

    fake2 = FakeCollect(4.0)
    monkeypatch.setattr(cal, "_collect", fake2)
    path = cal.prepare_bundle(cfg, str(src), ident, out)
    assert path == cal.bundle_path(out, ident)
    assert fake2.calls[-1]["prompts"] == lines
    assert cum.read_bytes() == before


# --- summing several bundles ----------------------------------------------

def _no_measure(*a, **k):
    raise AssertionError("must not measure")


def _write_bundle(path, ident, lines, value, *, legacy=False):
    """A bundle file as an earlier run would have left it."""
    H = {layer: torch.full(SHAPE, value) for layer in ident["shapes"]}
    meta = {
        "mode": "global",
        "source": ident["source"],
        "arch": ident["arch"],
        "clip": ident["clip"],
        "layers": sorted(H),
        "prompts": (
            cumulative.prompts_hash(lines) if legacy else cumulative.hashes_hash(_hashes(lines))
        ),
        "n_prompts": len(lines),
        "steps": ident["steps"],
        "resolution": ident["resolution"],
        "cfg": ident["cfg"],
        "seed": ident["seed"],
        "sampler": ident["sampler"],
        "scheduler": ident["scheduler"],
        "negative": ident["negative"],
    }
    if not legacy:
        meta["prompt_hashes"] = _hashes(lines)
    if ident.get("extras"):
        meta["extras"] = ident["extras"]
        meta["base_key"] = ident["key"]
    save_bundle(path, H, meta, dtype="fp32")
    return path


def test_two_exact_bundles_are_summed_without_measuring(tmp_path, monkeypatch, capsys):
    src = _checkpoint(tmp_path / "m.safetensors")
    out = tmp_path / "hessians"
    ab, cd = ["a", "b"], ["c", "d"]
    ident_ab = cal.bundle_identity(_cfg(_prompts(tmp_path, "pab.txt", ab)), str(src))
    ident_cd = cal.bundle_identity(_cfg(_prompts(tmp_path, "pcd.txt", cd)), str(src))
    cfg = _cfg(_prompts(tmp_path, "pall.txt", ab + cd))
    ident = cal.bundle_identity(cfg, str(src))
    _write_bundle(cal.bundle_path(out, ident_ab), ident_ab, ab, 1.0)
    _write_bundle(cal.bundle_path(out, ident_cd), ident_cd, cd, 5.0)
    monkeypatch.setattr(cal, "_collect", _no_measure)

    path = cal.prepare_bundle(cfg, str(src), ident, out)
    assert path == cumulative.cumulative_path(out, ident)
    bundle = load_bundle(path)
    for layer in ident["shapes"]:
        assert torch.allclose(bundle[layer], torch.full(SHAPE, 6.0))
    assert bundle.meta["n_prompts"] == 4
    assert bundle.meta["prompt_hashes"] == _hashes(ab + cd)
    printed = capsys.readouterr().out
    assert printed.count("from") == 2 and "new" not in printed


def test_a_legacy_prefix_seed_and_a_new_bundle_are_combined(tmp_path, monkeypatch):
    src = _checkpoint(tmp_path / "m.safetensors")
    out = tmp_path / "hessians"
    ab, cd = ["a", "b"], ["c", "d"]
    ident_ab = cal.bundle_identity(_cfg(_prompts(tmp_path, "pab.txt", ab)), str(src))
    ident_cd = cal.bundle_identity(_cfg(_prompts(tmp_path, "pcd.txt", cd)), str(src))
    cfg = _cfg(_prompts(tmp_path, "pall.txt", ab + cd))
    ident = cal.bundle_identity(cfg, str(src))
    _write_bundle(cal.bundle_path(out, ident_ab), ident_ab, ab, 3.0, legacy=True)
    _write_bundle(cal.bundle_path(out, ident_cd), ident_cd, cd, 4.0)
    monkeypatch.setattr(cal, "_collect", _no_measure)

    path = cal.prepare_bundle(cfg, str(src), ident, out)
    assert torch.allclose(load_bundle(path)[LAYERS[0]], torch.full(SHAPE, 7.0))


def test_overlapping_bundles_do_not_double_count(tmp_path, monkeypatch):
    src = _checkpoint(tmp_path / "m.safetensors")
    out = tmp_path / "hessians"
    abc, cd, all_ = ["a", "b", "c"], ["c", "d"], ["a", "b", "c", "d"]
    ident_abc = cal.bundle_identity(_cfg(_prompts(tmp_path, "pabc.txt", abc)), str(src))
    ident_cd = cal.bundle_identity(_cfg(_prompts(tmp_path, "pcd.txt", cd)), str(src))
    cfg = _cfg(_prompts(tmp_path, "pall.txt", all_))
    ident = cal.bundle_identity(cfg, str(src))
    _write_bundle(cal.bundle_path(out, ident_abc), ident_abc, abc, 1.0)
    _write_bundle(cal.bundle_path(out, ident_cd), ident_cd, cd, 9.0)
    fake = FakeCollect(2.0)
    monkeypatch.setattr(cal, "_collect", fake)

    path = cal.prepare_bundle(cfg, str(src), ident, out)
    assert fake.calls[-1]["prompts"] == ["d"]
    assert torch.allclose(load_bundle(path)[LAYERS[0]], torch.full(SHAPE, 3.0))


def test_duplicate_prompts_need_covered_copies(tmp_path, monkeypatch):
    src = _checkpoint(tmp_path / "m.safetensors")
    out = tmp_path / "hessians"
    a, aa = ["a"], ["a", "a"]
    ident_a = cal.bundle_identity(_cfg(_prompts(tmp_path, "pa.txt", a)), str(src))
    cfg = _cfg(_prompts(tmp_path, "paa.txt", aa))
    ident_aa = cal.bundle_identity(cfg, str(src))
    _write_bundle(cal.bundle_path(out, ident_a), ident_a, a, 2.0)
    fake = FakeCollect(3.0)
    monkeypatch.setattr(cal, "_collect", fake)

    path = cal.prepare_bundle(cfg, str(src), ident_aa, out)
    assert fake.calls[-1]["prompts"] == ["a"]
    assert torch.allclose(load_bundle(path)[LAYERS[0]], torch.full(SHAPE, 5.0))


def test_an_unrelated_bundle_is_ignored(tmp_path, monkeypatch):
    src = _checkpoint(tmp_path / "m.safetensors")
    out = tmp_path / "hessians"
    xy, ab = ["x", "y"], ["a", "b"]
    ident_xy = cal.bundle_identity(_cfg(_prompts(tmp_path, "pxy.txt", xy)), str(src))
    cfg = _cfg(_prompts(tmp_path, "pab.txt", ab))
    ident = cal.bundle_identity(cfg, str(src))
    _write_bundle(cal.bundle_path(out, ident_xy), ident_xy, xy, 1.0)
    fake = FakeCollect(4.0)
    monkeypatch.setattr(cal, "_collect", fake)

    path = cal.prepare_bundle(cfg, str(src), ident, out)
    assert fake.calls[-1]["prompts"] == ab
    assert torch.allclose(load_bundle(path)[LAYERS[0]], torch.full(SHAPE, 4.0))


def test_corr16_extension_collects_delta_in_fp32_when_ram_allows(tmp_path, monkeypatch):
    src = _checkpoint(tmp_path / "m.safetensors")
    out = tmp_path / "hessians"
    two = ["a", "b"]
    four = ["a", "b", "c", "d"]
    # Legacy "fp16" config alias maps cleanly to "corr16".
    cfg2 = _cfg(_prompts(tmp_path, "p2.txt", two), **{"global": {"hessian_dtype": "fp16"}})
    cfg4 = _cfg(_prompts(tmp_path, "p4.txt", four), **{"global": {"hessian_dtype": "corr16"}})
    ident2 = cal.bundle_identity(cfg2, str(src))
    ident4 = cal.bundle_identity(cfg4, str(src))
    fake = FakeCollect(1.0)
    monkeypatch.setattr(cal, "_collect", fake)
    monkeypatch.setattr(cal, "_available_bytes", lambda: 64 << 30)

    cum = cal.prepare_bundle(cfg2, str(src), ident2, out)
    assert fake.calls[-1]["hessian_dtype"] == "corr16"
    assert load_bundle(cum).meta["dtype"] == "corr16"

    # Extending keeps the freshly collected delta in FP32 to avoid pre-merge rounding,
    # while still persisting the merged cumulative bundle in corr16.
    path = cal.prepare_bundle(cfg4, str(src), ident4, out)
    assert path == cum
    assert fake.calls[-1]["hessian_dtype"] == "fp32"
    assert load_bundle(path).meta["dtype"] == "corr16"

    # Under tight host RAM, fall back safely to corr16 collection instead of risking OOM.
    six = ["a", "b", "c", "d", "e", "f"]
    cfg6 = _cfg(_prompts(tmp_path, "p6.txt", six), **{"global": {"hessian_dtype": "corr16"}})
    ident6 = cal.bundle_identity(cfg6, str(src))
    monkeypatch.setattr(cal, "_available_bytes", lambda: 1 << 30)
    cal.prepare_bundle(cfg6, str(src), ident6, out)
    assert fake.calls[-1]["hessian_dtype"] == "corr16"


def test_bucket_grouped_order_largest_first_and_preserves_assignments():
    from ditquant.safetensors_meta import bucket_for_prompt, resolution_buckets

    buckets = resolution_buckets([1024, 1536], ["1:1", "2:3", "3:2"])
    indices = list(range(12))
    order = cal._bucket_grouped_order(buckets, indices)
    assert sorted(order) == list(range(len(indices)))

    areas = [w * h for (w, h) in (bucket_for_prompt(buckets, indices[pos]) for pos in order)]
    # Monotonically non-increasing area (largest resolution buckets run first)
    assert areas == sorted(areas, reverse=True)
    # Contiguous runs per unique bucket, preserving original prompt order within each bucket
    seen_buckets = []
    for pos in order:
        b = bucket_for_prompt(buckets, indices[pos])
        if not seen_buckets or seen_buckets[-1] != b:
            assert b not in seen_buckets
            seen_buckets.append(b)


def test_stream_merge_bundles_and_fold_bundle_into_preserve_and_split_aliases(tmp_path):
    """Streaming merge matches in-memory sum bit-for-bit, including in-place replace & alias splits."""
    from ditquant.ptq.hessian import PackedTriangle, fold_bundle_into, pack, stream_merge_bundles

    torch.manual_seed(0)
    x1 = torch.randn(16, 32)
    x2 = torch.randn(16, 32)
    x3 = torch.randn(16, 32)
    h_ab1 = x1.T @ x1
    h_ab2 = x2.T @ x2
    h_c2 = x3.T @ x3

    pt1 = PackedTriangle(data=pack(h_ab1), scale=None, k=32)
    pt2 = PackedTriangle(data=pack(h_ab2), scale=None, k=32)
    pt3 = PackedTriangle(data=pack(h_c2), scale=None, k=32)

    p1 = tmp_path / "b1.safetensors"
    p2 = tmp_path / "b2.safetensors"
    # In b1: a, b, c share one alias. In b2: a and b stay aliased, c diverges.
    save_bundle(p1, {"a": pt1, "b": pt1, "c": pt1}, {"layers": ["a", "b", "c"]}, dtype="fp32")
    save_bundle(p2, {"a": pt2, "b": pt2, "c": pt3}, {"layers": ["a", "b", "c"]}, dtype="fp32")

    # 1. fold_bundle_into matches exact sums and splits c from (a, b).
    folded: dict[str, PackedTriangle] = {}
    fold_bundle_into(folded, p1, step_idx=0)
    fold_bundle_into(folded, p2, step_idx=1)
    assert folded["a"].data.data_ptr() == folded["b"].data.data_ptr()
    assert folded["a"].data.data_ptr() != folded["c"].data.data_ptr()
    assert torch.allclose(folded["a"].unpack(), h_ab1 + h_ab2, atol=1e-5)
    assert torch.allclose(folded["c"].unpack(), h_ab1 + h_c2, atol=1e-5)

    # 2. stream_merge_bundles in-place onto p1 (Windows-safe close-before-replace) + corr16 check.
    out_corr = tmp_path / "merged_corr16.safetensors"
    stream_merge_bundles([p1, p2], out_corr, {"mode": "global"}, dtype="corr16")
    with load_bundle(out_corr) as bc:
        assert bc.meta["dtype"] == "corr16"
        assert bc.meta.get("aliases") == {"b": "a"}
        assert torch.allclose(bc["a"], h_ab1 + h_ab2, rtol=1e-3, atol=1e-3)
        assert torch.allclose(bc["c"], h_ab1 + h_c2, rtol=1e-3, atol=1e-3)

    stream_merge_bundles([p1, p2], p1, {"mode": "global"}, dtype="fp32")
    with load_bundle(p1) as b_in:
        assert b_in.meta.get("aliases") == {"b": "a"}
        assert torch.allclose(b_in["a"], h_ab1 + h_ab2, atol=1e-5)
        assert torch.allclose(b_in["b"], h_ab1 + h_ab2, atol=1e-5)
        assert torch.allclose(b_in["c"], h_ab1 + h_c2, atol=1e-5)


def test_hessian_collector_stream_packed_to_matches_finish_packed_and_merges_base(tmp_path):
    """HessianCollector.stream_packed_to writes bit-exact triangles and merges base bundles on the fly."""
    import types

    import torch.nn as nn

    from ditquant.ptq.hessian import MANIFEST_KEY, PackedTriangle, pack
    from ditquant.ptq.hooks import HessianCollector
    from ditquant.streaming import StreamingSafetensorsWriter

    class _Block(nn.Module):
        def __init__(self):
            super().__init__()
            self.q = nn.Linear(32, 32, bias=False)
            self.k = nn.Linear(32, 32, bias=False)
            self.o = nn.Linear(32, 32, bias=False)

        def forward(self, x):
            return self.o(self.q(x) + self.k(x))

    torch.manual_seed(3)
    blk = _Block()
    fake_model = types.SimpleNamespace(model=blk)
    shapes = {"q": (32, 32), "k": (32, 32), "o": (32, 32)}
    x_in = torch.randn(12, 32)

    # Reference via finish_packed
    c_ref = HessianCollector(shapes, max_bytes=1 << 30, device="cpu")
    c_ref.attach(fake_model)
    with torch.inference_mode():
        blk(x_in)
    ref_H = c_ref.finish_packed(dtype="fp32")
    ref_amax = dict(c_ref.input_amax)

    # Streaming directly to writer without base
    p_stream = tmp_path / "streamed.safetensors"
    aliases: dict[str, str] = {}
    layers_set: set[str] = set()
    c_str = HessianCollector(shapes, max_bytes=1 << 30, device="cpu")
    c_str.attach(fake_model)
    with torch.inference_mode():
        blk(x_in)
    with StreamingSafetensorsWriter(p_stream, expected_tensors=8, async_write=False) as w:
        c_str.stream_packed_to(w, dtype="fp32", aliases_out=aliases, layers_out=layers_set)
        rec = json.dumps({"layers": sorted(layers_set), "aliases": aliases, "layout": "triangle", "dtype": "fp32"})
        w.finalize(p_stream, metadata={MANIFEST_KEY: rec})
    assert c_str.input_amax == pytest.approx(ref_amax)
    assert aliases == {"q": "k"}  # sorted(["k", "q"]) -> owner "k", alias "q"
    with load_bundle(p_stream) as b:
        for name in shapes:
            assert torch.allclose(b[name], ref_H[name].unpack(), atol=1e-5)

    # Streaming merge with an existing base bundle where q & k are NOT aliased (alias split!)
    h_q_base = torch.eye(32) * 2.0
    h_k_base = torch.eye(32) * 5.0
    h_o_base = torch.eye(32) * 3.0
    p_base = tmp_path / "base.safetensors"
    save_bundle(
        p_base,
        {
            "q": PackedTriangle(data=pack(h_q_base), k=32),
            "k": PackedTriangle(data=pack(h_k_base), k=32),
            "o": PackedTriangle(data=pack(h_o_base), k=32),
        },
        {"layers": ["k", "o", "q"]},
        dtype="fp32",
    )

    p_merged = tmp_path / "merged.safetensors"
    aliases_m: dict[str, str] = {}
    layers_m: set[str] = set()
    c_m = HessianCollector(shapes, max_bytes=1 << 30, device="cpu")
    c_m.attach(fake_model)
    with torch.inference_mode():
        blk(x_in)
    with load_bundle(p_base) as bb, StreamingSafetensorsWriter(p_merged, expected_tensors=8, async_write=False) as w:
        c_m.stream_packed_to(
            w, dtype="fp32", base_bundles=[bb], aliases_out=aliases_m, layers_out=layers_m
        )
        rec = json.dumps({"layers": sorted(layers_m), "aliases": aliases_m, "layout": "triangle", "dtype": "fp32"})
        w.finalize(p_merged, metadata={MANIFEST_KEY: rec})
    assert aliases_m == {}
    with load_bundle(p_merged) as bm:
        assert torch.allclose(bm["q"], ref_H["q"].unpack() + h_q_base, atol=1e-5)
        assert torch.allclose(bm["k"], ref_H["k"].unpack() + h_k_base, atol=1e-5)
        assert torch.allclose(bm["o"], ref_H["o"].unpack() + h_o_base, atol=1e-5)

