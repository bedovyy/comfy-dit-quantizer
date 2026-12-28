"""End-to-end run(): a tiny checkpoint through the real pipeline."""
import json

import pytest
import torch

from ditquant.config import parse
from ditquant.pipeline import run
from ditquant.ptq.calibration import bundle_identity, bundle_path
from ditquant.ptq.hessian import save_bundle
from ditquant.source import Source

pytestmark = [
    pytest.mark.gpu,
    pytest.mark.skipif(not torch.cuda.is_available(), reason="needs cuda for comfy_kitchen"),
]

N, K = 16, 256


def _tensors(seed=0):
    g = torch.Generator().manual_seed(seed)
    return {
        "blocks.0.mlp.layer1.weight": (torch.randn(N, K, generator=g) * 0.05).bfloat16(),
        "blocks.0.adaln_modulation.1.weight": (torch.randn(8, K, generator=g) * 0.05).bfloat16(),
    }


def _cfg(**extra):
    raw = {"rules": [{"match": ["mlp"], "policy": "int8_tensorwise"}], **extra}
    return parse(raw, "t")


def test_rtn_run_writes_a_loadable_checkpoint(tmp_path, write_checkpoint):
    src = write_checkpoint(_tensors())
    dst = tmp_path / "out.safetensors"
    rc = run(_cfg(), [str(src)], str(dst), quiet=True)
    assert rc == 0
    assert dst.is_file()
    with Source(dst) as s:
        assert s.conf["blocks.0.mlp.layer1"] == {
            "format": "int8_tensorwise", "convrot": True, "convrot_groupsize": 256
        }
        assert "blocks.0.adaln_modulation.1" not in s.conf
        assert s.shape("blocks.0.adaln_modulation.1.weight") == (8, K)
        assert torch.isfinite(s.dequantize("blocks.0.mlp.layer1").float()).all()
        payload = json.loads(s.meta["ditquant"])
        assert payload["settings"]["algorithm"] == "rtn"
        assert payload["calibration"]["steps"] == 8


def test_fail_under_returns_exit_code_3(tmp_path, write_checkpoint):
    src = write_checkpoint(_tensors())
    dst = tmp_path / "out.safetensors"
    rc = run(_cfg(), [str(src)], str(dst), fail_under=("sqnr", 1e9), quiet=True)
    assert rc == 3
    assert dst.is_file()


def test_global_gptq_uses_a_prebuilt_bundle(tmp_path, write_checkpoint):
    src = write_checkpoint(_tensors())
    cfg = _cfg(algorithm="gptq")
    identity = bundle_identity(cfg, str(src))
    assert "blocks.0.mlp.layer1" in identity["shapes"]
    hdir = tmp_path / "hess"
    hdir.mkdir()
    H = {layer: torch.eye(shape[1]) for layer, shape in identity["shapes"].items()}
    save_bundle(bundle_path(hdir, identity), H, {
        "source": identity["source"],
        "arch": identity["arch"],
        "layers": list(identity["shapes"]),
    })
    dst = tmp_path / "gptq.safetensors"
    rc = run(cfg, [str(src)], str(dst), hessian_dir=str(hdir), quiet=True)
    assert rc == 0
    with Source(dst) as s:
        assert s.conf["blocks.0.mlp.layer1"]["format"] == "int8_tensorwise"
        payload = json.loads(s.meta["ditquant"])
        assert payload["settings"]["algorithm"] == "gptq"


def test_metrics_json_carries_the_memory_block(tmp_path, write_checkpoint):
    src = write_checkpoint(_tensors())
    dst = tmp_path / "out.safetensors"
    mj = tmp_path / "metrics.json"
    rc = run(_cfg(), [str(src)], str(dst), metrics_json=str(mj), quiet=True)
    assert rc == 0
    payload = json.loads(mj.read_text())
    assert isinstance(payload["layers"], list) and payload["layers"]
    mem = payload["memory"]
    assert mem["estimate"]["mode"] == "rtn"
    assert mem["estimate"]["vram_est_bytes"] > 0
    assert mem["peak"]["ram_peak"] is not None and mem["peak"]["ram_peak"] > 0
    assert "phases" in mem


def test_drop_policy_omits_tensors_and_records_resolved(tmp_path, write_checkpoint):
    g = torch.Generator().manual_seed(7)
    tensors = {
        "blocks.0.mlp.layer1.weight": (torch.randn(N, K, generator=g) * 0.05).bfloat16(),
        "last.down.weight": (torch.randn(N, K, generator=g) * 0.05).float(),
        "last.down.bias": torch.zeros(N, dtype=torch.float32),
        "last.up.weight": (torch.randn(N, K, generator=g) * 0.05).float(),
        "last.linear.weight": (torch.randn(N, K, generator=g) * 0.05).bfloat16(),
    }
    src = write_checkpoint(tensors)
    dst = tmp_path / "dropped.safetensors"
    dump = tmp_path / "resolved.json"
    cfg = parse({
        "scope": ["blocks."],
        "rules": [
            {"match": ["last.down", "last.up"], "policy": "drop"},
            {"match": [""], "policy": "int8_tensorwise"},
        ],
    }, "t")
    rc = run(cfg, [str(src)], str(dst), dump=str(dump), verify=True, quiet=True)
    assert rc == 0
    with Source(dst) as s:
        assert "last.down.weight" not in s.keys
        assert "last.down.bias" not in s.keys
        assert "last.up.weight" not in s.keys
        assert "last.linear.weight" in s.keys
        assert "blocks.0.mlp.layer1" in s.conf
    dumped = json.loads(dump.read_text(encoding="utf-8"))
    assert dumped["layers"]["last.down"] == {"policy": "drop"}
    assert dumped["layers"]["last.up"] == {"policy": "drop"}
    assert dumped["layers"]["blocks.0.mlp.layer1"]["policy"] == "int8_tensorwise"


def test_scalar_scale_with_refit_channel_does_not_corrupt_weights():
    """per_channel=False scalar scale must skip per-channel refit_channel instead of amplifying wq."""
    from ditquant.layer_runner import _quantize
    from ditquant.metrics import compare
    from ditquant.quant_type import get as get_type

    g = torch.Generator().manual_seed(11)
    # Deliberately give rows wildly different magnitudes so per-channel refit would emit mul != 1
    w = (torch.randn(N, K, generator=g) * 0.05).bfloat16()
    w[0] *= 20.0
    H = torch.eye(K, dtype=torch.float32) * 10.0

    cfg = parse({
        "algorithm": "ldlq",
        "calibration": {"ptq": {"refit_channel": True}},
        "rules": [{"match": [""], "policy": "int8_tensorwise", "options": {"per_channel": False, "convrot": False}}],
    }, "t")
    qtype = get_type("int8_tensorwise")
    ctx = cfg.context(cfg.rules[0])
    qt = _quantize(w, qtype, ctx, "blocks.0.mlp.layer1", {"blocks.0.mlp.layer1": H}, cfg, torch.device("cpu"), quiet=True)
    m = compare(w, qt.dequantize(), 8.0)
    assert m.sqnr > 30.0, f"scalar scale with refit_channel corrupted weights: {m}"


def test_multi_shard_rtn_merge_succeeds(tmp_path, write_checkpoint):
    """Data-free RTN merges multiple sharded SRC checkpoints into one quantized file."""
    g = torch.Generator().manual_seed(19)
    s1 = write_checkpoint(
        {"blocks.0.mlp.layer1.weight": (torch.randn(N, K, generator=g) * 0.05).bfloat16()},
        name="shard1.safetensors",
    )
    s2 = write_checkpoint(
        {
            "blocks.1.mlp.layer1.weight": (torch.randn(N, K, generator=g) * 0.05).bfloat16(),
            "blocks.0.adaln_modulation.1.weight": (torch.randn(8, K, generator=g) * 0.05).bfloat16(),
        },
        name="shard2.safetensors",
    )
    dst = tmp_path / "merged.safetensors"
    rc = run(_cfg(), [str(s1), str(s2)], str(dst), quiet=True)
    assert rc == 0
    with Source(dst) as s:
        assert "blocks.0.mlp.layer1" in s.conf
        assert "blocks.1.mlp.layer1" in s.conf
        assert "blocks.0.adaln_modulation.1.weight" in s.keys
        assert "blocks.0.adaln_modulation.1" not in s.conf


def test_multi_shard_calibrated_run_raises_config_error(tmp_path, write_checkpoint):
    """Multi-shard SRC... merge is RTN-only; calibrated configs fail fast with ConfigError."""
    from ditquant.config import ConfigError

    s1 = write_checkpoint(_tensors(), name="shard1.safetensors")
    s2 = write_checkpoint(_tensors(), name="shard2.safetensors")
    cfg = parse({"algorithm": "ldlq", "rules": [{"match": [""], "policy": "int8_tensorwise"}]}, "t")
    with pytest.raises(ConfigError, match="data-free RTN only"):
        run(cfg, [str(s1), str(s2)], str(tmp_path / "out.safetensors"), quiet=True)


def test_self_test_honors_quiet(capsys):
    """self_test(..., quiet=True) suppresses stdout output."""
    from ditquant.pipeline import self_test

    rc = self_test(_cfg(), quiet=True)
    assert rc == 0
    assert capsys.readouterr().out == ""


def test_cpu_prefetch_matches_disabled_prefetch_bit_exactly(tmp_path, write_checkpoint, monkeypatch):
    """1-slot CPU NVMe prefetch produces bit-exact quantized weights across multiple layers + Hessian bundle."""
    g = torch.Generator().manual_seed(23)
    tensors = {
        "blocks.0.mlp.layer1.weight": (torch.randn(N, K, generator=g) * 0.05).bfloat16(),
        "blocks.0.mlp.layer2.weight": (torch.randn(N, K, generator=g) * 0.05).bfloat16(),
        "blocks.1.mlp.layer1.weight": (torch.randn(N, K, generator=g) * 0.05).bfloat16(),
        "blocks.1.mlp.layer2.weight": (torch.randn(N, K, generator=g) * 0.05).bfloat16(),
        "blocks.0.adaln_modulation.1.weight": (torch.randn(8, K, generator=g) * 0.05).bfloat16(),
    }
    src = write_checkpoint(tensors)
    cfg = _cfg(algorithm="ldlq")
    identity = bundle_identity(cfg, str(src))
    hdir = tmp_path / "hess"
    hdir.mkdir()
    H = {layer: torch.eye(shape[1]) * (1.0 + i * 0.1) for i, (layer, shape) in enumerate(identity["shapes"].items())}
    save_bundle(
        bundle_path(hdir, identity),
        H,
        {"source": identity["source"], "arch": identity["arch"], "layers": list(identity["shapes"])},
    )

    dst_pf = tmp_path / "with_prefetch.safetensors"
    dst_no = tmp_path / "no_prefetch.safetensors"
    monkeypatch.delenv("DITQUANT_DISABLE_PREFETCH", raising=False)
    assert run(cfg, [str(src)], str(dst_pf), hessian_dir=str(hdir), quiet=True) == 0
    monkeypatch.setenv("DITQUANT_DISABLE_PREFETCH", "1")
    assert run(cfg, [str(src)], str(dst_no), hessian_dir=str(hdir), quiet=True) == 0

    with Source(dst_pf) as a, Source(dst_no) as b:
        assert sorted(a.keys) == sorted(b.keys)
        for k in a.keys:
            assert torch.equal(a.get(k), b.get(k)), f"mismatch on {k}"


def test_group_actorder_end_to_end_nvfp4_and_w4a8(tmp_path, write_checkpoint):
    """actorder='group' runs end-to-end on GPU for NVFP4 and W4A8 with aligned fitted scales and provenance."""
    g = torch.Generator().manual_seed(31)
    src = write_checkpoint(
        {
            "blocks.0.mlp.layer1.weight": (torch.randn(N, K, generator=g) * 0.05).bfloat16(),
            "blocks.0.adaln_modulation.1.weight": (torch.randn(8, K, generator=g) * 0.05).bfloat16(),
        }
    )
    # Correlated Hessian with uneven group importance
    X = torch.randn(512, K, generator=g) * torch.linspace(0.5, 4.0, K)
    H_mat = (X.T @ X) / 512.0
    for pol in ("nvfp4", "asym_w4a8_int8"):
        cfg = parse(
            {
                "algorithm": "ldlq",
                "calibration": {"ptq": {"actorder": "group"}},
                "rules": [{"match": ["mlp"], "policy": pol}],
            },
            "t",
        )
        identity = bundle_identity(cfg, str(src))
        hdir = tmp_path / f"hess_{pol}"
        hdir.mkdir()
        save_bundle(
            bundle_path(hdir, identity),
            {layer: H_mat.clone() for layer in identity["shapes"]},
            {"source": identity["source"], "arch": identity["arch"], "layers": list(identity["shapes"])},
        )
        dst = tmp_path / f"out_{pol}.safetensors"
        assert run(cfg, [str(src)], str(dst), hessian_dir=str(hdir), quiet=True) == 0
        with Source(dst) as s:
            assert s.conf["blocks.0.mlp.layer1"]["format"] == pol
            dq = s.dequantize("blocks.0.mlp.layer1").float()
            assert torch.isfinite(dq).all()
            payload = json.loads(s.meta["ditquant"])
            assert payload["settings"]["actorder"] == "group"


def test_quantize_preserves_custom_source_metadata_including_large_vocab(tmp_path):
    """Custom safetensors __metadata__ (e.g. engram.*, vocab_json) must survive quantization intact."""
    from safetensors.torch import save_file

    src = tmp_path / "custom_meta_src.safetensors"
    big_vocab = json.dumps({f"artist_{i}": i for i in range(6000)}, separators=(",", ":"))
    assert len(big_vocab) > 100_000
    save_file(
        _tensors(),
        str(src),
        metadata={
            "engram.version": "1",
            "engram.tensor_key": "moss_engrams.weight",
            "mosstard.name": "MOSS-TARD",
            "vocab_json": big_vocab,
            # Stale quantization metadata should be replaced, not leaked verbatim
            "_quantization_metadata": '{"stale": true}',
        },
    )
    dst = tmp_path / "custom_meta_out.safetensors"
    rc = run(_cfg(), [str(src)], str(dst), quiet=True)
    assert rc == 0
    with Source(dst) as s:
        assert s.meta["engram.version"] == "1"
        assert s.meta["engram.tensor_key"] == "moss_engrams.weight"
        assert s.meta["mosstard.name"] == "MOSS-TARD"
        assert s.meta["vocab_json"] == big_vocab
        assert "ditquant" in s.meta
        assert "ditquant_config" in s.meta
        assert s.meta.get("format") == "pt"
        assert "_quantization_metadata" not in s.meta

    # --no-metadata omits ditquant & ditquant_config while still keeping source custom metadata
    dst_nometa = tmp_path / "custom_nometa_out.safetensors"
    rc = run(_cfg(), [str(src)], str(dst_nometa), quiet=True, save_metadata=False)
    assert rc == 0
    with Source(dst_nometa) as s:
        assert s.meta["engram.version"] == "1"
        assert s.meta["vocab_json"] == big_vocab
        assert s.meta.get("format") == "pt"
        assert "ditquant" not in s.meta
        assert "ditquant_config" not in s.meta
        assert "_quantization_metadata" not in s.meta

    from webui.services.config_cli import build_flag_args

    assert "--no-metadata" not in build_flag_args({"no_metadata": False})
    assert "--no-metadata" in build_flag_args({"no_metadata": True})


def test_data_free_rtn_skips_sequential_mode(tmp_path, write_checkpoint, monkeypatch):
    """A pure RTN config with leftover calibration.mode=sequential runs RTN without entering sequential/ComfyUI."""
    from ditquant import pipeline as pipemod

    src = write_checkpoint(_tensors())
    dst = tmp_path / "rtn_seq_leftover.safetensors"
    cfg = parse(
        {
            "algorithm": "rtn",
            "calibration": {"mode": "sequential"},
            "rules": [{"match": [""], "policy": "int8_tensorwise"}],
        },
        "t",
    )

    def _boom(*args, **kwargs):
        raise AssertionError("_run_sequential must not be called for data-free RTN")

    monkeypatch.setattr(pipemod, "_run_sequential", _boom)
    rc = run(cfg, [str(src)], str(dst), quiet=True)
    assert rc == 0
    with Source(dst) as s:
        assert "blocks.0.mlp.layer1" in s.conf




