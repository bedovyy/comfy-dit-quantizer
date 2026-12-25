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
        assert payload["calibration"]["steps"] == 30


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

