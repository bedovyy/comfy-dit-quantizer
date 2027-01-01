"""CPU tests for compare-weights: weight-space metrics, legacy fallback, CLI forms, JSON."""
from __future__ import annotations

import json
import math
from pathlib import Path

import pytest
import torch

from tools import compare_weights as cw

REPO = Path(__file__).resolve().parents[1]


def _save(path, tensors, metadata=None):
    from safetensors.torch import save_file

    save_file(tensors, str(path), metadata=metadata)
    return path


def _bf16(t):
    return t.to(torch.float32).to(torch.bfloat16)


def test_compare_weights_flag_form_weight_metrics_and_legacy_fallback(tmp_path):
    torch.manual_seed(0)
    w1 = _bf16(torch.randn(8, 16) * 0.1)
    w2 = _bf16(torch.randn(8, 16) * 0.1)  # kept layer (identical)
    orig = _save(tmp_path / "orig.safetensors", {"blocks.0.a.weight": w1, "blocks.0.b.weight": w2})

    q1 = torch.clamp(torch.round(w1.float() / 0.05), -127, 127).to(torch.int8)
    scale = torch.tensor([0.05], dtype=torch.float32)
    wq1 = q1.float() * scale
    ckpt = _save(tmp_path / "legacy.safetensors", {
        "blocks.0.a.weight": q1,
        "blocks.0.a.scale_weight": scale,
        "blocks.0.b.weight": w2,
    })

    out = tmp_path / "out.json"
    rc = cw.main(["--orig", str(orig), "--ckpts", str(ckpt), "--json", str(out), "--worst", "0"])
    assert rc == 0
    payload = json.loads(out.read_text(encoding="utf-8"))
    assert payload["orig"] == str(orig) and payload["bundle"] is None
    res = payload[str(ckpt)]
    assert res["layers"] == 2 and res["kept"] == 1 and res["scored"] == 2

    by_layer = {r["layer"]: r for r in res["per_layer"]}
    a = by_layer["blocks.0.a"]
    w_orig = w1.float()
    d = w_orig - wq1
    exp_sqnr = 10.0 * math.log10(float((w_orig ** 2).sum()) / float((d ** 2).sum()))
    exp_cos = float((w_orig * wq1).sum()) / (float(w_orig.norm()) * float(wq1.norm()))
    assert a["kept"] is False and a["exact"] is False and a["dequant_error"] is None
    assert a["sqnr_db"] == pytest.approx(exp_sqnr, rel=1e-4)
    assert a["rel_l2"] == pytest.approx(float(d.norm()) / float(w_orig.norm()), rel=1e-4)
    assert a["max_abs"] == pytest.approx(float(d.abs().max()), rel=1e-4)
    assert a["cos_sim"] == pytest.approx(exp_cos, rel=1e-5)
    assert a["nmse"] is None

    b = by_layer["blocks.0.b"]
    assert b["kept"] is True and b["exact"] is True and b["sqnr_db"] is None
    assert b["rel_l2"] == 0.0 and b["max_abs"] == 0.0 and b["cos_sim"] == 1.0

    assert res["mean_sqnr_db"] == pytest.approx(exp_sqnr, rel=1e-4)
    assert res["median_sqnr_db"] == pytest.approx(exp_sqnr, rel=1e-4)
    assert res["min_sqnr_db"] == pytest.approx(exp_sqnr, rel=1e-4)
    assert res["max_abs"] == pytest.approx(float(d.abs().max()), rel=1e-4)
    assert res["mean_cos_sim"] == pytest.approx(0.5 * (1.0 + exp_cos), rel=1e-5)
    assert "mean_nmse" not in res


def test_compare_weights_bundle_adds_hessian_nmse_and_keeps_positional_form(tmp_path):
    torch.manual_seed(1)
    w1 = _bf16(torch.randn(16, 16) * 0.1)
    orig = _save(tmp_path / "orig.safetensors", {"blocks.0.a.weight": w1})
    q1 = torch.clamp(torch.round(w1.float() / 0.1), -127, 127).to(torch.int8)
    scale = torch.tensor([0.1], dtype=torch.float32)
    ckpt = _save(tmp_path / "q.safetensors", {
        "blocks.0.a.weight": q1,
        "blocks.0.a.scale_weight": scale,
    })

    from ditquant.ptq.hessian import save_bundle

    bundle = tmp_path / "h.safetensors"
    save_bundle(bundle, {"blocks.0.a": torch.eye(16, dtype=torch.float32)},
                {"layers": ["blocks.0.a"]}, dtype="fp32")

    wq = q1.float() * scale
    d = w1.float() - wq
    exp_nmse = float((d ** 2).sum()) / float((w1.float() ** 2).sum())

    # legacy positional form: ORIG BUNDLE CKPT
    out = tmp_path / "out.json"
    rc = cw.main([str(orig), str(bundle), str(ckpt), "--json", str(out), "--worst", "1"])
    assert rc == 0
    payload = json.loads(out.read_text(encoding="utf-8"))
    assert payload["bundle"] == str(bundle)
    res = payload[str(ckpt)]
    assert res["mean_nmse"] == pytest.approx(exp_nmse, rel=1e-4)
    assert res["median_nmse"] == pytest.approx(exp_nmse, rel=1e-4)
    assert res["max_nmse"] == pytest.approx(exp_nmse, rel=1e-4)
    assert res["mean_w_err"] == pytest.approx(math.sqrt(exp_nmse), rel=1e-4)
    assert res["by_k"] == {"16": pytest.approx(exp_nmse, rel=1e-4)}
    row = res["per_layer"][0]
    assert row["nmse"] == pytest.approx(exp_nmse, rel=1e-4) and row["k"] == 16
    # weight-space metrics are still present alongside the Hessian ones
    assert row["sqnr_db"] is not None and row["rel_l2"] is not None

    # flag form with bundle gives the same numbers
    out2 = tmp_path / "out2.json"
    assert cw.main(["--orig", str(orig), "--bundle", str(bundle), "--ckpts", str(ckpt),
                    "--json", str(out2), "--worst", "0"]) == 0
    assert json.loads(out2.read_text(encoding="utf-8"))[str(ckpt)]["mean_nmse"] == pytest.approx(exp_nmse, rel=1e-4)


def test_compare_weights_records_dequant_errors_without_aborting(tmp_path):
    torch.manual_seed(2)
    w1 = _bf16(torch.randn(8, 16) * 0.1)
    w2 = _bf16(torch.randn(8, 16) * 0.1)
    orig = _save(tmp_path / "orig.safetensors", {"blocks.0.a.weight": w1, "blocks.0.b.weight": w2})
    # int8 weight without any scale -> dequant_error; the kept bf16 layer still scores
    ckpt = _save(tmp_path / "broken.safetensors", {
        "blocks.0.a.weight": torch.ones(8, 16, dtype=torch.int8),
        "blocks.0.b.weight": w2,
    })
    out = tmp_path / "out.json"
    rc = cw.main(["--orig", str(orig), "--ckpts", str(ckpt), "--json", str(out), "--worst", "0"])
    assert rc == 0
    res = json.loads(out.read_text(encoding="utf-8"))[str(ckpt)]
    by_layer = {r["layer"]: r for r in res["per_layer"]}
    assert by_layer["blocks.0.a"]["dequant_error"]
    assert by_layer["blocks.0.a"]["sqnr_db"] is None
    assert by_layer["blocks.0.b"]["exact"] is True
    assert res["scored"] == 1
    assert res["mean_sqnr_db"] is None


def test_compare_weights_conf_format_that_cannot_be_dequantized_records_error(tmp_path):
    torch.manual_seed(3)
    w = _bf16(torch.randn(8, 16) * 0.1)
    orig = _save(tmp_path / "orig.safetensors", {"blocks.0.a.weight": w})
    meta = {"_quantization_metadata": json.dumps({"layers": {"blocks.0.a": {"format": "awq_w4a16"}}})}
    ckpt = _save(tmp_path / "awq.safetensors", {"blocks.0.a.weight": w}, metadata=meta)
    out = tmp_path / "out.json"
    assert cw.main(["--orig", str(orig), "--ckpts", str(ckpt), "--json", str(out), "--worst", "0"]) == 0
    res = json.loads(out.read_text(encoding="utf-8"))[str(ckpt)]
    row = res["per_layer"][0]
    assert row["dequant_error"] and "UnsupportedError" in row["dequant_error"]
    assert res["scored"] == 0


def test_compare_weights_unscaled_fp8_is_quantized_not_kept(tmp_path):
    torch.manual_seed(4)
    w = _bf16(torch.randn(8, 16) * 0.1)
    orig = _save(tmp_path / "orig.safetensors", {"blocks.0.a.weight": w})
    wq = w.float().to(torch.float8_e4m3fn)
    ckpt = _save(tmp_path / "fp8.safetensors", {"blocks.0.a.weight": wq})
    out = tmp_path / "out.json"
    assert cw.main(["--orig", str(orig), "--ckpts", str(ckpt), "--json", str(out), "--worst", "0"]) == 0
    res = json.loads(out.read_text(encoding="utf-8"))[str(ckpt)]
    assert res["kept"] == 0
    row = res["per_layer"][0]
    assert row["kept"] is False and row["dequant_error"] is None
    w_orig = w.float()
    d = w_orig - wq.float()
    exp = 10.0 * math.log10(float((w_orig ** 2).sum()) / float((d ** 2).sum()))
    assert row["sqnr_db"] == pytest.approx(exp, rel=1e-4)


def test_compare_weights_rejects_mixed_or_incomplete_forms():
    with pytest.raises(SystemExit):
        cw.main(["--orig", "a.safetensors"])
    with pytest.raises(SystemExit):
        cw.main(["a.safetensors", "b.safetensors"])
    with pytest.raises(SystemExit):
        cw.main(["a.safetensors", "b.safetensors", "c.safetensors", "--orig", "a.safetensors", "--ckpts", "c.safetensors"])


def test_compare_weights_unannotated_uint8_records_error_not_kept(tmp_path):
    torch.manual_seed(5)
    w = _bf16(torch.randn(8, 16) * 0.1)
    orig = _save(tmp_path / "orig.safetensors", {"blocks.0.a.weight": w})
    packed = torch.zeros(8, 8, dtype=torch.uint8)
    ckpt = _save(tmp_path / "raw_u8.safetensors", {"blocks.0.a.weight": packed})
    out = tmp_path / "out.json"
    assert cw.main(["--orig", str(orig), "--ckpts", str(ckpt), "--json", str(out), "--worst", "0"]) == 0
    res = json.loads(out.read_text(encoding="utf-8"))[str(ckpt)]
    assert res["kept"] == 0
    assert res["scored"] == 0
    row = res["per_layer"][0]
    assert row["kept"] is False
    assert row["dequant_error"] and "uint8" in row["dequant_error"]


def test_compare_weights_shape_mismatch_records_error_without_crashing(tmp_path):
    torch.manual_seed(6)
    w1 = _bf16(torch.randn(8, 16) * 0.1)
    w2 = _bf16(torch.randn(8, 16) * 0.1)
    orig = _save(tmp_path / "orig.safetensors", {"blocks.0.a.weight": w1, "blocks.0.b.weight": w2})
    ckpt = _save(tmp_path / "mismatch.safetensors", {
        "blocks.0.a.weight": _bf16(torch.randn(8, 32) * 0.1),
        "blocks.0.b.weight": w2,
    })
    out = tmp_path / "out.json"
    assert cw.main(["--orig", str(orig), "--ckpts", str(ckpt), "--json", str(out), "--worst", "0"]) == 0
    res = json.loads(out.read_text(encoding="utf-8"))[str(ckpt)]
    by_layer = {r["layer"]: r for r in res["per_layer"]}
    assert by_layer["blocks.0.a"]["kept"] is False
    assert by_layer["blocks.0.a"]["dequant_error"] and "shape mismatch" in by_layer["blocks.0.a"]["dequant_error"]
    assert by_layer["blocks.0.b"]["kept"] is True
    assert by_layer["blocks.0.b"]["exact"] is True
    assert res["scored"] == 1
    assert res["kept"] == 1


def test_compare_weights_aligns_mismatched_wrapper_prefixes(tmp_path):
    torch.manual_seed(7)
    w = _bf16(torch.randn(8, 16) * 0.1)
    orig = _save(tmp_path / "bare.safetensors", {f"blocks.{i}.attn.weight": w.clone() for i in range(4)})
    q = torch.clamp(torch.round(w.float() / 0.05), -127, 127).to(torch.int8)
    scale = torch.tensor([0.05], dtype=torch.float32)
    cand_tensors = {}
    for i in range(4):
        cand_tensors[f"model.diffusion_model.blocks.{i}.attn.weight"] = q.clone()
        cand_tensors[f"model.diffusion_model.blocks.{i}.attn.scale_weight"] = scale.clone()
    ckpt = _save(tmp_path / "wrapped.safetensors", cand_tensors)

    out = tmp_path / "aligned.json"
    assert cw.main(["--orig", str(orig), "--ckpts", str(ckpt), "--json", str(out), "--worst", "0"]) == 0
    res = json.loads(out.read_text(encoding="utf-8"))[str(ckpt)]
    assert res["layers"] == 4 and res["scored"] == 4 and res["kept"] == 0
    assert {r["layer"] for r in res["per_layer"]} == {f"blocks.{i}.attn" for i in range(4)}
    assert res["mean_sqnr_db"] is not None and res["mean_sqnr_db"] > 10.0


def test_extract_module_weight_supports_quantized_tensor_get_weight_cast_and_plain():
    """Generic extractor handles QuantizedTensor-like .dequantize(), get_weight(), cast_bias_weight(), and plain FP."""
    torch.manual_seed(8)
    dev = torch.device("cpu")
    target = torch.randn(4, 8)

    # 1. Tensor subclass overriding .dequantize() + optional pre_quant_scale
    class _FakeQTensor(torch.Tensor):
        layout_cls = object

        @staticmethod
        def __new__(cls, data):
            return torch.Tensor._make_subclass(cls, data, require_grad=False)

        def dequantize(self):
            return self.as_subclass(torch.Tensor).float() * 0.5

    class _ModQ(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.weight = torch.nn.Parameter(_FakeQTensor(target * 2.0), requires_grad=False)
            self.pre_quant_scale = torch.full((8,), 2.0)

    wq, err, kept = cw._extract_module_weight(_ModQ(), dev)
    assert err is None and kept is False
    assert torch.allclose(wq, target * 2.0, atol=1e-5)

    # 2. Custom ops module with tensor_type + get_weight()
    class _FakeGGMLTensor(torch.Tensor):
        tensor_type = 13

        @staticmethod
        def __new__(cls, data):
            return torch.Tensor._make_subclass(cls, data, require_grad=False)

    class _ModGGML(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.weight = torch.nn.Parameter(_FakeGGMLTensor(target), requires_grad=False)

        def is_ggml_quantized(self, weight=None):
            return True

        def get_weight(self, t, dtype):
            return t.as_subclass(torch.Tensor).to(dtype)

    wq2, err2, kept2 = cw._extract_module_weight(_ModGGML(), dev)
    assert err2 is None and kept2 is False
    assert torch.allclose(wq2, target, atol=1e-5)

    # 3. Custom ops module with cast_bias_weight()
    class _ModCast(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.weight = torch.nn.Parameter(torch.zeros(4, 8, dtype=torch.int8), requires_grad=False)

        def cast_bias_weight(self, dtype=None, device=None):
            return target.to(device=device, dtype=dtype), None

    wq3, err3, kept3 = cw._extract_module_weight(_ModCast(), dev)
    assert err3 is None and kept3 is False
    assert torch.allclose(wq3, target, atol=1e-5)

    # 4. Plain BF16 Linear -> kept=True
    lin = torch.nn.Linear(8, 4, bias=False).to(torch.bfloat16)
    wq4, err4, kept4 = cw._extract_module_weight(lin, dev)
    assert err4 is None and kept4 is True
    assert torch.allclose(wq4, lin.weight.float())


def test_compare_weights_plugin_skip_and_custom_patcher_flow(tmp_path, monkeypatch):
    """Plugins declaring SUPPORTS_WEIGHT_COMPARE=False skip cleanly; custom patchers score accurately."""
    torch.manual_seed(9)
    w1 = _bf16(torch.randn(8, 16) * 0.1)
    w2 = _bf16(torch.randn(8, 16) * 0.1)
    orig = _save(tmp_path / "orig.safetensors", {
        "blocks.0.a.weight": w1,
        "blocks.0.b.weight": w2,
    })
    native = _save(tmp_path / "native.safetensors", {
        "blocks.0.a.weight": w1,
        "blocks.0.b.weight": w2,
    })
    ext_skip = _save(tmp_path / "ext_skip.safetensors", {
        "blocks.0.a.weight": torch.zeros(8, 8, dtype=torch.uint8),
    })
    ext_ok = _save(tmp_path / "ext_ok.safetensors", {
        "blocks.0.a.weight": torch.zeros(8, 8, dtype=torch.uint8),
        "blocks.0.b.weight": w2,
    })

    skip_plugin = tmp_path / "skip_loader.py"
    skip_plugin.write_text(
        "SUPPORTS_WEIGHT_COMPARE = False\n"
        "WEIGHT_COMPARE_REASON = 'closed engine; use Compare tab'\n"
        "def load(env, path):\n"
        "    raise AssertionError('should not be loaded')\n",
        encoding="utf-8",
    )

    # Mock ComfyEnv + custom_loaders.load_model for ext_ok
    wq_a = (w1.float() + 0.005).to(torch.float32)

    class _FakeQTensor(torch.Tensor):
        layout_cls = object

        @staticmethod
        def __new__(cls, data):
            return torch.Tensor._make_subclass(cls, data, require_grad=False)

        def dequantize(self):
            return self.as_subclass(torch.Tensor).float()

    class _FakeDiffModel(torch.nn.Module):
        def __init__(self):
            super().__init__()
            blk = torch.nn.Module()
            ma = torch.nn.Module()
            ma.weight = torch.nn.Parameter(_FakeQTensor(wq_a), requires_grad=False)
            mb = torch.nn.Linear(16, 8, bias=False)
            mb.weight = torch.nn.Parameter(w2.clone(), requires_grad=False)
            blk.a = ma
            blk.b = mb
            self.blocks = torch.nn.ModuleList([blk])

    class _FakePatcher:
        def __init__(self):
            self.model = type("_M", (), {"diffusion_model": _FakeDiffModel()})()

    class _FakeEnv:
        def __init__(self, path, dynamic=False):
            self.path = Path(path)

        def __enter__(self):
            return self

        def __exit__(self, *exc):
            return False

        def unload(self):
            pass

    monkeypatch.setattr("ditquant.ptq.comfy_env.ComfyEnv", _FakeEnv)
    monkeypatch.setattr(cw.custom_loaders, "load_model", lambda env, path, reg, **kw: _FakePatcher())

    fake_comfy = tmp_path / "ComfyUI"
    fake_comfy.mkdir()
    out = tmp_path / "mixed_ext.json"
    rc = cw.main([
        "--orig", str(orig),
        "--ckpts", str(native), str(ext_skip), str(ext_ok),
        "--comfyui", str(fake_comfy),
        "--loader", f"*ext_skip*={skip_plugin}",
        "--loader", "*ext_ok*=FakeCustomNode",
        "--json", str(out),
        "--worst", "0",
    ])
    assert rc == 0
    payload = json.loads(out.read_text(encoding="utf-8"))
    assert payload[str(native)]["scored"] == 2 and payload[str(native)]["kept"] == 2
    assert payload[str(ext_skip)]["unsupported_reason"] == "closed engine; use Compare tab"
    assert payload[str(ext_skip)]["scored"] == 0
    assert payload[str(ext_ok)]["scored"] == 2 and payload[str(ext_ok)]["kept"] == 1
    assert payload[str(ext_ok)]["loader"] == "node:FakeCustomNode"
    assert payload[str(ext_ok)]["mean_sqnr_db"] is not None


def test_compare_weights_gguf_without_loader_skips_cleanly(tmp_path):
    w = _bf16(torch.randn(8, 16) * 0.1)
    orig = _save(tmp_path / "orig.safetensors", {"blocks.0.a.weight": w})
    gguf = tmp_path / "cand-Q5_K_M.gguf"
    gguf.write_bytes(b"GGUF\x03\x00\x00\x00" + b"\x00" * 32)
    out = tmp_path / "gguf_noloader.json"
    assert cw.main(["--orig", str(orig), "--ckpts", str(gguf), "--json", str(out), "--worst", "0"]) == 0
    res = json.loads(out.read_text(encoding="utf-8"))[str(gguf)]
    assert res["scored"] == 0
    assert "GGUF" in res["unsupported_reason"] and "--loader" in res["unsupported_reason"]

