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
