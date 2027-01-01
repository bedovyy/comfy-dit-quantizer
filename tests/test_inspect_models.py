"""Zero-torch checkpoint inspector: classification, diff, anomalies, CLI & JSON."""
from __future__ import annotations

import json
import struct
import subprocess
import sys
from pathlib import Path

import pytest

from tools import inspect_models as insp

REPO = Path(__file__).resolve().parents[1]


# ---------------------------------------------------------------------------
# synthetic safetensors helpers (no torch: arbitrary dtypes by hand)
# ---------------------------------------------------------------------------


def _bf16(vals):
    return struct.pack(f"<{len(vals)}H", *[struct.unpack("<I", struct.pack("<f", v))[0] >> 16 for v in vals])


def _f32(vals):
    return struct.pack(f"<{len(vals)}f", *vals)


def _f16(vals):
    return struct.pack(f"<{len(vals)}e", *vals)


def _i8(vals):
    return struct.pack(f"<{len(vals)}b", *vals)


def _u8(vals):
    return bytes(vals)


def _e4m3(*codes):
    return bytes(codes)


def _write(path, tensors, metadata=None):
    header = {}
    data = bytearray()
    for name, (dtype, shape, raw) in tensors.items():
        header[name] = {
            "dtype": dtype,
            "shape": list(shape),
            "data_offsets": [len(data), len(data) + len(raw)],
        }
        data.extend(raw)
    if metadata:
        header["__metadata__"] = metadata
    hb = json.dumps(header).encode("utf-8")
    Path(path).write_bytes(struct.pack("<Q", len(hb)) + hb + bytes(data))
    return Path(path)


def _cq(obj):
    raw = json.dumps(obj).encode("utf-8")
    return ("U8", [len(raw)], bytes(raw))


def _ref_model(tmp_path, name="ref.safetensors"):
    tensors = {
        "blocks.0.mlp.layer1.weight": ("BF16", [4, 8], _bf16([0.1] * 32)),
        "blocks.0.mlp.layer2.weight": ("BF16", [4, 32], _bf16([0.1] * 128)),
        "blocks.0.attn.q_proj.weight": ("BF16", [4, 8], _bf16([0.2] * 32)),
        "blocks.0.norm.weight": ("BF16", [8], _bf16([1.0] * 8)),
        "blocks.0.mlp.layer1.bias": ("BF16", [4], _bf16([0.0] * 4)),
    }
    return _write(tmp_path / name, tensors)


def _quant_model(tmp_path, name="q.safetensors"):
    tensors = {
        # float8_e4m3fn, per-tensor scale, static input scale
        "blocks.0.mlp.layer1.weight": ("F8_E4M3", [4, 8], _e4m3(*([0x38] * 32))),
        "blocks.0.mlp.layer1.weight_scale": ("F32", [1], _f32([0.5])),
        "blocks.0.mlp.layer1.input_scale": ("F32", [], _f32([0.25])),
        "blocks.0.mlp.layer1.comfy_quant": _cq({"format": "float8_e4m3fn"}),
        # nvfp4: packed U8 weight (4,16) -> logical (4,32); block scale (4,2) fp8
        "blocks.0.mlp.layer2.weight": ("U8", [4, 16], _u8([0] * 64)),
        "blocks.0.mlp.layer2.weight_scale": ("F8_E4M3", [4, 2], _e4m3(*([0x38] * 8))),
        "blocks.0.mlp.layer2.weight_scale_2": ("F32", [], _f32([0.5])),
        "blocks.0.mlp.layer2.comfy_quant": _cq({"format": "nvfp4"}),
        # keep layer (plain bf16)
        "blocks.0.attn.q_proj.weight": ("BF16", [4, 8], _bf16([0.2] * 32)),
        # int8 rowwise + dynamic activation (no input_scale)
        "blocks.0.attn.k_proj.weight": ("I8", [4, 8], _i8([3] * 32)),
        "blocks.0.attn.k_proj.weight_scale": ("F32", [4, 1], _f32([0.5] * 4)),
        "blocks.0.attn.k_proj.comfy_quant": _cq(
            {"format": "int8_tensorwise", "convrot": True, "convrot_groupsize": 256}
        ),
        # fp8 + awq-lite pre_quant_scale
        "blocks.0.attn.v_proj.weight": ("F8_E4M3", [4, 8], _e4m3(*([0x38] * 32))),
        "blocks.0.attn.v_proj.weight_scale": ("F32", [1], _f32([0.5])),
        "blocks.0.attn.v_proj.pre_quant_scale": ("F32", [1, 8], _f32([1.0] * 8)),
        "blocks.0.attn.v_proj.comfy_quant": _cq({"format": "float8_e4m3fn"}),
    }
    return _write(tmp_path / name, tensors)


def _metadata_model(tmp_path):
    qm = {"format_version": "1.0", "layers": {"blocks.0.mlp.layer1": {"format": "nvfp4"}}}
    tensors = {
        "blocks.0.mlp.layer1.weight": ("U8", [4, 16], _u8([0] * 64)),
        "blocks.0.mlp.layer1.weight_scale": ("F8_E4M3", [4, 2], _e4m3(*([0x38] * 8))),
        "blocks.0.mlp.layer1.weight_scale_2": ("F32", [], _f32([0.5])),
    }
    return _write(tmp_path / "meta.safetensors", tensors, metadata={"_quantization_metadata": json.dumps(qm)})


def _legacy_model(tmp_path):
    tensors = {
        "blocks.0.mlp.layer1.weight": ("F8_E4M3", [4, 8], _e4m3(*([0x38] * 32))),
        "blocks.0.mlp.layer1.scale_weight": ("F32", [1], _f32([0.5])),
        "blocks.0.mlp.layer2.weight": ("I8", [4, 8], _i8([1] * 32)),
        "blocks.0.mlp.layer2.scale_weight": ("F32", [4, 1], _f32([0.1, 0.2, 0.3, 0.4])),
    }
    return _write(tmp_path / "legacy.safetensors", tensors)


def _anomaly_model(tmp_path):
    tensors = {
        "blocks.0.mlp.layer1.weight": ("F8_E4M3", [4, 8], _e4m3(*([0x38] * 32))),
        "blocks.0.mlp.layer1.weight_scale": ("F32", [1], _f32([float("nan")])),
        "blocks.0.mlp.layer1.comfy_quant": _cq({"format": "float8_e4m3fn"}),
        "blocks.0.mlp.layer2.weight": ("F8_E4M3", [4, 8], _e4m3(*([0x38] * 32))),
        "blocks.0.mlp.layer2.weight_scale": ("F32", [1], _f32([0.0])),
        "blocks.0.mlp.layer2.comfy_quant": _cq({"format": "float8_e4m3fn"}),
        # quantized norm layer without comfy_quant (N >= MIN_OUT so the denylist fires)
        "blocks.0.norm.weight": ("F8_E4M3", [16, 8], _e4m3(*([0x38] * 128))),
        "blocks.0.norm.weight_scale": ("F32", [1], _f32([0.5])),
    }
    return _write(tmp_path / "anom.safetensors", tensors)


# ---------------------------------------------------------------------------
# zero-torch contract
# ---------------------------------------------------------------------------


def test_importing_the_inspector_does_not_pull_in_torch():
    code = (
        f"import sys; sys.path.insert(0, {str(REPO)!r}); import tools.inspect_models; "
        "assert 'torch' not in sys.modules, 'torch was imported'"
    )
    out = subprocess.run([sys.executable, "-c", code], cwd=REPO, capture_output=True, text=True)
    assert out.returncode == 0, out.stderr


def test_main_command_is_registered_zero_torch():
    from ditquant import __main__ as m

    mod_name, attr, pass_argv, needs_cuda, _ = m._COMMANDS["inspect-models"]
    assert (mod_name, attr, pass_argv, needs_cuda) == ("tools.inspect_models", "main", True, False)


# ---------------------------------------------------------------------------
# classification
# ---------------------------------------------------------------------------


def test_classifies_a_mixed_comfy_quant_model(tmp_path):
    q = _quant_model(tmp_path)
    summary, entries = insp.inspect_model(q)

    e1 = entries["blocks.0.mlp.layer1"]
    assert e1["format"] == "float8_e4m3fn"
    assert e1["format_source"] == "comfy_quant"
    assert e1["granularity"] == "per-tensor"
    assert e1["act_quant"] == "static"
    assert e1["anomalies"] == []
    assert e1["scales"]["weight_scale"]["stats"]["value"] == pytest.approx(0.5)
    assert e1["scales"]["input_scale"]["stats"]["value"] == pytest.approx(0.25)

    e2 = entries["blocks.0.mlp.layer2"]
    assert e2["format"] == "nvfp4"
    assert e2["granularity"] == "blockwise"
    assert e2["group_size"] == 16
    assert e2["shape"] == [4, 16]  # packed U8
    assert e2["logical_shape"] == [4, 32]
    assert e2["act_quant"] == "dynamic"
    assert e2["scales"]["weight_scale"]["stats"]["numel"] == 8
    assert e2["scales"]["weight_scale"]["stats"]["min"] == pytest.approx(1.0)
    assert e2["scales"]["weight_scale_2"]["stats"]["value"] == pytest.approx(0.5)

    keep = entries["blocks.0.attn.q_proj"]
    assert keep["format"] == "keep"
    assert keep["granularity"] is None
    assert keep["act_quant"] == "none"
    assert keep["flags"]["structural_reject"] == "small-N"  # 4 rows < MIN_OUT

    k = entries["blocks.0.attn.k_proj"]
    assert k["format"] == "int8_tensorwise"
    assert k["granularity"] == "per-channel"
    assert k["act_quant"] == "dynamic"
    assert k["comfy_quant"]["convrot"] is True

    v = entries["blocks.0.attn.v_proj"]
    assert v["format"] == "float8_e4m3fn"
    assert v["flags"].get("awq_lite") is True
    assert v["act_quant"] == "dynamic"

    assert summary["weight_count"] == 5
    assert summary["kept_count"] == 1
    assert summary["quantized_count"] == 4
    assert summary["anomaly_count"] == 0
    counts = summary["format_counts"]
    assert counts["keep"]["layers"] == 1
    assert counts["nvfp4"]["layers"] == 1
    assert counts["float8_e4m3fn"]["layers"] == 2
    assert sum(c["layers"] for c in counts.values()) == 5


def test_format_counts_use_logical_shapes_for_packed_formats(tmp_path):
    p = _write(tmp_path / "mixed.safetensors", {
        # packed nvfp4: U8 (4, 16) -> logical (4, 32) = 128 params
        "blocks.0.mlp.layer1.weight": ("U8", [4, 16], _u8([0] * 64)),
        "blocks.0.mlp.layer1.weight_scale": ("F8_E4M3", [4, 2], _e4m3(*([0x38] * 8))),
        "blocks.0.mlp.layer1.weight_scale_2": ("F32", [], _f32([0.5])),
        "blocks.0.mlp.layer1.comfy_quant": _cq({"format": "nvfp4"}),
        # keep layer with the same logical size (4 x 32)
        "blocks.0.mlp.layer2.weight": ("BF16", [4, 32], _bf16([0.1] * 128)),
    })
    summary, _ = insp.inspect_model(p)
    counts = summary["format_counts"]
    assert counts["nvfp4"]["params"] == 128
    assert counts["keep"]["params"] == 128
    assert counts["nvfp4"]["pct"] == pytest.approx(50.0)
    assert counts["keep"]["pct"] == pytest.approx(50.0)


def test_metadata_container_and_inferred_legacy_formats(tmp_path):
    meta = _metadata_model(tmp_path)
    _, entries = insp.inspect_model(meta)
    e = entries["blocks.0.mlp.layer1"]
    assert e["format"] == "nvfp4"
    assert e["format_source"] == "metadata"
    assert e["granularity"] == "blockwise"
    assert e["group_size"] == 16
    assert e["scales"]["weight_scale_2"]["stats"]["value"] == pytest.approx(0.5)

    legacy = _legacy_model(tmp_path)
    _, entries = insp.inspect_model(legacy)
    l1 = entries["blocks.0.mlp.layer1"]
    assert l1["format"] == "fp8_legacy"
    assert l1["format_source"] == "inferred"
    assert l1["granularity"] == "per-tensor"
    assert "missing_comfy_quant" in l1["anomalies"]
    l2 = entries["blocks.0.mlp.layer2"]
    assert l2["format"] == "int8_legacy"
    assert l2["granularity"] == "per-channel"
    assert l2["scales"]["scale_weight"]["stats"]["min"] == pytest.approx(0.1)
    assert l2["scales"]["scale_weight"]["stats"]["max"] == pytest.approx(0.4)
    assert "missing_comfy_quant" in l2["anomalies"]


def test_anomalies_are_reported_per_layer(tmp_path):
    anom = _anomaly_model(tmp_path)
    summary, entries = insp.inspect_model(anom)

    e1 = entries["blocks.0.mlp.layer1"]
    assert "nan_or_inf_scale" in e1["anomalies"]
    assert e1["scales"]["weight_scale"]["stats"]["nan_count"] == 1

    e2 = entries["blocks.0.mlp.layer2"]
    assert "zero_scale" in e2["anomalies"]
    assert e2["scales"]["weight_scale"]["stats"]["value"] == 0.0

    norm = entries["blocks.0.norm"]
    assert norm["flags"]["structural_reject"] == "denylist"
    assert "unexpected_quantized_non_linear" in norm["anomalies"]
    assert "missing_comfy_quant" in norm["anomalies"]

    assert summary["anomaly_count"] == 3


def test_all_tensors_includes_non_weight_entries(tmp_path):
    ref = _ref_model(tmp_path)
    _, plain = insp.inspect_model(ref)
    assert "blocks.0.mlp.layer1.bias" not in plain
    _, full = insp.inspect_model(ref, all_tensors=True)
    bias = full["blocks.0.mlp.layer1.bias"]
    assert bias["format"] == "tensor"
    assert bias["is_weight"] is False
    assert full["blocks.0.mlp.layer1"]["is_weight"] is True


# ---------------------------------------------------------------------------
# compare / diff
# ---------------------------------------------------------------------------


def test_compare_detects_diffs_and_union(tmp_path):
    ref = _ref_model(tmp_path)
    q = _quant_model(tmp_path)
    res = insp.compare_checkpoints(str(ref), [str(q)])
    assert res["ok"] is True
    models = res["models"]
    assert [m["is_ref"] for m in models] == [True, False]
    assert models[0]["name"] == "ref.safetensors"
    assert models[1]["name"] == "q.safetensors"

    by_name = {L["name"]: L for L in res["layers"]}
    # same format/dtype/shape on both sides -> not a diff
    assert by_name["blocks.0.attn.q_proj"]["diff"] is False
    # keep (bf16) vs float8_e4m3fn -> diff
    assert by_name["blocks.0.mlp.layer1"]["diff"] is True
    assert by_name["blocks.0.mlp.layer1"]["per_model"][1]["format"] == "float8_e4m3fn"
    assert by_name["blocks.0.mlp.layer1"]["per_model"][0]["format"] == "keep"
    # only in candidate -> diff (absent on the ref side)
    assert by_name["blocks.0.attn.k_proj"]["diff"] is True
    assert by_name["blocks.0.attn.k_proj"]["per_model"][0] == {"present": False}
    # only in ref -> diff
    assert by_name["blocks.0.norm"]["diff"] is True
    assert "blocks.0.mlp.layer1.bias" not in by_name  # non-weight tensors need --all-tensors
    res_all = insp.compare_checkpoints(str(ref), [str(q)], all_tensors=True)
    all_by_name = {L["name"]: L for L in res_all["layers"]}
    assert all_by_name["blocks.0.mlp.layer1.bias"]["diff"] is True
    assert all_by_name["blocks.0.mlp.layer1.bias"]["per_model"][0]["format"] == "tensor"
    assert res["summary"]["layers"] == len(res["layers"])
    assert res["summary"]["diff"] == sum(1 for L in res["layers"] if L["diff"])
    assert res["summary"]["anomalies"] == 0
    assert by_name["blocks.0.mlp.layer1"]["is_2d_linear"] is True
    assert by_name["blocks.0.norm"]["is_2d_linear"] is False


def test_shape_mismatch_against_reference_is_an_anomaly(tmp_path):
    ref = _ref_model(tmp_path)
    cand = _write(
        tmp_path / "cand.safetensors",
        {"blocks.0.mlp.layer1.weight": ("BF16", [4, 16], _bf16([0.1] * 64))},
    )
    res = insp.compare_checkpoints(str(ref), [str(cand)])
    row = next(L for L in res["layers"] if L["name"] == "blocks.0.mlp.layer1")
    assert row["has_anomaly"] is True
    assert "shape_mismatch" in row["per_model"][1]["anomalies"]
    assert "shape_mismatch" not in row["per_model"][0]["anomalies"]


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------


def test_cli_writes_json_and_applies_filters(tmp_path, capsys):
    ref = _ref_model(tmp_path)
    q = _quant_model(tmp_path)
    out = tmp_path / "out" / "report.json"
    rc = insp.main([str(ref), str(q), "--json", str(out), "--filter", "mlp"])
    text = capsys.readouterr().out
    assert rc == 0
    assert "Models" in text and "Layers:" in text
    assert "blocks.0.attn.k_proj" not in text  # filtered out of the table
    assert "blocks.0.mlp.layer1" in text

    payload = json.loads(out.read_text(encoding="utf-8"))
    assert payload["ok"] is True
    assert len(payload["models"]) == 2
    assert isinstance(payload["layers"], list) and payload["layers"]
    first = payload["layers"][0]
    for key in ("name", "shape", "is_2d_linear", "diff", "has_anomaly", "per_model"):
        assert key in first
    assert len(first["per_model"]) == 2


def test_cli_diff_only_and_anomalies_only(tmp_path, capsys):
    anom = _anomaly_model(tmp_path)
    rc = insp.main([str(anom), "--anomalies-only"])
    text = capsys.readouterr().out
    assert rc == 0
    assert "blocks.0.norm" in text
    assert "blocks.0.mlp.layer1" in text
    assert "Anomalies" in text and "nan_or_inf_scale" in text

    q = _quant_model(tmp_path)
    ref = _ref_model(tmp_path)
    insp.main([str(ref), str(q), "--diff-only"])
    text = capsys.readouterr().out
    assert "blocks.0.attn.q_proj" not in text  # identical keep layer hidden


def test_main_py_dispatches_inspect_models(tmp_path):
    q = _quant_model(tmp_path)
    out = subprocess.run(
        [sys.executable, str(REPO / "main.py"), "inspect-models", str(q)],
        cwd=REPO, capture_output=True, text=True,
    )
    assert out.returncode == 0, out.stderr
    assert "Models" in out.stdout and "nvfp4" in out.stdout


def test_mxfp8_e8m0_scale_stats_decoded(tmp_path):
    # E8M0 codes: 126 -> 0.5, 127 -> 1.0, 128 -> 2.0, 255 -> NaN
    p = _write(tmp_path / "mxfp8.safetensors", {
        "blocks.0.mlp.layer1.weight": ("F8_E4M3", [2, 64], _e4m3(*([0x38] * 128))),
        "blocks.0.mlp.layer1.weight_scale": ("F8_E8M0", [2, 2], _u8([126, 127, 128, 255])),
        "blocks.0.mlp.layer1.comfy_quant": _cq({"format": "mxfp8"}),
        "blocks.0.mlp.layer2.weight": ("F8_E4M3", [2, 64], _e4m3(*([0x38] * 128))),
        "blocks.0.mlp.layer2.weight_scale": ("F8_E8M0", [2, 2], _u8([126, 127, 127, 128])),
        "blocks.0.mlp.layer2.comfy_quant": _cq({"format": "mxfp8"}),
    })
    summary, entries = insp.inspect_model(p)

    e1 = entries["blocks.0.mlp.layer1"]
    assert e1["format"] == "mxfp8"
    assert e1["granularity"] == "blockwise"
    assert e1["group_size"] == 32
    st1 = e1["scales"]["weight_scale"]["stats"]
    assert st1 is not None
    assert st1["numel"] == 4
    assert st1["nan_count"] == 1
    assert st1["min"] == pytest.approx(0.5)
    assert st1["median"] == pytest.approx(1.0)
    assert st1["max"] == pytest.approx(2.0)
    assert "nan_or_inf_scale" in e1["anomalies"]

    e2 = entries["blocks.0.mlp.layer2"]
    st2 = e2["scales"]["weight_scale"]["stats"]
    assert st2 is not None
    assert st2["nan_count"] == 0
    assert st2["min"] == pytest.approx(0.5)
    assert st2["median"] == pytest.approx(1.0)
    assert st2["max"] == pytest.approx(2.0)
    assert e2["anomalies"] == []
    assert summary["anomaly_count"] == 1


def test_zero_in_weight_zeros_or_codebook_is_not_zero_scale_anomaly(tmp_path):
    p = _write(tmp_path / "asym.safetensors", {
        "blocks.0.mlp.layer1.weight": ("I8", [4, 8], _i8([1] * 32)),
        "blocks.0.mlp.layer1.weight_scale": ("F32", [4, 1], _f32([0.1, 0.2, 0.3, 0.4])),
        "blocks.0.mlp.layer1.weight_zeros": ("F32", [4, 1], _f32([0.0, 0.0, 0.0, 0.0])),
        "blocks.0.mlp.layer1.weight_correction": ("F32", [4, 1], _f32([0.0, 0.0, 0.0, 0.0])),
        "blocks.0.mlp.layer1.weight_codebook": ("F32", [4], _f32([-1.0, 0.0, 0.5, 1.0])),
        "blocks.0.mlp.layer1.comfy_quant": _cq({"format": "asym_w4a8_int8"}),
    })
    summary, entries = insp.inspect_model(p)
    e = entries["blocks.0.mlp.layer1"]
    assert e["flags"]["has_zeros"] is True
    assert e["flags"]["has_correction"] is True
    assert "zero_scale" not in e["anomalies"]
    assert summary["anomaly_count"] == 0


# ---------------------------------------------------------------------------
# GGUF v2/v3 zero-torch header inspection
# ---------------------------------------------------------------------------
def _gguf_str(s: str) -> bytes:
    b = s.encode("utf-8")
    return struct.pack("<Q", len(b)) + b


def _write_gguf(path: Path, tensors: list[tuple[str, list[int], int]], kv: list[tuple[str, int, bytes]] | None = None):
    """Write a minimal valid GGUF v3 header (zero external dependencies)."""
    kv = kv or []
    buf = bytearray()
    buf.extend(b"GGUF")
    buf.extend(struct.pack("<I", 3))  # version 3
    buf.extend(struct.pack("<QQ", len(tensors), len(kv)))
    for k, vtype, raw_val in kv:
        buf.extend(_gguf_str(k))
        buf.extend(struct.pack("<I", vtype))
        buf.extend(raw_val)
    offset = 0
    for name, ggml_dims, ggml_type_id in tensors:
        buf.extend(_gguf_str(name))
        buf.extend(struct.pack("<I", len(ggml_dims)))
        for d in ggml_dims:
            buf.extend(struct.pack("<Q", d))
        buf.extend(struct.pack("<IQ", ggml_type_id, offset))
        offset += 64
    path.write_bytes(bytes(buf))
    return path


def test_gguf_header_inspection_and_cross_format_compare(tmp_path):
    # GGUF stores dims reversed: [in_features, out_features] -> PyTorch [out, in]
    orig_shape_kv = struct.pack("<IQ", 5, 2) + struct.pack("<ii", 4, 32)  # ARRAY of 2 INT32
    # Also include a large dummy array to verify fast skipping
    skip_arr_kv = struct.pack("<IQ", 4, 8) + struct.pack("<8I", *range(8))
    gguf_path = _write_gguf(
        tmp_path / "model-Q4_K_M.gguf",
        tensors=[
            ("blocks.0.mlp.layer1.weight", [8, 4], 12),      # Q4_K, PyTorch [4, 8]
            ("blocks.0.mlp.layer2.weight", [128], 14),       # Q6_K, orig_shape overrides to [4, 32]
            ("blocks.0.attn.q_proj.weight", [8, 4], 30),     # BF16 (keep), PyTorch [4, 8]
            ("blocks.0.norm.weight", [8, 16], 8),            # Q8_0 on norm -> anomaly
            ("blocks.0.mlp.layer1.bias", [4], 0),            # F32 bias (non-weight)
        ],
        kv=[
            ("general.architecture", 8, _gguf_str("anima")),
            ("comfy.gguf.orig_shape.blocks.0.mlp.layer2.weight", 9, orig_shape_kv),
            ("dummy.tokens", 9, skip_arr_kv),
        ],
    )

    summary, entries = insp.inspect_model(gguf_path)
    assert summary["weight_count"] == 4
    assert summary["kept_count"] == 1
    assert summary["quantized_count"] == 3
    assert summary["gguf_meta"]["general.architecture"] == "anima"

    e1 = entries["blocks.0.mlp.layer1"]
    assert e1["format"] == "gguf_q4_k" and e1["format_source"] == "gguf"
    assert e1["dtype"] == "Q4_K" and e1["shape"] == [4, 8]
    assert e1["granularity"] == "blockwise" and e1["group_size"] == 256
    assert e1["act_quant"] == "none"

    e2 = entries["blocks.0.mlp.layer2"]
    assert e2["format"] == "gguf_q6_k" and e2["shape"] == [4, 32]

    q = entries["blocks.0.attn.q_proj"]
    assert q["format"] == "keep" and q["dtype"] == "BF16" and q["granularity"] is None

    norm = entries["blocks.0.norm"]
    assert "unexpected_quantized_non_linear" in norm["anomalies"]

    # Non-weight tensor appears only when all_tensors=True
    assert "blocks.0.mlp.layer1.bias" not in entries
    _, full = insp.inspect_model(gguf_path, all_tensors=True)
    assert full["blocks.0.mlp.layer1.bias"]["format"] == "tensor"

    # Cross-container comparison: BF16 safetensors ref vs GGUF candidate
    ref = _ref_model(tmp_path)
    cmp = insp.compare_checkpoints(str(ref), [str(gguf_path)])
    assert cmp["ok"] is True and len(cmp["models"]) == 2
    by_name = {L["name"]: L for L in cmp["layers"]}
    assert by_name["blocks.0.attn.q_proj"]["diff"] is False
    assert by_name["blocks.0.mlp.layer1"]["diff"] is True
    assert by_name["blocks.0.mlp.layer1"]["per_model"][1]["format"] == "gguf_q4_k"
    assert by_name["blocks.0.mlp.layer2"]["per_model"][1]["shape"] == [4, 32]
    assert "shape_mismatch" not in by_name["blocks.0.mlp.layer2"]["per_model"][1]["anomalies"]


def test_fast_u8_histogram_and_float_stats_match_exact_python(tmp_path):
    import math

    def _ref_stats(vals, numel):
        nan = sum(1 for v in vals if math.isnan(v))
        inf = sum(1 for v in vals if math.isinf(v))
        fin = sorted(v for v in vals if math.isfinite(v))
        zero = sum(1 for v in fin if v == 0.0)
        out = {"numel": numel, "nan_count": nan, "inf_count": inf, "zero_count": zero}
        if fin:
            m = len(fin)
            out["min"] = fin[0]
            out["max"] = fin[-1]
            out["median"] = fin[m // 2] if m % 2 else 0.5 * (fin[m // 2 - 1] + fin[m // 2])
        if numel == 1 and len(vals) == 1 and math.isfinite(vals[0]):
            out["value"] = vals[0]
        return out

    # Test every 8-bit dtype on odd, even, NaN/Inf, +/-0, and scalar inputs
    for dtype, raw in (
        ("F8_E4M3", bytes([0x00, 0x80, 0x38, 0x40, 0x7F, 0xFF, 0x30])),
        ("F8_E4M3", bytes([0x38, 0x40, 0x44, 0x48])),
        ("F8_E5M2", bytes([0x00, 0x3C, 0x7C, 0xFC, 0x7E, 0x40])),
        ("F8_E8M0", bytes([125, 126, 127, 128, 255])),
        ("I8", bytes([0, 1, 127, 128, 255])),
        ("U8", bytes([0, 5, 10, 200])),
        ("F8_E4M3", bytes([0x38])),
    ):
        got = insp._stats_from_u8(raw, dtype, len(raw), len(raw))
        exp = _ref_stats(insp._decode_values(raw, dtype), len(raw))
        for k in ("numel", "nan_count", "inf_count", "zero_count"):
            assert got[k] == exp[k], (dtype, k)
        for k in ("min", "max", "median", "value"):
            if k in exp:
                assert got[k] == pytest.approx(exp[k], rel=1e-6), (dtype, k)

    # Test vectorized float path (F32 / F16 / BF16) matches exact reference
    np = insp._get_np()
    if np is not None:
        for dtype, raw in (
            ("F32", _f32([-2.5, 0.0, 0.5, 1.5, float("nan"), float("inf")])),
            ("F16", _f16([-1.0, 0.0, 0.25, 2.0, 4.0])),
            ("BF16", _bf16([0.5, 1.0, 2.0, 4.0])),
        ):
            vals = insp._decode_values(raw, dtype)
            got = insp._stats_from_float_np(raw, dtype, len(vals), len(raw), np)
            exp = _ref_stats(vals, len(vals))
            assert got["nan_count"] == exp["nan_count"] and got["inf_count"] == exp["inf_count"]
            assert got["zero_count"] == exp["zero_count"]
            assert got["min"] == pytest.approx(exp["min"], rel=1e-5)
            assert got["max"] == pytest.approx(exp["max"], rel=1e-5)
            assert got["median"] == pytest.approx(exp["median"], rel=1e-5)


def test_inspect_model_cache_isolates_mutations_and_invalidates_on_change(tmp_path):
    p = _quant_model(tmp_path)
    s1, e1 = insp.inspect_model(p, model_id=0, is_ref=True)
    e1["blocks.0.mlp.layer1"]["anomalies"].append("injected_test_anomaly")

    # Second call hits cache but returns fresh summary metadata and clean anomalies list
    s2, e2 = insp.inspect_model(p, model_id=3, is_ref=False)
    assert s2["id"] == 3 and s2["is_ref"] is False
    assert s1["id"] == 0 and s1["is_ref"] is True
    assert "injected_test_anomaly" not in e2["blocks.0.mlp.layer1"]["anomalies"]

    # Overwriting the checkpoint with different size invalidates the cache
    _write(p, {"blocks.0.only.weight": ("BF16", [2, 2], _bf16([1.0] * 4))})
    s3, e3 = insp.inspect_model(p)
    assert s3["weight_count"] == 1 and list(e3.keys()) == ["blocks.0.only"]


def test_compare_aligns_mismatched_wrapper_prefixes_and_preserves_matching(tmp_path):
    # 1. Bare `blocks.*` vs `model.diffusion_model.blocks.*` (like krea2 variants)
    bare = _write(tmp_path / "krea2_bare.safetensors", {
        f"blocks.{i}.attn.wq.weight": ("BF16", [4, 8], _bf16([0.1] * 32)) for i in range(4)
    })
    wrapped = _write(tmp_path / "krea2_wrapped.safetensors", {
        **{f"model.diffusion_model.blocks.{i}.attn.wq.weight": ("F8_E4M3", [4, 8], _e4m3(*([0x38] * 32))) for i in range(4)},
        **{f"model.diffusion_model.blocks.{i}.attn.wq.weight_scale": ("F32", [1], _f32([0.5])) for i in range(4)},
        **{f"model.diffusion_model.blocks.{i}.attn.wq.comfy_quant": _cq({"format": "float8_e4m3fn"}) for i in range(4)},
    })
    res = insp.compare_checkpoints(str(bare), [str(wrapped)])
    assert len(res["layers"]) == 4
    assert res["models"][0].get("stripped_prefix") is None
    assert res["models"][1]["stripped_prefix"] == "model.diffusion_model."
    row0 = next(L for L in res["layers"] if L["name"] == "blocks.0.attn.wq")
    assert row0["per_model"][0]["format"] == "keep"
    assert row0["per_model"][1]["format"] == "float8_e4m3fn"
    assert row0["per_model"][1]["raw_name"] == "model.diffusion_model.blocks.0.attn.wq"

    # 2. `net.blocks.*` vs `model.diffusion_model.blocks.*` (like anima-base vs anima-turbo)
    net_m = _write(tmp_path / "anima_net.safetensors", {
        f"net.blocks.{i}.attn.wq.weight": ("BF16", [4, 8], _bf16([0.1] * 32)) for i in range(4)
    })
    res2 = insp.compare_checkpoints(str(net_m), [str(wrapped)])
    assert len(res2["layers"]) == 4
    assert res2["models"][0]["stripped_prefix"] == "net."
    assert res2["models"][1]["stripped_prefix"] == "model.diffusion_model."
    assert {L["name"] for L in res2["layers"]} == {f"blocks.{i}.attn.wq" for i in range(4)}

    # 3. Same prefix on both sides -> original names preserved untouched!
    wrapped2 = _write(tmp_path / "krea2_wrapped2.safetensors", {
        f"model.diffusion_model.blocks.{i}.attn.wq.weight": ("BF16", [4, 8], _bf16([0.2] * 32)) for i in range(4)
    })
    res3 = insp.compare_checkpoints(str(wrapped2), [str(wrapped)])
    assert res3["models"][0].get("stripped_prefix") is None
    assert res3["models"][1].get("stripped_prefix") is None
    assert all(L["name"].startswith("model.diffusion_model.") for L in res3["layers"])


def test_inspect_and_compare_extract_ditquant_input_scale_mult(tmp_path):
    """comfy_quant.ditquant.input_scale (and flat fallback) surfaces in flags and triggers compare diffs."""
    m1 = _write(tmp_path / "m1.safetensors", {
        "blocks.0.attn.q.weight": ("F8_E4M3", [4, 8], _e4m3(*([0x38] * 32))),
        "blocks.0.attn.q.weight_scale": ("F32", [1], _f32([0.5])),
        "blocks.0.attn.q.input_scale": ("F32", [1], _f32([0.1])),
        "blocks.0.attn.q.comfy_quant": _cq({"format": "float8_e4m3fn", "ditquant": {"input_scale": 1.0}}),
    })
    m2 = _write(tmp_path / "m2.safetensors", {
        "blocks.0.attn.q.weight": ("F8_E4M3", [4, 8], _e4m3(*([0x38] * 32))),
        "blocks.0.attn.q.weight_scale": ("F32", [1], _f32([0.5])),
        "blocks.0.attn.q.input_scale": ("F32", [1], _f32([0.12])),
        "blocks.0.attn.q.comfy_quant": _cq({"format": "float8_e4m3fn", "ditquant": {"input_scale": 1.2}}),
        "blocks.0.attn.k.weight": ("F8_E4M3", [4, 8], _e4m3(*([0x38] * 32))),
        "blocks.0.attn.k.weight_scale": ("F32", [1], _f32([0.5])),
        "blocks.0.attn.k.input_scale": ("F32", [1], _f32([0.15])),
        "blocks.0.attn.k.comfy_quant": _cq({"format": "float8_e4m3fn", "ditquant.input_scale": 1.5}),
    })
    _, e1 = insp.inspect_model(m1)
    _, e2 = insp.inspect_model(m2)
    assert e1["blocks.0.attn.q"]["flags"]["input_scale_mult"] == pytest.approx(1.0)
    assert e2["blocks.0.attn.q"]["flags"]["input_scale_mult"] == pytest.approx(1.2)
    assert e2["blocks.0.attn.k"]["flags"]["input_scale_mult"] == pytest.approx(1.5)

    cmp_res = insp.compare_checkpoints(str(m1), [str(m2)])
    q_row = next(L for L in cmp_res["layers"] if L["name"] == "blocks.0.attn.q")
    assert q_row["diff"] is True


def test_inspect_model_extracts_ditquant_config_metadata(tmp_path):
    """Embedded __metadata__.ditquant_config YAML is surfaced in the model summary."""
    yaml_text = "scale: mse\nalgorithm: ldlq\nrules:\n- match: ['']\n  policy: int8_tensorwise\n"
    m = _write(
        tmp_path / "with_cfg.safetensors",
        {"blocks.0.w.weight": ("BF16", [4, 8], b"\x00" * 64)},
        metadata={
            "ditquant": json.dumps({"version": "1.0.0", "settings": {"algorithm": "ldlq", "scale": "mse"}}),
            "ditquant_config": yaml_text,
        },
    )
    summary, _ = insp.inspect_model(m)
    assert summary["ditquant_config"] == yaml_text
    assert summary["ditquant_meta"]["settings"]["algorithm"] == "ldlq"


def test_inspect_fitq_logical_shape_granularity_flags_and_no_shape_mismatch(tmp_path):
    """FITQ packed I32 tiles expand to logical [N, K], per-channel scale, and zero shape_mismatch."""
    # Logical (32, 32) -> N/16=2 rows, K/16=2 tiles * W(t4)=32 -> packed I32 shape [2, 64]
    ref = _write(tmp_path / "ref.safetensors", {
        "blocks.0.attn.wq.weight": ("BF16", [32, 32], _bf16([0.1] * 1024)),
        "blocks.0.norm.weight": ("BF16", [32], _bf16([1.0] * 32)),
    })
    fitq = _write(tmp_path / "cand_fitq.safetensors", {
        "blocks.0.attn.wq.weight": ("I32", [2, 64], b"\x00" * (2 * 64 * 4)),
        "blocks.0.attn.wq.weight_scale": ("F16", [32], _f16([0.25] * 32)),
        "blocks.0.attn.wq.weight_sign_in": ("I32", [1], b"\x00" * 4),
        "blocks.0.attn.wq.comfy_quant": _cq({
            "format": "fitq", "code": "t4", "unit": 0.1202, "rot_in": 32, "rot_out": 1,
        }),
        "blocks.0.norm.weight": ("BF16", [32], _bf16([1.0] * 32)),
    })
    res = insp.compare_checkpoints(str(ref), [str(fitq)])
    m_fitq = res["models"][1]
    assert m_fitq["anomaly_count"] == 0
    assert m_fitq["patchable"] is False
    assert m_fitq["format_counts"]["fitq"]["params"] == 32 * 32

    wq_row = next(L for L in res["layers"] if L["name"] == "blocks.0.attn.wq")
    e = wq_row["per_model"][1]
    assert e["format"] == "fitq"
    assert e["shape"] == [2, 64]
    assert e["logical_shape"] == [32, 32]
    assert e["granularity"] == "per-channel"
    assert e["flags"]["fitq_code"] == "t4"
    assert e["flags"]["rot_in"] == 32
    assert "rot_out" not in e["flags"]
    assert "weight_sign_in" in e["scales"]
    assert e["anomalies"] == []
    assert "fitq(t4)" in insp._entry_label(e)


def test_inspect_unknown_packed_comfy_quant_avoids_shape_mismatch_false_positive(tmp_path):
    """Unknown external packed comfy_quant format without orig_shape does not spam shape_mismatch."""
    ref = _write(tmp_path / "ref.safetensors", {
        "blocks.0.mlp.w.weight": ("BF16", [16, 32], _bf16([0.1] * 512)),
    })
    ext = _write(tmp_path / "ext_packed.safetensors", {
        "blocks.0.mlp.w.weight": ("I32", [4, 12], b"\x00" * (4 * 12 * 4)),
        "blocks.0.mlp.w.weight_scale": ("F32", [16], _f32([0.5] * 16)),
        "blocks.0.mlp.w.comfy_quant": _cq({"format": "custom_vendor_q3"}),
    })
    res = insp.compare_checkpoints(str(ref), [str(ext)])
    row = res["layers"][0]
    e = row["per_model"][1]
    assert e["format"] == "custom_vendor_q3"
    assert e["flags"].get("packed_shape_unverified") is True
    assert "shape_mismatch" not in e["anomalies"]
    assert res["models"][1]["anomaly_count"] == 0


def test_inspect_vector_input_scale_and_opaque_container_generic_handling(tmp_path):
    """1D vector input_scale is classified per-channel (not scalar static) and opaque blobs get a note."""
    vec_ckpt = _write(tmp_path / "vec_scale.safetensors", {
        "blocks.0.mlp.w.weight": ("U8", [8, 16], _u8([0] * 128)),
        "blocks.0.mlp.w.weight_scale": ("F8_E4M3", [8, 2], _e4m3(*([0x38] * 16))),
        "blocks.0.mlp.w.weight_scale_2": ("F32", [1], _f32([0.5])),
        "blocks.0.mlp.w.input_scale": ("F32", [32], _f32([0.0] + [1.0, -1.0] * 15 + [1.0])),
    })
    _, entries = insp.inspect_model(vec_ckpt)
    e = entries["blocks.0.mlp.w"]
    assert e["act_quant"] == "per-channel"
    assert e["flags"].get("vector_input_scale") is True
    assert "zero_scale" not in e["anomalies"]

    opaque = _write(tmp_path / "opaque.safetensors", {
        "__custom_blob__": ("U8", [64], b"\x00" * 64),
    })
    summary, o_entries = insp.inspect_model(opaque)
    assert summary["weight_count"] == 0
    assert summary["opaque_container"] is True
    assert summary["patchable"] is False
    assert "No .weight tensors" in summary["container_note"]
    assert o_entries == {}


def test_inspect_user_loader_plugin_inspect_header_hook(tmp_path):
    """Optional `inspect_header` in `<user_dir>/loaders/*.py` customizes Phase 1 without core edits."""
    loaders_dir = tmp_path / "user" / "loaders"
    loaders_dir.mkdir(parents=True)
    plugin = loaders_dir / "custom_ext.py"
    plugin.write_text(
        "def inspect_header(path, header, meta, comfyui_path=None):\n"
        "    if meta.get('custom_ext_tag') != '1':\n"
        "        return None\n"
        "    return {\n"
        "        'format_label': 'custom_ext_nvfp4',\n"
        "        'source_label': 'plugin:custom_ext',\n"
        "        'suppress_anomalies': ['missing_comfy_quant'],\n"
        "        'patchable': False,\n"
        "        'weight_compare_supported': False,\n"
        "        'weight_compare_reason': 'opaque runtime engine',\n"
        "        'note': 'Custom external checkpoint detected',\n"
        "    }\n",
        encoding="utf-8",
    )
    ckpt = _write(
        tmp_path / "ext.safetensors",
        {
            "blocks.0.mlp.w.weight": ("U8", [8, 16], _u8([0] * 128)),
            "blocks.0.mlp.w.weight_scale": ("F8_E4M3", [8, 2], _e4m3(*([0x38] * 16))),
            "blocks.0.mlp.w.weight_scale_2": ("F32", [1], _f32([0.5])),
        },
        metadata={"custom_ext_tag": "1"},
    )
    summary, entries = insp.inspect_model(ckpt, user_dir=tmp_path / "user")
    assert summary["anomaly_count"] == 0
    assert summary["patchable"] is False
    assert summary["container_note"] == "Custom external checkpoint detected"
    assert summary["weight_compare_supported"] is False
    assert summary["weight_compare_reason"] == "opaque runtime engine"
    e = entries["blocks.0.mlp.w"]
    assert e["format"] == "custom_ext_nvfp4"
    assert e["format_source"] == "plugin:custom_ext"
    assert e["anomalies"] == []



