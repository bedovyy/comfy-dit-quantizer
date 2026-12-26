"""Unit tests for zero-requantization checkpoint inspection & patching (`tools/patch_checkpoint.py`)."""
from __future__ import annotations

import json
import struct
from pathlib import Path

import pytest

from tools import patch_checkpoint as pc
from tools.inspect_models import read_header


def _pack_bf16(vals: list[float]) -> bytes:
    out = []
    for v in vals:
        (u32,) = struct.unpack("<I", struct.pack("<f", float(v)))
        out.append((u32 >> 16) & 0xFFFF)
    return struct.pack(f"<{len(out)}H", *out)


def _write_st(path: Path, tensors: dict[str, tuple[str, list[int], bytes]], metadata: dict[str, str] | None = None) -> Path:
    hdr: dict = {}
    if metadata:
        hdr["__metadata__"] = dict(metadata)
    off = 0
    chunks: list[bytes] = []
    for key, (dtype, shape, raw) in tensors.items():
        hdr[key] = {"dtype": dtype, "shape": list(shape), "data_offsets": [off, off + len(raw)]}
        chunks.append(raw)
        off += len(raw)
    raw_hdr = json.dumps(hdr, separators=(",", ":")).encode("utf-8")
    path.write_bytes(struct.pack("<Q", len(raw_hdr)) + raw_hdr + b"".join(chunks))
    return path


def _cq(obj: dict) -> tuple[str, list[int], bytes]:
    raw = json.dumps(obj, separators=(",", ":")).encode("utf-8")
    return ("U8", [len(raw)], raw)


def _read_f32_scalar(path: Path, key: str) -> float:
    hdr, data_start = read_header(path)
    info = hdr[key]
    b0, b1 = info["data_offsets"]
    with path.open("rb") as fh:
        fh.seek(data_start + b0)
        raw = fh.read(b1 - b0)
    return float(struct.unpack("<f", raw)[0])


def _read_cq(path: Path, key: str) -> dict:
    hdr, data_start = read_header(path)
    info = hdr[key]
    b0, b1 = info["data_offsets"]
    with path.open("rb") as fh:
        fh.seek(data_start + b0)
        raw = fh.read(b1 - b0)
    return json.loads(raw.decode("utf-8"))


def _make_mixed_ckpt(path: Path, prefix: str = "net.") -> Path:
    """Build a tiny multi-format safetensors checkpoint covering NVFP4+AWQ, NVFP4, convrot_w4a4, MXFP8, plain F32."""
    p = prefix
    # Logical [16, 32]: NVFP4 stores U8 [16, 16]; convrot_w4a4 stores U8 [16, 16]; MXFP8 stores F8_E4M3 [16, 32]
    tensors = {
        # 1. NVFP4 WITH AWQ pre_quant_scale AND static input_scale
        f"{p}blocks.0.attn.q.weight": ("U8", [16, 16], bytes(range(256))),
        f"{p}blocks.0.attn.q.bias": ("F32", [16], struct.pack("<16f", *[0.5] * 16)),
        f"{p}blocks.0.attn.q.weight_scale": ("F8_E4M3", [16, 2], bytes([0x38] * 32)),
        f"{p}blocks.0.attn.q.weight_scale_2": ("F32", [1], struct.pack("<f", 0.25)),
        f"{p}blocks.0.attn.q.input_scale": ("F32", [1], struct.pack("<f", 0.02)),
        f"{p}blocks.0.attn.q.pre_quant_scale": ("BF16", [32], _pack_bf16([2.0] * 16 + [0.5] * 16)),
        f"{p}blocks.0.attn.q.comfy_quant": _cq({"format": "nvfp4"}),
        # 2. NVFP4 WITHOUT AWQ, dynamic activation (no input_scale)
        f"{p}blocks.0.attn.k.weight": ("U8", [16, 16], bytes([0x11] * 256)),
        f"{p}blocks.0.attn.k.weight_scale": ("F8_E4M3", [16, 2], bytes([0x38] * 32)),
        f"{p}blocks.0.attn.k.weight_scale_2": ("F32", [1], struct.pack("<f", 0.5)),
        f"{p}blocks.0.attn.k.comfy_quant": _cq({"format": "nvfp4"}),
        # 3. convrot_w4a4 (linear_dtype editable, input_scale unsupported)
        f"{p}blocks.0.mlp.fc1.weight": ("U8", [16, 16], bytes([0x22] * 256)),
        f"{p}blocks.0.mlp.fc1.weight_scale": ("F16", [16, 1], bytes(32)),
        f"{p}blocks.0.mlp.fc1.comfy_quant": _cq({"format": "convrot_w4a4", "convrot_groupsize": 256}),
        # 4. mxfp8 (input_scale ignored by ComfyUI; full_precision_matrix_mult editable)
        f"{p}blocks.0.mlp.fc2.weight": ("F8_E4M3", [16, 32], bytes([0x38] * 512)),
        f"{p}blocks.0.mlp.fc2.weight_scale": ("U8", [16, 1], bytes([127] * 16)),
        f"{p}blocks.0.mlp.fc2.comfy_quant": _cq({"format": "mxfp8"}),
        # 5. Unquantized FP32 norm + bare tensor to test downcast_fp32 and drop
        f"{p}blocks.0.norm.weight": ("F32", [16], struct.pack("<16f", *[1.0] * 16)),
        f"{p}last.unused_scale": ("F32", [4], struct.pack("<4f", 1.0, 2.0, 3.0, 4.0)),
    }
    meta = {"ditquant": json.dumps({"version": "1.0.0", "settings": {"algorithm": "ldlq"}})}
    return _write_st(path, tensors, metadata=meta)


def _make_hessian_bundle(path: Path) -> Path:
    meta = {
        "ditquant": json.dumps({
            "layout": "triangle",
            "dtype": "fp16",
            "layers": ["blocks.0.attn.q", "blocks.0.attn.k"],
            "input_amax": {
                "blocks.0.attn.q": 100.0,
                "blocks.0.attn.k": 53.76,
            },
        })
    }
    return _write_st(path, {"blocks.0.attn.q.H": ("F16", [1], bytes(2))}, metadata=meta)


def _make_awq_cache(path: Path) -> Path:
    # Shared-input alias: blocks.0.attn.k aliases blocks.0.attn.q!
    # act_amax_ch = [10.0]*16 + [40.0]*16:
    #   - without pqs: max = 40.0
    #   - with q's pqs ([2.0]*16 + [0.5]*16): max(20.0, 20.0) = 20.0!
    amax = [10.0] * 16 + [40.0] * 16
    meta = {
        "ditquant": json.dumps({
            "kind": "awq",
            "dtype": "awq",
            "layers": ["blocks.0.attn.q", "blocks.0.attn.k"],
            "aliases": {"blocks.0.attn.k": "blocks.0.attn.q"},
        })
    }
    return _write_st(
        path,
        {
            "blocks.0.attn.q.act_scale": ("F32", [32], struct.pack("<32f", *[1.0] * 32)),
            "blocks.0.attn.q.act_amax_ch": ("F32", [32], struct.pack("<32f", *amax)),
            "blocks.0.attn.q.x_sub": ("BF16", [2, 32], _pack_bf16([0.0] * 64)),
        },
        metadata=meta,
    )


def test_inspect_patchable_capabilities_and_awq_locks(tmp_path):
    ckpt = _make_mixed_ckpt(tmp_path / "src.safetensors")
    hess = _make_hessian_bundle(tmp_path / "h.safetensors")
    awq = _make_awq_cache(tmp_path / "h-awq.safetensors")

    # Inspect with plain Hessian bundle
    info_h = pc.inspect_patchable(ckpt, bundle_path=hess)
    assert info_h["ok"] is True
    assert info_h["summary"]["awq_layers"] == 1
    assert info_h["summary"]["with_input_scale"] == 1
    assert info_h["summary"]["input_scale_capable"] == 2
    assert info_h["summary"]["convrot_w4a4_layers"] == 1
    by_name = {L["name"]: L for L in info_h["layers"]}

    q = by_name["net.blocks.0.attn.q"]
    assert q["has_pre_quant_scale"] is True
    assert q["capabilities"]["input_scale_mult"]["ok"] is True
    assert q["capabilities"]["input_scale_drop"]["ok"] is True
    assert q["capabilities"]["input_scale_set"]["ok"] is True
    assert "warning" in q["capabilities"]["input_scale_set"]
    # Blocked on plain Hessian bundle because pre_quant_scale is present!
    assert q["capabilities"]["input_scale_inject"]["ok"] is False
    assert q["capabilities"]["input_scale_inject"]["source_needed"] == "awq_only"
    assert q["capabilities"]["comfy_quant_flags"]["full_precision_matrix_mult"]["ok"] is True
    assert q["capabilities"]["comfy_quant_flags"]["linear_dtype"]["ok"] is False
    assert any(lk["key"] == "pre_quant_scale" for lk in q["capabilities"]["locked"])

    # Non-AWQ NVFP4 layer works with plain Hessian bundle
    k = by_name["net.blocks.0.attn.k"]
    assert k["has_pre_quant_scale"] is False
    assert k["capabilities"]["input_scale_inject"]["ok"] is True

    # convrot_w4a4 supports linear_dtype + full_precision_matrix_mult, not input_scale
    fc1 = by_name["net.blocks.0.mlp.fc1"]
    assert fc1["capabilities"]["comfy_quant_flags"]["linear_dtype"]["ok"] is True
    assert fc1["capabilities"]["comfy_quant_flags"]["linear_dtype"]["current"] == "int4"
    assert fc1["capabilities"]["input_scale_set"]["ok"] is False

    # mxfp8 ignores input_scale in ComfyUI
    fc2 = by_name["net.blocks.0.mlp.fc2"]
    assert fc2["capabilities"]["input_scale_set"]["ok"] is False
    assert fc2["capabilities"]["comfy_quant_flags"]["full_precision_matrix_mult"]["ok"] is True

    # Inspect with AWQ cache -> BOTH AWQ and non-AWQ layers are ready for input_scale inject!
    info_a = pc.inspect_patchable(ckpt, bundle_path=awq)
    by_name_a = {L["name"]: L for L in info_a["layers"]}
    assert by_name_a["net.blocks.0.attn.q"]["capabilities"]["input_scale_inject"]["ok"] is True
    assert by_name_a["net.blocks.0.attn.k"]["capabilities"]["input_scale_inject"]["ok"] is True


def test_input_scale_mult_set_drop_roundtrip(tmp_path):
    ckpt = _make_mixed_ckpt(tmp_path / "src.safetensors")
    dst1 = tmp_path / "mult_set.safetensors"

    # Multiply q's input_scale by 1.5 (0.02 -> 0.03) and set k's input_scale to 0.04
    res1 = pc.apply_patch(
        ckpt,
        dst1,
        [
            {"op": "input_scale_mult", "match": ["attn.q"], "factor": 1.5},
            {"op": "input_scale_set", "match": ["attn.k"], "value": 0.04},
        ],
    )
    assert res1["summary"]["modified_layers"] == 2
    assert _read_f32_scalar(dst1, "net.blocks.0.attn.q.input_scale") == pytest.approx(0.03, rel=1e-5)
    assert _read_f32_scalar(dst1, "net.blocks.0.attn.k.input_scale") == pytest.approx(0.04, rel=1e-5)

    # Drop input_scale across all layers
    dst2 = tmp_path / "dropped.safetensors"
    res2 = pc.apply_patch(dst1, dst2, [{"op": "input_scale_drop"}])
    assert res2["summary"]["modified_layers"] == 2
    hdr2, _ = read_header(dst2)
    assert "net.blocks.0.attn.q.input_scale" not in hdr2
    assert "net.blocks.0.attn.k.input_scale" not in hdr2
    # Weights & pre_quant_scale untouched
    assert "net.blocks.0.attn.q.pre_quant_scale" in hdr2


def test_input_scale_inject_awq_guard_and_awq_cache_math(tmp_path):
    ckpt = _make_mixed_ckpt(tmp_path / "src.safetensors")
    hess = _make_hessian_bundle(tmp_path / "h.safetensors")
    awq = _make_awq_cache(tmp_path / "h-awq.safetensors")

    # 1. Plain Hessian bundle: blocks AWQ layer `q`, succeeds on non-AWQ layer `k`
    dst_h = tmp_path / "from_hess.safetensors"
    res_h = pc.apply_patch(
        ckpt,
        dst_h,
        [{"op": "input_scale_inject", "match": ["attn."], "mult": 1.0}],
        bundle_path=hess,
    )
    assert res_h["ops"][0]["applied"] == 1
    assert len(res_h["ops"][0]["blocked"]) == 1
    assert res_h["ops"][0]["blocked"][0]["layer"] == "net.blocks.0.attn.q"
    assert "pre_quant_scale" in res_h["ops"][0]["blocked"][0]["reason"]
    # k = 53.76 / 2688.0 = 0.02
    assert _read_f32_scalar(dst_h, "net.blocks.0.attn.k.input_scale") == pytest.approx(53.76 / 2688.0, rel=1e-5)
    # q kept its original 0.02 untouched
    assert _read_f32_scalar(dst_h, "net.blocks.0.attn.q.input_scale") == pytest.approx(0.02, rel=1e-5)

    # 2. AWQ cache: succeeds on BOTH (with prefix alignment + alias resolution + post-pqs multiplication!)
    dst_a = tmp_path / "from_awq.safetensors"
    res_a = pc.apply_patch(
        ckpt,
        dst_a,
        [{"op": "input_scale_inject", "match": ["attn."], "mult": 1.1}],
        bundle_path=awq,
    )
    assert res_a["ops"][0]["applied"] == 2
    assert res_a["ops"][0]["blocked"] == []
    # q (with pqs): max(|act_amax_ch * pqs|) = 20.0 -> 20.0 * 1.1 / 2688.0
    assert _read_f32_scalar(dst_a, "net.blocks.0.attn.q.input_scale") == pytest.approx(20.0 * 1.1 / 2688.0, rel=1e-5)
    # k (no pqs, aliased to q): max(|act_amax_ch|) = 40.0 -> 40.0 * 1.1 / 2688.0
    assert _read_f32_scalar(dst_a, "net.blocks.0.attn.k.input_scale") == pytest.approx(40.0 * 1.1 / 2688.0, rel=1e-5)


def test_comfy_quant_runtime_flags_locked_rejection_and_metadata_container(tmp_path):
    ckpt = _make_mixed_ckpt(tmp_path / "src.safetensors")
    dst = tmp_path / "flags.safetensors"

    res = pc.apply_patch(
        ckpt,
        dst,
        [
            {"op": "full_precision_mm", "match": ["attn.q", "mlp.fc2"], "value": True},
            {"op": "linear_dtype", "match": ["mlp."], "value": "int8"},
        ],
    )
    assert res["ops"][0]["applied"] == 2
    # mlp.fc1 (convrot_w4a4) applied; mlp.fc2 (mxfp8) blocked
    assert res["ops"][1]["applied"] == 1
    assert len(res["ops"][1]["blocked"]) == 1
    assert res["ops"][1]["blocked"][0]["layer"] == "net.blocks.0.mlp.fc2"

    assert _read_cq(dst, "net.blocks.0.attn.q.comfy_quant")["full_precision_matrix_mult"] is True
    assert _read_cq(dst, "net.blocks.0.mlp.fc2.comfy_quant")["full_precision_matrix_mult"] is True
    assert _read_cq(dst, "net.blocks.0.mlp.fc1.comfy_quant")["linear_dtype"] == "int8"

    # Reverting back to defaults removes the optional keys cleanly
    dst2 = tmp_path / "flags_reset.safetensors"
    pc.apply_patch(
        dst,
        dst2,
        [
            {"op": "full_precision_mm", "match": ["attn.q"], "value": False},
            {"op": "linear_dtype", "match": ["mlp.fc1"], "value": "int4"},
        ],
    )
    assert "full_precision_matrix_mult" not in _read_cq(dst2, "net.blocks.0.attn.q.comfy_quant")
    assert "linear_dtype" not in _read_cq(dst2, "net.blocks.0.mlp.fc1.comfy_quant")

    # Locked comfy_quant keys must be rejected
    with pytest.raises(ValueError, match="locked"):
        pc.plan_patch(ckpt, [{"op": "set_comfy_quant", "key": "format", "value": "mxfp8"}])
    with pytest.raises(ValueError, match="locked"):
        pc.plan_patch(ckpt, [{"op": "set_comfy_quant", "key": "convrot_groupsize", "value": 128}])

    # Legacy `_quantization_metadata` container roundtrip
    meta_ckpt = _write_st(
        tmp_path / "meta_src.safetensors",
        {
            "blocks.0.q.weight": ("F8_E4M3", [16, 32], bytes(512)),
            "blocks.0.q.weight_scale": ("F32", [1], struct.pack("<f", 0.1)),
        },
        metadata={
            "_quantization_metadata": json.dumps({
                "format_version": "1.0",
                "layers": {"blocks.0.q": {"format": "float8_e4m3fn"}},
            })
        },
    )
    meta_dst = tmp_path / "meta_dst.safetensors"
    pc.apply_patch(meta_ckpt, meta_dst, [{"op": "full_precision_mm", "value": True}])
    mhdr, _ = read_header(meta_dst)
    qm = json.loads(mhdr["__metadata__"]["_quantization_metadata"])
    assert qm["layers"]["blocks.0.q"]["full_precision_matrix_mult"] is True
    assert "blocks.0.q.comfy_quant" not in mhdr


def test_replace_from_donor_prefix_alignment_shape_check_and_sidecar_cleanup(tmp_path):
    ckpt = _make_mixed_ckpt(tmp_path / "src.safetensors", prefix="net.")
    # Donor uses `model.diffusion_model.` prefix; attn.q is BF16 [16, 32] (matches packed NVFP4 [16, 16]!),
    # attn.k has mismatched shape [8, 32] (must be blocked!).
    donor_q_bytes = _pack_bf16([1.25] * (16 * 32))
    donor = _write_st(
        tmp_path / "donor.safetensors",
        {
            "model.diffusion_model.blocks.0.attn.q.weight": ("BF16", [16, 32], donor_q_bytes),
            "model.diffusion_model.blocks.0.attn.k.weight": ("BF16", [8, 32], bytes(8 * 32 * 2)),
        },
    )

    dst = tmp_path / "mixed.safetensors"
    res = pc.apply_patch(
        ckpt,
        dst,
        [{"op": "replace", "match": ["attn."]}],
        donor_path=donor,
    )
    assert res["ops"][0]["applied"] == 1
    assert len(res["ops"][0]["blocked"]) == 1
    assert "mismatch" in res["ops"][0]["blocked"][0]["reason"].lower()

    hdr, data_start = read_header(dst)
    # Stale NVFP4 + AWQ sidecars for attn.q must ALL be removed!
    for stale in ("weight_scale", "weight_scale_2", "input_scale", "pre_quant_scale", "comfy_quant"):
        assert f"net.blocks.0.attn.q.{stale}" not in hdr
    # Bias preserved when donor lacked bias; weight replaced with exact BF16 bytes!
    assert "net.blocks.0.attn.q.bias" in hdr
    assert hdr["net.blocks.0.attn.q.weight"]["dtype"] == "BF16"
    assert hdr["net.blocks.0.attn.q.weight"]["shape"] == [16, 32]
    b0, b1 = hdr["net.blocks.0.attn.q.weight"]["data_offsets"]
    with dst.open("rb") as fh:
        fh.seek(data_start + b0)
        assert fh.read(b1 - b0) == donor_q_bytes


def test_drop_downcast_fp32_rename_prefix_and_provenance(tmp_path):
    ckpt = _make_mixed_ckpt(tmp_path / "src.safetensors", prefix="net.")
    dst = tmp_path / "clean.safetensors"

    res = pc.apply_patch(
        ckpt,
        dst,
        [
            {"op": "drop", "match": ["/mlp\\.fc1/", "last.unused_scale"]},
            {"op": "downcast_fp32", "dtype": "bf16"},
            {"op": "rename_prefix", "old": "net.", "new": "model.diffusion_model."},
        ],
    )
    assert res["summary"]["dropped_layers"] == 1
    assert res["summary"]["dropped_bare_tensors"] == 1
    hdr, _ = read_header(dst)

    # Dropped layer & bare tensor gone
    assert "model.diffusion_model.blocks.0.mlp.fc1.weight" not in hdr
    assert "model.diffusion_model.blocks.0.mlp.fc1.comfy_quant" not in hdr
    assert "model.diffusion_model.last.unused_scale" not in hdr

    # Plain FP32 tensors (norm.weight, attn.q.bias) downcast to BF16
    assert hdr["model.diffusion_model.blocks.0.norm.weight"]["dtype"] == "BF16"
    assert hdr["model.diffusion_model.blocks.0.attn.q.bias"]["dtype"] == "BF16"

    # Quantization scale F32 tensors strictly preserved as F32!
    assert hdr["model.diffusion_model.blocks.0.attn.q.weight_scale_2"]["dtype"] == "F32"
    assert hdr["model.diffusion_model.blocks.0.attn.q.input_scale"]["dtype"] == "F32"
    assert hdr["model.diffusion_model.blocks.0.attn.k.weight_scale_2"]["dtype"] == "F32"

    # Provenance preserves original ditquant info and appends patches[] history
    dq = json.loads(hdr["__metadata__"]["ditquant"])
    assert dq["settings"]["algorithm"] == "ldlq"
    assert len(dq["patches"]) == 1
    assert dq["patches"][0]["summary"]["dropped_layers"] == 1


def test_cli_inspect_dry_run_inplace_guard_and_progress(tmp_path, capsys):
    ckpt = _make_mixed_ckpt(tmp_path / "src.safetensors")

    # 1. --inspect --json
    assert pc.main([str(ckpt), "--inspect", "--json"]) == 0
    out_insp = json.loads(capsys.readouterr().out)
    assert out_insp["ok"] is True and out_insp["summary"]["awq_layers"] == 1

    # 2. --dry-run --json
    assert pc.main([str(ckpt), "--drop-input-scale", "--dry-run", "--json"]) == 0
    out_dry = json.loads(capsys.readouterr().out)
    assert out_dry["summary"]["modified_layers"] == 1

    # 3. Refuse in-place overwrite without --force
    assert pc.main([str(ckpt), str(ckpt), "--drop-input-scale"]) == 2
    assert "refusing to overwrite" in capsys.readouterr().err

    # 4. Succeed with --json-progress to a new destination
    dst = tmp_path / "patched.safetensors"
    assert pc.main([str(ckpt), str(dst), "--full-precision-mm", "true", "--match", "attn.q", "--json-progress"]) == 0
    stdout = capsys.readouterr().out
    assert "PROGRESS " in stdout
    assert _read_cq(dst, "net.blocks.0.attn.q.comfy_quant")["full_precision_matrix_mult"] is True

    # 5. In-place overwrite allowed with --force
    assert pc.main([str(dst), str(dst), "--drop-input-scale", "--force"]) == 0
    hdr, _ = read_header(dst)
    assert "net.blocks.0.attn.q.input_scale" not in hdr


def test_ditquant_input_scale_multiplier_metadata_lifecycle(tmp_path):
    """comfy_quant.ditquant.input_scale is written on inject, scaled on mult, cleared on set/drop."""
    ckpt = _make_mixed_ckpt(tmp_path / "src.safetensors")
    awq = _make_awq_cache(tmp_path / "h-awq.safetensors")

    # 1. Inject from AWQ cache with mult=1.0 -> records comfy_quant["ditquant"]["input_scale"] = 1.0
    dst1 = tmp_path / "injected.safetensors"
    res1 = pc.apply_patch(
        ckpt,
        dst1,
        [{"op": "input_scale_inject", "match": ["attn."], "mult": 1.0}],
        bundle_path=awq,
    )
    assert res1["ops"][0]["applied"] == 2
    assert _read_cq(dst1, "net.blocks.0.attn.q.comfy_quant")["ditquant"] == {"input_scale": 1.0}
    assert _read_cq(dst1, "net.blocks.0.attn.k.comfy_quant")["ditquant"] == {"input_scale": 1.0}

    # Inspect exposes input_scale_mult on both layers
    insp = pc.inspect_patchable(dst1)
    by_name = {L["name"]: L for L in insp["layers"]}
    assert by_name["net.blocks.0.attn.q"]["input_scale_mult"] == pytest.approx(1.0)
    assert by_name["net.blocks.0.attn.k"]["input_scale_mult"] == pytest.approx(1.0)

    # 2. Multiply by 1.25 -> multiplier updates 1.0 -> 1.25 in plan diff and written comfy_quant
    plan2 = pc.plan_patch(dst1, [{"op": "input_scale_mult", "match": ["attn.q"], "factor": 1.25}])
    q_diff = next(d for d in plan2["layer_diffs"] if d["layer"] == "net.blocks.0.attn.q")
    assert q_diff["before"]["input_scale_mult"] == pytest.approx(1.0)
    assert q_diff["after"]["input_scale_mult"] == pytest.approx(1.25)

    dst2 = tmp_path / "mult.safetensors"
    pc.apply_patch(dst1, dst2, [{"op": "input_scale_mult", "match": ["attn.q"], "factor": 1.25}])
    assert _read_cq(dst2, "net.blocks.0.attn.q.comfy_quant")["ditquant"] == {"input_scale": 1.25}

    # 3. Direct set on attn.k and drop on attn.q both clear ditquant.input_scale cleanly (no empty dict)
    dst3 = tmp_path / "cleared.safetensors"
    pc.apply_patch(
        dst2,
        dst3,
        [
            {"op": "input_scale_set", "match": ["attn.k"], "value": 0.05},
            {"op": "input_scale_drop", "match": ["attn.q"]},
        ],
    )
    assert "ditquant" not in _read_cq(dst3, "net.blocks.0.attn.k.comfy_quant")
    assert "ditquant" not in _read_cq(dst3, "net.blocks.0.attn.q.comfy_quant")

