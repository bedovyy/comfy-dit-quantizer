"""Streaming I/O and memory tests: streaming safetensors writer, cold reader, NativeCapture, DynamicVRAM."""
from __future__ import annotations

import json
import types

import pytest
import torch
from safetensors import safe_open
from safetensors.torch import save_file

from ditquant.checkpoint import Writer, encode_conf
from ditquant.config import Config
from ditquant.pipeline import _install_quantized_weight, run as pipeline_run
from ditquant.ptq import hessian, hooks
from ditquant.source import Source
from ditquant.streaming import ColdSafetensorsReader, StreamingSafetensorsWriter


def test_streaming_writer_all_dtypes_and_edge_shapes(tmp_path):
    dst = tmp_path / "all_dtypes.safetensors"
    tensors = {
        "f64": torch.tensor([1.25, -3.5], dtype=torch.float64),
        "f32": torch.randn(4, 8, dtype=torch.float32),
        "f16": torch.randn(4, 8, dtype=torch.float16),
        "bf16": torch.randn(4, 8, dtype=torch.bfloat16),
        "i64": torch.tensor([1, -2, 3], dtype=torch.int64),
        "i32": torch.tensor([10, -20], dtype=torch.int32),
        "i16": torch.tensor([7, -8], dtype=torch.int16),
        "i8": torch.tensor([-128, 0, 127], dtype=torch.int8),
        "u8": torch.tensor([0, 42, 255], dtype=torch.uint8),
        "bool": torch.tensor([True, False, True], dtype=torch.bool),
        "scalar": torch.tensor(2.5, dtype=torch.float32),
        "empty": torch.empty((0, 4), dtype=torch.bfloat16),
    }
    if hasattr(torch, "float8_e4m3fn"):
        tensors["f8_e4m3"] = torch.tensor([0.5, -1.0, 2.0, 0.0]).to(torch.float8_e4m3fn)
    if hasattr(torch, "float8_e5m2"):
        tensors["f8_e5m2"] = torch.tensor([0.5, -1.0, 2.0, 0.0]).to(torch.float8_e5m2)

    for async_write in (False, True):
        out = tmp_path / f"out_{async_write}.safetensors"
        with StreamingSafetensorsWriter(out, expected_tensors=32, async_write=async_write) as w:
            for k, t in tensors.items():
                w.write_tensor(k, t)
            w.finalize(out, metadata={"mode": str(async_write)})

        # Readable by both safetensors.safe_open and ColdSafetensorsReader
        with safe_open(str(out), framework="pt", device="cpu") as f:
            assert f.metadata() == {"mode": str(async_write)}
            for k, orig in tensors.items():
                got = f.get_tensor(k)
                assert got.dtype == orig.dtype and got.shape == orig.shape
                if orig.numel() > 0:
                    assert torch.equal(
                        got.reshape(-1).view(torch.uint8), orig.reshape(-1).view(torch.uint8)
                    )

        with ColdSafetensorsReader(out) as r:
            assert r.meta == {"mode": str(async_write)}
            for k, orig in tensors.items():
                got = r.get_tensor(k)
                assert got.dtype == orig.dtype and got.shape == orig.shape
                if orig.numel() > 0:
                    assert torch.equal(
                        got.reshape(-1).view(torch.uint8), orig.reshape(-1).view(torch.uint8)
                    )


def test_streaming_writer_header_overflow_fallback(tmp_path):
    """When metadata + keys exceed pre-reserved header slot, rewrite fallback succeeds."""
    dst = tmp_path / "overflow.safetensors"
    t1 = torch.randn(32, 64, dtype=torch.bfloat16)
    t2 = torch.arange(16, dtype=torch.int32)
    big_meta = {"payload": "x" * 2048}

    with StreamingSafetensorsWriter(dst, reserve_bytes=16, async_write=False) as w:
        w.write_tensor("a.weight", t1)
        w.write_tensor("b.idx", t2)
        w.finalize(dst, metadata=big_meta)

    assert [p.name for p in tmp_path.iterdir()] == ["overflow.safetensors"]
    with safe_open(str(dst), framework="pt", device="cpu") as f:
        assert f.metadata() == big_meta
        assert torch.equal(f.get_tensor("a.weight"), t1)
        assert torch.equal(f.get_tensor("b.idx"), t2)


def test_streaming_writer_abort_leaves_no_stray_files(tmp_path):
    dst = tmp_path / "aborted.safetensors"
    with pytest.raises(RuntimeError):
        with StreamingSafetensorsWriter(dst, async_write=True) as w:
            w.write_tensor("a", torch.randn(8, 8))
            raise RuntimeError("boom")
    assert not dst.exists()
    assert list(tmp_path.iterdir()) == []


def test_checkpoint_writer_streaming_mode_and_verify(tmp_path):
    class _FakeType:
        def state_dict(self, qt, prefix):
            return {prefix: qt["q"], f"{prefix}_scale": qt["s"]}

        def comfy_conf(self, qt):
            return {"format": "fake"}

    for container in ("comfy_quant", "metadata"):
        out = tmp_path / f"{container}.safetensors"
        with Writer(container, stream_path=out, expected_tensors=16) as w:
            plain = torch.randn(4, 4, dtype=torch.bfloat16)
            w.add_plain("plain.weight", plain)
            w.add_quantized(
                "blocks.0.mlp",
                {"q": torch.ones(4, 8, dtype=torch.int8), "s": torch.full((4, 1), 0.25)},
                _FakeType(),
            )
            assert w.verify() == []
            assert w.tensor_count == (4 if container == "comfy_quant" else 3)
            w.save(out, metadata={"tag": container})

        with Source(out) as s:
            assert s.conf["blocks.0.mlp"] == {"format": "fake"}
            assert torch.equal(s.get("plain.weight"), plain)
            assert s.dtype("plain.weight") == torch.bfloat16
            assert s.shape("blocks.0.mlp.weight") == (4, 8)

    # Verify catches dangling comfy_quant marker in streaming mode too
    bad = tmp_path / "bad.safetensors"
    with Writer("comfy_quant", stream_path=bad) as w:
        w.add_plain("orphan.comfy_quant", encode_conf({"format": "fake"}))
        assert any("comfy_quant without weight" in p for p in w.verify())
    assert not bad.exists()


@pytest.mark.skipif(not torch.cuda.is_available(), reason="needs CUDA")
def test_cold_reader_get_tensor_on_device_matches_cpu(tmp_path):
    p = tmp_path / "gpu_read.safetensors"
    tensors = {
        "a": torch.randn(128, 256, dtype=torch.bfloat16),
        "b": torch.randn(64, 64, dtype=torch.float32),
        "c": torch.randint(-128, 127, (32, 64), dtype=torch.int8),
        "empty": torch.empty((0, 8), dtype=torch.float32),
    }
    save_file(tensors, str(p))
    with Source(p) as s:
        for k, want in tensors.items():
            got = s.get_on_device(k, torch.device("cuda"))
            assert got.device.type == "cuda"
            assert got.dtype == want.dtype and got.shape == want.shape
            assert torch.equal(got.cpu(), want)


def test_pipeline_run_inplace_overwrite_succeeds(tmp_path):
    """Streaming writer writes to temp file first, so dst == src works safely."""
    p = tmp_path / "model.safetensors"
    save_file(
        {
            "blocks.0.mlp.proj.weight": (torch.randn(128, 256) * 0.05).bfloat16(),
            "blocks.0.mlp.proj.bias": torch.zeros(128, dtype=torch.bfloat16),
        },
        str(p),
    )
    cfg = Config(container="comfy_quant", default="int8_tensorwise", algorithm="rtn", scale="amax")
    rc = pipeline_run(cfg, [str(p)], str(p), metrics_mode="off", verify=True, quiet=True)
    assert rc == 0
    with Source(p) as s:
        assert "blocks.0.mlp.proj" in s.conf
        assert s.get("blocks.0.mlp.proj.weight").dtype == torch.int8


def test_native_capture_native_dtype_and_shared_input_dedup():
    class _Block(torch.nn.Module):
        def __init__(self, d=32, dtype=torch.bfloat16):
            super().__init__()
            self.q = torch.nn.Linear(d, d, bias=False, dtype=dtype)
            self.k = torch.nn.Linear(d, d, bias=False, dtype=dtype)
            self.v = torch.nn.Linear(d, d, bias=False, dtype=dtype)
            self.out = torch.nn.Linear(d, d, bias=False, dtype=dtype)

        def forward(self, x, mutate_between=False):
            q = self.q(x)
            if mutate_between:
                x.add_(1.0)
            k = self.k(x)
            v = self.v(x)
            return self.out(q + k + v)

    class _Wrap:
        def __init__(self, m):
            self.model = m

    torch.manual_seed(0)
    mod = _Wrap(_Block(32, torch.bfloat16))
    shapes = {n: (32, 32) for n in ("q", "k", "v", "out")}
    x0 = torch.randn(16, 32, dtype=torch.bfloat16)

    # 1. Shared input Q/K/V -> BF16 native dtype + single shared host copy
    cap = hooks.NativeCapture(shapes)
    cap.attach(mod)
    with torch.inference_mode():
        mod.model(x0)
    out = cap.finish()
    assert out["q"][0].dtype == torch.bfloat16
    assert out["q"][0] is out["k"][0] and out["q"][0] is out["v"][0]
    assert out["out"][0] is not out["q"][0]
    # Only 2 unique BF16 tensors (x0 + q+k+v): 2 * 16 * 32 * 2 = 2048 bytes
    assert cap.bytes == 2 * 16 * 32 * 2

    # 2. In-place mutation inside inference_mode() must NOT falsely alias
    cap2 = hooks.NativeCapture(shapes)
    cap2.attach(mod)
    xm = torch.randn(16, 32, dtype=torch.bfloat16)
    before = xm.clone()
    with torch.inference_mode():
        mod.model(xm, mutate_between=True)
    out2 = cap2.finish()
    assert out2["q"][0] is not out2["k"][0]
    assert out2["k"][0] is out2["v"][0]
    assert torch.equal(out2["q"][0], before)
    assert torch.equal(out2["k"][0], before + 1.0)

    # 3. FP32 activations remain FP32 (zero precision downgrade)
    mod_f32 = _Wrap(_Block(32, torch.float32))
    cap3 = hooks.NativeCapture(shapes)
    cap3.attach(mod_f32)
    mod_f32.model(torch.randn(8, 32, dtype=torch.float32))
    out3 = cap3.finish()
    assert out3["q"][0].dtype == torch.float32
    assert out3["q"][0] is out3["k"][0]


def test_install_quantized_weight_handles_dynamic_vram_mock():
    """DynamicVRAM weight install replaces Parameter, invalidates VBAR & refreshes backup."""
    lin = torch.nn.Linear(16, 16, bias=False, dtype=torch.bfloat16)
    old_w = lin.weight
    old_w._model_dtype = torch.bfloat16
    lin._v = ("fake_vbar", 0, 512)
    lin._v_signature = object()

    peer = torch.nn.Linear(16, 16, bias=False, dtype=torch.bfloat16)
    peer._v_signature = object()
    grp = types.SimpleNamespace(_v_weight=object(), linears=[lin, peer])
    lin._combined_linear = grp

    bk_entry = types.SimpleNamespace(weight=old_w, inplace_update=False)
    bk_entry._replace = lambda **kw: types.SimpleNamespace(
        weight=kw.get("weight", bk_entry.weight), inplace_update=False
    )
    model = types.SimpleNamespace(
        is_dynamic=lambda: True,
        backup={"blocks.0.q.weight": bk_entry},
    )

    deq = torch.full((16, 16), 0.5, dtype=torch.float32)
    _install_quantized_weight(model, lin, deq)

    # New Parameter installed (old_w untouched!)
    assert lin.weight is not old_w
    assert getattr(lin.weight, "_model_dtype", None) == torch.bfloat16
    assert torch.allclose(lin.weight.float(), deq)
    assert lin._v_signature is None
    assert grp._v_weight is None
    assert peer._v_signature is None
    assert torch.allclose(model.backup["blocks.0.q.weight"].weight.float(), deq)


def test_memory_estimate_reflects_streaming_ram_for_large_model(tmp_path):
    """Streaming writer bounds RTN/global RAM to ~3 layers instead of full model_bytes."""
    from ditquant import memory
    from ditquant.config import parse
    from ditquant.policy import Plan
    import struct

    # Header-only 20-layer model (~20 * 2 MiB = 40 MiB total, max layer = 2 MiB)
    header = {}
    off = 0
    nbytes = 1024 * 1024 * 2
    for i in range(20):
        header[f"blocks.{i}.mlp.weight"] = {
            "dtype": "BF16",
            "shape": [1024, 1024],
            "data_offsets": [off, off + nbytes],
        }
        off += nbytes
    raw = json.dumps(header).encode("utf-8")
    p = tmp_path / "big.safetensors"
    p.write_bytes(struct.pack("<Q", len(raw)) + raw)

    cfg = parse({"rules": [{"match": ["mlp"], "policy": "int8_tensorwise"}]}, "t")
    est = memory.estimate_memory(cfg, [str(p)], Plan(cfg))
    assert est.model_bytes == 20 * nbytes
    # Streaming staging buffer is 3 * max_layer << full 20 * max_layer model!
    assert est.ram_est == 3 * nbytes
    assert est.ram_est < est.model_bytes


def test_passthrough_streaming_sha16_matches_hashlib(tmp_path):
    """Sequential ColdSafetensorsReader scan computes exact SHA-256 without a 2nd read."""
    import hashlib
    from ditquant import provenance

    p = tmp_path / "sha_test.safetensors"
    save_file(
        {
            "z_last.weight": torch.randn(16, 32, dtype=torch.bfloat16),
            "a_first.weight": torch.randn(32, 32, dtype=torch.float32),
            "m_mid.bias": torch.zeros(16, dtype=torch.bfloat16),
        },
        str(p),
    )
    want = hashlib.sha256(p.read_bytes()).hexdigest()[:16]

    provenance._REGISTERED_SHA.clear()
    provenance._sha16_cached.cache_clear()
    with Source(p, compute_sha=True) as s:
        for k in s.weights():
            _ = s.get(k)
    assert provenance.has_cached_sha16(p)
    assert provenance.file_sha16(p) == want
    # Served from registered pass-through digest -> zero disk misses on _sha16_cached!
    assert provenance._sha16_cached.cache_info().misses == 0


def test_dynamic_vram_env_escape_hatch_and_aimdo_reader_fallback(tmp_path, monkeypatch):
    """DITQUANT_DISABLE_DYNAMIC_VRAM=1 and broken aimdo reader degrade cleanly."""
    from ditquant import streaming
    from ditquant.ptq.comfy_env import ComfyEnv

    # 1. ComfyEnv honors DITQUANT_DISABLE_DYNAMIC_VRAM=1
    fake_comfy = tmp_path / "comfy_root"
    (fake_comfy / "comfy").mkdir(parents=True)
    (fake_comfy / "comfy" / "sd.py").write_text("", encoding="utf-8")
    monkeypatch.setenv("DITQUANT_DISABLE_DYNAMIC_VRAM", "1")
    env = ComfyEnv(fake_comfy, dynamic=True)
    assert env.dynamic is False

    # 2. If comfy_aimdo.host_buffer.read_file_to_device raises TypeError (signature
    #    change upstream), ColdSafetensorsReader latches fallback and still reads exact data.
    if torch.cuda.is_available():
        p = tmp_path / "fallback.safetensors"
        want = torch.randn(64, 64, dtype=torch.bfloat16)
        save_file({"w": want}, str(p))

        class _BrokenHB:
            def read_file_to_device(self, *args, **kwargs):
                raise TypeError("simulated upstream signature change")

        monkeypatch.setattr(streaming, "_AIMDO_READER_DISABLED", False)
        monkeypatch.setattr(streaming, "_aimdo_host_buffer", lambda: _BrokenHB())
        with ColdSafetensorsReader(p) as r:
            got = r.get_tensor_on_device("w", torch.device("cuda"))
        assert streaming._AIMDO_READER_DISABLED is True
        assert torch.equal(got.cpu(), want)


