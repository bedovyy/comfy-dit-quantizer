"""Unit tests for multi-GPU discovery, sharding, AWQ merge, and orchestrators."""
from __future__ import annotations

import json
import subprocess
from pathlib import Path

import pytest
import torch

from ditquant import cli, gpu_env
from ditquant.ptq import _cal_worker as cal_worker
from ditquant.ptq import awq, hessian
from tools import _compare_multigpu as cmp_mgpu
from tools import compare_latents as cl


def test_resolve_gpu_list_parses_ids_all_and_rejects_bad(monkeypatch):
    assert gpu_env.resolve_gpu_list(None) == []
    assert gpu_env.resolve_gpu_list("") == []
    assert gpu_env.resolve_gpu_list("0, 2, 1, 2") == ["0", "2", "1"]
    assert gpu_env.resolve_gpu_list("1") == ["1"]

    for var in ("HIP_VISIBLE_DEVICES", "ROCR_VISIBLE_DEVICES", "CUDA_VISIBLE_DEVICES"):
        monkeypatch.delenv(var, raising=False)
    monkeypatch.setenv("HIP_VISIBLE_DEVICES", "0,2,3")
    assert gpu_env.resolve_gpu_list("all") == ["0", "2", "3"]

    monkeypatch.delenv("HIP_VISIBLE_DEVICES", raising=False)
    monkeypatch.setattr(gpu_env, "detect_gpu_count", lambda: 4)
    assert gpu_env.resolve_gpu_list("all") == ["0", "1", "2", "3"]

    monkeypatch.setattr(gpu_env, "detect_gpu_count", lambda: 0)
    with pytest.raises(ValueError, match="no CUDA/ROCm GPUs"):
        gpu_env.resolve_gpu_list("all")

    for bad in ("-1", "0,,1", "0, "):
        with pytest.raises(ValueError, match="invalid --gpus"):
            gpu_env.resolve_gpu_list(bad)


def test_worker_gpu_env_clears_parent_visibility_and_sets_utf8():
    base = {
        "PATH": "/usr/bin",
        "HIP_VISIBLE_DEVICES": "0,1,2,3",
        "ROCR_VISIBLE_DEVICES": "0,1",
        "CUDA_VISIBLE_DEVICES": "0,1",
    }
    env = gpu_env.worker_gpu_env("2", base)
    assert env["CUDA_VISIBLE_DEVICES"] == "2"
    assert env["HIP_VISIBLE_DEVICES"] == "2"
    assert "ROCR_VISIBLE_DEVICES" not in env
    assert env["PYTHONUNBUFFERED"] == "1"
    assert env["PYTHONUTF8"] == "1"


def test_partition_contiguous_balances_chunks_and_preserves_order():
    assert gpu_env.partition_contiguous(list(range(10)), 4) == [
        [0, 1, 2],
        [3, 4, 5],
        [6, 7],
        [8, 9],
    ]
    assert gpu_env.partition_contiguous([7, 8], 4) == [[7], [8]]
    assert gpu_env.partition_contiguous([], 4) == []


def test_plan_compare_shards_model_vs_sample_strategies():
    models = [(f"m{i}", f"/tmp/m{i}.safetensors") for i in range(5)]
    samples = [{"name": f"s{i}"} for i in range(16)]

    # 5 models across 4 GPUs -> model-sharded (LPT bin packing: 2, 1, 1, 1)
    missing_all = {i: list(range(16)) for i in range(5)}
    strat, shards = cmp_mgpu.plan_compare_shards(models, samples, missing_all, ["0", "1", "2", "3"])
    assert strat == "model"
    assert len(shards) == 4
    assigned_models = sorted(mi for sh in shards for mi, _ in sh["tasks"])
    assert assigned_models == [0, 1, 2, 3, 4]
    assert sorted(len(sh["tasks"]) for sh in shards) == [1, 1, 1, 2]

    # Only 1 uncached candidate model over 16 samples on 4 GPUs -> sample-sharded (4 each)
    missing_one = {2: list(range(16))}
    strat2, shards2 = cmp_mgpu.plan_compare_shards(models, samples, missing_one, ["0", "1", "2", "3"])
    assert strat2 == "sample"
    assert len(shards2) == 4
    assert [sidxs for sh in shards2 for _, sidxs in sh["tasks"]] == [
        [0, 1, 2, 3],
        [4, 5, 6, 7],
        [8, 9, 10, 11],
        [12, 13, 14, 15],
    ]

    # 2 uncached models over 10 samples on 4 GPUs -> sample-sharded across all 4 GPUs
    missing_two = {0: list(range(10)), 1: list(range(10))}
    strat3, shards3 = cmp_mgpu.plan_compare_shards(models[:2], samples[:10], missing_two, ["0", "1", "2", "3"])
    assert strat3 == "sample"
    assert len(shards3) == 4
    cov_m0 = sorted(si for sh in shards3 for mi, sidxs in sh["tasks"] if mi == 0 for si in sidxs)
    cov_m1 = sorted(si for sh in shards3 for mi, sidxs in sh["tasks"] if mi == 1 for si in sidxs)
    assert cov_m0 == list(range(10))
    assert cov_m1 == list(range(10))


def test_plan_calibration_shards_preserves_global_indices():
    shards = cal_worker.plan_calibration_shards(list(range(16, 32)), ["0", "1", "2", "3"])
    assert shards == [
        ("0", [16, 17, 18, 19]),
        ("1", [20, 21, 22, 23]),
        ("2", [24, 25, 26, 27]),
        ("3", [28, 29, 30, 31]),
    ]


def test_merge_awq_stats_weighted_mean_max_and_reservoir_cap():
    k = 16
    s1 = awq.AWQStats(
        act_scale=torch.full((k,), 1.0),
        act_amax_ch=torch.full((k,), 3.0),
        x_sub=torch.ones(10, k, dtype=torch.bfloat16),
    )
    s2 = awq.AWQStats(
        act_scale=torch.full((k,), 4.0),
        act_amax_ch=torch.full((k,), 5.0),
        x_sub=torch.full((10, k), 2.0, dtype=torch.bfloat16),
    )
    merged = awq.merge_awq_stats([({"l0": s1}, 1), ({"l0": s2}, 3)], max_rows=12)
    st = merged["l0"]
    # Weighted mean: (1*1 + 3*4) / 4 = 3.25
    assert torch.allclose(st.act_scale, torch.full((k,), 3.25))
    assert torch.allclose(st.act_amax_ch, torch.full((k,), 5.0))
    assert st.x_sub.shape == (12, k)
    assert st.x_sub.dtype == torch.bfloat16


def test_collect_multigpu_folds_fp32_shards_and_awq_identically(tmp_path, monkeypatch):
    """End-to-end orchestrator check with mocked workers writing real FP32 shards."""
    from ditquant import config as cfgmod
    from ditquant import paths as pathsmod

    monkeypatch.setattr(pathsmod, "comfyui_root", lambda *_a, **_kw: tmp_path)

    cfg = cfgmod.parse({
        "algorithm": "ldlq",
        "rules": [{"match": [""], "policy": "int8_tensorwise"}],
        "calibration": {"mode": "global"},
    })
    shapes = {"blocks.0.proj": (16, 8)}
    identity = {
        "key": "k0",
        "settings_key": "sk0",
        "source": {"sha256_16": "0" * 16},
        "arch": "a" * 16,
        "clip": None,
        "prompts": "p" * 16,
        "shapes": shapes,
    }

    h0 = torch.eye(8, dtype=torch.float32) * 2.0
    h1 = torch.eye(8, dtype=torch.float32) * 5.0
    shard_tensors = [h0, h1]
    shard_amax = [1.5, 4.2]

    class _FakeProc:
        def __init__(self, spec_path: Path):
            spec = json.loads(spec_path.read_text(encoding="utf-8"))
            w_idx = int(spec["worker_idx"])
            H = {"blocks.0.proj": shard_tensors[w_idx]}
            meta = {
                "layers": ["blocks.0.proj"],
                "nonlinear": [],
                "unseen": [],
                "input_amax": {"blocks.0.proj": shard_amax[w_idx]},
                "n_prompts": len(spec["prompts"]),
                "dtype": "fp32",
            }
            hessian.save_bundle(spec["out_bundle"], H, meta, dtype="fp32")
            if spec.get("out_awq"):
                awq.save_awq_cache(
                    spec["out_awq"],
                    {
                        "blocks.0.proj": awq.AWQStats(
                            act_scale=torch.full((8,), float(w_idx + 1)),
                            act_amax_ch=torch.full((8,), shard_amax[w_idx]),
                            x_sub=torch.ones(4, 8, dtype=torch.bfloat16),
                        )
                    },
                    {"kind": "awq"},
                )
            Path(spec["out_meta"]).write_text(json.dumps(meta), encoding="utf-8")
            self.pid = 10000 + w_idx
            self.stdout = iter([
                f'PROGRESS {{"phase":"prompts","i":{len(spec["prompts"])},"n":{len(spec["prompts"])}}}\n'
            ])

        def poll(self):
            return 0

        def wait(self, timeout=None):
            return 0

    def _fake_popen(argv, **kw):
        return _FakeProc(Path(argv[-1]))

    monkeypatch.setattr(subprocess, "Popen", _fake_popen)
    awq_out: dict = {}
    H_merged, meta_merged = cal_worker.collect_multigpu(
        cfg,
        str(tmp_path / "m.safetensors"),
        shapes,
        identity,
        prompts=["p0", "p1", "p2", "p3"],
        prompt_indices=[0, 1, 2, 3],
        gpu_ids=["0", "1"],
        work_parent_dir=tmp_path,
        quiet=True,
        awq_shapes=shapes,
        awq_out=awq_out,
    )
    got_dense = hessian.unpack(H_merged["blocks.0.proj"].to_fp32_tril())
    assert torch.allclose(got_dense, h0 + h1)
    assert meta_merged["input_amax"]["blocks.0.proj"] == pytest.approx(4.2)
    assert meta_merged["n_prompts"] == 4
    assert "blocks.0.proj" in awq_out
    assert torch.allclose(awq_out["blocks.0.proj"].act_scale, torch.full((8,), 1.5))
    assert torch.allclose(awq_out["blocks.0.proj"].act_amax_ch, torch.full((8,), 4.2))
    # Temporary shard dir must be cleaned up.
    assert not list(tmp_path.glob(".mgpu-cal-*"))


def test_cli_parsers_accept_and_validate_gpus(capsys):
    cmp_args = cl._build_parser().parse_args([
        "orig.safetensors", "q.safetensors", "--input", "s.json", "--gpus", "0,1,2,3"
    ])
    assert cmp_args.gpus == "0,1,2,3"

    rc = cli.main(["configs/all-fp8.yaml", "--validate-only", "--gpus", "-1"])
    assert rc == 2
    out = json.loads(capsys.readouterr().out)
    assert out["ok"] is False
    assert "invalid --gpus" in out["errors"][0]


def test_visible_gpu_ids_and_local_cuda_device_index(monkeypatch):
    for var in ("HIP_VISIBLE_DEVICES", "ROCR_VISIBLE_DEVICES", "CUDA_VISIBLE_DEVICES"):
        monkeypatch.delenv(var, raising=False)

    # Unset visibility env: maps physical index directly.
    monkeypatch.setattr(gpu_env, "detect_gpu_count", lambda: 4)
    assert gpu_env.visible_gpu_ids() == ["0", "1", "2", "3"]
    assert gpu_env.local_cuda_device_index("2", device_count=4) == 2
    with pytest.raises(ValueError, match="out of range"):
        gpu_env.local_cuda_device_index("4", device_count=4)

    # Restricted via HIP_VISIBLE_DEVICES=2,3: physical '2' -> local 0, '3' -> local 1.
    monkeypatch.setenv("HIP_VISIBLE_DEVICES", "2,3")
    assert gpu_env.visible_gpu_ids() == ["2", "3"]
    assert gpu_env.local_cuda_device_index("2", device_count=2) == 0
    assert gpu_env.local_cuda_device_index("3", device_count=2) == 1

    # Non-numeric UUIDs in CUDA_VISIBLE_DEVICES also map cleanly.
    monkeypatch.delenv("HIP_VISIBLE_DEVICES", raising=False)
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "GPU-aaa,GPU-bbb")
    assert gpu_env.visible_gpu_ids() == ["GPU-aaa", "GPU-bbb"]
    assert gpu_env.local_cuda_device_index("GPU-aaa", device_count=2) == 0
    assert gpu_env.local_cuda_device_index("GPU-bbb", device_count=2) == 1

    # Empty visibility hides all GPUs without raising.
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "")
    assert gpu_env.visible_gpu_ids() == []


def test_sigterm_as_interrupt_raises_and_restores_handler():
    import os
    import signal

    if not hasattr(signal, "SIGTERM"):
        pytest.skip("SIGTERM unavailable")
    before = signal.getsignal(signal.SIGTERM)
    with pytest.raises(SystemExit) as exc:
        with gpu_env.sigterm_as_interrupt():
            os.kill(os.getpid(), signal.SIGTERM)
    assert exc.value.code == 143
    assert signal.getsignal(signal.SIGTERM) == before


def test_cal_worker_forces_fp32_collection_for_fp16_config(tmp_path, monkeypatch):
    """Multi-GPU worker must collect its shard in FP32 even when the config asks for fp16."""
    from ditquant import config as cfgmod
    from ditquant.ptq import calibration as calmod

    seen_dtypes: list[str] = []

    def _fake_collect(cfg, src, shapes, identity, **kw):
        seen_dtypes.append(cfgmod.calibration_settings(cfg).get("hessian_dtype", "fp16"))
        return (
            {"blocks.0.proj": torch.eye(8, dtype=torch.float32)},
            {"layers": ["blocks.0.proj"], "nonlinear": [], "unseen": [], "n_prompts": 2},
        )

    monkeypatch.setattr(calmod, "_collect", _fake_collect)
    cfg = cfgmod.parse({
        "algorithm": "ldlq",
        "rules": [{"match": [""], "policy": "int8_tensorwise"}],
        "calibration": {"mode": "global", "global": {"hessian_dtype": "fp16"}},
    })
    spec_path = tmp_path / "worker_spec.json"
    out_bundle = tmp_path / "shard.safetensors"
    out_meta = tmp_path / "shard_meta.json"
    spec_path.write_text(
        json.dumps({
            "worker_idx": 0,
            "gpu_id": "0",
            "cfg_dict": cfg.as_dict(),
            "cfg_source": "<test>",
            "src": str(tmp_path / "m.safetensors"),
            "shapes": {"blocks.0.proj": [16, 8]},
            "identity": {"key": "k0", "settings_key": "sk0"},
            "prompts": ["p0", "p1"],
            "prompt_indices": [0, 1],
            "groups": None,
            "extra": False,
            "comfyui": None,
            "out_bundle": str(out_bundle),
            "out_meta": str(out_meta),
            "awq_shapes": None,
            "out_awq": None,
        }),
        encoding="utf-8",
    )

    rc = cal_worker._run_worker(spec_path)
    assert rc == 0
    assert seen_dtypes == ["fp32"]
    assert hessian.read_manifest(out_bundle)["dtype"] == "fp32"


def test_cal_worker_preencoded_conds_roundtrip_and_fallback(tmp_path, monkeypatch):
    """_run_encode_worker saves weights_only-safe .pt and gracefully skips non-serializable conds."""
    from ditquant import config as cfgmod
    from ditquant.ptq import calibration as calmod
    from ditquant.ptq import comfy_env as envmod
    from ditquant.ptq import inputs as inputsmod

    class _FakeEnv:
        def __init__(self, *_a, **_kw):
            pass

        def __enter__(self):
            return self

        def __exit__(self, *_a):
            return False

        def load_clip(self, path, clip_type):
            return ("fake_clip", path, clip_type)

        def unload_clip(self, clip):
            pass

    monkeypatch.setenv("COMFYUI_PATH", str(tmp_path))
    monkeypatch.setattr(envmod, "ComfyEnv", _FakeEnv)
    cfg = cfgmod.parse({
        "algorithm": "ldlq",
        "rules": [{"match": [""], "policy": "int8_tensorwise"}],
        "calibration": {
            "mode": "global",
            "clip": {"path": "dummy_clip.safetensors", "type": "qwen_image"},
            "negative": "neg_text",
        },
    })

    # 1) Normal ComfyUI conditioning structure (list of [tensor, dict]) saves & loads weights_only=True.
    def _encode_ok(_clip, text):
        with torch.inference_mode():
            val = float(len(text))
            return [[torch.full((1, 4, 8), val), {"pooled_output": torch.ones(1, 4)}]]

    monkeypatch.setattr(inputsmod, "encode", _encode_ok)
    out_pt = tmp_path / "encoded.pt"
    enc_spec = tmp_path / "enc_spec.json"
    enc_spec.write_text(
        json.dumps({
            "cfg_dict": cfg.as_dict(),
            "cfg_source": "<test>",
            "comfyui": str(tmp_path),
            "prompts": ["hello", "world!"],
            "out_path": str(out_pt),
        }),
        encoding="utf-8",
    )
    assert cal_worker._run_encode_worker(enc_spec) == 0
    assert out_pt.is_file()
    loaded = torch.load(out_pt, map_location="cpu", weights_only=True)
    assert set(loaded["prompts"]) == {"hello", "world!"}
    assert float(loaded["prompts"]["hello"][0][0][0, 0, 0]) == 5.0
    assert not loaded["prompts"]["hello"][0][0].is_inference()

    # Verify _run_worker forwards preencoded_conds to _collect.
    seen_pre: list = []

    def _fake_collect(cfg, src, shapes, identity, **kw):
        seen_pre.append(kw.get("preencoded_conds"))
        return (
            {"blocks.0.proj": torch.eye(8, dtype=torch.float32)},
            {"layers": ["blocks.0.proj"], "nonlinear": [], "unseen": [], "n_prompts": 2},
        )

    monkeypatch.setattr(calmod, "_collect", _fake_collect)
    w_spec = tmp_path / "w_spec.json"
    w_spec.write_text(
        json.dumps({
            "worker_idx": 0,
            "gpu_id": "0",
            "cfg_dict": cfg.as_dict(),
            "cfg_source": "<test>",
            "src": str(tmp_path / "m.safetensors"),
            "shapes": {"blocks.0.proj": [16, 8]},
            "identity": {"key": "k0", "settings_key": "sk0"},
            "prompts": ["hello", "world!"],
            "prompt_indices": [0, 1],
            "groups": None,
            "extra": False,
            "comfyui": None,
            "out_bundle": str(tmp_path / "s.safetensors"),
            "out_meta": str(tmp_path / "s.json"),
            "awq_shapes": None,
            "out_awq": None,
            "preencoded_conds": str(out_pt),
        }),
        encoding="utf-8",
    )
    assert cal_worker._run_worker(w_spec) == 0
    assert len(seen_pre) == 1 and seen_pre[0] is not None
    assert set(seen_pre[0]["prompts"]) == {"hello", "world!"}

    # 2) Custom non-weights_only-safe object triggers graceful skip (rc=0, no output file).
    class _CustomCondObj:
        pass

    monkeypatch.setattr(inputsmod, "encode", lambda _c, _t: [[torch.zeros(1, 2), {"custom": _CustomCondObj()}]])
    out_pt_bad = tmp_path / "encoded_bad.pt"
    enc_spec_bad = tmp_path / "enc_spec_bad.json"
    enc_spec_bad.write_text(
        json.dumps({
            "cfg_dict": cfg.as_dict(),
            "cfg_source": "<test>",
            "comfyui": str(tmp_path),
            "prompts": ["hello"],
            "out_path": str(out_pt_bad),
        }),
        encoding="utf-8",
    )
    assert cal_worker._run_encode_worker(enc_spec_bad) == 0
    assert not out_pt_bad.exists()


def test_compare_multigpu_encode_worker_roundtrip_and_fallback(tmp_path, monkeypatch):
    """Multi-GPU compare CLIP pre-encoder saves weights_only-safe conds once and falls back cleanly."""
    from ditquant.ptq import comfy_env as envmod
    from ditquant.ptq import inputs as inputsmod
    from tools import _compare_multigpu as cm

    class _FakeEnv:
        def __init__(self, *args, **kwargs):
            pass

        def __enter__(self):
            return self

        def __exit__(self, *exc):
            return False

        def load_clip(self, path, clip_type):
            return ("fake-clip", path, clip_type)

        def unload_clip(self, clip):
            pass

    monkeypatch.setattr(envmod, "ComfyEnv", _FakeEnv)
    monkeypatch.setattr(
        inputsmod,
        "encode",
        lambda _clip, text: [[torch.full((1, 4), float(len(text))), {"pooled_output": torch.ones(1, 2)}]],
    )

    out_pt = tmp_path / "cmp_encoded.pt"
    spec = tmp_path / "cmp_enc_spec.json"
    spec.write_text(
        json.dumps({
            "comfyui": str(tmp_path),
            "clip_spec": {"path": "clip.safetensors", "type": "moss_image"},
            "texts": ["hello", "world!", ""],
            "out_path": str(out_pt),
        }),
        encoding="utf-8",
    )
    assert cm._run_encode_worker(spec) == 0
    assert out_pt.is_file()
    loaded = torch.load(out_pt, map_location="cpu", weights_only=True)
    assert set(loaded) == {"hello", "world!", ""}
    assert float(loaded["world!"][0][0].mean()) == pytest.approx(6.0)

    # Non-weights_only-safe conditioning falls back cleanly (rc=0, no .pt written).
    class _Exotic:
        pass

    monkeypatch.setattr(inputsmod, "encode", lambda _c, _t: [[torch.zeros(1, 2), {"x": _Exotic()}]])
    out_bad = tmp_path / "cmp_bad.pt"
    spec_bad = tmp_path / "cmp_enc_bad.json"
    spec_bad.write_text(
        json.dumps({
            "comfyui": str(tmp_path),
            "clip_spec": {"path": "clip.safetensors", "type": "moss_image"},
            "texts": ["hello"],
            "out_path": str(out_bad),
        }),
        encoding="utf-8",
    )
    assert cm._run_encode_worker(spec_bad) == 0
    assert not out_bad.exists()

