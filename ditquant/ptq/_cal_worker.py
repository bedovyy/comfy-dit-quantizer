#!/usr/bin/env python3
"""Multi-GPU prompt-sharded worker & orchestrator for global Hessian calibration.

Each worker subprocess runs on one isolated GPU (`CUDA_VISIBLE_DEVICES` /
`HIP_VISIBLE_DEVICES`), runs the standard `_collect()` on its contiguous shard
of missing prompts (preserving each prompt's exact global index for
multi-resolution/aspect-ratio bucket parity), and writes an FP32 packed
lower-triangle shard bundle (+ optional AWQ stats shard). The parent streams
worker progress, merges every shard in FP32 via `cumulative.merge`, and deletes
each temporary shard immediately after folding it in so peak disk & RAM stay
bounded.
"""
from __future__ import annotations

import json
import os
import queue
import shutil
import subprocess
import sys
import tempfile
import threading
from collections import deque
from pathlib import Path
from typing import Any

_REPO_ROOT = Path(__file__).resolve().parents[2]
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

from ditquant.gpu_env import (  # noqa: E402
    partition_contiguous,
    sigterm_as_interrupt,
    spawn_worker_popen_kwargs,
    terminate_workers,
    worker_gpu_env,
)


def plan_calibration_shards(
    prompt_indices: list[int],
    gpu_ids: list[str],
) -> list[tuple[str, list[int]]]:
    """Split *prompt_indices* into balanced contiguous shards mapped to *gpu_ids*."""
    chunks = partition_contiguous(list(prompt_indices), len(gpu_ids))
    return [(gpu_ids[i], chunk) for i, chunk in enumerate(chunks) if chunk]


def collect_multigpu(
    cfg,
    src: str,
    shapes: dict[str, tuple[int, ...]],
    identity: dict[str, Any],
    *,
    prompts: list[str],
    prompt_indices: list[int],
    gpu_ids: list[str],
    work_parent_dir: str | Path | None = None,
    quiet: bool = False,
    groups: int | None = None,
    extra: bool = False,
    awq_shapes: dict[str, tuple[int, ...]] | None = None,
    awq_out: dict[str, Any] | None = None,
    awq_unseen_out: list[str] | None = None,
    stream_to: str | Path | None = None,
    stream_dtype: str = "fp32",
    merge_paths: list[Path] | None = None,
    meta_overrides: dict[str, Any] | None = None,
    base_amax: dict[str, float] | None = None,
) -> tuple[dict[str, Any] | None, dict[str, Any]]:
    """Run global Hessian collection across `gpu_ids` and return merged `(H, manifest)`.

    When `stream_to` is set, merges all worker shards (plus any `merge_paths`)
    straight to `stream_to` one canonical layer at a time via `stream_merge_bundles`
    so parent Host RAM stays O(1 layer) instead of 2x full bundle size.
    """
    from .. import paths as pathsmod
    from ..config import ConfigError, calibration_settings
    from .awq import load_awq_cache, merge_awq_stats
    from .calibration import _manifest, _merge_input_amax
    from .comfy_env import release_host_memory
    from .hessian import fold_bundle_into, stream_merge_bundles
    from .progress import Bar
    from .progress import write as _write

    log = (lambda _m: None) if quiet else _write
    try:
        comfyui = str(pathsmod.comfyui_root())
    except FileNotFoundError as exc:
        raise ConfigError(str(exc)) from exc

    shards = plan_calibration_shards(prompt_indices, gpu_ids)
    w_count = len(shards)
    if w_count < 2:
        from .calibration import _collect

        return _collect(
            cfg,
            src,
            shapes,
            identity,
            quiet=quiet,
            groups=groups,
            extra=extra,
            prompts=prompts,
            prompt_indices=prompt_indices,
            awq_shapes=awq_shapes,
            awq_out=awq_out,
            awq_unseen_out=awq_unseen_out,
            stream_to=stream_to,
            stream_dtype=stream_dtype,
            merge_paths=merge_paths,
            meta_overrides=meta_overrides,
            base_amax=base_amax,
        )

    gpu_str = ",".join(gid for gid, _ in shards)
    log(
        f"  multi-gpu calibration: {len(prompts)} prompt(s) across {w_count} GPU(s) "
        f"[{gpu_str}] ({', '.join(f'gpu{gid}:{len(idxs)}p' for gid, idxs in shards)})"
    )

    # Keep temporary FP32 shards beside hessian_dir when available so large
    # bundles stay on SSD rather than filling a RAM-backed /tmp tmpfs.
    if work_parent_dir is not None:
        base_tmp = Path(work_parent_dir)
        base_tmp.mkdir(parents=True, exist_ok=True)
        tmp_dir = Path(tempfile.mkdtemp(prefix=f".mgpu-cal-{os.getpid()}-", dir=str(base_tmp)))
    else:
        tmp_dir = Path(tempfile.mkdtemp(prefix="ditquant-mgpu-cal-"))

    cal = calibration_settings(cfg)
    worker_ram = max(2.0, float(cal.get("max_ram_gb", 8)) / w_count)
    cfg_dict = cfg.as_dict()
    cal_dict = dict(cfg_dict.get("calibration") or {})
    cal_dict["max_ram_gb"] = worker_ram
    cfg_dict["calibration"] = cal_dict

    idx_to_prompt = {g_idx: p for g_idx, p in zip(prompt_indices, prompts)}
    worker_script = str(Path(__file__).resolve())
    procs: list[subprocess.Popen[str]] = []
    shard_paths: list[tuple[Path, Path, Path | None, int]] = []
    worker_tails: list[deque[str]] = [deque(maxlen=60) for _ in shards]
    ev_q: queue.Queue[tuple[int, str | None]] = queue.Queue()

    bar = Bar(len(prompts), desc="prompts", enabled=not quiet)
    try:
        with sigterm_as_interrupt():
            preencoded_path: Path | None = None
            if cal.get("clip"):
                unique_prompts = list(dict.fromkeys(prompts))
                enc_spec_path = tmp_dir / "encode_spec.json"
                enc_out_path = tmp_dir / "encoded_prompts.pt"
                enc_spec = {
                    "cfg_dict": cfg_dict,
                    "cfg_source": cfg.source,
                    "comfyui": comfyui,
                    "prompts": unique_prompts,
                    "out_path": str(enc_out_path),
                }
                enc_spec_path.write_text(json.dumps(enc_spec), encoding="utf-8")
                enc_gid = shards[0][0]
                enc_proc = subprocess.Popen(
                    [sys.executable, worker_script, "--encode", str(enc_spec_path)],
                    **spawn_worker_popen_kwargs(_REPO_ROOT, worker_gpu_env(enc_gid)),
                )
                procs.append(enc_proc)
                enc_tail: deque[str] = deque(maxlen=40)
                assert enc_proc.stdout is not None
                for raw in enc_proc.stdout:
                    enc_tail.append(raw.rstrip("\r\n"))
                enc_rc = enc_proc.wait()
                procs.remove(enc_proc)
                if enc_rc != 0:
                    tail = "\n".join(enc_tail)
                    raise RuntimeError(
                        f"calibration CLIP encoder on GPU {enc_gid} exited with code {enc_rc}:\n{tail}"
                    )
                if enc_out_path.is_file():
                    preencoded_path = enc_out_path
                    log(
                        f"  multi-gpu calibration: pre-encoded {len(unique_prompts)} unique prompt(s) "
                        f"once on GPU {enc_gid} (shared across {w_count} workers)"
                    )

            for w_idx, (gid, shard_idxs) in enumerate(shards):
                spec_path = tmp_dir / f"worker_{w_idx}_spec.json"
                bundle_out = tmp_dir / f"shard_{w_idx}.safetensors"
                meta_out = tmp_dir / f"shard_{w_idx}_meta.json"
                awq_shard_out = (tmp_dir / f"awq_{w_idx}.safetensors") if awq_shapes else None
                shard_paths.append((bundle_out, meta_out, awq_shard_out, len(shard_idxs)))
                spec = {
                    "worker_idx": w_idx,
                    "gpu_id": gid,
                    "cfg_dict": cfg_dict,
                    "cfg_source": cfg.source,
                    "src": str(src),
                    "shapes": {k: list(v) for k, v in shapes.items()},
                    "identity": identity,
                    "prompts": [idx_to_prompt[i] for i in shard_idxs],
                    "prompt_indices": list(shard_idxs),
                    "groups": groups,
                    "extra": bool(extra),
                    "comfyui": comfyui,
                    "out_bundle": str(bundle_out),
                    "out_meta": str(meta_out),
                    "awq_shapes": ({k: list(v) for k, v in awq_shapes.items()} if awq_shapes else None),
                    "out_awq": (str(awq_shard_out) if awq_shard_out is not None else None),
                    "preencoded_conds": (str(preencoded_path) if preencoded_path is not None else None),
                }
                spec_path.write_text(json.dumps(spec), encoding="utf-8")
                env = worker_gpu_env(gid)
                env["DITQUANT_PROGRESS_JSON"] = "1"
                proc = subprocess.Popen(
                    [sys.executable, worker_script, str(spec_path)],
                    **spawn_worker_popen_kwargs(_REPO_ROOT, env),
                )
                procs.append(proc)

                def _pump(idx: int, p: subprocess.Popen[str]) -> None:
                    try:
                        assert p.stdout is not None
                        for raw in p.stdout:
                            ev_q.put((idx, raw.rstrip("\r\n")))
                    finally:
                        ev_q.put((idx, None))

                t = threading.Thread(target=_pump, args=(w_idx, proc), daemon=True)
                t.start()

            worker_done = [0] * w_count
            last_total = 0
            alive = w_count
            while alive > 0:
                try:
                    w_idx, line = ev_q.get(timeout=0.5)
                except queue.Empty:
                    continue
                if line is None:
                    alive -= 1
                    continue
                if line.startswith("PROGRESS "):
                    try:
                        ev = json.loads(line[len("PROGRESS ") :])
                    except json.JSONDecodeError:
                        continue
                    if ev.get("phase") == "prompts":
                        n_w = int(ev.get("n") or 1)
                        i_w = min(int(ev.get("i") or 0), n_w)
                        # Convert multi-pass counts back to prompt units if passes > 1.
                        shard_n = len(shards[w_idx][1])
                        scaled = int(round(i_w * shard_n / max(1, n_w)))
                        if scaled > worker_done[w_idx]:
                            worker_done[w_idx] = min(shard_n, scaled)
                            new_total = sum(worker_done)
                            if new_total > last_total:
                                gid = shards[w_idx][0]
                                bar.set_desc(f"prompts [gpu{gid}]")
                                for _ in range(new_total - last_total):
                                    bar.step()
                                last_total = new_total
                else:
                    worker_tails[w_idx].append(line)

            failed: list[tuple[int, int]] = []
            for w_idx, p in enumerate(procs):
                rc = p.wait()
                if rc != 0:
                    failed.append((w_idx, rc))
        if failed:
            w_idx, rc = failed[0]
            gid = shards[w_idx][0]
            tail = "\n".join(worker_tails[w_idx])
            raise RuntimeError(
                f"calibration worker on GPU {gid} exited with code {rc}:\n{tail}"
            )

        # Fold or stream-merge worker shards without holding 2x bundles in Host RAM.
        shard_metas: list[dict[str, Any]] = []
        awq_shards: list[tuple[dict[str, Any], int]] = []
        awq_unseen_sets: list[set[str]] = []
        bundle_files: list[Path] = []

        for bundle_out, meta_out, awq_shard_out, shard_n in shard_paths:
            if not bundle_out.is_file() or not meta_out.is_file():
                raise RuntimeError(f"calibration worker missing output {bundle_out.name}")
            s_meta = json.loads(meta_out.read_text(encoding="utf-8"))
            shard_metas.append(s_meta)
            bundle_files.append(bundle_out)
            if awq_shard_out is not None and awq_shard_out.is_file():
                st_map, _ = load_awq_cache(awq_shard_out)
                awq_shards.append((st_map, shard_n))
                awq_unseen_sets.append(set(s_meta.get("_awq_unseen") or ()))
                try:
                    awq_shard_out.unlink(missing_ok=True)
                except OSError:
                    pass

        nonlinear = sorted({n for m in shard_metas for n in (m.get("nonlinear") or [])})
        unseen_sets = [set(m.get("unseen") or []) for m in shard_metas]
        unseen = sorted(set.intersection(*unseen_sets)) if unseen_sets else []
        merged_amax = _merge_input_amax(
            ([base_amax] if base_amax else []) + [m.get("input_amax") for m in shard_metas]
        )

        if awq_out is not None and awq_shards:
            awq_cfg = cal["awq"]
            max_rows = int(awq_cfg.get("max_calls", 16)) * int(awq_cfg.get("tokens_per_step", 128))
            awq_out.update(merge_awq_stats(awq_shards, max_rows=max_rows))
        if awq_unseen_out is not None and awq_unseen_sets:
            awq_unseen_out.extend(sorted(set.intersection(*awq_unseen_sets)))

        if stream_to is not None:
            all_paths = [Path(p) for p in (merge_paths or ())] + bundle_files
            all_layers = sorted({layer for m in shard_metas for layer in (m.get("layers") or [])})
            if merge_paths:
                from .hessian import read_manifest as _read_manifest

                for mp in merge_paths:
                    all_layers = sorted(set(all_layers) | set(_read_manifest(mp).get("layers") or ()))
                unseen = sorted(set(unseen) - set(all_layers))
            manifest = _manifest(
                cfg,
                identity,
                all_layers,
                nonlinear,
                len(prompts),
                extra=extra,
                unseen=unseen,
                input_amax=merged_amax,
            )
            if not manifest.get("attention"):
                for m in shard_metas:
                    if m.get("attention"):
                        manifest["attention"] = m["attention"]
                        break
            if meta_overrides:
                manifest.update(meta_overrides)
            stream_merge_bundles(all_paths, stream_to, manifest, dtype=stream_dtype)
            for bp in bundle_files:
                try:
                    bp.unlink(missing_ok=True)
                except OSError:
                    pass
            release_host_memory()
            return None, manifest

        merged_H: dict[str, Any] = {}
        alias_hist: dict[str, list[str | None]] = {}
        for idx_b, bundle_out in enumerate(bundle_files):
            fold_bundle_into(merged_H, bundle_out, alias_history=alias_hist, step_idx=idx_b)
            try:
                bundle_out.unlink(missing_ok=True)
            except OSError:
                pass
        manifest = _manifest(
            cfg,
            identity,
            merged_H,
            nonlinear,
            len(prompts),
            extra=extra,
            unseen=unseen,
            input_amax=merged_amax,
        )
        if not manifest.get("attention"):
            for m in shard_metas:
                if m.get("attention"):
                    manifest["attention"] = m["attention"]
                    break
        return merged_H, manifest
    except KeyboardInterrupt:
        terminate_workers(procs)
        raise
    except BaseException:
        terminate_workers(procs)
        raise
    finally:
        bar.close()
        shutil.rmtree(tmp_dir, ignore_errors=True)


def _run_worker(spec_path: Path) -> int:
    from ditquant.gpu_env import configure_cuda_allocator

    configure_cuda_allocator()

    from ditquant import config as cfgmod
    from ditquant.ptq.awq import save_awq_cache
    from ditquant.ptq.calibration import _collect, _with_hessian_dtype
    from ditquant.ptq.hessian import save_bundle

    spec = json.loads(spec_path.read_text(encoding="utf-8"))
    if spec.get("comfyui"):
        os.environ["COMFYUI_PATH"] = str(spec["comfyui"])

    cfg = cfgmod.parse(spec["cfg_dict"], source=str(spec.get("cfg_source") or "<worker>"))
    # Collect each GPU shard in FP32 so summing across GPUs never double-rounds FP16.
    collect_cfg = _with_hessian_dtype(cfg, "fp32")
    shapes = {k: tuple(v) for k, v in spec["shapes"].items()}
    awq_shapes = (
        {k: tuple(v) for k, v in spec["awq_shapes"].items()} if spec.get("awq_shapes") else None
    )
    awq_buf: dict[str, Any] | None = {} if awq_shapes else None
    awq_unseen: list[str] = []

    preencoded_conds = None
    pre_path = spec.get("preencoded_conds")
    if pre_path:
        import torch

        preencoded_conds = torch.load(pre_path, map_location="cpu", weights_only=True)

    H, meta = _collect(
        collect_cfg,
        spec["src"],
        shapes,
        spec["identity"],
        quiet=False,
        groups=spec.get("groups"),
        extra=bool(spec.get("extra")),
        prompts=list(spec["prompts"]),
        prompt_indices=[int(i) for i in spec["prompt_indices"]],
        awq_shapes=awq_shapes,
        awq_out=awq_buf,
        awq_unseen_out=awq_unseen,
        preencoded_conds=preencoded_conds,
        stream_to=spec["out_bundle"],
        stream_dtype="fp32",
    )
    # Persist intermediate shard in FP32 when `_collect` was monkeypatched in tests.
    if H is not None:
        save_bundle(spec["out_bundle"], H, meta, dtype="fp32")
        del H
    if awq_buf and spec.get("out_awq"):
        save_awq_cache(
            spec["out_awq"],
            awq_buf,
            {"kind": "awq", "n_prompts": len(spec["prompts"])},
        )
    meta_out = dict(meta)
    if awq_unseen:
        meta_out["_awq_unseen"] = awq_unseen
    out_meta_p = Path(spec["out_meta"])
    tmp_meta = out_meta_p.with_name(f".{out_meta_p.name}.tmp.{os.getpid()}")
    tmp_meta.write_text(json.dumps(meta_out), encoding="utf-8")
    os.replace(tmp_meta, out_meta_p)
    return 0


def _to_plain_cpu(obj: Any) -> Any:
    """Recursively convert nested conditioning objects to plain non-inference CPU tensors."""
    import torch

    if torch.is_tensor(obj):
        return obj.detach().cpu().clone().contiguous()
    if isinstance(obj, list):
        return [_to_plain_cpu(x) for x in obj]
    if isinstance(obj, tuple):
        return tuple(_to_plain_cpu(x) for x in obj)
    if isinstance(obj, dict):
        return {k: _to_plain_cpu(v) for k, v in obj.items()}
    return obj


def _run_encode_worker(spec_path: Path) -> int:
    """Encode all unique calibration prompts once on one GPU and save as weights_only-safe .pt."""
    from ditquant.gpu_env import configure_cuda_allocator

    configure_cuda_allocator()

    import torch

    from ditquant import config as cfgmod
    from ditquant import paths as pathsmod
    from ditquant.ptq import inputs
    from ditquant.ptq.comfy_env import ComfyEnv

    spec = json.loads(spec_path.read_text(encoding="utf-8"))
    if spec.get("comfyui"):
        os.environ["COMFYUI_PATH"] = str(spec["comfyui"])

    cfg = cfgmod.parse(spec["cfg_dict"], source=str(spec.get("cfg_source") or "<encode-worker>"))
    cal = cfgmod.calibration_settings(cfg)
    clip_cfg = cal.get("clip")
    if not clip_cfg:
        return 0
    sampling = inputs.sampling(cal)
    unique_prompts = list(spec.get("prompts") or ())
    out_path = Path(spec["out_path"])

    with ComfyEnv(spec.get("comfyui") or str(pathsmod.comfyui_root()), cal.get("folders")) as env:
        clip = env.load_clip(clip_cfg["path"], clip_cfg.get("type", "stable_diffusion"))
        encoded_cache: dict[str, Any] = {}

        def _enc(text: str) -> Any:
            if text not in encoded_cache:
                encoded_cache[text] = _to_plain_cpu(inputs.encode(clip, text))
            return encoded_cache[text]

        negative = _enc(sampling["negative"])
        prompt_conds = {p: _enc(p) for p in unique_prompts}
        env.unload_clip(clip)

    payload = {"negative": negative, "prompts": prompt_conds}
    tmp_pt = out_path.with_name(f".{out_path.name}.tmp.{os.getpid()}")
    try:
        torch.save(payload, tmp_pt)
        # Verify the saved conditioning structure loads safely under weights_only=True.
        torch.load(tmp_pt, map_location="cpu", weights_only=True)
        os.replace(tmp_pt, out_path)
    except Exception as exc:
        tmp_pt.unlink(missing_ok=True)
        print(
            f"pre-encode skipped ({type(exc).__name__}: {exc}); workers will load CLIP individually",
            flush=True,
        )
    return 0


if __name__ == "__main__":
    if len(sys.argv) == 3 and sys.argv[1] == "--encode":
        raise SystemExit(_run_encode_worker(Path(sys.argv[2])))
    if len(sys.argv) != 2:
        raise SystemExit("usage: _cal_worker.py [--encode] SPEC_JSON")
    raise SystemExit(_run_worker(Path(sys.argv[1])))
