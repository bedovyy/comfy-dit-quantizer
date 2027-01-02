#!/usr/bin/env python3
"""Multi-GPU data-parallel worker & orchestrator for `tools/compare_latents.py`.

Each worker subprocess runs on one isolated GPU (`CUDA_VISIBLE_DEVICES` /
`HIP_VISIBLE_DEVICES`), encodes only the prompts it needs, samples its assigned
`(model, sample)` tasks, writes content-addressed latents (and optional decoded
PNGs) atomically to the shared cache directory, and reports per-sample timing
back via a per-worker JSON file so `meta.json` is never written concurrently.
"""
from __future__ import annotations

import json
import os
import queue
import subprocess
import sys
import tempfile
import threading
import time
from collections import deque
from pathlib import Path
from typing import Any

_REPO_ROOT = Path(__file__).resolve().parents[1]
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

from ditquant.gpu_env import (  # noqa: E402
    partition_contiguous,
    sigterm_as_interrupt,
    spawn_worker_popen_kwargs,
    terminate_workers,
    worker_gpu_env,
)

_WORKER_PREFIX = "COMPARE_WORKER_DONE "


def plan_compare_shards(
    models: list[tuple[str, str]],
    samples: list[dict[str, Any]],
    missing_by_model: dict[int, list[int]],
    gpu_ids: list[str],
) -> tuple[str, list[dict[str, Any]]]:
    """Partition missing `(model_idx, sample_idx)` work across `gpu_ids`.

    Chooses model-level sharding (LPT bin-packing) when there are at least as
    many active models as GPUs (zero duplicate model loads), and sample-level
    contiguous sharding otherwise (so even 1–3 models over 64 samples utilize
    every GPU cleanly with valid warmup/steady timing per worker).
    """
    active_models = [m_idx for m_idx in range(len(models)) if missing_by_model.get(m_idx)]
    if not active_models or not gpu_ids:
        return "none", []
    unique_samples = sorted({si for m_idx in active_models for si in missing_by_model[m_idx]})

    if len(active_models) >= len(gpu_ids) or len(unique_samples) <= 1:
        # Model-level LPT bin-packing across min(len(gpu_ids), len(active_models)) workers.
        w_count = min(len(gpu_ids), len(active_models))
        loads = [0] * w_count
        buckets: list[list[tuple[int, list[int]]]] = [[] for _ in range(w_count)]
        ordered_models = sorted(
            active_models, key=lambda mi: (-len(missing_by_model[mi]), mi)
        )
        for mi in ordered_models:
            best = min(range(w_count), key=lambda b: (loads[b], b))
            sidxs = list(missing_by_model[mi])
            buckets[best].append((mi, sidxs))
            loads[best] += len(sidxs)
        shards = [
            {"gpu_id": gpu_ids[w], "tasks": sorted(buckets[w], key=lambda item: item[0])}
            for w in range(w_count)
            if buckets[w]
        ]
        return "model", shards

    # Sample-level sharding across min(len(gpu_ids), len(unique_samples)) workers.
    chunks = partition_contiguous(unique_samples, len(gpu_ids))
    shards = []
    for w, chunk in enumerate(chunks):
        chunk_set = set(chunk)
        tasks: list[tuple[int, list[int]]] = []
        for mi in active_models:
            mine = [si for si in missing_by_model[mi] if si in chunk_set]
            if mine:
                tasks.append((mi, mine))
        if tasks:
            shards.append({"gpu_id": gpu_ids[w], "tasks": tasks})
    return "sample", shards


def run_compare_multigpu(
    *,
    gpu_ids: list[str],
    models: list[tuple[str, str]],
    model_ids: dict[str, str],
    loader_ids: dict[str, str],
    samples: list[dict[str, Any]],
    sample_keys: dict[str, str],
    missing_by_model: dict[int, list[int]],
    clip_spec: dict[str, Any],
    vae_spec: dict[str, Any],
    vae_id: str,
    work_cache_dir: Path,
    need_all_steps: bool,
    decode_pngs: bool,
    decode_all_steps: bool,
    use_cache_read: bool,
    skip_video_final_decode: bool = False,
    video_frames: int | None = None,
    attention: str,
    comfyui: str,
    loader_args: list[str],
    quiet: bool,
    bars,
    done_start: int,
    total: int,
    log,
) -> tuple[dict[str, dict[str, dict[str, Any]]], set[str], set[tuple[str, str, int]], str | None]:
    """Execute compare sampling (+ optional VAE PNG decode) across `gpu_ids`."""
    strategy, shards = plan_compare_shards(models, samples, missing_by_model, gpu_ids)
    if not shards:
        return {}, set(), set(), None

    gpu_list_str = ",".join(s["gpu_id"] for s in shards)
    total_pairs = sum(len(sidxs) for sh in shards for _, sidxs in sh["tasks"])
    log(
        f"[multi-gpu] running {total_pairs} sample(s) across {len(shards)} GPU(s) "
        f"[{gpu_list_str}] ({strategy}-sharded)"
    )

    tmp_dir = Path(tempfile.mkdtemp(prefix="ditquant-cmp-workers-"))
    procs: list[subprocess.Popen[str]] = []
    worker_out_paths: list[Path] = []
    worker_tails: list[deque[str]] = [deque(maxlen=60) for _ in shards]
    ev_q: queue.Queue[tuple[int, str | None]] = queue.Queue()
    worker_script = str(Path(__file__).resolve())

    try:
        with sigterm_as_interrupt():
            preencoded_path: Path | None = None
            if len(shards) >= 2 and clip_spec.get("path"):
                unique_texts: list[str] = []
                seen_texts: set[str] = set()
                all_needed_sidxs = sorted({si for sh in shards for _, sidxs in sh["tasks"] for si in sidxs})
                for si in all_needed_sidxs:
                    for key_t in ("prompt", "negative"):
                        txt = str(samples[si].get(key_t) or "")
                        if txt not in seen_texts:
                            seen_texts.add(txt)
                            unique_texts.append(txt)
                if unique_texts:
                    enc_spec_path = tmp_dir / "encode_spec.json"
                    enc_out_path = tmp_dir / "encoded_prompts.pt"
                    enc_spec = {
                        "comfyui": comfyui,
                        "clip_spec": clip_spec,
                        "texts": unique_texts,
                        "out_path": str(enc_out_path),
                    }
                    enc_spec_path.write_text(json.dumps(enc_spec), encoding="utf-8")
                    enc_gid = shards[0]["gpu_id"]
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
                        raise SystemExit(
                            f"error: compare CLIP encoder on GPU {enc_gid} exited with code {enc_rc}:\n{tail}"
                        )
                    if enc_out_path.is_file():
                        preencoded_path = enc_out_path
                        log(
                            f"[multi-gpu] pre-encoded {len(unique_texts)} unique prompt(s) once on GPU {enc_gid} "
                            f"(shared across {len(shards)} workers)"
                        )

            for w_idx, sh in enumerate(shards):
                spec_path = tmp_dir / f"worker_{w_idx}_spec.json"
                out_path = tmp_dir / f"worker_{w_idx}_out.json"
                worker_out_paths.append(out_path)
                spec = {
                    "worker_idx": w_idx,
                    "gpu_id": sh["gpu_id"],
                    "models": [
                        {
                            "idx": m_idx,
                            "name": models[m_idx][0],
                            "path": models[m_idx][1],
                            "model_id": model_ids[models[m_idx][0]],
                            "loader_id": loader_ids.get(models[m_idx][0]),
                            "is_ref": m_idx == 0,
                            "sample_indices": sidxs,
                        }
                        for m_idx, sidxs in sh["tasks"]
                    ],
                    "samples": [
                        {"idx": i, "sample": samples[i], "key": sample_keys[samples[i]["name"]]}
                        for i in sorted({si for _, sidxs in sh["tasks"] for si in sidxs})
                    ],
                    "clip_spec": clip_spec,
                    "preencoded_conds": (str(preencoded_path) if preencoded_path is not None else None),
                    "vae_spec": vae_spec,
                    "vae_id": vae_id,
                    "cache_dir": str(work_cache_dir),
                    "need_all_steps": bool(need_all_steps),
                    "decode_pngs": bool(decode_pngs),
                    "decode_all_steps": bool(decode_all_steps),
                    "skip_video_final_decode": bool(skip_video_final_decode),
                    "video_frames": video_frames,
                    "use_cache_read": bool(use_cache_read),
                    "attention": attention,
                    "comfyui": comfyui,
                    "loader_args": list(loader_args),
                    "result_out": str(out_path),
                    "quiet": bool(quiet),
                }
                spec_path.write_text(json.dumps(spec), encoding="utf-8")
                env = worker_gpu_env(sh["gpu_id"])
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

            alive_readers = len(procs)
            done = done_start
            while alive_readers > 0:
                try:
                    w_idx, line = ev_q.get(timeout=0.5)
                except queue.Empty:
                    continue
                if line is None:
                    alive_readers -= 1
                    continue
                if line.startswith(_WORKER_PREFIX):
                    try:
                        ev = json.loads(line[len(_WORKER_PREFIX) :])
                    except json.JSONDecodeError:
                        continue
                    done += 1
                    mname = str(ev.get("model") or "")
                    sname = str(ev.get("sample") or "")
                    dt = ev.get("seconds")
                    gid = shards[w_idx]["gpu_id"]
                    bars.set_desc(f"[gpu{gid}] {mname}/{sname}")
                    bars.outer()
                    if not bars.enabled and not bars.json_progress:
                        print(
                            "PROGRESS "
                            + json.dumps({
                                "done": done,
                                "total": total,
                                "model": mname,
                                "sample": sname,
                                "seconds": dt,
                                "gpu": gid,
                            }),
                            flush=True,
                        )
                else:
                    worker_tails[w_idx].append(line)

            failed: list[tuple[int, int]] = []
            for w_idx, p in enumerate(procs):
                rc = p.wait()
                if rc != 0:
                    failed.append((w_idx, rc))
        if failed:
            w_idx, rc = failed[0]
            gid = shards[w_idx]["gpu_id"]
            tail = "\n".join(worker_tails[w_idx])
            raise SystemExit(
                f"error: compare worker on GPU {gid} exited with code {rc}:\n{tail}"
            )

        merged_timings: dict[str, dict[str, dict[str, Any]]] = {}
        merged_refs: set[str] = set()
        decoded_pngs: set[tuple[str, str, int]] = set()
        active_attn: str | None = None
        for out_path in worker_out_paths:
            if not out_path.is_file():
                raise SystemExit(f"error: compare worker did not write {out_path.name}")
            data = json.loads(out_path.read_text(encoding="utf-8"))
            if active_attn is None and data.get("attention_backend"):
                active_attn = str(data["attention_backend"])
            for mname, tmap in (data.get("timings") or {}).items():
                merged_timings.setdefault(mname, {}).update(tmap)
            for rel in data.get("cache_refs") or []:
                merged_refs.add(str(rel))
            for item in data.get("decoded_pngs") or []:
                if isinstance(item, list) and len(item) == 3:
                    decoded_pngs.add((str(item[0]), str(item[1]), int(item[2])))
        return merged_timings, merged_refs, decoded_pngs, active_attn
    except KeyboardInterrupt:
        terminate_workers(procs)
        raise
    except BaseException:
        terminate_workers(procs)
        raise
    finally:
        import shutil

        shutil.rmtree(tmp_dir, ignore_errors=True)


def _run_worker(spec_path: Path) -> int:
    from ditquant.gpu_env import configure_cuda_allocator

    configure_cuda_allocator()

    import argparse

    import torch

    from ditquant.ptq import inputs
    from ditquant.ptq.comfy_env import ComfyEnv
    from tools import compare_cache as cc
    from tools import custom_loaders as cl
    from tools._pixel_metrics import AsyncPngWriter
    from tools.compare_latents import _save_pixels_png, decode_pixel_frames, run_sample

    spec = json.loads(spec_path.read_text(encoding="utf-8"))
    cache_dir = Path(spec["cache_dir"])
    need_all_steps = bool(spec["need_all_steps"])
    decode_pngs = bool(spec["decode_pngs"])
    decode_all_steps = bool(spec["decode_all_steps"])
    skip_video_final_decode = bool(spec.get("skip_video_final_decode", False))
    video_frames = spec.get("video_frames")
    use_cache_read = bool(spec["use_cache_read"])
    clip_spec = spec.get("clip_spec") or {}
    vae_spec = spec.get("vae_spec") or {}
    vae_id = str(spec.get("vae_id") or "novae")

    loader_args = spec.get("loader_args") or []
    loader_registry = None
    if loader_args:
        ns = argparse.Namespace(loader=list(loader_args), loaders_dir=None)
        loader_registry = cl.registry_from_args(ns)

    samples_by_idx: dict[int, tuple[dict[str, Any], str]] = {
        int(item["idx"]): (item["sample"], str(item["key"])) for item in spec["samples"]
    }
    needed_sample_idxs = sorted(samples_by_idx)

    timings: dict[str, dict[str, dict[str, Any]]] = {}
    cache_refs: set[str] = set()
    decoded_pngs: list[list[Any]] = []
    to_decode: list[tuple[str, str, str, str, int, torch.Tensor, bool, int]] = []
    active_attn: str | None = None

    with ComfyEnv(spec["comfyui"], attention=spec.get("attention") or "default") as env:
        active_attn = getattr(env, "attention_backend", None)
        positive: dict[int, object] = {}
        negative: dict[int, object] = {}
        pre_path = spec.get("preencoded_conds")
        if needed_sample_idxs and clip_spec.get("path"):
            if pre_path and Path(pre_path).is_file():
                cond_map = torch.load(pre_path, map_location="cpu", weights_only=True)
                for s_idx in needed_sample_idxs:
                    s = samples_by_idx[s_idx][0]
                    positive[s_idx] = cond_map[str(s.get("prompt") or "")]
                    negative[s_idx] = cond_map[str(s.get("negative") or "")]
                del cond_map
            else:
                clip_type = clip_spec.get("type", "stable_diffusion")
                clip = env.load_clip(clip_spec["path"], clip_type)
                enc_cache: dict[str, object] = {}
                for s_idx in needed_sample_idxs:
                    s = samples_by_idx[s_idx][0]
                    pt = str(s.get("prompt") or "")
                    if pt not in enc_cache:
                        enc_cache[pt] = inputs.encode(clip, pt)
                    positive[s_idx] = enc_cache[pt]
                    nt = str(s.get("negative") or "")
                    if nt not in enc_cache:
                        enc_cache[nt] = inputs.encode(clip, nt)
                    negative[s_idx] = enc_cache[nt]
                enc_cache.clear()
                env.unload_clip(clip)
                clip = None

        use_sync = torch.cuda.is_available()
        noop_log = lambda *_a, **_kw: None  # noqa: E731
        for m_item in spec["models"]:
            mname = str(m_item["name"])
            mpath = str(m_item["path"])
            mid = str(m_item["model_id"])
            is_ref = bool(m_item["is_ref"])
            sidxs = [int(i) for i in m_item["sample_indices"]]
            if not sidxs:
                continue
            model = cl.load_model(env, mpath, loader_registry, is_ref=is_ref, log=noop_log)
            m_timings = timings.setdefault(mname, {})
            for pos_i, s_idx in enumerate(sidxs):
                s, skey = samples_by_idx[s_idx]
                if use_sync:
                    torch.cuda.synchronize()
                t0 = time.perf_counter()
                lat_dict = run_sample(model, positive.get(s_idx), negative.get(s_idx), s, None)
                if use_sync:
                    torch.cuda.synchronize()
                dt = time.perf_counter() - t0
                is_warmup = pos_i == 0 and len(sidxs) >= 2
                rel_lat, _ = cc.save_cached_latents(
                    cache_dir, mid, skey, lat_dict, keep_all_steps=need_all_steps
                )
                cache_refs.add(rel_lat)
                m_timings[skey] = {
                    "name": s["name"],
                    "sec": round(dt, 3),
                    "warmup": is_warmup,
                    "steps": int(s["steps"]),
                }
                if decode_pngs and vae_spec.get("path"):
                    from ditquant.ptq import latents as latmod

                    steps = sorted(lat_dict)
                    wanted = steps if decode_all_steps else steps[-1:]
                    frames_val = int(s.get("frames") or 0)
                    is_vid = frames_val >= 2
                    final_st = steps[-1]
                    for st in wanted:
                        if is_vid and skip_video_final_decode and int(st) == final_st:
                            continue
                        to_decode.append((
                            mname,
                            mid,
                            s["name"],
                            skey,
                            int(st),
                            latmod.primary(lat_dict[st]).detach().cpu(),
                            bool(is_vid and int(st) == final_st),
                            frames_val,
                        ))
                del lat_dict
                print(
                    _WORKER_PREFIX
                    + json.dumps({
                        "model": mname,
                        "sample": s["name"],
                        "seconds": round(dt, 2),
                    }),
                    flush=True,
                )
            if hasattr(env, "discard_model"):
                env.discard_model(model)
            del model
            env.unload()

        # Prompt conditioning tensors are no longer needed during VAE decoding.
        positive.clear()
        negative.clear()

        if to_decode and vae_spec.get("path"):
            from ditquant.ptq import latents as latmod

            pixel_device = torch.device("cuda") if torch.cuda.is_available() else torch.device("cpu")
            pending_dec: list[tuple[str, str, str, str, int, torch.Tensor, bool, list[tuple[int, str, Path]]]] = []
            for mname, mid, sname, skey, st, lat, is_multi, frames_val in to_decode:
                existing_hits: list[tuple[int, str, Path]] = []
                if use_cache_read:
                    if is_multi:
                        hits = cc.find_cached_image_frames(cache_dir, mid, vae_id, skey, st)
                        if frames_val >= 16:
                            target_f = (
                                max(1, int(video_frames))
                                if video_frames is not None
                                else latmod.auto_compare_frame_count(frames_val)
                            )
                            min_frames = min(target_f, max(1, frames_val - 1))
                        else:
                            min_frames = 1
                        if len(hits) >= min_frames:
                            cache_refs.update(rel for _, rel, _ in hits)
                            decoded_pngs.append([mname, sname, st])
                            continue
                        existing_hits = hits
                    else:
                        hit_rel, _hit_path = cc.find_cached_image_rel(cache_dir, mid, vae_id, skey, st)
                        if hit_rel is not None:
                            cache_refs.add(hit_rel)
                            decoded_pngs.append([mname, sname, st])
                            continue
                pending_dec.append((mname, mid, sname, skey, st, lat, is_multi, existing_hits))
            to_decode.clear()
            if pending_dec:
                vae = env.load_vae(vae_spec["path"])
                if pixel_device.type == "cuda" and hasattr(vae, "output_device"):
                    vae.output_device = pixel_device
                writer = AsyncPngWriter()
                try:
                    while pending_dec:
                        mname, mid, sname, skey, st, lat, is_multi, existing_hits = pending_dec.pop(0)
                        pix, frame_indices = decode_pixel_frames(
                            vae, lat, pixel_device, max_frames=video_frames if is_multi else 1
                        )
                        del lat
                        use_multi = bool(frame_indices) and is_multi
                        if use_multi and existing_hits:
                            wanted_set = set(frame_indices)
                            for fidx, _rel, cp in existing_hits:
                                if fidx not in wanted_set:
                                    try:
                                        cp.unlink(missing_ok=True)
                                    except OSError:
                                        pass
                        items = (
                            [(pix[i : i + 1], fidx) for i, fidx in enumerate(frame_indices)]
                            if use_multi
                            else [(pix[:1], None)]
                        )
                        for frame_t, fidx in items:
                            rel = cc.image_rel_path(mid, vae_id, skey, st, frame_idx=fidx)
                            cpath = cache_dir / rel
                            cpath.parent.mkdir(parents=True, exist_ok=True)
                            _save_pixels_png(frame_t, cpath, writer=writer)
                            cache_refs.add(rel)
                        del pix
                        decoded_pngs.append([mname, sname, st])
                finally:
                    writer.close()
                if hasattr(env, "discard_model"):
                    env.discard_model(getattr(vae, "patcher", None))
                del vae
                env.unload()

    out_path = Path(spec["result_out"])
    tmp_out = out_path.with_name(f".{out_path.name}.tmp.{os.getpid()}")
    tmp_out.write_text(
        json.dumps({
            "timings": timings,
            "cache_refs": sorted(cache_refs),
            "decoded_pngs": decoded_pngs,
            "attention_backend": active_attn,
        }),
        encoding="utf-8",
    )
    os.replace(tmp_out, out_path)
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
    """Encode all unique compare prompts once on one GPU and save as weights_only-safe .pt."""
    from ditquant.gpu_env import configure_cuda_allocator

    configure_cuda_allocator()

    import torch

    from ditquant.ptq import inputs
    from ditquant.ptq.comfy_env import ComfyEnv

    spec = json.loads(spec_path.read_text(encoding="utf-8"))
    clip_spec = spec.get("clip_spec") or {}
    if not clip_spec.get("path"):
        return 0
    texts = list(spec.get("texts") or ())
    out_path = Path(spec["out_path"])

    with ComfyEnv(spec["comfyui"]) as env:
        clip_type = clip_spec.get("type", "stable_diffusion")
        clip = env.load_clip(clip_spec["path"], clip_type)
        cond_map: dict[str, Any] = {}
        for txt in texts:
            if txt not in cond_map:
                cond_map[txt] = _to_plain_cpu(inputs.encode(clip, txt))
        env.unload_clip(clip)
        clip = None

    tmp_pt = out_path.with_name(f".{out_path.name}.tmp.{os.getpid()}")
    try:
        torch.save(cond_map, tmp_pt)
        torch.load(tmp_pt, map_location="cpu", weights_only=True)
        os.replace(tmp_pt, out_path)
    except Exception as exc:
        tmp_pt.unlink(missing_ok=True)
        print(
            f"compare pre-encode skipped ({type(exc).__name__}: {exc}); workers will load CLIP individually",
            flush=True,
        )
    return 0


if __name__ == "__main__":
    if len(sys.argv) == 3 and sys.argv[1] == "--encode":
        raise SystemExit(_run_encode_worker(Path(sys.argv[2])))
    if len(sys.argv) != 2:
        raise SystemExit("usage: _compare_multigpu.py [--encode] SPEC_JSON")
    raise SystemExit(_run_worker(Path(sys.argv[1])))
