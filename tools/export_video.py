"""Composite side-by-side comparison video / Animated WebP exporter.

Supports two input paths:
1. Fast CPU path (`from_latent=False`, default): composites already-cached
   `CRF 16` MP4 clips using `ffmpeg` (`libx264` or lossy `libwebp_anim`) with
   optional white header / metrics strip, optional live `5x |model - ref|`
   heatmap row (matching `ab_export.js:fill5xDiffRgba`), and optional audio
   stream passthrough/AAC muxing. Requires zero GPU / zero torch imports.
2. Lossless GPU path (`from_latent=True`): runs as a short-lived subprocess
   (`python -m tools.export_video --decode-manifest <json>`) that loads the
   ComfyUI Video (+ optional Audio) VAE, decodes the cached final-step latents
   to mathematically lossless temp clips (`libx264rgb -crf 0`), composites them
   through the exact same `ffmpeg` pipeline, and exits so all VRAM is released.
"""
from __future__ import annotations

import argparse
import base64
import json
import math
import re
import shutil
import subprocess
import tempfile
from pathlib import Path
from typing import Any

# Maximum canvas width when exporting Animated WebP so multi-model grids/strips
# keep 3-column 480p grids unscaled while staying fast and web-shareable
# (libwebp hard cap is 16383 px).
WEBP_MAX_WIDTH = 3072
MP4_MAX_WIDTH = 8192

_SAMPLE_KEY_RE = re.compile(r"__([0-9a-f]{8,64})__s\d+", re.IGNORECASE)
_SAFE_NAME_RE = re.compile(r"[^a-zA-Z0-9._-]+")


def sanitize_filename_part(text: str) -> str:
    return _SAFE_NAME_RE.sub("_", str(text or "")).strip("_") or "export"


def extract_sample_key_from_rel(rel: str | None) -> str | None:
    """Extract the canonical `<sample_key>` hex token from a cached image/video path."""
    if not rel:
        return None
    m = _SAMPLE_KEY_RE.search(str(rel))
    return m.group(1) if m else None


def resolve_model_sha16(res: dict[str, Any], model: str) -> str | None:
    """Find the 16-hex `sha16` cache directory id for *model* inside a compare result JSON."""
    for entry in res.get("models") or []:
        if isinstance(entry, dict) and entry.get("name") == model:
            sha = str(entry.get("sha16") or "").strip()
            if sha:
                return sha
    # Fallback: parse prefix from cached video or image relative path `<sha16>/images/...`.
    v_entry = ((res.get("videos") or {}).get(model) or {})
    for info in v_entry.values():
        f = info.get("file") if isinstance(info, dict) else (info if isinstance(info, str) else "")
        if f and "/" in f:
            head = f.split("/", 1)[0].strip()
            if re.fullmatch(r"[0-9a-f]{8,64}", head):
                return head
    im_entry = ((res.get("images") or {}).get(model) or {})
    for files in im_entry.values():
        if isinstance(files, list) and files:
            f = str(files[0])
            if "/" in f:
                head = f.split("/", 1)[0].strip()
                if re.fullmatch(r"[0-9a-f]{8,64}", head):
                    return head
    return None


def resolve_sample_key(res: dict[str, Any], model: str, sample: str) -> str | None:
    """Extract `<sample_key>` for `(model, sample)` from result JSON video/image entries."""
    v_by_m = (res.get("videos") or {}).get(model) or {}
    v_info = v_by_m.get(sample)
    if isinstance(v_info, dict):
        key = extract_sample_key_from_rel(v_info.get("file"))
        if key:
            return key
    elif isinstance(v_info, str):
        key = extract_sample_key_from_rel(v_info)
        if key:
            return key
    im_by_m = (res.get("images") or {}).get(model) or {}
    files = im_by_m.get(sample)
    if isinstance(files, list):
        for f in files:
            key = extract_sample_key_from_rel(str(f))
            if key:
                return key
    # Fallback across other models for the same sample (same sample_key across all models).
    for by_s in (res.get("videos") or {}).values():
        if not isinstance(by_s, dict):
            continue
        info = by_s.get(sample)
        rel = info.get("file") if isinstance(info, dict) else (info if isinstance(info, str) else None)
        key = extract_sample_key_from_rel(rel)
        if key:
            return key
    for by_s in (res.get("images") or {}).values():
        if not isinstance(by_s, dict):
            continue
        fl = by_s.get(sample)
        if isinstance(fl, list):
            for f in fl:
                key = extract_sample_key_from_rel(str(f))
                if key:
                    return key
    return None


def _write_optional_b64_png(b64_str: str | None, dst: Path) -> Path | None:
    if not b64_str:
        return None
    raw = str(b64_str).strip()
    if "," in raw and raw.lower().startswith("data:"):
        raw = raw.split(",", 1)[1]
    if not raw:
        return None
    data = base64.b64decode(raw)
    if not data.startswith(b"\x89PNG\r\n\x1a\n"):
        raise ValueError("overlay strip payload is not a valid PNG")
    dst.write_bytes(data)
    return dst


def build_ffmpeg_composite_cmd(
    *,
    ffmpeg_bin: str,
    model_clips: list[Path],
    out_path: Path,
    fmt: str,
    tile_w: int,
    tile_h: int,
    gap: int,
    cols: int | None = None,
    src_fps: float = 24.0,
    webp_fps: float | None = None,
    header_png: Path | None = None,
    row_header_pngs: list[Path | None] | None = None,
    diff: bool = False,
    ref_idx: int | None = None,
    ref_clip: Path | None = None,
    diff_header_png: Path | None = None,
    ref_info_png: Path | None = None,
    audio_clip: Path | None = None,
    audio_wav: Path | None = None,
) -> list[str]:
    """Construct the `ffmpeg` command that composites grids/strips, headers, 5x diff, and audio."""
    if fmt not in ("mp4", "webp"):
        raise ValueError(f"unsupported export format: {fmt!r}")
    if not model_clips:
        raise ValueError("at least one video clip is required")

    n_models = len(model_clips)
    # Multi-row grids are used only when 5x diff is disabled; with diff keep a single row + diff row.
    n_cols = n_models if diff else max(1, min(n_models, int(cols or n_models)))
    n_rows = max(1, math.ceil(n_models / n_cols))
    tw = max(32, int(tile_w))
    th = max(32, int(tile_h))
    gp = max(0, int(gap))
    total_w = n_cols * tw + max(0, n_cols - 1) * gp
    fps_val = float(src_fps) if (math.isfinite(src_fps) and src_fps > 0) else 24.0

    cmd: list[str] = [ffmpeg_bin, "-y", "-loglevel", "error"]
    input_idx = 0

    def add_input(*args: str) -> int:
        nonlocal input_idx
        idx = input_idx
        cmd.extend(args)
        input_idx += 1
        return idx

    clip_indices: list[int] = [add_input("-i", str(p)) for p in model_clips]

    # Separate ref video input only if diff is requested and ref is not already one of model_clips.
    extra_ref_idx: int | None = None
    if diff and ref_idx is None and ref_clip is not None:
        extra_ref_idx = add_input("-i", str(ref_clip))

    eff_row_hdrs: list[Path | None]
    if row_header_pngs:
        eff_row_hdrs = list(row_header_pngs[:n_rows]) + [None] * max(0, n_rows - len(row_header_pngs))
    else:
        eff_row_hdrs = [header_png] + [None] * max(0, n_rows - 1)

    row_hdr_ins: list[int | None] = []
    for hp in eff_row_hdrs:
        if hp is not None and hp.is_file():
            row_hdr_ins.append(add_input("-loop", "1", "-framerate", f"{fps_val:.6g}", "-i", str(hp)))
        else:
            row_hdr_ins.append(None)

    diff_hdr_in: int | None = None
    if diff and diff_header_png is not None and diff_header_png.is_file():
        diff_hdr_in = add_input("-loop", "1", "-framerate", f"{fps_val:.6g}", "-i", str(diff_header_png))

    ref_info_in: int | None = None
    if diff and ref_info_png is not None and ref_info_png.is_file():
        ref_info_in = add_input("-loop", "1", "-framerate", f"{fps_val:.6g}", "-i", str(ref_info_png))

    # Audio input for H.264 MP4 export.
    aud_in: int | None = None
    if fmt == "mp4":
        if audio_wav is not None and audio_wav.is_file():
            aud_in = add_input("-i", str(audio_wav))
        elif audio_clip is not None and audio_clip.is_file():
            # Reuse existing clip index when audio_clip is already in model_clips.
            try:
                aud_in = clip_indices[model_clips.index(audio_clip)]
            except ValueError:
                aud_in = add_input("-i", str(audio_clip))

    filters: list[str] = []

    # 1. Normalize each model video stream to RGB24 at exact `(tw, th)` and split when needed for diff.
    # For diff, ref stream needs one copy for main row (if present) + one copy per candidate column.
    cand_indices = [i for i in range(n_models) if i != ref_idx]
    need_diff = bool(diff and (ref_idx is not None or extra_ref_idx is not None))

    main_labels: list[str] = []
    cand_diff_src: dict[int, str] = {}
    ref_copies: list[str] = []

    for i, c_in in enumerate(clip_indices):
        base = f"c{i}_norm"
        filters.append(f"[{c_in}:v]scale={tw}:{th}:flags=lanczos,setsar=1,format=rgb24[{base}]")
        if need_diff and i == ref_idx:
            n_ref_uses = 1 + len(cand_indices)
            if n_ref_uses == 1:
                main_labels.append(base)
            else:
                outs = ["ref_main"] + [f"ref_d{k}" for k in range(len(cand_indices))]
                filters.append(f"[{base}]split={n_ref_uses}" + "".join(f"[{o}]" for o in outs))
                main_labels.append("ref_main")
                ref_copies = outs[1:]
        elif need_diff:
            m_lbl = f"c{i}_m"
            d_lbl = f"c{i}_d"
            filters.append(f"[{base}]split=2[{m_lbl}][{d_lbl}]")
            main_labels.append(m_lbl)
            cand_diff_src[i] = d_lbl
        else:
            main_labels.append(base)

    if need_diff and extra_ref_idx is not None:
        base = "eref_norm"
        filters.append(f"[{extra_ref_idx}:v]scale={tw}:{th}:flags=lanczos,setsar=1,format=rgb24[{base}]")
        if len(cand_indices) == 1:
            ref_copies = [base]
        elif len(cand_indices) > 1:
            outs = [f"ref_d{k}" for k in range(len(cand_indices))]
            filters.append(f"[{base}]split={len(cand_indices)}" + "".join(f"[{o}]" for o in outs))
            ref_copies = outs

    # 2. Horizontal stack per grid row (`n_rows == 1` when diff is active; multi-row 16:9 grid otherwise).
    row_video_labels: list[str] = []
    for r in range(n_rows):
        row_items = main_labels[r * n_cols : (r + 1) * n_cols]
        padded_row: list[str] = []
        for c in range(n_cols):
            if c < len(row_items):
                lbl = row_items[c]
                gap_color = "0xe5e7eb"
            else:
                lbl = f"r{r}_c{c}_blank"
                filters.append(f"color=c=white:s={tw}x{th}:r={fps_val:.6g},format=rgb24[{lbl}]")
                gap_color = "0xffffff"
            if c == 0 or gp == 0:
                padded_row.append(lbl)
            else:
                pl = f"r{r}_c{c}_mp"
                filters.append(f"[{lbl}]pad=w={tw + gp}:h={th}:x={gp}:y=0:color={gap_color}[{pl}]")
                padded_row.append(pl)
        if n_cols == 1:
            row_video_labels.append(padded_row[0])
        else:
            row_lbl = "main_row" if n_rows == 1 else f"main_row_{r}"
            filters.append("".join(f"[{lbl}]" for lbl in padded_row) + f"hstack=inputs={n_cols}:shortest=1[{row_lbl}]")
            row_video_labels.append(row_lbl)

    # 3. Optional bottom 5x |model - ref| diff row (exact match to `fill5xDiffRgba`, single-row mode only).
    diff_row: str | None = None
    if need_diff:
        diff_tiles: list[str] = []
        ref_cursor = 0
        for i in range(n_cols):
            if i == ref_idx:
                if ref_info_in is not None:
                    tl = f"d{i}_info"
                    filters.append(f"[{ref_info_in}:v]scale={tw}:{th}:flags=lanczos,setsar=1,format=rgb24[{tl}]")
                else:
                    tl = f"d{i}_blank"
                    filters.append(f"color=c=white:s={tw}x{th}:r={fps_val:.6g},format=rgb24[{tl}]")
            else:
                r_lbl = ref_copies[ref_cursor]
                ref_cursor += 1
                c_lbl = cand_diff_src[i]
                tl = f"d{i}_hm"
                filters.append(
                    f"[{r_lbl}][{c_lbl}]blend=all_mode=difference,"
                    f"format=rgb24,"
                    f"colorchannelmixer=rr=0.333333:rg=0.333333:rb=0.333333:"
                    f"gr=0.333333:gg=0.333333:gb=0.333333:"
                    f"br=0.333333:bg=0.333333:bb=0.333333,"
                    f"lutrgb=r='clip(val*12.5,0,255)':"
                    f"g='clip((val*5/255-0.35)*2.2*255,0,255)':"
                    f"b='clip((val*5/255-0.72)*3.5*255,0,255)'[{tl}]"
                )
            if i == 0 or gp == 0:
                diff_tiles.append(tl)
            else:
                pl = f"d{i}_dp"
                filters.append(f"[{tl}]pad=w={tw + gp}:h={th}:x={gp}:y=0:color=0xe5e7eb[{pl}]")
                diff_tiles.append(pl)
        if n_cols == 1:
            diff_row = diff_tiles[0]
        else:
            diff_row = "diff_row"
            filters.append("".join(f"[{lbl}]" for lbl in diff_tiles) + f"hstack=inputs={n_cols}:shortest=1[{diff_row}]")

    # 4. Vertical stack: per-row header + video row (separated by `#e5e7eb` gap), plus optional diff row.
    v_parts: list[str] = []
    for r in range(n_rows):
        h_in = row_hdr_ins[r]
        rv = row_video_labels[r]
        if h_in is not None:
            hl = f"hdr_v_{r}" if n_rows > 1 else "hdr_v"
            pad_top = f",pad=w={total_w}:h=ih+{gp}:x=0:y={gp}:color=0xe5e7eb" if (r > 0 and gp > 0) else ""
            filters.append(f"[{h_in}:v]scale={total_w}:-1:flags=lanczos,setsar=1,format=rgb24{pad_top}[{hl}]")
            v_parts.append(hl)
            v_parts.append(rv)
        else:
            if r > 0 and gp > 0:
                rv_p = f"{rv}_pad"
                filters.append(f"[{rv}]pad=w={total_w}:h={th + gp}:x=0:y={gp}:color=0xe5e7eb[{rv_p}]")
                v_parts.append(rv_p)
            else:
                v_parts.append(rv)
    if diff_row is not None:
        if diff_hdr_in is not None:
            filters.append(f"[{diff_hdr_in}:v]scale={total_w}:-1:flags=lanczos,setsar=1,format=rgb24[dhdr_v]")
            v_parts.append("dhdr_v")
        v_parts.append(diff_row)

    if len(v_parts) == 1:
        cur = v_parts[0]
    else:
        cur = "v_comp"
        filters.append("".join(f"[{lbl}]" for lbl in v_parts) + f"vstack=inputs={len(v_parts)}:shortest=1[{cur}]")

    # 5. Final output post-processing (fps + even-pixel padding for H.264 yuv420p).
    post: list[str] = []
    if fmt == "webp" and webp_fps is not None and math.isfinite(webp_fps) and webp_fps > 0 and webp_fps < fps_val - 0.5:
        post.append(f"fps={webp_fps:.6g}")
    if fmt == "mp4":
        post.append("pad=ceil(iw/2)*2:ceil(ih/2)*2:0:0:color=white")
        post.append("format=yuv420p")

    if post:
        filters.append(f"[{cur}]{','.join(post)}[vout]")
        final_v = "[vout]"
    else:
        final_v = f"[{cur}]"

    cmd.extend(["-filter_complex", ";".join(filters), "-map", final_v])

    if fmt == "mp4":
        if aud_in is not None:
            cmd.extend(["-map", f"{aud_in}:a?", "-c:a", "aac", "-b:a", "192k", "-shortest"])
        else:
            cmd.append("-an")
        cmd.extend([
            "-c:v", "libx264",
            "-preset", "veryfast",
            "-crf", "18",
            "-pix_fmt", "yuv420p",
            "-movflags", "+faststart",
            str(out_path),
        ])
    else:
        cmd.extend([
            "-an",
            "-c:v", "libwebp_anim",
            "-lossless", "0",
            "-quality", "75",
            "-compression_level", "2",
            "-loop", "0",
            str(out_path),
        ])

    return cmd


def export_composite_from_clips(
    *,
    model_clips: list[Path],
    out_path: Path,
    fmt: str,
    tile_w: int,
    tile_h: int,
    gap: int,
    cols: int | None = None,
    src_fps: float = 24.0,
    webp_fps: float | None = None,
    header_png_b64: str | None = None,
    row_header_pngs_b64: list[str | None] | None = None,
    diff: bool = False,
    ref_idx: int | None = None,
    ref_clip: Path | None = None,
    diff_header_png_b64: str | None = None,
    ref_info_png_b64: str | None = None,
    audio_clip: Path | None = None,
    audio_wav: Path | None = None,
) -> Path:
    """Run `ffmpeg` to build a composite H.264 MP4 or lossy Animated WebP from clip paths."""
    ffmpeg_bin = shutil.which("ffmpeg")
    if not ffmpeg_bin:
        raise RuntimeError("ffmpeg not found in PATH; cannot export comparison video")

    with tempfile.TemporaryDirectory(prefix="dq_vexp_") as td_str:
        td = Path(td_str)
        hdr_p = _write_optional_b64_png(header_png_b64, td / "hdr.png")
        row_hdr_ps: list[Path | None] | None = None
        if row_header_pngs_b64:
            row_hdr_ps = [
                _write_optional_b64_png(b64, td / f"hdr_r{idx}.png")
                for idx, b64 in enumerate(row_header_pngs_b64)
            ]
        dhdr_p = _write_optional_b64_png(diff_header_png_b64, td / "dhdr.png") if diff else None
        rinfo_p = _write_optional_b64_png(ref_info_png_b64, td / "rinfo.png") if diff else None

        cmd = build_ffmpeg_composite_cmd(
            ffmpeg_bin=ffmpeg_bin,
            model_clips=model_clips,
            out_path=out_path,
            fmt=fmt,
            tile_w=tile_w,
            tile_h=tile_h,
            gap=gap,
            cols=cols,
            src_fps=src_fps,
            webp_fps=webp_fps,
            header_png=hdr_p,
            row_header_pngs=row_hdr_ps,
            diff=diff,
            ref_idx=ref_idx,
            ref_clip=ref_clip,
            diff_header_png=dhdr_p,
            ref_info_png=rinfo_p,
            audio_clip=audio_clip,
            audio_wav=audio_wav,
        )
        proc = subprocess.run(cmd, capture_output=True, text=True)
        if proc.returncode != 0:
            err = (proc.stderr or proc.stdout or "").strip()
            raise RuntimeError(f"ffmpeg video export failed (exit {proc.returncode}): {err[:600]}")
        if not out_path.is_file() or out_path.stat().st_size == 0:
            raise RuntimeError("ffmpeg exited cleanly but produced an empty export file")
        return out_path


# ---------------------------------------------------------------------------
# Lossless latent re-decode helper (runs only in isolated subprocess)
# ---------------------------------------------------------------------------
def _encode_lossless_rgb_clip(frames_nchw, dst_path: Path, fps: float, ffmpeg_bin: str) -> None:
    """Encode `[T, 3, H, W]` float frames in `[0, 1]` to a mathematically lossless MKV clip."""
    import torch

    from tools.video_media import all_decoded_frames_nchw

    frames = all_decoded_frames_nchw(frames_nchw)
    n_frames, _, h, w = (int(d) for d in frames.shape)
    if n_frames <= 0:
        raise ValueError("decoded latent yielded zero frames")
    rgb = (
        frames.permute(0, 2, 3, 1)
        .mul(255.0)
        .round()
        .clamp_(0, 255)
        .to(torch.uint8)
        .cpu()
        .contiguous()
        .numpy()
    )
    cmd = [
        ffmpeg_bin,
        "-y",
        "-loglevel",
        "error",
        "-f",
        "rawvideo",
        "-pix_fmt",
        "rgb24",
        "-s",
        f"{w}x{h}",
        "-r",
        f"{fps:.6g}",
        "-i",
        "-",
        "-c:v",
        "libx264rgb",
        "-crf",
        "0",
        "-preset",
        "ultrafast",
        "-an",
        str(dst_path),
    ]
    proc = subprocess.run(cmd, input=rgb.tobytes(), capture_output=True)
    if proc.returncode != 0:
        err = (proc.stderr or b"").decode("utf-8", errors="replace").strip()
        raise RuntimeError(f"lossless temp clip encode failed: {err[:400]}")


def _run_decode_manifest(manifest_path: Path) -> None:
    """Subprocess entry point: decode cached latents via ComfyUI VAE and export composite."""
    import gc

    import torch

    from ditquant.ptq import comfy_env
    from ditquant.ptq import latents as latmod
    from tools import compare_cache as cc
    from tools.compare_latents import _decode as decode_video_latent
    from tools.video_media import (
        auto_detect_audio_vae,
        decode_audio_waveform,
        infer_video_fps,
        write_wav_pcm16,
    )

    m = json.loads(manifest_path.read_text(encoding="utf-8"))
    comfyui = str(m["comfyui"])
    vae_path = str(m["vae_path"])
    audio_vae_path = m.get("audio_vae_path")
    cache_dir = Path(m["cache_dir"])
    sample_key = str(m["sample_key"])
    step = int(m["step"])
    models: list[dict[str, str]] = list(m["models"])  # [{"name": ..., "sha16": ...}]
    ref_entry: dict[str, str] | None = m.get("ref_entry")
    audio_model: str | None = m.get("audio_model")
    fmt = str(m["format"])
    out_path = Path(m["out_path"])
    fps_hint = float(m.get("src_fps") or 0.0)

    ffmpeg_bin = shutil.which("ffmpeg")
    if not ffmpeg_bin:
        raise RuntimeError("ffmpeg not found in PATH")

    # Collect unique (model_name -> sha16) to decode once per model.
    needed: list[tuple[str, str]] = []
    seen_names: set[str] = set()
    for item in models:
        nm = str(item["name"])
        if nm not in seen_names:
            seen_names.add(nm)
            needed.append((nm, str(item["sha16"])))
    if ref_entry and str(ref_entry["name"]) not in seen_names:
        seen_names.add(str(ref_entry["name"]))
        needed.append((str(ref_entry["name"]), str(ref_entry["sha16"])))

    # Load all cached latents on CPU first so any cache miss fails fast before loading ComfyUI.
    loaded_latents: dict[str, Any] = {}
    for nm, sha16 in needed:
        cached = cc.load_cached_latents(cache_dir, sha16, sample_key)
        if not cached:
            raise FileNotFoundError(
                f"cached latent not found for model {nm!r} (sha16={sha16}, sample_key={sample_key})"
            )
        lat = cached.get(step)
        if lat is None:
            lat = cached[max(cached.keys())]
        loaded_latents[nm] = lat

    device = torch.device("cuda") if torch.cuda.is_available() else torch.device("cpu")
    with comfy_env.ComfyEnv(comfyui) as env:
        vae = env.load_vae(vae_path)
        if device.type == "cuda" and hasattr(vae, "output_device"):
            vae.output_device = device

        has_audio_stream = bool(
            fmt == "mp4"
            and audio_model
            and audio_model in loaded_latents
            and len(latmod.streams(loaded_latents[audio_model])) >= 2
        )
        src_fps = fps_hint if fps_hint > 0 else infer_video_fps(vae, has_audio=has_audio_stream)

        with tempfile.TemporaryDirectory(prefix="dq_lat_dec_") as td_str:
            td = Path(td_str)
            clip_by_model: dict[str, Path] = {}
            for idx, (nm, _) in enumerate(needed):
                lat = loaded_latents[nm]
                pixels = decode_video_latent(vae, lat, device)
                clip_p = td / f"clip_{idx}.mkv"
                _encode_lossless_rgb_clip(pixels, clip_p, src_fps, ffmpeg_bin)
                clip_by_model[nm] = clip_p
                del pixels
                if device.type == "cuda":
                    torch.cuda.empty_cache()

            # Unload video VAE before optionally loading Audio VAE.
            del vae
            env.unload()
            gc.collect()
            if device.type == "cuda":
                torch.cuda.empty_cache()

            audio_wav_path: Path | None = None
            if has_audio_stream and audio_model is not None:
                a_path = audio_vae_path or auto_detect_audio_vae(comfyui, vae_path)
                if a_path:
                    a_vae = env.load_vae(str(a_path))
                    aud_streams = latmod.streams(loaded_latents[audio_model])
                    if len(aud_streams) >= 2:
                        wav, sr = decode_audio_waveform(a_vae, aud_streams[1], device)
                        audio_wav_path = td / "audio.wav"
                        write_wav_pcm16(wav, sr, audio_wav_path)
                    del a_vae
                    env.unload()

            model_clips = [clip_by_model[str(item["name"])] for item in models]
            ref_idx = m.get("ref_idx")
            ref_clip = (
                clip_by_model[str(ref_entry["name"])]
                if (ref_entry is not None and ref_idx is None)
                else None
            )
            export_composite_from_clips(
                model_clips=model_clips,
                out_path=out_path,
                fmt=fmt,
                tile_w=int(m["tile_w"]),
                tile_h=int(m["tile_h"]),
                gap=int(m["gap"]),
                cols=int(m["cols"]) if m.get("cols") is not None else None,
                src_fps=src_fps,
                webp_fps=float(m["webp_fps"]) if m.get("webp_fps") is not None else None,
                header_png_b64=m.get("header_png_b64"),
                row_header_pngs_b64=m.get("row_header_pngs_b64"),
                diff=bool(m.get("diff", False)),
                ref_idx=int(ref_idx) if ref_idx is not None else None,
                ref_clip=ref_clip,
                diff_header_png_b64=m.get("diff_header_png_b64"),
                ref_info_png_b64=m.get("ref_info_png_b64"),
                audio_wav=audio_wav_path,
            )


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Export composite comparison video / Animated WebP.")
    ap.add_argument("--decode-manifest", required=True, help="JSON manifest describing latent decode & export")
    args = ap.parse_args(argv)
    _run_decode_manifest(Path(args.decode_manifest))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
