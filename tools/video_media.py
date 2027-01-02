"""Video MP4 encoding, audio VAE decoding, and temporal/audio quality metrics.

Used by `tools/compare_latents.py` (and `tools/compare_cache.py`) for video and
audio-video DiT model comparison (Stages 2 & 3). Pure-PyTorch / stdlib + ffmpeg
so no extra Python packages are required, and image-only workflows incur zero
overhead.
"""
from __future__ import annotations

import math
import os
import shutil
import subprocess
import tempfile
import wave
from pathlib import Path
from typing import Any

import numpy as np
import torch

from tools.compare_cache import is_valid_mp4_file  # noqa: F401 (shared zero-torch check)

# ---------------------------------------------------------------------------
# FPS inference & Audio VAE discovery
# ---------------------------------------------------------------------------


def infer_video_fps(
    vae: Any = None,
    sample: dict[str, Any] | None = None,
    *,
    has_audio: bool = False,
) -> float:
    """Infer playback FPS for a decoded video clip (`16` for Wan, `24` for MiniMax H3 / LTX)."""
    if isinstance(sample, dict) and sample.get("fps") is not None:
        try:
            fps_v = float(sample["fps"])
            if math.isfinite(fps_v) and fps_v > 0:
                return fps_v
        except (TypeError, ValueError):
            pass
    names = []
    if vae is not None:
        names.append(type(vae).__name__.lower())
        fsm = getattr(vae, "first_stage_model", None)
        if fsm is not None:
            names.append(type(fsm).__name__.lower())
    joined = " ".join(names)
    if "wan" in joined:
        return 16.0
    if any(k in joined for k in ("minimax", "ltx", "cosmos", "hunyuan", "mochi", "cogvideo")):
        return 24.0
    if has_audio:
        return 24.0
    return 24.0


def auto_detect_audio_vae(comfyui: str | Path | None, vae_path: str | None) -> str | None:
    """Best-effort discovery of a matching audio VAE in ComfyUI's VAE folder for 2-stream AV latents."""
    if not comfyui:
        return None
    root = Path(comfyui)
    candidates_dirs: list[Path] = []
    if vae_path:
        vp = Path(vae_path)
        if vp.is_file() and vp.parent.is_dir():
            candidates_dirs.append(vp.parent)
    for sub in ("models/vae", "models/VAE"):
        d = root / sub
        if d.is_dir() and d not in candidates_dirs:
            candidates_dirs.append(d)
    # Also consult extra_model_paths.yaml via ditquant.paths when available.
    try:
        from ditquant import paths as pathsmod

        for d in pathsmod.model_dirs(root, "vae"):
            if d.is_dir() and d not in candidates_dirs:
                candidates_dirs.append(d)
    except Exception:
        pass

    vname = Path(str(vae_path or "")).name.lower()
    want_family = ""
    if "minimax" in vname or "h3" in vname:
        want_family = "minimax"
    elif "ltx23" in vname:
        want_family = "ltx23"
    elif "ltx" in vname:
        want_family = "ltx"

    matches: list[Path] = []
    for d in candidates_dirs:
        try:
            for p in sorted(d.glob("*.safetensors")):
                nm = p.name.lower()
                if "audio" not in nm or "vae" not in nm:
                    continue
                if want_family and want_family not in nm:
                    continue
                matches.append(p)
        except OSError:
            continue
    if not matches and want_family == "ltx23":
        return auto_detect_audio_vae(comfyui, "ltx_video_vae.safetensors")
    if not matches:
        return None
    # Prefer fp32 / bf16 audio VAEs deterministically.
    matches.sort(key=lambda p: (0 if "fp32" in p.name.lower() else (1 if "bf16" in p.name.lower() else 2), p.name))
    return str(matches[0])


# ---------------------------------------------------------------------------
# Tensor normalization & audio VAE decoding
# ---------------------------------------------------------------------------
def all_decoded_frames_nchw(
    pixels: torch.Tensor,
    *,
    as_float: bool = True,
) -> torch.Tensor:
    """Normalize any ComfyUI decoded video/image tensor to `[T, 3, H, W]`.

    When `as_float=False`, returns a zero-copy permuted view without full-video
    FP32/contiguous duplication (callers stream or slice in chunks).
    """
    t = pixels.detach()
    if t.ndim == 5:
        if t.shape[-1] in (1, 3, 4):
            # [B, T, H, W, C]
            t = t[0].permute(0, 3, 1, 2)
        elif t.shape[1] in (1, 3, 4):
            # [B, C, T, H, W]
            t = t[0].permute(1, 0, 2, 3)
        else:
            t = t[0]
    elif t.ndim == 4:
        if t.shape[-1] in (1, 3, 4):
            # [T, H, W, C] or [1, H, W, C]
            t = t.permute(0, 3, 1, 2)
        # else already [T, C, H, W]
    elif t.ndim == 3:
        if t.shape[-1] in (1, 3, 4):
            t = t.permute(2, 0, 1).unsqueeze(0)
        else:
            t = t.unsqueeze(0)
    if t.shape[1] == 1:
        t = t.expand(-1, 3, -1, -1)
    elif t.shape[1] > 3:
        t = t[:, :3]
    if not as_float:
        return t
    return t.float().clamp(0.0, 1.0)


def decode_audio_waveform(
    audio_vae: Any,
    audio_latent: torch.Tensor,
    device: torch.device | str,
) -> tuple[torch.Tensor, int]:
    """Decode an audio latent stream with a ComfyUI audio VAE to `([C, L] fp32 CPU, sample_rate)`."""
    dev = torch.device(device)
    with torch.inference_mode():
        lat = audio_latent.to(dev)
        wav = audio_vae.decode(lat)
        if isinstance(wav, dict) and "waveform" in wav:
            wav = wav["waveform"]
        if isinstance(wav, (tuple, list)):
            wav = wav[0]
        w = wav.detach().float()
        if w.ndim == 3:
            # Expected [B, C, L] (MiniMaxH3AudioVAE) or [B, L, C]
            w = w[0]
            if w.shape[0] > w.shape[1] and w.shape[1] <= 8:
                w = w.transpose(0, 1)
        elif w.ndim == 2:
            if w.shape[0] > w.shape[1] and w.shape[1] <= 8:
                w = w.transpose(0, 1)
        elif w.ndim == 1:
            w = w.unsqueeze(0)
        w = w.clamp(-1.0, 1.0).contiguous()
    sr = int(
        getattr(audio_vae, "audio_sample_rate", None)
        or getattr(getattr(audio_vae, "first_stage_model", None), "audio_sample_rate", None)
        or getattr(getattr(audio_vae, "first_stage_model", None), "sample_rate", None)
        or 32000
    )
    return w.cpu(), sr


def write_wav_pcm16(wav_cl: torch.Tensor, sample_rate: int, path: Path) -> None:
    """Write `[C, L]` float waveform in `[-1, 1]` to a 16-bit PCM WAV file."""
    w = wav_cl.detach().float().cpu().clamp(-1.0, 1.0)
    if w.ndim == 1:
        w = w.unsqueeze(0)
    channels = int(w.shape[0])
    # Interleave [L, C] as signed int16
    pcm = (w.transpose(0, 1).numpy() * 32767.0).round().astype(np.int16)
    path.parent.mkdir(parents=True, exist_ok=True)
    with wave.open(str(path), "wb") as wf:
        wf.setnchannels(channels)
        wf.setsampwidth(2)
        wf.setframerate(int(sample_rate))
        wf.writeframes(pcm.tobytes())


# ---------------------------------------------------------------------------
# Chunked RGB24 -> ffmpeg piping & H.264/AAC MP4 encoding (atomic replace)
# ---------------------------------------------------------------------------
def pipe_rgb_frames_to_ffmpeg(
    frames_nchw: torch.Tensor,
    cmd: list[str],
    *,
    chunk_frames: int = 16,
    timeout: float = 600.0,
) -> tuple[int, str]:
    """Stream `[T, 3, H, W]` float frames in small chunks as raw RGB24 into *cmd* (`ffmpeg`).

    Avoids materializing a full-video uint8 copy plus `tobytes()` duplicate in host RAM.
    """
    frames = all_decoded_frames_nchw(frames_nchw, as_float=False)
    n_frames = int(frames.shape[0])
    step = max(1, int(chunk_frames))

    proc = subprocess.Popen(
        cmd,
        stdin=subprocess.PIPE,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
    )
    try:
        assert proc.stdin is not None
        for i in range(0, n_frames, step):
            chunk = frames[i : i + step].permute(0, 2, 3, 1)
            arr = (
                chunk.to(dtype=torch.float32)
                .clamp(0.0, 1.0)
                .mul_(255.0)
                .round_()
                .to(torch.uint8)
                .cpu()
                .contiguous()
                .numpy()
            )
            try:
                proc.stdin.write(memoryview(arr))
            except BrokenPipeError:
                break
        try:
            proc.stdin.close()
        except OSError:
            pass
        proc.stdin = None
        _out, err = proc.communicate(timeout=timeout)
    except subprocess.TimeoutExpired:
        proc.kill()
        proc.communicate()
        raise RuntimeError(f"ffmpeg timed out after {int(timeout)}s") from None
    except BaseException:
        if proc.stdin is not None:
            try:
                proc.stdin.close()
            except OSError:
                pass
            proc.stdin = None
        proc.kill()
        proc.communicate()
        raise
    return int(proc.returncode), (err or b"").decode("utf-8", errors="replace").strip()


def encode_video_mp4(
    frames_nchw: torch.Tensor,
    path: Path,
    *,
    fps: float = 24.0,
    audio_wav: torch.Tensor | None = None,
    audio_sr: int = 32000,
    crf: int = 16,
    timeout: float = 600.0,
) -> dict[str, Any]:
    """Encode `[T, 3, H, W]` float frames (+ optional `[C, L]` audio) into a faststart H.264 MP4."""
    frames = all_decoded_frames_nchw(frames_nchw, as_float=False)
    n_frames, _, h, w = (int(d) for d in frames.shape)
    if n_frames <= 0:
        raise ValueError("encode_video_mp4 received zero frames")
    fps_val = float(fps) if (math.isfinite(fps) and fps > 0) else 24.0

    path.parent.mkdir(parents=True, exist_ok=True)
    tmp_mp4 = path.with_name(f".{path.name}.tmp.{os.getpid()}.mp4")
    tmp_wav: Path | None = None
    has_audio = audio_wav is not None and audio_wav.numel() > 0

    ffmpeg_bin = shutil.which("ffmpeg")
    if not ffmpeg_bin:
        raise RuntimeError("ffmpeg not found in PATH; cannot encode comparison MP4 video")

    try:
        cmd: list[str] = [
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
            f"{fps_val:.6g}",
            "-i",
            "pipe:0",
        ]
        if has_audio and audio_wav is not None:
            fd, wav_name = tempfile.mkstemp(prefix="ditquant-aud-", suffix=".wav")
            os.close(fd)
            tmp_wav = Path(wav_name)
            write_wav_pcm16(audio_wav, audio_sr, tmp_wav)
            cmd += ["-i", str(tmp_wav)]

        vf_parts: list[str] = []
        if (w % 2) != 0 or (h % 2) != 0:
            vf_parts.append("pad=ceil(iw/2)*2:ceil(ih/2)*2")
        if vf_parts:
            cmd += ["-vf", ",".join(vf_parts)]

        cmd += [
            "-c:v",
            "libx264",
            "-preset",
            "fast",
            "-crf",
            str(int(crf)),
            "-pix_fmt",
            "yuv420p",
            "-movflags",
            "+faststart",
        ]
        if has_audio:
            cmd += ["-c:a", "aac", "-b:a", "256k", "-shortest"]
        else:
            cmd += ["-an"]
        cmd.append(str(tmp_mp4))

        rc, err_txt = pipe_rgb_frames_to_ffmpeg(frames, cmd, timeout=timeout)
        if rc != 0 or not is_valid_mp4_file(tmp_mp4):
            raise RuntimeError(f"ffmpeg failed (exit {rc}): {err_txt[:400]}")
        os.replace(tmp_mp4, path)
    finally:
        if tmp_mp4.exists():
            try:
                tmp_mp4.unlink()
            except OSError:
                pass
        if tmp_wav is not None and tmp_wav.exists():
            try:
                tmp_wav.unlink()
            except OSError:
                pass

    return {
        "fps": round(fps_val, 3),
        "frames": n_frames,
        "width": w,
        "height": h,
        "duration": round(n_frames / fps_val, 3),
        "has_audio": bool(has_audio),
    }


# ---------------------------------------------------------------------------
# Stage 3: Temporal Video Consistency & Audio Signal Quality Metrics
# ---------------------------------------------------------------------------
@torch.inference_mode()
def temporal_video_metrics(
    ref_frames: torch.Tensor,
    cand_frames: torch.Tensor,
    *,
    chunk_frames: int = 16,
) -> dict[str, float]:
    """Compare consecutive frame-to-frame temporal deltas `(I[t+1] - I[t])` across a full video.

    Catches temporal flicker, shimmer, and motion divergence missed by per-frame spatial metrics.
    When `T >= 3`, starts from frame 1 so any I2V/Ref2V anchor at frame 0 does not dilute errors.
    Processes in overlapping chunks to keep peak host/device RAM bounded (<80 MiB even at 120f).
    """
    a = all_decoded_frames_nchw(ref_frames, as_float=False)
    b = all_decoded_frames_nchw(cand_frames, as_float=False)
    t_len = min(int(a.shape[0]), int(b.shape[0]))
    if t_len < 2:
        return {}
    start = 1 if t_len >= 3 else 0
    if t_len - start < 2:
        return {}

    step = max(1, int(chunk_frames))
    sum_abs = 0.0
    sum_sq = 0.0
    n_elems = 0
    dev = a.device
    for i in range(start, t_len - 1, step):
        end = min(t_len, i + step + 1)
        ca = a[i:end].to(device=dev, dtype=torch.float32).clamp(0.0, 1.0)
        cb = b[i:end].to(device=dev, dtype=torch.float32).clamp(0.0, 1.0)
        diff = (cb[1:] - cb[:-1]) - (ca[1:] - ca[:-1])
        sum_abs += float(diff.abs().sum().item())
        sum_sq += float(diff.pow(2).sum().item())
        n_elems += int(diff.numel())
    if n_elems <= 0:
        return {}
    temp_err = sum_abs / n_elems
    mse = sum_sq / n_elems
    temp_psnr = 99.0 if mse <= 0.0 else float(-10.0 * math.log10(max(mse, 1e-30)))
    return {
        "px_temp_err": temp_err,
        "px_temp_psnr": temp_psnr,
    }


@torch.inference_mode()
def audio_waveform_metrics(
    ref_wav: torch.Tensor,
    cand_wav: torch.Tensor,
    *,
    device: torch.device | str | None = None,
) -> dict[str, float]:
    """Compute perceptual & waveform fidelity between candidate and reference decoded audio `[C, L]`."""
    a = ref_wav.detach().float()
    b = cand_wav.detach().float()
    if a.ndim == 1:
        a = a.unsqueeze(0)
    if b.ndim == 1:
        b = b.unsqueeze(0)
    c = min(int(a.shape[0]), int(b.shape[0]))
    length = min(int(a.shape[-1]), int(b.shape[-1]))
    if c <= 0 or length < 64:
        return {}
    dev = torch.device(device) if device is not None else a.device
    a = a[:c, :length].to(dev)
    b = b[:c, :length].to(dev)

    # 1. Waveform SNR (dB)
    sig_pow = float(a.double().pow(2).sum().item())
    err_pow = float((b.double() - a.double()).pow(2).sum().item())
    if err_pow <= 0.0:
        snr_db = 99.0
    elif sig_pow <= 1e-18:
        snr_db = 0.0
    else:
        snr_db = float(max(-60.0, min(99.0, 10.0 * math.log10(sig_pow / max(err_pow, 1e-30)))))

    # 2. Multi-resolution Log-STFT Magnitude L1 & Cosine (timbre / speech / music fidelity)
    fft_sizes = [n for n in (512, 1024, 2048) if n <= length]
    if not fft_sizes:
        fft_sizes = [max(64, 1 << (length.bit_length() - 1))]
    l1_vals: list[float] = []
    cos_vals: list[float] = []
    eps = 1e-3
    for n_fft in fft_sizes:
        hop = max(1, n_fft // 4)
        win = torch.hann_window(n_fft, device=dev, dtype=torch.float32)
        sa = torch.stft(a, n_fft=n_fft, hop_length=hop, window=win, return_complex=True).abs()
        sb = torch.stft(b, n_fft=n_fft, hop_length=hop, window=win, return_complex=True).abs()
        la = torch.log(sa + eps)
        lb = torch.log(sb + eps)
        l1_vals.append(float((lb - la).abs().mean().item()))
        # Use log1p(|STFT|) for spectral cosine so silent bins (0) do not bias cosine with -log(eps).
        fa = torch.log1p(sa).reshape(-1).double()
        fb = torch.log1p(sb).reshape(-1).double()
        denom = float((fa.norm() * fb.norm()).item())
        cos_vals.append(float((fa * fb).sum().item() / denom) if denom > 1e-12 else 1.0)

    return {
        "aud_snr_db": snr_db,
        "aud_stft_l1": float(sum(l1_vals) / len(l1_vals)),
        "aud_cos": float(sum(cos_vals) / len(cos_vals)),
    }
