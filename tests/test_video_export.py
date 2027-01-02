"""Tests for composite video / Animated WebP export (`tools/export_video.py` & WebUI API)."""
from __future__ import annotations

import base64
import json
import shutil
import struct
import subprocess
import urllib.error
import urllib.request
import zlib
from pathlib import Path
from types import SimpleNamespace

import pytest

from tools import export_video as ev
from webui import server as webui_server
from webui.services.env import BridgeConfig
from webui.services.runs import export_compare_video


def _make_tiny_png(w: int, h: int, rgb: tuple[int, int, int] = (255, 255, 255)) -> bytes:
    """Build a minimal valid RGB PNG byte string using stdlib zlib only."""
    row = b"\x00" + bytes(rgb) * w
    raw = row * h

    def chunk(tag: bytes, data: bytes) -> bytes:
        crc = zlib.crc32(tag + data) & 0xFFFFFFFF
        return struct.pack(">I", len(data)) + tag + data + struct.pack(">I", crc)

    ihdr = struct.pack(">IIBBBBB", w, h, 8, 2, 0, 0, 0)
    return (
        b"\x89PNG\r\n\x1a\n"
        + chunk(b"IHDR", ihdr)
        + chunk(b"IDAT", zlib.compress(raw))
        + chunk(b"IEND", b"")
    )


def _make_test_mp4(path: Path, color: str = "blue", w: int = 64, h: int = 64, with_audio: bool = True) -> None:
    ffmpeg = shutil.which("ffmpeg")
    assert ffmpeg is not None
    cmd = [
        ffmpeg, "-y", "-loglevel", "error",
        "-f", "lavfi", "-i", f"color=c={color}:s={w}x{h}:d=0.5:r=24",
    ]
    if with_audio:
        cmd.extend(["-f", "lavfi", "-i", "sine=frequency=440:duration=0.5:sample_rate=32000"])
    cmd.extend(["-c:v", "libx264", "-preset", "ultrafast", "-pix_fmt", "yuv420p"])
    if with_audio:
        cmd.extend(["-c:a", "aac", "-shortest"])
    cmd.append(str(path))
    subprocess.run(cmd, check=True)


def test_resolve_sample_key_and_sha16():
    res = {
        "models": [
            {"name": "orig", "sha16": "a32572fb90b5508b"},
            {"name": "cand", "sha16": "200b3061bc2e5c75"},
        ],
        "videos": {
            "orig": {"anime-00": {"file": "a32572fb90b5508b/images/dac50052__fd9dd5e04109__s020.mp4", "fps": 24.0}},
        },
        "images": {
            "cand": {"anime-00": ["200b3061bc2e5c75/images/fd21b386__fd9dd5e04109__s020__f008.png"]},
        },
    }
    assert ev.resolve_model_sha16(res, "orig") == "a32572fb90b5508b"
    assert ev.resolve_model_sha16(res, "cand") == "200b3061bc2e5c75"
    assert ev.resolve_sample_key(res, "orig", "anime-00") == "fd9dd5e04109"
    assert ev.resolve_sample_key(res, "cand", "anime-00") == "fd9dd5e04109"


def test_build_ffmpeg_cmd_options(tmp_path: Path):
    clips = [tmp_path / "a.mp4", tmp_path / "b.mp4"]
    for c in clips:
        c.write_bytes(b"")
    cmd_mp4 = ev.build_ffmpeg_composite_cmd(
        ffmpeg_bin="ffmpeg",
        model_clips=clips,
        out_path=Path("/tmp/out.mp4"),
        fmt="mp4",
        tile_w=512,
        tile_h=768,
        gap=4,
        src_fps=24.0,
        diff=True,
        ref_idx=0,
        audio_clip=clips[1],
    )
    assert "libx264" in cmd_mp4
    assert "+faststart" in cmd_mp4
    assert "1:a?" in cmd_mp4
    flt = cmd_mp4[cmd_mp4.index("-filter_complex") + 1]
    assert "blend=all_mode=difference" in flt
    assert "lutrgb=" in flt
    assert "pad=ceil(iw/2)*2:ceil(ih/2)*2" in flt

    cmd_webp = ev.build_ffmpeg_composite_cmd(
        ffmpeg_bin="ffmpeg",
        model_clips=clips,
        out_path=Path("/tmp/out.webp"),
        fmt="webp",
        tile_w=512,
        tile_h=768,
        gap=4,
        src_fps=24.0,
        webp_fps=12.0,
        diff=False,
    )
    assert "libwebp_anim" in cmd_webp
    assert "-an" in cmd_webp
    assert "0" == cmd_webp[cmd_webp.index("-lossless") + 1]
    flt_w = cmd_webp[cmd_webp.index("-filter_complex") + 1]
    assert "fps=12" in flt_w


@pytest.mark.skipif(shutil.which("ffmpeg") is None, reason="ffmpeg not installed")
def test_export_compare_video_mp4_and_webp_with_diff(tmp_path: Path):
    cache_dir = tmp_path / "output" / "compare_cache"
    results_dir = tmp_path / "output" / "results"
    (cache_dir / "1111111111111111" / "images").mkdir(parents=True)
    (cache_dir / "2222222222222222" / "images").mkdir(parents=True)
    results_dir.mkdir(parents=True)

    rel_a = "1111111111111111/images/v1__abcdef012345__s020.mp4"
    rel_b = "2222222222222222/images/v1__abcdef012345__s020.mp4"
    _make_test_mp4(cache_dir / rel_a, color="blue", w=64, h=64, with_audio=True)
    _make_test_mp4(cache_dir / rel_b, color="red", w=64, h=64, with_audio=True)

    run_obj = {
        "reference": "orig",
        "models": [
            {"name": "orig", "sha16": "1111111111111111"},
            {"name": "cand", "sha16": "2222222222222222"},
        ],
        "videos": {
            "orig": {"s0": {"file": rel_a, "fps": 24.0, "frames": 12, "width": 64, "height": 64, "has_audio": True}},
            "cand": {"s0": {"file": rel_b, "fps": 24.0, "frames": 12, "width": 64, "height": 64, "has_audio": True}},
        },
        "compare_config": {"steps": 20},
    }
    (results_dir / "test_run.json").write_text(json.dumps(run_obj), encoding="utf-8")

    cfg = BridgeConfig(
        repo_root=Path(__file__).resolve().parent.parent,
        models_dir=tmp_path,
        results_dir=results_dir,
        compare_cache_dir=cache_dir,
    )
    hdr_b64 = "data:image/png;base64," + base64.b64encode(_make_tiny_png(132, 24)).decode("ascii")
    dhdr_b64 = "data:image/png;base64," + base64.b64encode(_make_tiny_png(132, 16)).decode("ascii")
    rinfo_b64 = "data:image/png;base64," + base64.b64encode(_make_tiny_png(64, 64)).decode("ascii")

    # 1. H.264 MP4 with 5x diff + audio
    data, ctype, fname, err, status = export_compare_video(cfg, {
        "run": "test_run",
        "sample": "s0",
        "step": 20,
        "scope": "ab",
        "format": "mp4",
        "models": ["orig", "cand"],
        "diff": True,
        "audio_model": "cand",
        "tile_w": 64,
        "tile_h": 64,
        "gap": 4,
        "header_png_b64": hdr_b64,
        "diff_header_png_b64": dhdr_b64,
        "ref_info_png_b64": rinfo_b64,
    })
    assert status == 200 and err is None
    assert ctype == "video/mp4"
    assert fname and fname.endswith("_diff5x.mp4")
    assert data is not None and len(data) > 512 and data[4:8] == b"ftyp"

    # 2. Lossy Animated WebP @ 12fps
    wdata, wtype, wfname, werr, wstatus = export_compare_video(cfg, {
        "run": "test_run",
        "sample": "s0",
        "step": 20,
        "scope": "ab",
        "format": "webp",
        "webp_fps": 12,
        "models": ["orig", "cand"],
        "diff": False,
        "tile_w": 64,
        "tile_h": 64,
        "gap": 4,
        "header_png_b64": hdr_b64,
    })
    assert wstatus == 200 and werr is None
    assert wtype == "image/webp"
    assert wfname and wfname.endswith("_12fps.webp")
    assert wdata is not None and wdata[:4] == b"RIFF" and wdata[8:12] == b"WEBP"


@pytest.mark.skipif(shutil.which("ffmpeg") is None, reason="ffmpeg not installed")
def test_export_compare_video_multirow_grid_mp4_and_webp(tmp_path: Path):
    """Multi-row grid (3 models in 2x2 with 1 blank trailing cell + per-row headers) encodes cleanly."""
    cache_dir = tmp_path / "output" / "compare_cache"
    results_dir = tmp_path / "output" / "results"
    results_dir.mkdir(parents=True)
    shas = ["1111111111111111", "2222222222222222", "3333333333333333"]
    names = ["orig", "m1", "m2"]
    colors = ["blue", "red", "green"]
    videos: dict[str, dict] = {}
    models_meta = []
    for sha, nm, col in zip(shas, names, colors, strict=True):
        (cache_dir / sha / "images").mkdir(parents=True)
        rel = f"{sha}/images/v1__abcdef012345__s020.mp4"
        _make_test_mp4(cache_dir / rel, color=col, w=80, h=48, with_audio=True)
        videos[nm] = {"s0": {"file": rel, "fps": 24.0, "frames": 12, "width": 80, "height": 48, "has_audio": True}}
        models_meta.append({"name": nm, "sha16": sha})

    run_obj = {"reference": "orig", "models": models_meta, "videos": videos, "compare_config": {"steps": 20}}
    (results_dir / "grid_run.json").write_text(json.dumps(run_obj), encoding="utf-8")

    cfg = BridgeConfig(
        repo_root=Path(__file__).resolve().parent.parent,
        models_dir=tmp_path,
        results_dir=results_dir,
        compare_cache_dir=cache_dir,
    )
    # 2x2 grid: total_w = 2*80 + 4 = 164; each row hdr = 20px, video = 48px, gap between rows = 4px
    # Expected total_h = (20 + 48) + 4 + (20 + 48) = 140
    row_hdrs = [
        "data:image/png;base64," + base64.b64encode(_make_tiny_png(164, 20)).decode("ascii"),
        "data:image/png;base64," + base64.b64encode(_make_tiny_png(164, 20)).decode("ascii"),
    ]
    data, ctype, _fname, err, status = export_compare_video(cfg, {
        "run": "grid_run",
        "sample": "s0",
        "step": 20,
        "scope": "all",
        "format": "mp4",
        "models": names,
        "diff": False,
        "audio_model": "orig",
        "tile_w": 80,
        "tile_h": 48,
        "gap": 4,
        "cols": 2,
        "row_header_pngs_b64": row_hdrs,
    })
    assert status == 200 and err is None and ctype == "video/mp4"
    assert data is not None and data[4:8] == b"ftyp"

    ffprobe = shutil.which("ffprobe")
    if ffprobe:
        out_mp4 = tmp_path / "grid.mp4"
        out_mp4.write_bytes(data)
        probe = json.loads(subprocess.check_output([
            ffprobe, "-v", "error", "-show_streams", "-of", "json", str(out_mp4)
        ], text=True))
        vstream = next(s for s in probe["streams"] if s["codec_type"] == "video")
        assert (vstream["width"], vstream["height"]) == (164, 140)

    wdata, wtype, _wfname, werr, wstatus = export_compare_video(cfg, {
        "run": "grid_run",
        "sample": "s0",
        "step": 20,
        "scope": "all",
        "format": "webp",
        "webp_fps": 12,
        "models": names,
        "diff": False,
        "tile_w": 80,
        "tile_h": 48,
        "gap": 4,
        "cols": 2,
        "row_header_pngs_b64": row_hdrs,
    })
    assert wstatus == 200 and werr is None and wtype == "image/webp"
    assert wdata is not None and wdata[:4] == b"RIFF" and wdata[8:12] == b"WEBP"


def test_export_video_endpoint_409_when_latent_and_gpu_job_running(tmp_path: Path, monkeypatch):
    srv = webui_server.ThreadingHTTPServer(("127.0.0.1", 0), webui_server.Handler)
    port = srv.server_address[1]
    import threading

    t = threading.Thread(target=srv.serve_forever, daemon=True)
    t.start()
    monkeypatch.setattr(
        webui_server,
        "JOBS",
        SimpleNamespace(current=SimpleNamespace(status="running", kind="compare")),
    )
    try:
        req = urllib.request.Request(
            f"http://127.0.0.1:{port}/api/compare/export-video",
            data=json.dumps({
                "run": "r",
                "sample": "s0",
                "format": "mp4",
                "models": ["orig", "cand"],
                "tile_w": 64,
                "tile_h": 64,
                "from_latent": True,
            }).encode("utf-8"),
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        with pytest.raises(urllib.error.HTTPError) as exc:
            urllib.request.urlopen(req)
        assert exc.value.code == 409
    finally:
        srv.shutdown()
        srv.server_close()
