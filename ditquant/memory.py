"""Memory estimates, warnings and peak measurements for a quantization run.

The estimate reads only the safetensors header and the config: it is a guide
(most formulas are conservative bounds), never a gate. Warnings are returned
as strings and the pipeline prints them without stopping. The peak tracker
reads what PyTorch and the OS actually reported.

Only the standard library is imported at module level (torch and the rest are
imported lazily) so `ditquant.cli` keeps working without torch for --help.
"""
from __future__ import annotations

import importlib.util
import os
import sys
from dataclasses import dataclass, field
from pathlib import Path

GIB = 1 << 30

#: safetensors dtypes the pipeline quantizes (QUANT_DTYPES: bf16/fp16/fp32)
_QUANT_DTYPES = frozenset({"BF16", "F16", "F32"})

#: Conservative phase-1 Hessian factorization VRAM per K^2 element:
#: flip-Cholesky + in-place solve_triangular measures ~13*K^2 in fp32 (default
#: for bf16/fp16 weights) and ~24*K^2 in fp64 (for fp32 weights or
#: compute_dtype=fp32), plus H/Hr headroom.
PHASE1_BYTES_PER_K2 = 20
PHASE1_FP64_BYTES_PER_K2 = 28


def _gib(v: int | None) -> float | None:
    return None if v is None else round(v / GIB, 2)


@dataclass(frozen=True)
class HardwareMem:
    """Free/total VRAM and available/total physical RAM, in bytes."""

    vram_free: int | None = None
    vram_total: int | None = None
    ram_avail: int | None = None
    ram_total: int | None = None
    gpu_name: str | None = None

    def as_dict(self) -> dict:
        return {
            "vram_free_gib": _gib(self.vram_free),
            "vram_total_gib": _gib(self.vram_total),
            "ram_avail_gib": _gib(self.ram_avail),
            "ram_total_gib": _gib(self.ram_total),
            "vram_free_bytes": self.vram_free,
            "vram_total_bytes": self.vram_total,
            "ram_avail_bytes": self.ram_avail,
            "ram_total_bytes": self.ram_total,
            "gpu_name": self.gpu_name,
        }


@dataclass
class MemoryEstimate:
    mode: str
    vram_est: int
    ram_est: int
    model_bytes: int = 0
    k_max: int = 0
    sum_k2: int = 0
    n_passes: int = 1
    notes: list[str] = field(default_factory=list)

    def as_dict(self) -> dict:
        return {
            "mode": self.mode,
            "vram_est_gib": _gib(self.vram_est),
            "ram_est_gib": _gib(self.ram_est),
            "model_gib": _gib(self.model_bytes),
            "vram_est_bytes": self.vram_est,
            "ram_est_bytes": self.ram_est,
            "model_bytes": self.model_bytes,
            "k_max": self.k_max,
            "sum_k2": self.sum_k2,
            "n_passes": self.n_passes,
            "notes": list(self.notes),
        }


# -- host RAM / VRAM probing ---------------------------------------------------


def _proc_meminfo() -> tuple[int, int] | None:
    """(MemAvailable, MemTotal) from /proc/meminfo, or None off Linux.

    Preferred over sysconf: SC_AVPHYS_PAGES leaves page cache out and
    under-reports available memory, which would warn when nothing is wrong.
    """
    try:
        avail = total = None
        with open("/proc/meminfo", encoding="ascii") as f:
            for line in f:
                if line.startswith("MemAvailable:"):
                    avail = int(line.split()[1]) * 1024
                elif line.startswith("MemTotal:"):
                    total = int(line.split()[1]) * 1024
        if avail is not None and total is not None:
            return avail, total
    except OSError:
        pass
    return None


def _windows_ram() -> tuple[int, int] | None:
    try:
        import ctypes

        class _MemStatus(ctypes.Structure):
            _fields_ = [
                ("dwLength", ctypes.c_ulong),
                ("dwMemoryLoad", ctypes.c_ulong),
                ("ullTotalPhys", ctypes.c_ulonglong),
                ("ullAvailPhys", ctypes.c_ulonglong),
                ("ullTotalPageFile", ctypes.c_ulonglong),
                ("ullAvailPageFile", ctypes.c_ulonglong),
                ("ullTotalVirtual", ctypes.c_ulonglong),
                ("ullAvailVirtual", ctypes.c_ulonglong),
                ("ullAvailExtendedVirtual", ctypes.c_ulonglong),
            ]

        st = _MemStatus()
        st.dwLength = ctypes.sizeof(st)
        k32 = ctypes.WinDLL("kernel32", use_last_error=True)
        fn = k32.GlobalMemoryStatusEx
        fn.argtypes = [ctypes.POINTER(_MemStatus)]
        fn.restype = ctypes.c_int
        if fn(ctypes.byref(st)):
            return int(st.ullAvailPhys), int(st.ullTotalPhys)
    except Exception:
        pass
    return None


def _sysconf_ram() -> tuple[int, int] | None:
    try:
        page = int(os.sysconf("SC_PAGE_SIZE"))
        return int(os.sysconf("SC_AVPHYS_PAGES")) * page, int(os.sysconf("SC_PHYS_PAGES")) * page
    except (AttributeError, ValueError, OSError):
        return None


def _host_ram() -> tuple[int | None, int | None]:
    got = _proc_meminfo()
    if got is not None:
        return got
    if sys.platform == "win32":
        got = _windows_ram()
        return got if got is not None else (None, None)
    got = _sysconf_ram()
    return got if got is not None else (None, None)


def host_ram_available() -> int | None:
    """Available physical RAM in bytes; no CUDA query (for callers that only need RAM)."""
    return _host_ram()[0]


def probe_hardware() -> HardwareMem:
    """Free/total VRAM (CUDA, when available) and physical RAM, best effort."""
    vram_free = vram_total = None
    gpu_name = None
    try:
        import torch

        if torch.cuda.is_available():
            free, total = torch.cuda.mem_get_info()
            vram_free, vram_total = int(free), int(total)
            gpu_name = str(torch.cuda.get_device_name(0))
    except Exception:
        pass
    ram_avail, ram_total = _host_ram()
    return HardwareMem(vram_free, vram_total, ram_avail, ram_total, gpu_name)


# -- peak tracker ----------------------------------------------------------------


def _peak_rss() -> int | None:
    """Peak resident set size of this process in bytes, or None."""
    if sys.platform == "win32":
        try:
            import ctypes

            class _Pmc(ctypes.Structure):
                _fields_ = [
                    ("cb", ctypes.c_ulong),
                    ("PageFaultCount", ctypes.c_ulong),
                    ("PeakWorkingSetSize", ctypes.c_size_t),
                    ("WorkingSetSize", ctypes.c_size_t),
                    ("QuotaPeakPagedPoolUsage", ctypes.c_size_t),
                    ("QuotaPagedPoolUsage", ctypes.c_size_t),
                    ("QuotaPeakNonPagedPoolUsage", ctypes.c_size_t),
                    ("QuotaNonPagedPoolUsage", ctypes.c_size_t),
                    ("PagefileUsage", ctypes.c_size_t),
                    ("PeakPagefileUsage", ctypes.c_size_t),
                ]

            pmc = _Pmc()
            pmc.cb = ctypes.sizeof(pmc)
            k32 = ctypes.WinDLL("kernel32", use_last_error=True)
            psapi = ctypes.WinDLL("psapi", use_last_error=True)
            k32.GetCurrentProcess.restype = ctypes.c_void_p
            psapi.GetProcessMemoryInfo.argtypes = [
                ctypes.c_void_p, ctypes.POINTER(_Pmc), ctypes.c_ulong,
            ]
            psapi.GetProcessMemoryInfo.restype = ctypes.c_int
            proc = k32.GetCurrentProcess()
            if psapi.GetProcessMemoryInfo(proc, ctypes.byref(pmc), pmc.cb):
                return int(pmc.PeakWorkingSetSize)
        except Exception:
            pass
        return None
    try:
        import resource

        rss = int(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss)
    except Exception:
        return None
    return rss if sys.platform == "darwin" else rss * 1024  # Linux reports KiB


class PeakTracker:
    """Peak VRAM (PyTorch allocator stats) and peak RSS of this process.

    `reset()` restarts the CUDA peak counters so a phase can be measured on its
    own; the RSS peak is a process-lifetime high-water mark and cannot reset.
    """

    def __init__(self):
        self._torch = None
        self._cuda = False
        try:
            import torch

            self._torch = torch
            self._cuda = bool(torch.cuda.is_available())
        except Exception:
            pass
        self.reset()

    def reset(self) -> None:
        if self._cuda:
            try:
                self._torch.cuda.reset_peak_memory_stats()
            except Exception:
                pass

    def vram(self) -> tuple[int | None, int | None]:
        """(peak allocated, peak reserved) bytes since the last reset."""
        if not self._cuda:
            return None, None
        try:
            t = self._torch
            return int(t.cuda.max_memory_allocated()), int(t.cuda.max_memory_reserved())
        except Exception:
            return None, None

    def ram(self) -> int | None:
        return _peak_rss()

    def snapshot(self) -> dict:
        alloc, reserved = self.vram()
        return {"vram_alloc": alloc, "vram_reserved": reserved, "ram_peak": self.ram()}


# -- estimate ------------------------------------------------------------------


def _read_json_header(path: str | Path) -> dict:
    """The safetensors JSON header (tensors + __metadata__), stdlib only."""
    from .safetensors_meta import read_safetensors_header

    hdr, _ = read_safetensors_header(path)
    return hdr


def safetensors_metadata(path: str | Path) -> dict:
    """The `__metadata__` mapping of a safetensors file ({} when absent)."""
    try:
        meta = _read_json_header(path).get("__metadata__")
    except (OSError, ValueError):
        return {}
    return meta if isinstance(meta, dict) else {}


def _read_header(path: str | Path) -> dict[str, tuple[str, tuple[int, ...], int]]:
    """safetensors header only: tensor name -> (dtype, shape, nbytes)."""
    header = _read_json_header(path)
    out: dict[str, tuple[str, tuple[int, ...], int]] = {}
    for name, info in header.items():
        if name == "__metadata__" or not isinstance(info, dict):
            continue
        start, end = info.get("data_offsets", (0, 0))
        out[name] = (
            str(info.get("dtype", "")),
            tuple(int(v) for v in info.get("shape", ())),
            int(end) - int(start),
        )
    return out


def _activation_margin(resolution: int, frames: int | None = None) -> int:
    """VRAM headroom for the sampling pass: 2 GiB at 1024 px (1f), scaling with video latent frames."""
    from .timing import video_latent_frames_approx

    try:
        res = float(resolution)
    except (TypeError, ValueError):
        res = 1024.0
    t_lat = video_latent_frames_approx(frames)
    # 0.5 GiB fixed workspace + 1.5 GiB spatial-temporal activation term (= 2.0 GiB at 1024px image).
    return int(max(GIB, int(0.5 * GIB) + int(1.5 * GIB * ((res / 1024.0) ** 2) * t_lat)))


def _block_key(layer: str) -> str:
    from .selection import block_of

    return block_of(layer) or "~" + layer


def _clip_bytes(cfg) -> int:
    """Size of the configured CLIP text encoder file in bytes, or 0 if unset/unresolvable."""
    from . import paths as pathsmod
    from .config import calibration_settings

    cal = calibration_settings(cfg)
    clip = cal.get("clip") or {}
    path = clip.get("path") if isinstance(clip, dict) else None
    if not path:
        return 0
    try:
        resolved = pathsmod.resolve_model(
            path, pathsmod.comfyui_root(), "clip", cal.get("folders")
        )
        return int(Path(resolved).stat().st_size)
    except (FileNotFoundError, OSError):
        return 0


def _awq_host_bytes(shapes: dict[str, tuple[int, ...]], awq_cfg: dict) -> int:
    """Deduplicated CPU RAM held by `AWQCollector` during calibration."""
    if not shapes:
        return 0
    from .ptq.dedup import sibling_units

    rows = max(1, int(awq_cfg.get("max_calls", 16))) * max(
        1, int(awq_cfg.get("tokens_per_step", 32))
    )
    total = 0
    for unit in sibling_units(shapes):
        k = int(shapes[unit[0]][-1])
        # x_sub: [rows, k] bf16 (2 B) + act_scale & act_amax_ch: 2 * [k] fp32 (8 B)
        total += rows * k * 2 + k * 8
    return total


def _awq_streaming_host_bytes(shapes: dict[str, tuple[int, ...]], awq_cfg: dict) -> int:
    """Peak CPU RAM held by cold-streaming `AWQBundle` (1 canonical owner + scalar amax cache)."""
    if not shapes:
        return 0
    rows = max(1, int(awq_cfg.get("max_calls", 16))) * max(
        1, int(awq_cfg.get("tokens_per_step", 32))
    )
    k_max = max(int(s[-1]) for s in shapes.values())
    return rows * k_max * 2 + k_max * 8


def _cache_status(
    cfg,
    src: str,
    hessian_dir: str | None,
    awq_targets: dict[str, tuple[int, ...]] | None = None,
    in_targets: dict[str, tuple[int, ...]] | None = None,
) -> tuple[bool, bool, bool]:
    """Return `(hessian_hit, awq_hit, input_amax_hit)` computing identity at most once."""
    if not hessian_dir:
        return False, False, False
    try:
        from .config import calibration_settings
        from .ptq import calibration as calmod
        from .ptq import cumulative
        from .ptq.hessian import read_manifest

        cal = calibration_settings(cfg)
        identity = calmod.bundle_identity(cfg, src)
        hess_hit = False
        matched_meta: dict = {}
        exact = calmod.bundle_path(hessian_dir, identity)
        if exact.is_file():
            hess_hit = True
            matched_meta = read_manifest(exact)
        else:
            cum = cumulative.cumulative_path(hessian_dir, identity)
            if cum.is_file():
                meta = read_manifest(cum)
                covered = cumulative.covered(meta)
                if covered is not None and (
                    cumulative.missing_indices(covered, identity["prompt_hashes"]) == []
                ):
                    hess_hit = True
                    matched_meta = meta
        if not hess_hit and identity.get("hessian_block") is not None:
            proj = calmod.find_projectable_bundle(cfg, src, identity, hessian_dir)
            if proj is not None:
                hess_hit = True
                matched_meta = read_manifest(proj[0])

        awq_hit = False
        if awq_targets:
            awq_cfg = cal["awq"]
            awq_p = calmod.awq_cache_path(hessian_dir, identity, awq_cfg)
            if awq_p.is_file():
                awq_hit = calmod.verify_awq_cache(
                    read_manifest(awq_p), identity, awq_cfg, set(awq_targets)
                )

        in_amax_hit = False
        extra_in = set(in_targets or ()) - set(awq_targets or ())
        if extra_in and hess_hit:
            raw_amax = matched_meta.get("input_amax")
            if isinstance(raw_amax, dict):
                in_amax_hit = extra_in <= set(raw_amax)
        return hess_hit, awq_hit, in_amax_hit
    except Exception:
        return False, False, False


def _bundle_hit(cfg, src: str, hessian_dir: str | None) -> bool:
    """Whether this run's global Hessians are already in `hessian_dir`."""
    return _cache_status(cfg, src, hessian_dir)[0]


def estimate_memory(
    cfg, srcs, plan, *, hessian_dir: str | None = None,
    mode: str | None = None, per_block: int | None = None,
) -> MemoryEstimate:
    """Predict peak VRAM and host RAM for this run from headers and the config.

    Deterministic parts: tensor bytes from the safetensors header, the Hessian
    accumulators (4 * sum k^2 per pass, split like `calibration._passes`), the
    phase-1 Cholesky buffers (`PHASE1_BYTES_PER_K2 * k_max^2` for fp32 or
    `PHASE1_FP64_BYTES_PER_K2 * k_max^2` when fp64 factorization is selected),
    the triangle index cache (4 * k_max^2) and the output assembly buffer. The
    sampling pass gets a fixed activation margin by resolution; DynamicVRAM
    cannot be detected before ComfyUI loads, so weights are assumed resident
    (conservative).
    """
    from .config import calibration_settings
    from .selection import quantizable, rejected

    cal = calibration_settings(cfg)
    mode = str(mode or cal.get("mode", "global"))

    model_bytes = 0
    layers: dict[str, tuple[tuple[int, ...], str, int]] = {}
    for src in srcs:
        for name, (dtype, shape, nbytes) in _read_header(src).items():
            model_bytes += nbytes
            if name.endswith(".weight"):
                layers[name[: -len(".weight")]] = (shape, dtype, nbytes)

    targets: dict[str, tuple[int, ...]] = {}
    calibrated: dict[str, tuple[int, ...]] = {}
    awq_targets: dict[str, tuple[int, ...]] = {}
    in_targets: dict[str, tuple[int, ...]] = {}
    needs_delta = False
    for layer, (shape, dtype, _nbytes) in layers.items():
        if len(shape) != 2 or dtype not in _QUANT_DTYPES:
            continue
        qtype, ctx, named = plan.resolve(layer)
        if qtype is None or ctx is None:
            continue
        if quantizable(qtype, ctx, layer, shape, named) is not None:
            continue
        targets[layer] = shape
        if qtype.uses_awq(ctx):
            awq_targets[layer] = shape
        if qtype.input_scale_multiplier(ctx) is not None:
            in_targets[layer] = shape
        if ctx.algorithm != "rtn":
            calibrated[layer] = shape
            try:
                from .ptq import algo as algomod

                if "delta" in algomod.get(ctx.algorithm).needs:
                    needs_delta = True
            except Exception:
                needs_delta = needs_delta or ctx.algorithm == "gptaq"

    max_layer_bytes = max((layers[layer][2] for layer in targets), default=0)
    k_max = max((shape[-1] for shape in targets.values()), default=0)
    # Streaming safetensors writer + cold reader hold at most a few layers in
    # flight instead of buffering the entire output model in Host RAM.
    stream_buf = min(model_bytes, max(max_layer_bytes, 1) * 3) if model_bytes else 0

    try:
        import torch

        from .ptq import comfy_env as envmod
        from .ptq import hooks as hooksmod

        if "comfy.memory_management" in sys.modules:
            dynamic = bool(hooksmod._dynamic_vram())
        else:
            dynamic = bool(
                torch.cuda.is_available()
                and not envmod._dynamic_vram_disabled()
                and importlib.util.find_spec("comfy_aimdo") is not None
            )
    except Exception:
        dynamic = False
    from .safetensors_meta import effective_resolution_stats, format_resolution_display
    from .timing import video_latent_frames_approx

    raw_res = cal.get("resolution", 1024)
    raw_ratios = cal.get("aspect_ratios")
    raw_mult = cal.get("resolution_multiple")
    raw_frames = cal.get("frames")
    t_lat = video_latent_frames_approx(raw_frames)
    resolution, mean_res, _buckets = effective_resolution_stats(raw_res, raw_ratios, multiple=raw_mult)
    res_disp = format_resolution_display(raw_res, raw_ratios, multiple=raw_mult)
    if raw_frames is not None:
        res_disp = f"{res_disp} · {int(raw_frames)}f"
    margin = _activation_margin(resolution, frames=raw_frames)
    base_layers = {
        layer: shape
        for layer, (shape, _dtype, _n) in layers.items()
        if len(shape) == 2 and rejected(layer, shape) is None
    }

    if not calibrated:
        if not awq_targets and not in_targets:
            return MemoryEstimate(
                mode="rtn",
                vram_est=max_layer_bytes * 4,
                ram_est=stream_buf,
                model_bytes=model_bytes,
                k_max=k_max,
                sum_k2=0,
                n_passes=1,
                notes=["no Hessian: RTN streaming buffers only"],
            )
        notes = []
        _, awq_cached, _ = _cache_status(cfg, srcs[0], hessian_dir, awq_targets, in_targets)
        need_awq_pass = bool(awq_targets) and not awq_cached
        need_in_pass = bool(set(in_targets) - set(awq_targets))
        awq_shapes = (
            {**base_layers, **awq_targets}
            if (need_awq_pass and hessian_dir)
            else awq_targets
        )
        awq_ram = (
            _awq_streaming_host_bytes(awq_targets, cal["awq"])
            if (awq_targets and awq_cached)
            else (_awq_host_bytes(awq_shapes, cal["awq"]) if awq_targets else 0)
        )
        vram_est = max_layer_bytes * 4
        if need_awq_pass or need_in_pass:
            clip_b = _clip_bytes(cfg)
            clip_vram = (clip_b + GIB) if clip_b else 0
            act_vram = max((0 if dynamic else model_bytes) + margin, clip_vram)
            vram_est = max(vram_est, act_vram)
            kind = "awq" if need_awq_pass else "input_scale"
            notes.append(f"{kind} calibration pass: ~{act_vram / GIB:.1f} GiB VRAM")
            if clip_b:
                notes.append(f"clip encoder ~{clip_b / GIB:.1f} GiB")
        elif awq_targets:
            notes.append(f"awq cache hit: streaming buffer {awq_ram / (1 << 20):.1f} MiB")
        if awq_ram and need_awq_pass:
            notes.append(f"awq stats host buffer {awq_ram / GIB:.1f} GiB")
        return MemoryEstimate(
            mode="rtn",
            vram_est=vram_est,
            ram_est=stream_buf + awq_ram,
            model_bytes=model_bytes,
            k_max=k_max,
            sum_k2=0,
            n_passes=1 if (need_awq_pass or need_in_pass) else 0,
            notes=notes,
        )

    notes: list[str] = []
    if not dynamic:
        notes.append(
            "weights assumed resident in VRAM (DynamicVRAM is not active before ComfyUI loads)"
        )
    notes.append(f"activation margin {margin / GIB:.1f} GiB at {res_disp}")

    compute_dtype = str(cal.get("compute_dtype", "auto"))
    has_fp32_cal = any(layers[layer][1] == "F32" for layer in calibrated)
    phase1_mult = (
        PHASE1_FP64_BYTES_PER_K2
        if (compute_dtype == "fp32" or (compute_dtype == "auto" and has_fp32_cal))
        else PHASE1_BYTES_PER_K2
    )

    try:
        from .ptq.dedup import estimate_hessian_gpu_bytes
        from .ptq.kernels import packed_tile_bytes, triton_available

        has_triton_gpu = triton_available("cuda")
    except Exception:
        has_triton_gpu = False
        packed_tile_bytes = None  # type: ignore[assignment]
        estimate_hessian_gpu_bytes = None  # type: ignore[assignment]

    hessian_block = cal.get("hessian_block") if mode == "global" else None

    def _acc_bytes(shapes_obj) -> int:
        if isinstance(shapes_obj, dict) and estimate_hessian_gpu_bytes is not None:
            return estimate_hessian_gpu_bytes(
                shapes_obj,
                packed=bool(has_triton_gpu and packed_tile_bytes is not None),
                dedup=True,
                hessian_block=hessian_block,
            )
        if hessian_block == "diag":
            from .ptq.block_diag import diag_bytes

            return sum(diag_bytes(s[-1]) for s in shapes_obj)
        if isinstance(hessian_block, int):
            from .ptq.block_diag import block_diag_dense_bytes, block_diag_tile_bytes

            return sum(
                (
                    block_diag_tile_bytes(s[-1], hessian_block)
                    if has_triton_gpu
                    else block_diag_dense_bytes(s[-1], hessian_block)
                )
                for s in shapes_obj
            )
        if has_triton_gpu and packed_tile_bytes is not None:
            return sum(packed_tile_bytes(s[-1]) for s in shapes_obj)
        return sum(4 * s[-1] * s[-1] for s in shapes_obj)

    if mode == "sequential":
        group_bytes: dict[str, int] = {}
        group_sum: dict[str, int] = {}
        group_k: dict[str, int] = {}
        for layer, shape in calibrated.items():
            key = _block_key(layer)
            group_sum[key] = group_sum.get(key, 0) + shape[-1] * shape[-1]
            group_bytes[key] = group_bytes.get(key, 0) + _acc_bytes([shape])
            group_k[key] = group_k.get(key, 0) + shape[-1]
        max_group = max(group_sum.values(), default=0)
        max_group_bytes = max(group_bytes.values(), default=0)
        sum_k2 = sum(group_sum.values())
        phase1 = phase1_mult * k_max * k_max
        clip_b = _clip_bytes(cfg)
        clip_vram = (clip_b + GIB) if clip_b else 0
        vram = max((0 if dynamic else model_bytes) + max_group_bytes + margin, phase1, clip_vram)
        if clip_b:
            notes.append(f"clip encoder ~{clip_b / GIB:.1f} GiB")
        # Packed FP32 triangles (2*K^2) for non-delta sequential blocks; 4*K^2 with dXXT.
        seq_hess_mult = 4 if needs_delta else 2
        ram = model_bytes + seq_hess_mult * max_group
        if awq_targets:
            by_blk: dict[str, dict[str, tuple[int, ...]]] = {}
            for layer, shape in awq_targets.items():
                by_blk.setdefault(_block_key(layer), {})[layer] = shape
            blk_awq_ram = max(
                (_awq_host_bytes(blk, cal["awq"]) for blk in by_blk.values()),
                default=0,
            )
            ram += blk_awq_ram
            notes.append(f"awq per-block stats buffer {blk_awq_ram / GIB:.2f} GiB")
        if needs_delta:
            per_block = per_block if per_block is not None else cal.get("per_block")
            if per_block is None:
                try:
                    from .ptq import inputs as inputsmod

                    per_block = len(inputsmod.calibration_prompts(cal))
                except Exception:
                    per_block = None
            if per_block:
                steps = int(cal.get("steps", 8))
                tokens = max(1, int(round(((mean_res // 16) ** 2) * t_lat)))
                # NativeCapture keeps native dtype (2 B for BF16/FP16, 4 B for FP32).
                elem_bytes = 4 if has_fp32_cal else 2
                cap_est = int(per_block) * steps * tokens * elem_bytes * max(group_k.values(), default=0)
                cap = int(float(cal.get("max_ram_gb", 8)) * GIB)
                ram += min(cap, cap_est)
                notes.append(
                    f"gptaq native capture ~{cap_est / GIB:.1f} GiB, capped at max_ram_gb "
                    f"{cap / GIB:.1f} GiB"
                )
        notes.append(f"{len(group_sum)} block group(s), largest sum k^2 = {max_group}")
        return MemoryEstimate(
            mode="sequential",
            vram_est=vram,
            ram_est=ram,
            model_bytes=model_bytes,
            k_max=k_max,
            sum_k2=sum_k2,
            n_passes=1,
            notes=notes,
        )

    # global
    base = base_layers
    extras = {layer: shape for layer, shape in calibrated.items() if layer not in base}
    sum_k2 = sum(s[-1] * s[-1] for s in base.values()) + sum(s[-1] * s[-1] for s in extras.values())
    k_max = max([k_max] + [s[-1] for s in base.values()] + [s[-1] for s in extras.values()])
    if hessian_block == "diag":
        # ConvRot promotes 1-D diag to 256x256 block-diagonal; unrotated stays O(K).
        eff_b = min(k_max, 256)
        n_blk_max = max(1, (k_max + 255) // 256)
        phase1 = phase1_mult * n_blk_max * eff_b * eff_b
        index_cache = 0
    elif isinstance(hessian_block, int):
        eff_b = min(k_max, hessian_block)
        n_blk_max = max(1, (k_max + hessian_block - 1) // hessian_block)
        phase1 = phase1_mult * n_blk_max * eff_b * eff_b
        index_cache = 0
    else:
        phase1 = phase1_mult * k_max * k_max
        # With Triton GPU unpack, Bundle transfers 1-D triangles straight to CUDA
        # without allocating the CPU int64 `_lower_index` table.
        index_cache = 0 if has_triton_gpu else 4 * k_max * k_max

    cached, awq_cached, in_amax_cached = _cache_status(
        cfg, srcs[0], hessian_dir, awq_targets, in_targets
    )
    need_awq_pass = bool(awq_targets) and not awq_cached
    need_in_pass = bool(set(in_targets) - set(awq_targets)) and cached and not in_amax_cached
    awq_shapes = (
        {**base, **awq_targets}
        if (need_awq_pass and hessian_dir)
        else awq_targets
    )
    awq_ram = (
        _awq_streaming_host_bytes(awq_targets, cal["awq"])
        if (awq_targets and awq_cached)
        else (_awq_host_bytes(awq_shapes, cal["awq"]) if awq_targets else 0)
    )

    n_passes = 0
    calib_vram = 0
    hess_host = 0
    runs_comfy = (not cached) or need_awq_pass or need_in_pass
    clip_b = _clip_bytes(cfg) if runs_comfy else 0
    clip_vram = (clip_b + GIB) if clip_b else 0

    if cached:
        notes.append("bundle cache hit: calibration excluded")
        if need_awq_pass or need_in_pass:
            act_vram = max((0 if dynamic else model_bytes) + margin, clip_vram)
            calib_vram = max(calib_vram, act_vram)
            kind = "awq" if need_awq_pass else "input_scale"
            notes.append(f"{kind} calibration pass (cache miss): ~{act_vram / GIB:.1f} GiB VRAM")
        elif awq_targets:
            notes.append(f"awq cache hit: streaming buffer {awq_ram / (1 << 20):.1f} MiB")
    else:
        base_acc = _acc_bytes(base)
        extra_acc = _acc_bytes(extras)
        pass_shapes = base if base else extras
        pass_acc = base_acc if base else extra_acc
        other_acc = extra_acc if base else 0
        streaming_hess = bool(hessian_dir)
        try:
            from .ptq import calibration as calmod

            groups = calmod._passes(
                pass_shapes, srcs[0], cal.get("groups"), lambda _m: None,
                reserve=0 if dynamic else model_bytes,
                dtype=str(cal.get("hessian_dtype", "fp32")),
                hessian_block=hessian_block,
                streaming=streaming_hess,
                dynamic=dynamic,
            )
            n_passes = max(1, len(groups))
        except Exception:
            n_passes = 1
        per_pass_bytes = max(pass_acc / n_passes if pass_acc else 0, other_acc)
        calib_vram = max((0 if dynamic else model_bytes) + per_pass_bytes + margin, clip_vram)
        # When `hessian_dir` is set, `_collect()` streams one layer at a time to
        # disk via `StreamingSafetensorsWriter`; otherwise `finish_packed` holds
        # all 1-D lower triangles in host RAM.
        all_h_shapes = list(base.values()) + list(extras.values())
        h_dtype = str(cal.get("hessian_dtype", "fp32"))
        if hessian_block == "diag":
            from .ptq.block_diag import diag_bytes

            hess_host = (
                diag_bytes(k_max)
                if streaming_hess
                else sum(diag_bytes(s[-1]) for s in all_h_shapes)
            )
        elif isinstance(hessian_block, int):
            from .ptq.block_diag import block_tril_len

            bpe = 4 if h_dtype == "fp32" else 2
            hess_host = (
                block_tril_len(k_max, hessian_block) * bpe
                if streaming_hess
                else sum(block_tril_len(s[-1], hessian_block) * bpe for s in all_h_shapes)
            )
        else:
            elem = 2 if h_dtype == "fp32" else 1
            hess_host = (elem * k_max * k_max) if streaming_hess else (elem * sum_k2)
        notes.append(
            f"calibration: {n_passes} pass(es) over {len(base)} base + {len(extras)} extra layer(s)"
            + (f" (hessian_block={hessian_block})" if hessian_block is not None else "")
        )
        notes.append(
            f"hessian {'stream' if streaming_hess else 'host'} buffer {hess_host / GIB:.1f} GiB "
            f"({h_dtype})"
        )
        if awq_targets:
            if awq_cached:
                notes.append(f"awq cache hit: streaming buffer {awq_ram / (1 << 20):.1f} MiB")
            else:
                notes.append(f"awq piggyback on pass 1: stats buffer {awq_ram / GIB:.1f} GiB")
    if clip_b:
        notes.append(f"clip encoder ~{clip_b / GIB:.1f} GiB")
    if awq_ram and cached and need_awq_pass:
        notes.append(f"awq stats host buffer {awq_ram / GIB:.1f} GiB")
    vram = max(calib_vram, phase1, max_layer_bytes * 4)
    ram = stream_buf + hess_host + index_cache + awq_ram
    notes.append(f"phase-1 buffers {phase1_mult}*k_max^2 = {phase1 / GIB:.1f} GiB (k_max={k_max})")
    return MemoryEstimate(
        mode="global",
        vram_est=vram,
        ram_est=ram,
        model_bytes=model_bytes,
        k_max=k_max,
        sum_k2=sum_k2,
        n_passes=n_passes,
        notes=notes,
    )


# -- warnings ------------------------------------------------------------------


def check_memory(est: MemoryEstimate, hw: HardwareMem, threshold: float = 0.90) -> list[str]:
    """Warnings when the estimate exceeds `threshold` of what is free.

    Returns strings only: the estimate is approximate and must never block a
    run. Each warning names the concrete option that would reduce the peak.
    """
    out: list[str] = []
    pct = int(threshold * 100)
    if hw.vram_free is not None and hw.vram_free > 0 and est.vram_est > hw.vram_free * threshold:
        head = (
            f"estimated VRAM ~{est.vram_est / GIB:.1f} GiB > {pct}% of free VRAM "
            f"({hw.vram_free / GIB:.1f} GiB)"
        )
        hints = []
        if est.model_bytes and hw.vram_free < est.model_bytes:
            hints.append("free VRAM is below the model size: check for other GPU processes")
        if est.mode == "global":
            if est.n_passes > 1:
                hints.append(
                    f"pass -g N to split the calibration passes (currently {est.n_passes})"
                )
            else:
                hints.append("pass -g N to split the calibration passes")
        elif est.mode == "sequential":
            hints.append("use --mode global (one pass, splittable with -g N)")
            hints.append("lower calibration.sequential.per_block")
        if not hints:
            hints.append("check for other GPU processes")
        out.append(f"{head}: " + ", ".join(hints))
    if hw.ram_avail is not None and hw.ram_avail > 0 and est.ram_est > hw.ram_avail * threshold:
        out.append(
            f"estimated RAM ~{est.ram_est / GIB:.1f} GiB > {pct}% of available RAM "
            f"({hw.ram_avail / GIB:.1f} GiB): use --hessian-dtype fp16, lower "
            "calibration.sequential.per_block, or adjust calibration.max_ram_gb"
        )
    return out


# -- formatting ------------------------------------------------------------------


def format_estimate(est: MemoryEstimate, hw: HardwareMem) -> str:
    vram = f"VRAM ~{est.vram_est / GIB:.1f}"
    if hw.vram_free is not None:
        vram += f" / {hw.vram_free / GIB:.1f} GiB free"
    else:
        vram += " GiB"
    ram = f"RAM ~{est.ram_est / GIB:.1f}"
    if hw.ram_avail is not None:
        ram += f" / {hw.ram_avail / GIB:.1f} GiB avail"
    else:
        ram += " GiB"
    return f"memory est: {vram}, {ram}"


def format_peak(peak: dict) -> str:
    """One line from the `peak` block: measured peak next to the estimate."""
    alloc = peak.get("vram_alloc")
    reserved = peak.get("vram_reserved")
    if alloc is None:
        vram = "VRAM n/a"
    elif reserved is None:
        vram = f"VRAM {alloc / GIB:.1f} GiB alloc"
    else:
        vram = f"VRAM {alloc / GIB:.1f} GiB alloc ({reserved / GIB:.1f} GiB reserved)"
    ram = peak.get("ram_peak")
    ram_s = f"RAM {ram / GIB:.1f} GiB" if ram is not None else "RAM n/a"
    ev, er = peak.get("est_vram"), peak.get("est_ram")
    est_s = ""
    if ev is not None and er is not None:
        est_s = f" (est VRAM ~{ev / GIB:.1f}, RAM ~{er / GIB:.1f} GiB)"
    return f"peak memory: {vram} | {ram_s}{est_s}"


def estimate_time(
    cfg,
    srcs: list[str],
    plan,
    *,
    mem_est: MemoryEstimate | None = None,
    hw: HardwareMem | None = None,
    hessian_dir: str | None = None,
    mode: str | None = None,
    per_block: int | None = None,
    calibrate_only: bool = False,
    history_path: str | Path | None = None,
):
    """Estimate end-to-end quantization runtime (Tier 1 analytical + Tier 2 local history)."""
    from .config import calibration_settings
    from .provenance import lookup_cached_sha16
    from .selection import quantizable
    from .timing import estimate_quantize_time, header_shape_stats

    cal = calibration_settings(cfg)
    eff_mode = mode or str(cal.get("mode", "global"))
    eff_hdir = hessian_dir if hessian_dir is not None else (
        cal.get("hessian_dir") if eff_mode == "global" else None
    )
    if mem_est is None:
        mem_est = estimate_memory(
            cfg, srcs, plan, hessian_dir=eff_hdir, mode=eff_mode, per_block=per_block
        )
    if hw is None:
        hw = probe_hardware()

    hstats = header_shape_stats(srcs)
    layers: dict[str, tuple[tuple[int, ...], str, int]] = {}
    for src in srcs:
        for key, (dtype, shape, nbytes) in _read_header(src).items():
            if key.endswith(".weight"):
                layers[key[: -len(".weight")]] = (shape, dtype, nbytes)
    awq_targets: dict[str, tuple[int, ...]] = {}
    in_targets: dict[str, tuple[int, ...]] = {}
    calibrated_layers: dict[str, tuple[int, ...]] = {}
    has_nvfp4 = False
    algos_used: set[str] = set()
    for layer, (shape, dtype, _n) in layers.items():
        if dtype not in _QUANT_DTYPES:
            continue
        qtype, ctx, named = plan.resolve(layer)
        if qtype is None or ctx is None:
            continue
        if quantizable(qtype, ctx, layer, shape, named) is not None:
            continue
        algos_used.add(ctx.algorithm)
        if qtype.name == "nvfp4":
            has_nvfp4 = True
        if ctx.algorithm != "rtn":
            calibrated_layers[layer] = shape
        if qtype.uses_awq(ctx):
            awq_targets[layer] = shape
        if qtype.input_scale_multiplier(ctx) is not None:
            in_targets[layer] = shape

    eff_algo = (
        "gptaq" if "gptaq" in algos_used
        else "ldlq" if "ldlq" in algos_used
        else "gptq" if "gptq" in algos_used
        else str(getattr(cfg, "algorithm", "rtn") or "rtn")
    )

    try:
        from .ptq import inputs as inputsmod

        n_prompts = len(inputsmod.calibration_prompts(cal))
    except Exception:
        n_prompts = int(cal.get("max_prompts") or 64)

    cached = awq_cached = in_amax_cached = False
    if eff_mode == "global" and srcs:
        cached, awq_cached, in_amax_cached = _cache_status(
            cfg, srcs[0], eff_hdir, awq_targets, in_targets
        )

    from .safetensors_meta import effective_resolution_stats

    _max_res, mean_res, res_buckets = effective_resolution_stats(
        cal.get("resolution", 1024), cal.get("aspect_ratios")
    )
    eff_pb = per_block if per_block is not None else cal.get("per_block")
    gptaq_overflow = False
    if eff_mode == "sequential" and eff_algo == "gptaq" and calibrated_layers:
        group_k: dict[str, int] = {}
        for layer, shape in calibrated_layers.items():
            gk = _block_key(layer)
            group_k[gk] = group_k.get(gk, 0) + shape[-1]
        pb_val = int(eff_pb) if eff_pb else n_prompts
        steps_v = int(cal.get("steps", 8))
        tokens = max(1, (mean_res // 16) ** 2)
        elem_b = 4 if hstats["has_fp32"] else 2
        cap_est = pb_val * steps_v * tokens * elem_b * max(group_k.values(), default=0)
        gptaq_overflow = cap_est > int(float(cal.get("max_ram_gb", 8)) * GIB)

    awq_step = float((cal.get("awq") or {}).get("alpha_step", 0.1))
    awq_steps = max(2, int(round(1.0 / max(0.01, awq_step))) + 1)

    src_sha = lookup_cached_sha16(srcs[0]) if (srcs and Path(srcs[0]).is_file()) else None

    return estimate_quantize_time(
        mode=eff_mode,
        algorithm=eff_algo,
        model_bytes=mem_est.model_bytes or hstats["model_bytes"],
        total_params=hstats["total_params"],
        sum_k3=hstats["sum_k3"],
        n_passes=max(1, mem_est.n_passes),
        n_blocks=hstats["n_blocks"],
        n_prompts=n_prompts,
        per_block=int(eff_pb) if eff_pb else None,
        steps=int(cal.get("steps", 8)),
        cfg_val=float(cal.get("cfg", 5.0)),
        resolution=mean_res,
        resolution_buckets=res_buckets,
        clip_bytes=_clip_bytes(cfg),
        hessian_cached=cached,
        awq_cached=awq_cached,
        in_amax_cached=in_amax_cached,
        hessian_block=cal.get("hessian_block") if eff_mode == "global" else None,
        uses_awq=bool(awq_targets),
        uses_input_scale=bool(in_targets),
        calibrate_only=bool(calibrate_only),
        needs_hessian=bool(calibrated_layers),
        has_nvfp4=has_nvfp4,
        actorder=bool(cal.get("actorder", False)),
        scale=str(getattr(cfg, "scale", "amax") or "amax"),
        awq_alpha_steps=awq_steps,
        has_fp32_cal=bool(hstats["has_fp32"]),
        gptaq_overflow=gptaq_overflow,
        source_sha=src_sha,
        gpu_name=hw.gpu_name,
        vram_free_bytes=hw.vram_free,
        vram_total_bytes=hw.vram_total,
        history_path=history_path,
    )
