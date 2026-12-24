"""Memory estimates, warnings and peak measurements for a quantization run.

The estimate reads only the safetensors header and the config: it is a guide
(most formulas are conservative bounds), never a gate. Warnings are returned
as strings and the pipeline prints them without stopping. The peak tracker
reads what PyTorch and the OS actually reported.

Only the standard library is imported at module level (torch and the rest are
imported lazily) so `ditquant.cli` keeps working without torch for --help.
"""
from __future__ import annotations

import json
import os
import struct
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
    try:
        import torch

        if torch.cuda.is_available():
            free, total = torch.cuda.mem_get_info()
            vram_free, vram_total = int(free), int(total)
    except Exception:
        pass
    ram_avail, ram_total = _host_ram()
    return HardwareMem(vram_free, vram_total, ram_avail, ram_total)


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
    with Path(path).open("rb") as f:
        raw = f.read(8)
        if len(raw) != 8:
            raise ValueError(f"{path}: not a safetensors file (short header)")
        (length,) = struct.unpack("<Q", raw)
        return json.loads(f.read(length).decode("utf-8"))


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


def _activation_margin(resolution: int) -> int:
    """VRAM headroom for the sampling pass: 2 GiB at 1024 px, at least 1 GiB."""
    try:
        res = float(resolution)
    except (TypeError, ValueError):
        res = 1024.0
    return int(max(GIB, 2 * GIB * (res / 1024.0) ** 2))


def _block_key(layer: str) -> str:
    from .selection import block_of

    return block_of(layer) or "~" + layer


def _bundle_hit(cfg, src: str, hessian_dir: str | None) -> bool:
    """Whether this run's global Hessians are already in `hessian_dir`."""
    if not hessian_dir:
        return False
    try:
        from .ptq import calibration as calmod
        from .ptq import cumulative
        from .ptq.hessian import read_manifest

        identity = calmod.bundle_identity(cfg, src)
        if calmod.bundle_path(hessian_dir, identity).is_file():
            return True
        cum = cumulative.cumulative_path(hessian_dir, identity)
        if cum.is_file():
            covered = cumulative.covered(read_manifest(cum))
            if covered is not None:
                return cumulative.missing_indices(covered, identity["prompt_hashes"]) == []
    except Exception:
        return False
    return False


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

    if not calibrated:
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

    notes: list[str] = []
    try:
        from .ptq import hooks as hooksmod

        dynamic = bool(hooksmod._dynamic_vram())
    except Exception:
        dynamic = False
    if not dynamic:
        notes.append(
            "weights assumed resident in VRAM (DynamicVRAM is not active before ComfyUI loads)"
        )
    resolution = int(cal.get("resolution", 1024))
    margin = _activation_margin(resolution)
    notes.append(f"activation margin {margin / GIB:.1f} GiB at {resolution} px")

    compute_dtype = str(cal.get("compute_dtype", "auto"))
    has_fp32_cal = any(layers[layer][1] == "F32" for layer in calibrated)
    phase1_mult = (
        PHASE1_FP64_BYTES_PER_K2
        if (compute_dtype == "fp32" or (compute_dtype == "auto" and has_fp32_cal))
        else PHASE1_BYTES_PER_K2
    )

    try:
        from .ptq.kernels import packed_tile_bytes, triton_available

        has_triton_gpu = triton_available("cuda")
    except Exception:
        has_triton_gpu = False
        packed_tile_bytes = None  # type: ignore[assignment]

    def _acc_bytes(shapes_iter) -> int:
        if has_triton_gpu and packed_tile_bytes is not None:
            return sum(packed_tile_bytes(s[-1]) for s in shapes_iter)
        return sum(4 * s[-1] * s[-1] for s in shapes_iter)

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
        vram = max((0 if dynamic else model_bytes) + max_group_bytes + margin, phase1)
        # Packed FP32 triangles (2*K^2) for non-delta sequential blocks; 4*K^2 with dXXT.
        seq_hess_mult = 4 if needs_delta else 2
        ram = model_bytes + seq_hess_mult * max_group
        if needs_delta:
            per_block = per_block if per_block is not None else cal.get("per_block")
            if per_block is None:
                try:
                    from .ptq import inputs as inputsmod

                    per_block = len(inputsmod.calibration_prompts(cal))
                except Exception:
                    per_block = None
            if per_block:
                steps = int(cal.get("steps", 30))
                tokens = max(1, (resolution // 16) ** 2)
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
    base = {
        layer: shape
        for layer, (shape, _dtype, _n) in layers.items()
        if len(shape) == 2 and rejected(layer, shape) is None
    }
    extras = {layer: shape for layer, shape in calibrated.items() if layer not in base}
    sum_k2 = sum(s[-1] * s[-1] for s in base.values()) + sum(s[-1] * s[-1] for s in extras.values())
    k_max = max([k_max] + [s[-1] for s in base.values()] + [s[-1] for s in extras.values()])
    phase1 = phase1_mult * k_max * k_max
    # With Triton GPU unpack, Bundle transfers 1-D triangles straight to CUDA
    # without allocating the CPU int64 `_lower_index` table.
    index_cache = 0 if has_triton_gpu else 4 * k_max * k_max

    cached = _bundle_hit(cfg, srcs[0], hessian_dir) if hessian_dir else False
    n_passes = 0
    calib_vram = 0
    hess_host = 0
    if cached:
        notes.append("bundle cache hit: calibration excluded")
    else:
        base_acc = _acc_bytes(base.values())
        extra_acc = _acc_bytes(extras.values())
        pass_shapes = base if base else extras
        pass_acc = base_acc if base else extra_acc
        other_acc = extra_acc if base else 0
        try:
            from .ptq import calibration as calmod

            groups = calmod._passes(
                pass_shapes, srcs[0], cal.get("groups"), lambda _m: None,
                reserve=0 if dynamic else model_bytes,
            )
            n_passes = max(1, len(groups))
        except Exception:
            n_passes = 1
        per_pass_bytes = max(pass_acc / n_passes if pass_acc else 0, other_acc)
        calib_vram = (0 if dynamic else model_bytes) + per_pass_bytes + margin
        # finish_packed stores 1-D lower triangles (~1*K^2 fp16, ~2*K^2 fp32)
        hess_host = 2 * sum_k2 if str(cal.get("hessian_dtype", "fp16")) == "fp32" else sum_k2
        notes.append(
            f"calibration: {n_passes} pass(es) over {len(base)} base + {len(extras)} extra layer(s)"
        )
        notes.append(
            f"hessian host buffer {hess_host / GIB:.1f} GiB "
            f"({cal.get('hessian_dtype', 'fp16')})"
        )
    vram = max(calib_vram, phase1)
    ram = stream_buf + hess_host + index_cache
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
