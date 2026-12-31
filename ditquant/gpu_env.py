"""Pre-torch GPU environment utilities (CUDA allocator + multi-GPU discovery/workers).

1. `configure_cuda_allocator()`: mirrors ComfyUI's `cuda_malloc.py` before
   `import torch` so NVIDIA CUDA picks up `cudaMallocAsync` (compatible with
   `comfy-aimdo`; safely skipped on ROCm builds).
2. Zero-torch multi-GPU helpers (`detect_gpu_count`, `resolve_gpu_list`,
   `worker_gpu_env`, `spawn_worker_popen_kwargs`, `terminate_workers`,
   `partition_contiguous`) shared by `quantize --gpus` and `compare --gpus`
   across NVIDIA CUDA and AMD ROCm.

Torch-free by construction so `main.py --help` and `--version` never import torch.
"""
from __future__ import annotations

import contextlib
import importlib.util
import json
import os
import re
import signal
import subprocess
import sys
import threading
import time
from typing import Any

# Pre-Turing / Maxwell / Pascal GPUs where cudaMallocAsync is unsupported or
# unstable (same blacklist as ComfyUI's `cuda_malloc.py`).
_BLACKLIST = frozenset({
    "GeForce GTX TITAN X", "GeForce GTX 980", "GeForce GTX 970", "GeForce GTX 960",
    "GeForce GTX 950", "GeForce 945M", "GeForce 940M", "GeForce 930M",
    "GeForce 920M", "GeForce 910M", "GeForce GTX 750", "GeForce GTX 745",
    "Quadro K620", "Quadro K1200", "Quadro K2200", "Quadro M500", "Quadro M520",
    "Quadro M600", "Quadro M620", "Quadro M1000", "Quadro M1200", "Quadro M2000",
    "Quadro M2200", "Quadro M3000", "Quadro M4000", "Quadro M5000", "Quadro M5500",
    "Quadro M6000", "GeForce MX110", "GeForce MX130", "GeForce 830M", "GeForce 840M",
    "GeForce GTX 850M", "GeForce GTX 860M", "GeForce GTX 1650", "GeForce GTX 1630",
    "Tesla M4", "Tesla M6", "Tesla M10", "Tesla M40", "Tesla M60",
})


def _torch_version_noimport() -> str:
    try:
        spec = importlib.util.find_spec("torch")
        if spec is None or not spec.submodule_search_locations:
            return ""
        for folder in spec.submodule_search_locations:
            ver_file = os.path.join(folder, "version.py")
            if os.path.isfile(ver_file):
                mod_spec = importlib.util.spec_from_file_location(
                    "_ditquant_torch_version", ver_file
                )
                if mod_spec is None or mod_spec.loader is None:
                    continue
                mod = importlib.util.module_from_spec(mod_spec)
                mod_spec.loader.exec_module(mod)
                return str(getattr(mod, "__version__", ""))
    except Exception:
        pass
    return ""


def _cuda_version(version_str: str) -> int | None:
    match = re.search(r"\+cu(\d+)", version_str)
    if match:
        try:
            return int(match.group(1))
        except ValueError:
            pass
    return None


def _gpu_supported() -> bool:
    if os.name == "nt":
        try:
            import ctypes

            class _DisplayDeviceA(ctypes.Structure):
                _fields_ = [
                    ("cb", ctypes.c_ulong),
                    ("DeviceName", ctypes.c_char * 32),
                    ("DeviceString", ctypes.c_char * 128),
                    ("StateFlags", ctypes.c_ulong),
                    ("DeviceID", ctypes.c_char * 128),
                    ("DeviceKey", ctypes.c_char * 128),
                ]

            dev = _DisplayDeviceA()
            dev.cb = ctypes.sizeof(dev)
            user32 = ctypes.windll.user32
            idx = 0
            while user32.EnumDisplayDevicesA(None, idx, ctypes.byref(dev), 0):
                idx += 1
                name = dev.DeviceString.decode("utf-8", errors="ignore")
                if "NVIDIA" in name and any(b in name for b in _BLACKLIST):
                    return False
            return True
        except Exception:
            return True
    try:
        out = subprocess.check_output(["nvidia-smi", "-L"], timeout=3)
    except Exception:
        return False
    names = [
        line.decode("utf-8", errors="ignore").split(" (UUID")[0]
        for line in out.splitlines()
        if line.strip()
    ]
    if not names:
        return False
    for name in names:
        if "NVIDIA" in name and any(b in name for b in _BLACKLIST):
            return False
    return True


def configure_cuda_allocator() -> bool:
    """Enable `backend:cudaMallocAsync` when safe and not already configured.

    Returns True if `PYTORCH_CUDA_ALLOC_CONF` was updated to include
    `backend:cudaMallocAsync`, False otherwise.
    """
    if "torch" in sys.modules:
        return False
    if os.environ.get("DITQUANT_DISABLE_CUDA_MALLOC", "").lower() in ("1", "true", "yes"):
        return False
    existing = os.environ.get("PYTORCH_CUDA_ALLOC_CONF", "")
    if "backend:" in existing:
        return False

    version = _torch_version_noimport()
    if not version or "+cu" not in version:
        return False
    try:
        major = int(version.split(".", 1)[0])
    except ValueError:
        return False
    if major < 2:
        return False

    cu = _cuda_version(version)
    if cu is None or (cu < 130 and not _gpu_supported()):
        return False

    os.environ["PYTORCH_CUDA_ALLOC_CONF"] = (
        f"{existing},backend:cudaMallocAsync" if existing else "backend:cudaMallocAsync"
    )
    return True


def is_cuda_malloc_async() -> bool:
    """Return True when PyTorch is configured with `backend:cudaMallocAsync`."""
    for key in ("PYTORCH_CUDA_ALLOC_CONF", "PYTORCH_ALLOC_CONF"):
        if "backend:cudaMallocAsync" in os.environ.get(key, ""):
            return True
    return False


# ---------------------------------------------------------------------------
# Zero-torch multi-GPU discovery, sharding, and worker subprocess isolation
# ---------------------------------------------------------------------------
_GPU_TOKEN_RE = re.compile(r"^(?:\d+|[A-Za-z][A-Za-z0-9_.:-]*)$")
_VISIBLE_GPU_VARS = ("HIP_VISIBLE_DEVICES", "ROCR_VISIBLE_DEVICES", "CUDA_VISIBLE_DEVICES")


def _env_visible_gpu_ids(env: dict[str, str] | None = None) -> list[str] | None:
    """Return explicit GPU IDs from parent visibility env vars, or None if unset."""
    src = os.environ if env is None else env
    for key in _VISIBLE_GPU_VARS:
        if key not in src:
            continue
        raw = src.get(key, "").strip()
        if not raw or raw in ("-1", "NoDevFiles"):
            return []
        tokens = [t.strip() for t in raw.split(",") if t.strip()]
        if tokens:
            return tokens
    return None


def detect_gpu_count() -> int:
    """Best-effort count of visible CUDA/ROCm GPUs without forcing a torch import."""
    env_ids = _env_visible_gpu_ids()
    if env_ids is not None:
        return len(env_ids)
    torch_mod = sys.modules.get("torch")
    if torch_mod is not None:
        try:
            if torch_mod.cuda.is_available():
                return int(torch_mod.cuda.device_count())
        except Exception:
            pass
    try:
        out = subprocess.run(
            ["nvidia-smi", "-L"],
            capture_output=True,
            text=True,
            encoding="utf-8",
            errors="replace",
            timeout=3,
        )
        if out.returncode == 0 and out.stdout.strip():
            lines = [ln for ln in out.stdout.splitlines() if ln.strip().startswith("GPU ")]
            if lines:
                return len(lines)
    except (OSError, subprocess.SubprocessError):
        pass
    try:
        out = subprocess.run(
            ["amd-smi", "static", "--asic", "--json"],
            capture_output=True,
            text=True,
            encoding="utf-8",
            errors="replace",
            timeout=3,
        )
        if out.returncode == 0 and out.stdout.strip():
            data = json.loads(out.stdout)
            entries = data.get("gpu_data") if isinstance(data, dict) else data
            if isinstance(entries, list) and entries:
                return len(entries)
    except (OSError, subprocess.SubprocessError, ValueError):
        pass
    try:
        out = subprocess.run(
            ["rocm-smi", "--showid", "--csv"],
            capture_output=True,
            text=True,
            encoding="utf-8",
            errors="replace",
            timeout=3,
        )
        if out.returncode == 0 and out.stdout.strip():
            lines = [ln.strip() for ln in out.stdout.splitlines() if ln.strip()]
            if len(lines) > 1:
                return len(lines) - 1
    except (OSError, subprocess.SubprocessError):
        pass
    return 0


def visible_gpu_ids(env: dict[str, str] | None = None) -> list[str]:
    """Return deduplicated visible GPU IDs (respecting visibility env vars), or `[]` if none."""
    env_ids = _env_visible_gpu_ids(env)
    if env_ids is not None:
        return list(dict.fromkeys(env_ids))
    count = detect_gpu_count()
    return [str(i) for i in range(max(0, count))]


def local_cuda_device_index(
    gpu_id: str,
    device_count: int | None = None,
    env: dict[str, str] | None = None,
) -> int | None:
    """Map a physical GPU ID (or UUID) to this process's local PyTorch CUDA index.

    When `CUDA_VISIBLE_DEVICES` / `HIP_VISIBLE_DEVICES` / `ROCR_VISIBLE_DEVICES`
    is set, PyTorch enumerates only those visible GPUs starting at 0, so physical
    ID `'2'` under `HIP_VISIBLE_DEVICES=2,3` is local index `0` (not `2`).
    """
    gid = str(gpu_id).strip()
    env_ids = _env_visible_gpu_ids(env)
    if env_ids is not None:
        if gid in env_ids:
            idx = env_ids.index(gid)
            if device_count is not None and idx >= device_count:
                raise ValueError(
                    f"--gpus {gid} maps to local device {idx}, out of range "
                    f"(detected {device_count} GPU(s))"
                )
            return idx
        if not gid.isdigit():
            return None
        idx = int(gid)
        if device_count is not None and idx >= device_count:
            raise ValueError(
                f"--gpus {gid} out of range (detected {device_count} visible GPU(s))"
            )
        return idx
    if not gid.isdigit():
        return None
    idx = int(gid)
    if device_count is not None and idx >= device_count:
        raise ValueError(
            f"--gpus {gid} out of range (detected {device_count} GPU(s))"
        )
    return idx


def resolve_gpu_list(spec: str | None) -> list[str]:
    """Parse `--gpus` (`'0,1,2,3'`, `'0,2'`, `'1'`, `'all'`, or None) into unique GPU IDs."""
    if spec is None:
        return []
    raw = str(spec).strip()
    if not raw:
        return []
    if raw.lower() in ("all", "auto"):
        env_ids = _env_visible_gpu_ids()
        if env_ids is not None:
            if not env_ids:
                raise ValueError("--gpus all: no visible GPUs (GPU visibility env var is empty)")
            return list(dict.fromkeys(env_ids))
        count = detect_gpu_count()
        if count <= 0:
            raise ValueError("--gpus all: no CUDA/ROCm GPUs detected")
        return [str(i) for i in range(count)]
    out: list[str] = []
    seen: set[str] = set()
    for part in raw.split(","):
        tok = part.strip()
        if not tok or not _GPU_TOKEN_RE.match(tok):
            raise ValueError(
                f"invalid --gpus entry {tok!r} in {spec!r} (expected comma-separated GPU IDs like '0,1,2,3' or 'all')"
            )
        if tok not in seen:
            seen.add(tok)
            out.append(tok)
    if not out:
        raise ValueError(f"invalid --gpus spec {spec!r}")
    return out


def worker_gpu_env(gpu_id: str, base_env: dict[str, str] | None = None) -> dict[str, str]:
    """Build subprocess environment pinned to a single physical GPU ID (CUDA + ROCm)."""
    env = dict(os.environ if base_env is None else base_env)
    for key in _VISIBLE_GPU_VARS:
        env.pop(key, None)
    gid = str(gpu_id).strip()
    env["CUDA_VISIBLE_DEVICES"] = gid
    env["HIP_VISIBLE_DEVICES"] = gid
    env["PYTHONUNBUFFERED"] = "1"
    env.setdefault("PYTHONUTF8", "1")
    if getattr(sys.flags, "no_user_site", 0):
        env.setdefault("PYTHONNOUSERSITE", "1")
    return env


def spawn_worker_popen_kwargs(cwd: str | os.PathLike[str], env: dict[str, str]) -> dict[str, Any]:
    """Common Popen kwargs for cross-platform isolated multi-GPU worker processes."""
    kw: dict[str, Any] = {
        "cwd": cwd,
        "env": env,
        "stdout": subprocess.PIPE,
        "stderr": subprocess.STDOUT,
        "text": True,
        "encoding": "utf-8",
        "errors": "replace",
        "bufsize": 1,
    }
    if os.name == "posix":
        kw["start_new_session"] = True
    elif os.name == "nt" and hasattr(subprocess, "CREATE_NEW_PROCESS_GROUP"):
        kw["creationflags"] = subprocess.CREATE_NEW_PROCESS_GROUP
    return kw


def terminate_workers(procs: list[subprocess.Popen[Any]], *, grace_sec: float = 1.5) -> None:
    """Terminate any still-running worker processes cleanly within a shared deadline."""
    alive = [p for p in procs if p is not None and p.poll() is None]
    if not alive:
        return
    for p in alive:
        try:
            if os.name == "posix":
                os.killpg(p.pid, signal.SIGTERM)
            else:
                p.terminate()
        except OSError:
            pass
    deadline = time.monotonic() + max(0.0, float(grace_sec))
    still_alive: list[subprocess.Popen[Any]] = []
    for p in alive:
        rem = max(0.0, deadline - time.monotonic())
        try:
            p.wait(timeout=rem)
        except subprocess.TimeoutExpired:
            still_alive.append(p)
    for p in still_alive:
        try:
            if os.name == "posix":
                os.killpg(p.pid, signal.SIGKILL)
            else:
                p.kill()
        except OSError:
            pass
    reap_deadline = time.monotonic() + 0.5
    for p in still_alive:
        rem = max(0.0, reap_deadline - time.monotonic())
        try:
            p.wait(timeout=rem)
        except subprocess.TimeoutExpired:
            pass


@contextlib.contextmanager
def sigterm_as_interrupt():
    """Raise `SystemExit(143)` on SIGTERM/SIGBREAK in the main thread so worker cleanup runs."""
    if threading.current_thread() is not threading.main_thread():
        yield
        return
    sigs = [
        sig
        for name in ("SIGTERM", "SIGBREAK")
        if (sig := getattr(signal, name, None)) is not None
    ]
    if not sigs:
        yield
        return

    def _on_sigterm(_signum: int, _frame: Any) -> None:
        raise SystemExit(143)

    saved: list[tuple[int, Any]] = []
    try:
        for sig in sigs:
            saved.append((sig, signal.getsignal(sig)))
            signal.signal(sig, _on_sigterm)
        yield
    finally:
        for sig, prev in reversed(saved):
            signal.signal(sig, prev)


def partition_contiguous[T](items: list[T], n_parts: int) -> list[list[T]]:
    """Split *items* into `min(n_parts, len(items))` balanced contiguous shards."""
    if not items or n_parts <= 0:
        return []
    w = min(int(n_parts), len(items))
    q, r = divmod(len(items), w)
    out: list[list[T]] = []
    pos = 0
    for i in range(w):
        sz = q + (1 if i < r else 0)
        out.append(items[pos : pos + sz])
        pos += sz
    return out
