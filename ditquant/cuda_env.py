"""Pre-torch CUDA allocator configuration matching ComfyUI's `cuda_malloc.py`.

Must run before `import torch` so PyTorch picks up `cudaMallocAsync`. Without it
PyTorch's native caching allocator holds freed VRAM in large slabs invisible to
`comfy-aimdo`, causing premature VBAR eviction and adding 128 MB of headroom per
allocation.

Torch-free by construction: reads `torch/version.py` directly via importlib so
`main.py quantize --help` and `--version` still work without importing torch.
"""
from __future__ import annotations

import importlib.util
import os
import re
import subprocess
import sys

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
