"""Import ComfyUI in-process without touching its CLI or its files."""
from __future__ import annotations

import atexit
import gc
import importlib
import sys
from pathlib import Path

import torch

from .. import memory, paths


def _checkpoint_dominant_dtype(path: str | Path) -> str | None:
    """Return 'fp32', 'fp16', 'bf16', or None from a safetensors header.

    Quantized checkpoints (carrying `.comfy_quant` or `_quantization_metadata`)
    return None so they stay on ComfyUI's default bf16 compute path.
    """
    p = Path(path)
    if p.suffix.lower() != ".safetensors" or not p.is_file():
        return None
    try:
        raw_header = memory._read_json_header(p)
    except (OSError, ValueError):
        return None
    meta = raw_header.get("__metadata__")
    if isinstance(meta, dict) and "_quantization_metadata" in meta:
        return None
    counts = {"F32": 0, "BF16": 0, "F16": 0}
    for name, info in raw_header.items():
        if name == "__metadata__" or not isinstance(info, dict):
            continue
        if name.endswith(".comfy_quant"):
            return None
        dt = str(info.get("dtype", ""))
        if dt in counts and len(info.get("shape", ())) >= 2:
            start, end = info.get("data_offsets", (0, 0))
            counts[dt] += max(0, int(end) - int(start))
    total = sum(counts.values())
    if total == 0:
        return None
    best = max(counts, key=counts.__getitem__)
    if counts[best] * 2 <= total:
        return None
    return {"F32": "fp32", "BF16": "bf16", "F16": "fp16"}[best]


def _mute_aimdo_log() -> None:
    """Stop aimdo's allocator calling back into Python during interpreter exit.

    aimdo logs through a ctypes callback into Python. At exit the cuBLAS and
    cuSOLVER static destructors free their workspaces through that allocator,
    and a call into a finalising interpreter segfaults -- after the output has
    been written and the metrics printed, so it looks like a crash for no
    reason. Muting the native log keeps the callback out of the way.
    """
    try:
        import comfy_aimdo.control as aimdo

        if aimdo.lib is not None:
            aimdo.set_log_none()
    except Exception:
        pass


class ComfyEnv:
    def __init__(self, path: str | Path, folders: dict | None = None, dynamic: bool = True):
        self.path = Path(path).resolve()
        # Folder names come from the config so a box that files its models
        # elsewhere keeps working; the ComfyUI defaults apply otherwise.
        self.folders = paths.folder_map(folders)
        self.dynamic = dynamic
        if not (self.path / "comfy" / "sd.py").is_file():
            raise FileNotFoundError(f"{self.path} does not look like a ComfyUI checkout")

    def __enter__(self):
        sys.path.insert(0, str(self.path))
        import comfy.options

        comfy.options.args_parsing = False
        # comfy-aimdo is initialized before any comfy module is imported: its
        # submodules (host_buffer, model_vbar, ...) capture `control.lib` at
        # import time, and comfy.model_management imports them on load. This is
        # the order ComfyUI's own main.py uses.
        aimdo_ready = self._aimdo_init() if self.dynamic else False
        import folder_paths  # noqa: F401  (registers model folders)

        self._load_extra_paths()
        self._cm = __import__("comfy.model_management", fromlist=["x"])
        self._dynamic = self._enable_dynamic_vram() if aimdo_ready else False
        return self

    @staticmethod
    def _aimdo_init() -> bool:
        try:
            import comfy_aimdo.control as aimdo
        except ImportError:
            return False
        try:
            if not aimdo.init():
                return False
            if not torch.cuda.is_available():
                return False
        except Exception:
            return False
        atexit.register(_mute_aimdo_log)
        # A comfy module imported before this point would have captured a
        # None `lib`; reload those aimdo submodules now that lib is set.
        for name in ("host_buffer", "model_vbar", "vram_buffer", "model_mmap", "storage"):
            mod = sys.modules.get(f"comfy_aimdo.{name}")
            if mod is not None and getattr(mod, "lib", None) is None:
                importlib.reload(mod)
        return True

    def _enable_dynamic_vram(self) -> bool:
        """Let comfy-aimdo manage the weights, as ComfyUI's main.py does.

        ComfyUI is imported as a library here and its server entry point never
        runs, so without this every weight is a plain tensor that pins its
        VRAM for the whole run. With DynamicVRAM the weights are VBAR pages
        that fault in per layer and can be evicted under pressure, so a
        Hessian accumulator can take that VRAM instead of falling back to the
        host. Returns whether the dynamic path is in use.
        """
        import comfy.memory_management as mm

        if mm.aimdo_enabled:
            return True
        import comfy_aimdo.control as aimdo

        try:
            if not aimdo.devctxs:
                devices = [(d.index, 0) for d in self._cm.get_all_torch_devices()]
                if not aimdo.init_devices(devices):
                    return False
        except Exception:
            return False
        import comfy.model_patcher as mp

        mp.CoreModelPatcher = mp.ModelPatcherDynamic
        mm.aimdo_enabled = True
        return True

    def _load_extra_paths(self) -> None:
        """Read extra_model_paths.yaml the way ComfyUI's main.py does.

        ComfyUI loads it from its own CLI startup, which we never run, so a box
        that keeps its models outside the checkout -- `base_path: /ai/data/sd`
        with `vae: models/VAE` -- would resolve nothing by name even though a
        real ComfyUI session would. Failures are left to raise: a broken file
        should look broken here too, not quietly resolve nothing.
        """
        config = self.path / "extra_model_paths.yaml"
        if not config.is_file():
            return
        from utils.extra_config import load_extra_path_config

        load_extra_path_config(str(config))

    def __exit__(self, *exc):
        self.unload()
        try:
            import comfy_aimdo.host_buffer as hb

            if getattr(hb, "lib", None) is not None:
                hb.cleanup_file_reader()
        except Exception:
            pass
        if str(self.path) in sys.path:
            sys.path.remove(str(self.path))
        return False

    # -- path resolution ---------------------------------------------------
    # A config should be portable: `qwen_3_4b.safetensors` means whatever
    # ComfyUI's own `models/text_encoders` says it means, not one box's absolute
    # path. An existing path always wins, so absolute paths keep working.
    def resolve(self, kind: str, value: str | Path,
                folders: dict | None = None) -> Path:
        p = Path(str(value)).expanduser()
        if p.is_file():
            return p
        import folder_paths

        names = paths.folder_map(folders)[kind] if folders else self.folders[kind]
        for folder in names:
            try:
                hit = folder_paths.get_full_path(folder, str(value))
            except KeyError:  # folder not registered in this ComfyUI build
                continue
            if hit and Path(hit).is_file():
                return Path(hit)
        return paths.resolve_model(value, self.path, kind, folders)

    # -- loading -----------------------------------------------------------
    def load_diffusion_model(
        self,
        path: str | Path,
        dtype: torch.dtype | str | None = "auto",
        *,
        quiet: bool = False,
    ):
        import comfy.sd

        resolved = self.resolve("diffusion", path)
        if isinstance(dtype, str):
            dom = _checkpoint_dominant_dtype(resolved)
            if dtype == "bf16":
                if dom == "fp32" and not quiet:
                    print(
                        f"warning: {resolved.name} is an FP32 checkpoint; loading in bf16 "
                        "(compute_dtype=bf16) may introduce precision loss",
                        file=sys.stderr,
                        flush=True,
                    )
                load_dtype: torch.dtype | None = torch.bfloat16
            elif dtype in ("auto", "fp32"):
                load_dtype = torch.float32 if dom == "fp32" else torch.bfloat16
            else:
                raise ValueError(f"unknown compute dtype {dtype!r}")
        else:
            load_dtype = dtype

        opts = {"dtype": load_dtype} if load_dtype is not None else {}
        return comfy.sd.load_diffusion_model(str(resolved), model_options=opts)

    def load_clip(self, path: str | Path, clip_type: str):
        import comfy.sd

        kind = getattr(comfy.sd.CLIPType, clip_type.upper(), None)
        if kind is None:
            raise ValueError(f"unknown CLIP type {clip_type!r}")
        return comfy.sd.load_clip(
            ckpt_paths=[str(self.resolve("clip", path))], clip_type=kind, model_options={}
        )

    def load_vae(self, path: str | Path):
        import comfy.sd
        import comfy.utils

        sd = comfy.utils.load_torch_file(str(self.resolve("vae", path)), safe_load=True)
        return comfy.sd.VAE(sd=sd)

    # -- runtime -----------------------------------------------------------
    def device(self) -> torch.device:
        return self._cm.get_torch_device()

    def unload(self) -> None:
        # Mirror ComfyUI execution.py post-node cleanup so comfy-aimdo cast
        # buffers, prefetch queues, dynamic pin flags and VBAR watermark limits
        # are released instead of lingering until interpreter exit.
        try:
            import comfy.memory_management as mm

            aimdo_on = bool(getattr(mm, "aimdo_enabled", False))
        except Exception:
            aimdo_on = False
        if aimdo_on:
            try:
                import comfy.model_prefetch as mp_pref

                mp_pref.cleanup_prefetch_queues()
            except Exception:
                pass
            if hasattr(self._cm, "reset_cast_buffers"):
                try:
                    self._cm.reset_cast_buffers()
                except Exception:
                    pass
            if hasattr(self._cm, "loaded_models"):
                try:
                    for m in self._cm.loaded_models():
                        if m is not None and getattr(m, "is_dynamic", lambda: False)():
                            pins = getattr(getattr(m, "model", None), "dynamic_pins", None)
                            if isinstance(pins, dict) and m.load_device in pins:
                                pins[m.load_device]["active"] = False
                except Exception:
                    pass
            try:
                import comfy_aimdo.model_vbar as mv

                if getattr(mv, "lib", None) is not None:
                    mv.vbars_reset_watermark_limits()
            except Exception:
                pass
        if hasattr(self._cm, "cleanup_ephemeral_models"):
            try:
                self._cm.cleanup_ephemeral_models()
            except Exception:
                pass
        self._cm.unload_all_models()
        gc.collect()
        self._cm.soft_empty_cache()

    def unload_clip(self, clip) -> None:
        """Free the text encoder's weights once its prompts are encoded.

        `load_models_gpu` keeps the patcher in ComfyUI's loaded-models list, so
        dropping the Python reference alone does not return the VRAM; this is
        the same unload ComfyUI runs when it swaps models.
        """
        self._cm.unload_model_and_clones(clip.patcher)


def model_index(comfyui: str | Path, folders: dict | None = None) -> dict:
    """Every model ComfyUI itself would resolve, with the path it resolves to.

    A WebUI needs both halves: the name to show and the absolute path to hand
    back to the CLI. Reading `extra_model_paths.yaml` is ComfyUI's job, so it is
    done here by importing the checkout rather than by re-parsing the file.
    """
    with ComfyEnv(comfyui, folders) as env:
        import folder_paths

        kinds = paths.folder_map(folders)
        models: dict[str, list[dict]] = {}
        roots: set[str] = set()
        for kind, names in kinds.items():
            seen: dict[str, str] = {}
            for folder in names:
                try:
                    listed = folder_paths.get_filename_list(folder)
                except KeyError:  # folder not registered in this ComfyUI build
                    continue
                for entry in listed:
                    full = folder_paths.get_full_path(folder, entry)
                    if full:
                        seen.setdefault(entry, str(Path(full).resolve()))
                for root in folder_paths.folder_names_and_paths.get(folder, ([], set()))[0]:
                    roots.add(str(Path(root).resolve()))
            models[kind] = [{"name": n, "path": p} for n, p in sorted(seen.items())]
        return {
            "comfyui": str(env.path),
            "roots": sorted(roots),
            "models": models,
        }
