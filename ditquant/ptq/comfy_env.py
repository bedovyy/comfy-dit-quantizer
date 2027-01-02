"""Import ComfyUI in-process without touching its CLI or its files."""
from __future__ import annotations

import atexit
import ctypes
import gc
import importlib
import os
import sys
from pathlib import Path

import torch

from .. import memory, paths


def release_host_memory() -> None:
    """Collect Python cycles and return freed glibc heap arenas to the OS on Linux."""
    gc.collect()
    if sys.platform.startswith("linux"):
        try:
            libc = ctypes.CDLL("libc.so.6")
            libc.malloc_trim.argtypes = [ctypes.c_size_t]
            libc.malloc_trim(0)
        except Exception:
            pass


def discard_non_dynamic_patcher(mm, patcher) -> None:
    """Drop a non-dynamic ModelPatcher directly without copying GPU weights back to CPU RAM."""
    if patcher is None or getattr(patcher, "is_dynamic", lambda: False)():
        return
    uuids = set()
    base_uuid = getattr(patcher, "clone_base_uuid", None)
    if base_uuid is not None:
        uuids.add(base_uuid)
    get_nested = getattr(patcher, "get_nested_additional_models", None)
    if callable(get_nested):
        try:
            for add_m in get_nested():
                u = getattr(add_m, "clone_base_uuid", None)
                if u is not None:
                    uuids.add(u)
        except Exception:
            pass
    loaded = getattr(mm, "current_loaded_models", None)
    if isinstance(loaded, list):
        for i in range(len(loaded) - 1, -1, -1):
            lm = loaded[i]
            m = getattr(lm, "model", None)
            if m is None:
                continue
            if m is patcher or (uuids and getattr(m, "clone_base_uuid", None) in uuids):
                try:
                    lm.model_unload(unpatch_weights=False)
                except Exception:
                    pass
                loaded.pop(i)
    cleanup = getattr(patcher, "cleanup", None)
    if callable(cleanup):
        try:
            cleanup()
        except Exception:
            pass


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


def _dynamic_vram_disabled() -> bool:
    return os.environ.get("DITQUANT_DISABLE_DYNAMIC_VRAM", "").lower() in ("1", "true", "yes")


def install_quantized_weight(model, module, deq: torch.Tensor) -> None:
    """Install dequantized weight onto `module`, safely under DynamicVRAM too.

    Under ComfyUI's `ModelPatcherDynamic`, `module.weight` can be backed by a
    read-only safetensors mmap, cached in host pinned memory (`_pins`), and
    resident in a VBAR (`_v_signature`). Replacing the Parameter instead of
    writing in-place, updating any pinned copy, and clearing `_v_signature`
    forces ComfyUI to reload the new quantized weight without segfaulting.
    """
    old_w = module.weight
    is_dyn_fn = getattr(model, "is_dynamic", None)
    is_dynamic = bool(is_dyn_fn()) if callable(is_dyn_fn) else False
    if is_dynamic:
        try:
            import comfy.model_management as mm

            if hasattr(mm, "sync_all_offload_streams"):
                mm.sync_all_offload_streams()
        except Exception:
            pass
        new_w = deq.detach().to(device=old_w.device, dtype=old_w.dtype).contiguous()
        if hasattr(module, "_v") or old_w.device.type == "cpu":
            new_p = torch.nn.Parameter(new_w, requires_grad=False)
            if hasattr(old_w, "_model_dtype"):
                new_p._model_dtype = old_w._model_dtype
            module.weight = new_p
            pins = module.__dict__.get("_pins")
            if pins:
                try:
                    import comfy.memory_management as cmm

                    gather_fn = getattr(cmm, "interpret_gathered_like", None)
                except Exception:
                    gather_fn = None
                for mpin in pins.values():
                    pin = mpin.get("pin")
                    if pin is not None and gather_fn is not None:
                        views = gather_fn(
                            [module.weight, getattr(module, "bias", None)], pin
                        )
                        if views and views[0] is not None:
                            views[0].copy_(new_p)
            if hasattr(module, "_v_signature"):
                module._v_signature = None
            grp = getattr(module, "_combined_linear", None)
            if grp is not None:
                grp._v_weight = None
                for peer in grp.linears:
                    if hasattr(peer, "_v_signature"):
                        peer._v_signature = None
            # Keep force-loaded backups (e.g. tiny <=16 KiB linears) updated too.
            backup = getattr(model, "backup", None)
            if isinstance(backup, dict):
                for bk_key, bk in list(backup.items()):
                    if bk.weight is old_w:
                        backup[bk_key] = bk._replace(
                            weight=new_w.to(device=bk.weight.device, dtype=bk.weight.dtype)
                        )
            return
    old_w.data.copy_(deq.to(device=old_w.device, dtype=old_w.dtype))


ATTENTION_CHOICES = ("default", "sdpa", "flash", "ck", "sage")
_ATTENTION_ALIASES = {
    "": "default",
    "default": "default",
    "sdpa": "sdpa",
    "pytorch": "sdpa",
    "flash": "flash",
    "ck": "ck",
    "ck_int8": "ck",
    "comfy_kitchen_int8": "ck",
    "sage": "sage",
}


def normalize_attention(value: str | None) -> str:
    """Normalize an attention selector to one of `ATTENTION_CHOICES`."""
    if value is None:
        return "default"
    key = str(value).strip().lower()
    if key in _ATTENTION_ALIASES:
        return _ATTENTION_ALIASES[key]
    raise ValueError(
        f"unknown attention backend {value!r} (expected one of {', '.join(ATTENTION_CHOICES)})"
    )


class ComfyEnv:
    def __init__(
        self,
        path: str | Path,
        folders: dict | None = None,
        dynamic: bool = True,
        *,
        require_weight_update: bool = False,
        attention: str | None = None,
    ):
        self.path = Path(path).resolve()
        # Folder names come from the config so a box that files its models
        # elsewhere keeps working; the ComfyUI defaults apply otherwise.
        self.folders = paths.folder_map(folders)
        self.dynamic = bool(dynamic and not _dynamic_vram_disabled())
        self.require_weight_update = require_weight_update
        self.attention = normalize_attention(attention)
        if not (self.path / "comfy" / "sd.py").is_file():
            raise FileNotFoundError(f"{self.path} does not look like a ComfyUI checkout")

    def _configure_attention(self) -> None:
        """Apply explicit ComfyUI attention CLI flags before `comfy.ldm.modules.attention` loads."""
        if self.attention == "default":
            return
        if self.attention == "flash":
            try:
                import flash_attn  # noqa: F401
            except Exception as exc:
                raise RuntimeError(
                    "attention='flash' requested, but flash_attn is not installed in this Python environment"
                ) from exc
        elif self.attention == "ck":
            try:
                import comfy_kitchen

                avail = bool(
                    getattr(comfy_kitchen, "int8_attention_is_available", lambda: False)()
                )
            except Exception:
                avail = False
            if not avail:
                raise RuntimeError(
                    "attention='ck' requested, but comfy_kitchen INT8 attention is unavailable on this machine"
                )
        elif self.attention == "sage":
            try:
                import sageattention  # noqa: F401
            except Exception as exc:
                raise RuntimeError(
                    "attention='sage' requested, but sageattention is not installed in this Python environment"
                ) from exc

        existing = sys.modules.get("comfy.ldm.modules.attention")
        if existing is not None:
            from .. import provenance as provmod

            active = provmod.attention()
            want_map = {"sdpa": "pytorch", "flash": "flash", "ck": "ck_int8", "sage": "sage"}
            if active != want_map.get(self.attention):
                raise RuntimeError(
                    f"ComfyUI attention is already initialized as {active!r}; "
                    f"cannot switch to {self.attention!r} in the same process"
                )
            return

        import comfy.cli_args as cli_args

        args = cli_args.args
        args.use_pytorch_cross_attention = self.attention == "sdpa"
        args.use_flash_attention = self.attention == "flash"
        args.use_ck_attention = self.attention == "ck"
        args.use_sage_attention = self.attention == "sage"

    @property
    def attention_backend(self) -> str | None:
        """Return the active ComfyUI attention backend name (e.g. 'pytorch', 'flash', 'ck_int8')."""
        from .. import provenance as provmod

        if "comfy.ldm.modules.attention" not in sys.modules:
            try:
                __import__("comfy.ldm.modules.attention")
            except Exception:
                return None
        return provmod.attention()

    @staticmethod
    def _has_gpu_accelerator() -> bool:
        if torch.cuda.is_available():
            return True
        xpu = getattr(torch, "xpu", None)
        if xpu is not None and callable(getattr(xpu, "is_available", None)) and xpu.is_available():
            return True
        mps = getattr(getattr(torch, "backends", None), "mps", None)
        if mps is not None and callable(getattr(mps, "is_available", None)) and mps.is_available():
            return True
        return False

    def __enter__(self):
        sys.path.insert(0, str(self.path))
        import comfy.options

        comfy.options.args_parsing = False
        if "comfy.model_management" not in sys.modules:
            try:
                import comfy.cli_args as cli_args

                if not self._has_gpu_accelerator():
                    cli_args.args.cpu = True
                if os.environ.get("DITQUANT_DISABLE_PINNED_MEMORY", "").strip().lower() in ("1", "true", "yes"):
                    cli_args.args.disable_pinned_memory = True
                raw_ao = os.environ.get("DITQUANT_ASYNC_OFFLOAD", "").strip()
                if raw_ao:
                    try:
                        cli_args.args.async_offload = int(raw_ao)
                    except ValueError:
                        pass
            except Exception:
                pass
        self._configure_attention()
        # comfy-aimdo is initialized before any comfy module is imported: its
        # submodules (host_buffer, model_vbar, ...) capture `control.lib` at
        # import time, and comfy.model_management imports them on load. This is
        # the order ComfyUI's own main.py uses.
        aimdo_ready = self._aimdo_init() if self.dynamic else False
        import folder_paths  # noqa: F401  (registers model folders)

        self._load_extra_paths()
        self._cm = __import__("comfy.model_management", fromlist=["x"])
        raw_max_pin = os.environ.get("DITQUANT_MAX_PINNED_GB", "").strip()
        if raw_max_pin and hasattr(self._cm, "MAX_PINNED_MEMORY"):
            try:
                cap_bytes = int(float(raw_max_pin) * (1 << 30))
                if cap_bytes >= 0 and (self._cm.MAX_PINNED_MEMORY < 0 or cap_bytes < self._cm.MAX_PINNED_MEMORY):
                    self._cm.MAX_PINNED_MEMORY = cap_bytes
            except ValueError:
                pass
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
        try:
            import comfy.memory_management as mm
            import comfy.model_patcher as mp
        except Exception:
            return False

        if not hasattr(mp, "ModelPatcherDynamic") or not hasattr(mm, "aimdo_enabled"):
            return False
        if self.require_weight_update and not hasattr(mm, "interpret_gathered_like"):
            # Upstream ComfyUI changed its DynamicVRAM pin layout; fall back cleanly
            # to standard ModelPatcher rather than risking stale pinned weights.
            print(
                "note: ComfyUI DynamicVRAM pin API changed; falling back to dynamic=False "
                "for sequential mode",
                file=sys.stderr,
                flush=True,
            )
            return False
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

        # ComfyUI's main.py lowers aimdo's C log level right after init_devices();
        # without this, aimdo stays at VVERBOSE and invokes its Python ctypes
        # `_native_log` callback on every cudaMallocAsync/cudaFreeAsync — which
        # corrupts CPython's exception state and segfaults whenever a tensor is
        # freed during StopIteration (generator exit, e.g. MiniMax H3 video VAE)
        # or CUDA OOM unwinding. Mute by default unless explicitly requested.
        lvl = os.environ.get("DITQUANT_AIMDO_LOG", "none").strip().lower()
        setter = getattr(aimdo, f"set_log_{lvl}", None) or getattr(aimdo, "set_log_none", None)
        if callable(setter):
            try:
                setter()
            except Exception:
                pass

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
                if dom == "fp32":
                    load_dtype = torch.float32
                elif dom == "fp16":
                    load_dtype = torch.float16
                else:
                    load_dtype = torch.bfloat16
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
        release_host_memory()
        self._cm.soft_empty_cache()

    def discard_model(self, patcher) -> None:
        """Permanently drop a loaded model/patcher without offloading non-dynamic weights to CPU."""
        if patcher is None:
            return
        if getattr(patcher, "is_dynamic", lambda: False)():
            self._cm.unload_model_and_clones(patcher)
        else:
            discard_non_dynamic_patcher(self._cm, patcher)

    def unload_clip(self, clip) -> None:
        """Free the text encoder's weights once its prompts are encoded.

        `load_models_gpu` keeps the patcher in ComfyUI's loaded-models list, so
        dropping the Python reference alone does not return VRAM. On non-dynamic
        loaders we discard without copying weights back from VRAM to host RAM.
        """
        self.discard_model(clip.patcher)
        release_host_memory()
        self._cm.soft_empty_cache()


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
