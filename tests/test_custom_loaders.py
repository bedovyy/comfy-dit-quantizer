"""Unit tests for decoupled custom model loader plugins (pure Python, no GPU / real ComfyUI)."""
from __future__ import annotations

import argparse
from pathlib import Path
import sys
import types

import pytest

from tools import compare_cache as cc
from tools import custom_loaders as cl


class _FakeModelPatcher:
    def __init__(self, tag: str, **info):
        self.model = object()
        self.tag = tag
        self.info = info

    def clone(self):
        return _FakeModelPatcher(self.tag, **self.info)


class _FakeEnv:
    def __init__(self, comfyui_path: Path):
        self.path = comfyui_path
        self.native_calls: list[Path] = []

    def resolve(self, kind: str, value: str | Path) -> Path:
        return Path(value)

    def load_diffusion_model(self, path: str | Path):
        p = Path(path)
        self.native_calls.append(p)
        return _FakeModelPatcher("native", path=str(p))


@pytest.fixture(autouse=True)
def _clean_loader_caches(monkeypatch):
    monkeypatch.setattr(cl, "_IMPORTED_NODES", {})
    monkeypatch.setattr(cl, "_IMPORTED_PLUGINS", {})
    monkeypatch.delenv(cl.ENV_VAR, raising=False)
    yield
    # Remove any synthetic `_ditquant_cn_*` / `_ditquant_loader_plugin_*` modules.
    for name in list(sys.modules):
        if name.startswith(("_ditquant_cn_", "_ditquant_loader_plugin_")):
            sys.modules.pop(name, None)


# ---------------------------------------------------------------------------
# Spec splitting, parsing & scoping
# ---------------------------------------------------------------------------
def test_split_loader_specs_preserves_kwarg_commas_and_splits_delimiters():
    raw = (
        "ComfyUI-FITQ; "
        "*.gguf=ComfyUI-GGUF:UnetLoaderGGUFAdvanced:dequant_dtype=float16,patch_on_device=true\n"
        "ref=my_plugin.py:alpha=0.5,flag=false"
    )
    assert cl.split_loader_specs(raw) == [
        "ComfyUI-FITQ",
        "*.gguf=ComfyUI-GGUF:UnetLoaderGGUFAdvanced:dequant_dtype=float16,patch_on_device=true",
        "ref=my_plugin.py:alpha=0.5,flag=false",
    ]
    # Comma-separated specs without kwargs split cleanly too.
    assert cl.split_loader_specs("ComfyUI-FITQ,*.gguf=ComfyUI-GGUF:UnetLoaderGGUF") == [
        "ComfyUI-FITQ",
        "*.gguf=ComfyUI-GGUF:UnetLoaderGGUF",
    ]
    # Kwarg list followed by another spec after comma splits cleanly.
    assert cl.split_loader_specs(
        "ComfyUI-GGUF:UnetLoaderGGUFAdvanced:dequant_dtype=float16,patch_on_device=true,ComfyUI-FITQ"
    ) == [
        "ComfyUI-GGUF:UnetLoaderGGUFAdvanced:dequant_dtype=float16,patch_on_device=true",
        "ComfyUI-FITQ",
    ]


def test_parse_loader_spec_all_three_types_and_edge_cases():
    # Type A (unscoped)
    a = cl.parse_loader_spec("ComfyUI-FITQ")
    assert a.kind == "node_import" and a.pattern is None and a.target == "ComfyUI-FITQ"
    assert a.canonical_id == "node:ComfyUI-FITQ"

    # Type B (unscoped WITH `=` inside kwargs — must NOT split as PATTERN=SPEC!)
    b = cl.parse_loader_spec("ComfyUI-GGUF:UnetLoaderGGUFAdvanced:dequant_dtype=float16,patch_on_device=true,n=4,ratio=0.25,opt=none")
    assert b.kind == "node_class" and b.pattern is None
    assert b.target == "ComfyUI-GGUF" and b.node_class == "UnetLoaderGGUFAdvanced"
    assert b.kwargs == {
        "dequant_dtype": "float16",
        "patch_on_device": True,
        "n": 4,
        "ratio": 0.25,
        "opt": None,
    }

    # Type B (scoped glob + kwargs)
    bs = cl.parse_loader_spec("*.gguf=ComfyUI-GGUF:UnetLoaderGGUF:dequant_dtype=bf16")
    assert bs.pattern == "*.gguf" and bs.target == "ComfyUI-GGUF" and bs.node_class == "UnetLoaderGGUF"
    assert bs.kwargs == {"dequant_dtype": "bf16"}

    # Type C (bare plugin, scoped plugin, Windows path)
    c1 = cl.parse_loader_spec("my_loader.py")
    assert c1.kind == "plugin" and c1.pattern is None and c1.target == "my_loader.py"
    c2 = cl.parse_loader_spec("*exotic*=/opt/loaders/exotic.py:scale=2")
    assert c2.kind == "plugin" and c2.pattern == "*exotic*" and c2.target == "/opt/loaders/exotic.py"
    assert c2.kwargs == {"scale": 2}
    c3 = cl.parse_loader_spec(r"C:\loaders\win_loader.py:mode=fast")
    assert c3.kind == "plugin" and c3.pattern is None and c3.target == r"C:\loaders\win_loader.py"
    assert c3.kwargs == {"mode": "fast"}

    # Invalid specs raise ValueError
    for bad in ("", "   ", "=ComfyUI-FITQ", "*.gguf=", "../escape", "ComfyUI-GGUF:", "ComfyUI-GGUF:Cls:badkw"):
        with pytest.raises(ValueError):
            cl.parse_loader_spec(bad)


def test_registry_scoping_precedence_and_env_fallback(monkeypatch):
    monkeypatch.setenv(cl.ENV_VAR, "ComfyUI-EnvFallback")
    reg = cl.build_registry(["*.gguf=ComfyUI-GGUF:UnetLoaderGGUF", "fitq=ComfyUI-FITQ", "ref=ComfyUI-Ref"])
    assert reg is not None

    # CLI flags precede env var; first match wins
    assert reg.match("/m/anima-Q4_K_M.gguf").target == "ComfyUI-GGUF"
    assert reg.match("/m/Anima-FITQ-v1.safetensors").target == "ComfyUI-FITQ"
    # Unscoped env fallback catches other candidates
    assert reg.match("/m/other.safetensors").target == "ComfyUI-EnvFallback"
    # Reference only matched by explicit `ref=` or explicit pattern, NOT unscoped fallback
    assert reg.match("/m/orig.safetensors", is_ref=True).target == "ComfyUI-Ref"
    assert reg.match("/m/orig.gguf", is_ref=True).target == "ComfyUI-GGUF"

    # Without `ref=`, unscoped spec skips reference
    reg2 = cl.build_registry(["ComfyUI-FITQ"], env_var=None)
    assert reg2.match("/m/orig.safetensors", is_ref=True) is None
    assert reg2.match("/m/cand.safetensors", is_ref=False).target == "ComfyUI-FITQ"

    # Empty CLI + empty env -> None (zero overhead)
    monkeypatch.delenv(cl.ENV_VAR, raising=False)
    assert cl.build_registry([]) is None


# ---------------------------------------------------------------------------
# Type A: Import-only custom node + PromptServer stub + stdout redirect
# ---------------------------------------------------------------------------
def test_type_a_imports_once_redirects_stdout_and_stubs_prompt_server(tmp_path, capsys, monkeypatch):
    comfy = tmp_path / "ComfyUI"
    node_dir = comfy / "custom_nodes" / "ComfyUI-Fake-FITQ"
    sub = node_dir / "pkg"
    sub.mkdir(parents=True)

    # Simulate ComfyUI's `server.PromptServer.instance == None`
    fake_server = types.ModuleType("server")

    class _FakePromptServer:
        instance = None

    fake_server.PromptServer = _FakePromptServer
    monkeypatch.setitem(sys.modules, "server", fake_server)

    (sub / "__init__.py").write_text("IMPORT_COUNT = 0\n", encoding="utf-8")
    (sub / "reg.py").write_text(
        "from server import PromptServer\n"
        "from . import IMPORT_COUNT\n"
        "COUNT = 0\n"
        "def register():\n"
        "    global COUNT\n"
        "    COUNT += 1\n"
        "    @PromptServer.instance.routes.get('/fake-fitq/ping')\n"
        "    def _ping(req): return 'ok'\n"
        "    PromptServer.instance.send_sync('fitq.ready', {})\n"
        "    print('NOISY IMPORT STDOUT')\n",
        encoding="utf-8",
    )
    (node_dir / "__init__.py").write_text(
        "from .pkg import reg\n"
        "reg.register()\n",
        encoding="utf-8",
    )

    env = _FakeEnv(comfy)
    reg = cl.build_registry(["ComfyUI-Fake-FITQ"])
    ckpt1 = tmp_path / "m1.safetensors"
    ckpt2 = tmp_path / "m2.safetensors"
    ckpt1.write_bytes(b"a")
    ckpt2.write_bytes(b"b")

    # Zero imports happen when registry is None
    assert cl.load_model(env, ckpt1, None).tag == "native"
    assert _FakePromptServer.instance is None

    # First Type A load installs stub, imports node once, redirects stdout -> stderr
    out1 = cl.load_model(env, ckpt1, reg)
    out2 = cl.load_model(env, ckpt2, reg)
    captured = capsys.readouterr()

    assert out1.tag == "native" and out2.tag == "native"
    assert "NOISY IMPORT STDOUT" not in captured.out
    assert "NOISY IMPORT STDOUT" in captured.err
    assert _FakePromptServer.instance is not None
    # Verify imported only once across two loads
    mod = next(iter(cl._IMPORTED_NODES.values()))
    assert mod.reg.COUNT == 1


# ---------------------------------------------------------------------------
# Type B: Generic NODE_CLASS_MAPPINGS + INPUT_TYPES + folder_paths + V3
# ---------------------------------------------------------------------------
def test_type_b_node_class_defaults_overrides_and_folder_paths_bridge(tmp_path, capsys, monkeypatch):
    comfy = tmp_path / "ComfyUI"
    node_dir = comfy / "custom_nodes" / "ComfyUI-Fake-GGUF"
    node_dir.mkdir(parents=True)

    # Synthetic folder_paths that only knows a different directory
    fake_fp = types.ModuleType("folder_paths")
    other_dir = tmp_path / "registered_unets"
    other_dir.mkdir()
    fake_fp.folder_names_and_paths = {
        "unet": ([str(other_dir)], {".safetensors"}),
        "unet_gguf": ([str(other_dir)], {".gguf"}),
    }

    def _orig_get_full_path(folder, filename):
        for d in fake_fp.folder_names_and_paths.get(folder, ([], set()))[0]:
            p = Path(d) / filename
            if p.is_file():
                return str(p)
        return None

    fake_fp.get_full_path = _orig_get_full_path
    fake_fp.get_filename_list = lambda folder: []
    monkeypatch.setitem(sys.modules, "folder_paths", fake_fp)

    (node_dir / "__init__.py").write_text(
        "import folder_paths\n"
        "class _MP:\n"
        "    def __init__(self, **kw):\n"
        "        self.model = object()\n"
        "        self.kw = kw\n"
        "class FakeGGUFLoader:\n"
        "    @classmethod\n"
        "    def INPUT_TYPES(cls):\n"
        "        return {\n"
        "            'required': {\n"
        "                'unet_name': (folder_paths.get_filename_list('unet_gguf'),),\n"
        "                'dequant_dtype': (['default', 'float16', 'bfloat16'],),\n"
        "                'patch_on_device': ('BOOLEAN', {'default': False}),\n"
        "                'threads': ('INT', {'default': 4}),\n"
        "            }\n"
        "        }\n"
        "    FUNCTION = 'load_unet'\n"
        "    def load_unet(self, unet_name, dequant_dtype, patch_on_device, threads):\n"
        "        print('GGUF NODE STDOUT')\n"
        "        resolved = folder_paths.get_full_path('custom_unlisted_folder', unet_name)\n"
        "        return (_MP(unet_name=unet_name, resolved=resolved, dequant_dtype=dequant_dtype, "
        "patch_on_device=patch_on_device, threads=threads),)\n"
        "NODE_CLASS_MAPPINGS = {'FakeGGUFLoader': FakeGGUFLoader}\n",
        encoding="utf-8",
    )

    ext_dir = tmp_path / "external_downloads"
    ext_dir.mkdir()
    gguf_file = ext_dir / "anima-Q4_K_M.gguf"
    gguf_file.write_bytes(b"GGUF")

    env = _FakeEnv(comfy)
    reg = cl.build_registry([
        "*.gguf=ComfyUI-Fake-GGUF:FakeGGUFLoader:dequant_dtype=float16,patch_on_device=true"
    ])
    mp = cl.load_model(env, gguf_file, reg)
    captured = capsys.readouterr()

    assert "GGUF NODE STDOUT" not in captured.out
    assert "GGUF NODE STDOUT" in captured.err
    assert mp.kw == {
        "unet_name": "anima-Q4_K_M.gguf",
        "resolved": str(gguf_file),
        "dequant_dtype": "float16",
        "patch_on_device": True,
        "threads": 4,
    }
    # folder_paths restored cleanly after invocation
    assert fake_fp.get_full_path is _orig_get_full_path
    assert str(ext_dir) not in fake_fp.folder_names_and_paths["unet"][0]

    # Missing class & unknown override give clear error messages
    bad_cls = cl.build_registry(["ComfyUI-Fake-GGUF:NoSuchNode"])
    with pytest.raises(ValueError, match="FakeGGUFLoader"):
        cl.load_model(env, gguf_file, bad_cls)

    bad_kw = cl.build_registry(["ComfyUI-Fake-GGUF:FakeGGUFLoader:typo_arg=1"])
    with pytest.raises(ValueError, match="unknown override"):
        cl.load_model(env, gguf_file, bad_kw)


def test_type_b_v3_node_comfy_entrypoint_and_node_output_unwrap(tmp_path):
    comfy = tmp_path / "ComfyUI"
    node_dir = comfy / "custom_nodes" / "ComfyUI-V3-Node"
    node_dir.mkdir(parents=True)
    (node_dir / "__init__.py").write_text(
        "class _Inp:\n"
        "    def __init__(self, id, io_type='STRING', options=None, default=None, optional=False):\n"
        "        self.id = id; self.io_type = io_type; self.options = options\n"
        "        self.default = default; self.optional = optional\n"
        "class _Schema:\n"
        "    node_id = 'V3ModelLoader'\n"
        "    inputs = [_Inp('model_path', 'STRING'), _Inp('mode', options=['fast', 'accurate'], default='fast')]\n"
        "class _NodeOutput:\n"
        "    def __init__(self, *args): self.args = args\n"
        "class _MP:\n"
        "    def __init__(self, p, m): self.model = object(); self.path = p; self.mode = m\n"
        "class V3Loader:\n"
        "    @classmethod\n"
        "    def define_schema(cls): return _Schema()\n"
        "    @classmethod\n"
        "    def execute(cls, model_path, mode): return _NodeOutput(_MP(model_path, mode))\n"
        "class _Ext:\n"
        "    async def get_node_list(self): return [V3Loader]\n"
        "async def comfy_entrypoint(): return _Ext()\n",
        encoding="utf-8",
    )
    ckpt = tmp_path / "m.bin"
    ckpt.write_bytes(b"123")
    env = _FakeEnv(comfy)
    reg = cl.build_registry(["ComfyUI-V3-Node:V3ModelLoader:mode=accurate"])
    mp = cl.load_model(env, ckpt, reg)
    assert mp.path == str(ckpt) and mp.mode == "accurate"


# ---------------------------------------------------------------------------
# Type C: User Python plugin (`<user_dir>/loaders/<name>.py`)
# ---------------------------------------------------------------------------
def test_type_c_user_plugin_loader(tmp_path, monkeypatch):
    udir = tmp_path / "user"
    loaders_dir = udir / "loaders"
    loaders_dir.mkdir(parents=True)
    monkeypatch.setenv("DITQUANT_USER_DIR", str(udir))

    (loaders_dir / "exotic.py").write_text(
        "class _MP:\n"
        "    def __init__(self, env, path, scale=1):\n"
        "        self.model = object(); self.env = env; self.path = str(path); self.scale = scale\n"
        "def load(env, path, scale=1):\n"
        "    return _MP(env, path, scale=scale)\n",
        encoding="utf-8",
    )

    ckpt = tmp_path / "exotic-model.safetensors"
    ckpt.write_bytes(b"x")
    env = _FakeEnv(tmp_path / "ComfyUI")
    reg = cl.build_registry(["*exotic*=exotic.py:scale=3"])
    mp = cl.load_model(env, ckpt, reg)
    assert mp.path == str(ckpt) and mp.scale == 3

    # Missing plugin raises FileNotFoundError mentioning user/loaders
    reg_miss = cl.build_registry(["missing_plugin.py"])
    with pytest.raises(FileNotFoundError, match="loaders"):
        cl.load_model(env, ckpt, reg_miss)


# ---------------------------------------------------------------------------
# Cache key backward compatibility + CLI parser wiring
# ---------------------------------------------------------------------------
def test_compare_cache_model_id_backward_compatible_and_loader_isolated(tmp_path):
    ckpt = tmp_path / "model.safetensors"
    ckpt.write_bytes(b"hello-model-bytes")

    native_id = cc.model_cache_id(ckpt)
    none_id = cc.model_cache_id(ckpt, loader=None)
    empty_id = cc.model_cache_id(ckpt, loader="")
    fitq_id = cc.model_cache_id(ckpt, loader="node:ComfyUI-FITQ")
    gguf_fp16 = cc.model_cache_id(ckpt, loader="node:ComfyUI-GGUF:UnetLoaderGGUFAdvanced:dequant_dtype=float16")
    gguf_bf16 = cc.model_cache_id(ckpt, loader="node:ComfyUI-GGUF:UnetLoaderGGUFAdvanced:dequant_dtype=bfloat16")

    assert native_id == none_id == empty_id
    assert len({native_id, fitq_id, gguf_fp16, gguf_bf16}) == 4

    cache_dir = tmp_path / "cache"
    meta = cc.update_model_meta(cache_dir, fitq_id, name="model", size_bytes=17, loader="node:ComfyUI-FITQ")
    assert meta["loader"] == "node:ComfyUI-FITQ"
    assert cc.read_model_meta(cache_dir, fitq_id)["loader"] == "node:ComfyUI-FITQ"


def test_add_loader_args_shared_cli_helper():
    ap = argparse.ArgumentParser()
    cl.add_loader_args(ap)
    ns = ap.parse_args(["--loader", "ComfyUI-FITQ", "--loader", "*.gguf=ComfyUI-GGUF:UnetLoaderGGUF"])
    reg = cl.registry_from_args(ns)
    assert reg is not None and len(reg.specs) == 2
    assert reg.specs[0].target == "ComfyUI-FITQ"
    assert reg.specs[1].pattern == "*.gguf"


# ---------------------------------------------------------------------------
# Zero-torch header auto-detection (`--loader auto`)
# ---------------------------------------------------------------------------
def _write_sft(path: Path, tensors: dict[str, tuple[str, list[int], bytes]], metadata: dict | None = None) -> Path:
    import json as _json
    import struct as _struct

    hdr: dict = {}
    data = bytearray()
    for name, (dt, shp, raw) in tensors.items():
        hdr[name] = {"dtype": dt, "shape": shp, "data_offsets": [len(data), len(data) + len(raw)]}
        data.extend(raw)
    if metadata:
        hdr["__metadata__"] = metadata
    hb = _json.dumps(hdr).encode("utf-8")
    path.write_bytes(_struct.pack("<Q", len(hb)) + hb + bytes(data))
    return path


def test_detect_loader_gguf_fitq_user_plugin_and_native(tmp_path, monkeypatch):
    import json as _json

    comfy = tmp_path / "ComfyUI"
    (comfy / "custom_nodes" / "ComfyUI-GGUF").mkdir(parents=True)
    (comfy / "custom_nodes" / "ComfyUI-GGUF" / "__init__.py").write_text("", encoding="utf-8")
    (comfy / "custom_nodes" / "ComfyUI-FITQ").mkdir(parents=True)
    (comfy / "custom_nodes" / "ComfyUI-FITQ" / "__init__.py").write_text("", encoding="utf-8")

    # Isolate user_dir so host user/loaders/ plugins never affect this test
    udir = tmp_path / "user"
    loaders_dir = udir / "loaders"
    loaders_dir.mkdir(parents=True)
    monkeypatch.setenv("DITQUANT_USER_DIR", str(udir))

    # 1. Native BF16 and native NVFP4 -> None
    bf16 = _write_sft(tmp_path / "orig.safetensors", {"blocks.0.q.weight": ("BF16", [4, 4], b"\x00" * 32)})
    nvfp4_cq = _json.dumps({"format": "nvfp4"}).encode("utf-8")
    nvfp4 = _write_sft(tmp_path / "nvfp4.safetensors", {
        "blocks.0.q.weight": ("U8", [4, 8], b"\x00" * 32),
        "blocks.0.q.comfy_quant": ("U8", [len(nvfp4_cq)], nvfp4_cq),
    })
    assert cl.detect_loader(bf16, comfyui_path=comfy) is None
    assert cl.detect_loader(nvfp4, comfyui_path=comfy) is None

    # 2. GGUF -> ComfyUI-GGUF:UnetLoaderGGUF (installed vs missing)
    gguf = tmp_path / "model-Q4_K_M.gguf"
    gguf.write_bytes(b"GGUF\x03\x00\x00\x00")
    det_g = cl.detect_loader(gguf, comfyui_path=comfy)
    assert det_g is not None and det_g.format_label == "gguf"
    assert det_g.spec == "ComfyUI-GGUF:UnetLoaderGGUF" and det_g.installed is True and det_g.error is None
    assert det_g.scoped_spec_for(gguf) == "*.gguf=ComfyUI-GGUF:UnetLoaderGGUF"

    empty_comfy = tmp_path / "EmptyComfy"
    (empty_comfy / "custom_nodes").mkdir(parents=True)
    det_g_miss = cl.detect_loader(gguf, comfyui_path=empty_comfy)
    assert det_g_miss is not None and det_g_miss.installed is False and det_g_miss.error

    # 3. FITQ via .comfy_quant AND via _quantization_metadata
    fitq_cq = _json.dumps({"format": "fitq", "code": "nf4"}).encode("utf-8")
    fitq = _write_sft(tmp_path / "anima-fitq.safetensors", {
        "blocks.0.q.weight": ("U8", [4, 8], b"\x00" * 32),
        "blocks.0.q.comfy_quant": ("U8", [len(fitq_cq)], fitq_cq),
    })
    det_f = cl.detect_loader(fitq, comfyui_path=comfy)
    assert det_f is not None and det_f.format_label == "fitq"
    assert det_f.spec == "ComfyUI-FITQ" and det_f.installed is True and det_f.error is None

    fitq_meta = _write_sft(
        tmp_path / "fitq-meta.safetensors",
        {"blocks.0.q.weight": ("U8", [4, 8], b"\x00" * 32)},
        metadata={"_quantization_metadata": _json.dumps({"layers": {"blocks.0.q": {"format": "fitq"}}})},
    )
    assert cl.detect_loader(fitq_meta, comfyui_path=comfy).spec == "ComfyUI-FITQ"

    # 4. Generic user plugin under <user_dir>/loaders/*.py with detect() + load()
    (loaders_dir / "vendor_fmt.py").write_text(
        "class _MP:\n"
        "    def __init__(self, tag): self.model = object(); self.tag = tag\n"
        "def detect(path, *, comfyui_path=None):\n"
        "    if 'vendorfmt' not in path.name.lower():\n"
        "        return None\n"
        "    if 'broken' in path.name.lower():\n"
        "        return {'format': 'vendorfmt', 'spec': None, 'error': 'ambiguous vendor family'}\n"
        "    return {'format': 'vendorfmt', 'spec': 'vendor_fmt.py:mode=fast', 'reason': 'vendorfmt header'}\n"
        "def load(env, path, mode='std'):\n"
        "    return _MP(f'vendor:{mode}:{path.name}')\n",
        encoding="utf-8",
    )
    # Leading-underscore helper modules are ignored by plugin discovery
    (loaders_dir / "_helper.py").write_text("def detect(path): raise RuntimeError('must be ignored')\n", encoding="utf-8")

    vendor_ok = _write_sft(tmp_path / "model-vendorfmt.safetensors", {"blocks.0.q.weight": ("U8", [4, 4], b"\x00" * 16)})
    det_v = cl.detect_loader(vendor_ok, comfyui_path=comfy)
    assert det_v is not None and det_v.format_label == "vendorfmt"
    assert det_v.spec == "vendor_fmt.py:mode=fast" and det_v.installed is True and det_v.error is None

    reg_auto = cl.build_registry(["auto"])
    assert reg_auto.cache_id_for(vendor_ok, comfyui_path=comfy) == "plugin:vendor_fmt.py:mode=fast"
    mp_v = cl.load_model(_FakeEnv(comfy), vendor_ok, reg_auto)
    assert mp_v.tag == "vendor:fast:model-vendorfmt.safetensors"

    # Native model still returns None even with user plugin installed
    assert cl.detect_loader(bf16, comfyui_path=comfy) is None

    vendor_err = _write_sft(tmp_path / "broken-vendorfmt.safetensors", {"blocks.0.q.weight": ("U8", [4, 4], b"\x00" * 16)})
    det_ve = cl.detect_loader(vendor_err, comfyui_path=comfy)
    assert det_ve is not None and det_ve.spec is None and det_ve.error == "ambiguous vendor family"


def test_loader_auto_resolution_override_precedence_and_cache_parity(tmp_path):
    import json as _json

    comfy = tmp_path / "ComfyUI"
    (comfy / "custom_nodes" / "ComfyUI-FITQ").mkdir(parents=True)
    (comfy / "custom_nodes" / "ComfyUI-FITQ" / "__init__.py").write_text("LOADED = True\n", encoding="utf-8")
    (comfy / "custom_nodes" / "ComfyUI-GGUF").mkdir(parents=True)
    (comfy / "custom_nodes" / "ComfyUI-GGUF" / "__init__.py").write_text(
        "class _MP:\n    def __init__(self, d): self.model = object(); self.dequant = d\n"
        "class UnetLoaderGGUF:\n"
        "    @classmethod\n    def INPUT_TYPES(cls): return {'required': {'unet_name': ([],)}}\n"
        "    FUNCTION = 'load'\n"
        "    def load(self, unet_name): return (_MP('default'),)\n"
        "class UnetLoaderGGUFAdvanced:\n"
        "    @classmethod\n    def INPUT_TYPES(cls): return {'required': {'unet_name': ([],), 'dequant_dtype': (['default', 'float16'],)}}\n"
        "    FUNCTION = 'load'\n"
        "    def load(self, unet_name, dequant_dtype): return (_MP(dequant_dtype),)\n"
        "NODE_CLASS_MAPPINGS = {'UnetLoaderGGUF': UnetLoaderGGUF, 'UnetLoaderGGUFAdvanced': UnetLoaderGGUFAdvanced}\n",
        encoding="utf-8",
    )

    bf16 = _write_sft(tmp_path / "orig.safetensors", {"blocks.0.q.weight": ("BF16", [4, 4], b"\x00" * 32)})
    fitq_cq = _json.dumps({"format": "fitq"}).encode("utf-8")
    fitq = _write_sft(tmp_path / "cand-fitq.safetensors", {
        "blocks.0.q.weight": ("U8", [4, 8], b"\x00" * 32),
        "blocks.0.q.comfy_quant": ("U8", [len(fitq_cq)], fitq_cq),
    })
    gguf = tmp_path / "cand-Q4_K_M.gguf"
    gguf.write_bytes(b"GGUF\x03\x00\x00\x00")

    reg_auto = cl.build_registry(["auto"])
    assert reg_auto is not None
    # Native model -> None (cache ID matches native 100%)
    assert reg_auto.cache_id_for(bf16, is_ref=True, comfyui_path=comfy) is None
    # FITQ & GGUF match exact canonical IDs of manual specs (shared cache!)
    assert reg_auto.cache_id_for(fitq, comfyui_path=comfy) == "node:ComfyUI-FITQ"
    assert reg_auto.cache_id_for(gguf, comfyui_path=comfy) == "node:ComfyUI-GGUF:UnetLoaderGGUF"

    # Explicit override before `auto` wins for GGUF while `auto` handles FITQ + native
    reg_mix = cl.build_registry([
        "*.gguf=ComfyUI-GGUF:UnetLoaderGGUFAdvanced:dequant_dtype=float16",
        "auto",
    ])
    env = _FakeEnv(comfy)
    assert cl.load_model(env, bf16, reg_mix, is_ref=True).tag == "native"
    assert cl.load_model(env, fitq, reg_mix).tag == "native"  # Type A imported FITQ, then native load
    mp_g = cl.load_model(env, gguf, reg_mix)
    assert mp_g.dequant == "float16"

    # Missing node fails fast under `--loader auto`
    empty_comfy = tmp_path / "NoNodes"
    (empty_comfy / "custom_nodes").mkdir(parents=True)
    with pytest.raises(RuntimeError, match="ComfyUI-GGUF"):
        reg_auto.cache_id_for(gguf, comfyui_path=empty_comfy)
