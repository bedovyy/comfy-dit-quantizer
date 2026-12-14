"""The WebUI's flag plumbing, without a browser or a server.

server.py is stdlib-only, so it loads by path like tools/inspect_bundle.py does.
"""
from __future__ import annotations

import argparse
import importlib.util
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
SERVER = REPO / "webui" / "server.py"


def _server():
    spec = importlib.util.spec_from_file_location("webui_server", SERVER)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    module.__dict__["CFG"] = argparse.Namespace(repo_root=REPO, comfyui=None)
    return module


def test_the_form_never_passes_policy():
    """`--policy` makes the CLI read no CONFIG, and the form always sends one.

    A config would land where SRC belongs and the run would fail inside
    safe_open, so the flag must not be built at all.
    """
    server = _server()
    argv = server.build_flag_args({"policy": "nvfp4", "algorithm": "ldlq"})
    assert "--policy" not in argv
    assert argv == ["--algorithm", "ldlq"]


def test_catalog_is_the_cli_vocabulary():
    server = _server()
    catalog = server.catalog_names()
    assert catalog is not None
    assert {"rtn", "gptq", "ldlq", "gptaq"} <= set(catalog["algorithms"])
    assert {"amax", "mse", "percentile", "none"} <= set(catalog["scales"])


def test_index_html_has_no_policy_field():
    html = (REPO / "webui" / "index.html").read_text(encoding="utf-8")
    assert 'id="policy"' not in html
    assert "--policy" not in html


def test_preview_reuses_the_run_flag_mapping():
    """One place turns flags into argv: the preview asks for the same one."""
    server = _server()
    flags = {"algorithm": "ldlq", "scale": "none", "hessian_dir": "/tmp/h"}
    argv = server.Handler._preview_argv(
        None, {"config": "c.yaml", "src": ["a.safetensors"], "dst": "o.safetensors", "flags": flags}
    )
    assert argv[-len(server.build_flag_args(flags)):] == server.build_flag_args(flags)
    assert "c.yaml" in argv and "a.safetensors" in argv and "o.safetensors" in argv


def test_preview_survives_an_empty_form():
    """Typing a destination must not make the preview an error."""
    server = _server()
    argv = server.Handler._preview_argv(None, {})
    assert "<config>" in argv and "<src>" in argv and "<dst.safetensors>" in argv
