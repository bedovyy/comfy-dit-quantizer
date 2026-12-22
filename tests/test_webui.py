"""Tests for the WebUI bridge adapter, progress telemetry, and HTTP/SSE server."""
from __future__ import annotations

import argparse
from http.server import ThreadingHTTPServer
import importlib.util
import io
import json
from pathlib import Path
import sys
import threading
from urllib.error import HTTPError
from urllib.request import Request, urlopen

from PIL import Image
import pytest

REPO = Path(__file__).resolve().parents[1]
SERVER = REPO / "webui" / "server.py"
BRIDGE = REPO / "webui" / "bridge.py"


def _load_module(name: str, path: Path):
    spec = importlib.util.spec_from_file_location(name, path)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


def _server():
    module = _load_module("webui_server", SERVER)
    module.__dict__["CFG"] = argparse.Namespace(repo_root=REPO, comfyui=None)
    return module


def _bridge():
    return _load_module("webui_bridge", BRIDGE)


# ---------------------------------------------------------------------------
# Existing contract tests (preserved)
# ---------------------------------------------------------------------------
def test_the_form_never_passes_policy():
    """`--policy` makes the CLI read no CONFIG, and the form always sends one."""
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
    server = _server()
    flags = {"algorithm": "ldlq", "scale": "none", "hessian_dir": "/tmp/h"}
    argv = server.Handler._preview_argv(
        None, {"config": "c.yaml", "src": ["a.safetensors"], "dst": "o.safetensors", "flags": flags}
    )
    assert argv[-len(server.build_flag_args(flags)):] == server.build_flag_args(flags)
    assert "c.yaml" in argv and "a.safetensors" in argv and "o.safetensors" in argv


def test_preview_survives_an_empty_form():
    server = _server()
    argv = server.Handler._preview_argv(None, {})
    assert "<config>" in argv and "<src>" in argv and "<dst.safetensors>" in argv


# ---------------------------------------------------------------------------
# Bridge schema, config inspection, flag scoping, T2 preview & progress
# ---------------------------------------------------------------------------
def test_bridge_schema_reads_cli_vocabulary_and_defaults():
    br = _bridge()
    schema = br.get_schema(REPO)
    assert "nvfp4" in schema["catalog"]["policies"]
    assert "ldlq" in schema["calibrated_algorithms"]
    assert "rtn" not in schema["calibrated_algorithms"]
    assert schema["sequential_only_algorithms"] == ["gptaq"]
    assert schema["calibration_defaults"]["mode"] == "global"
    assert schema["calibration_defaults"]["compute_dtype"] == "auto"
    assert schema["calibration_defaults"]["hessian_dtype"] == "fp16"
    assert schema["calibration_defaults"]["awq"]["alpha_step"] == pytest.approx(0.1)


def test_bridge_inspect_config_merges_v2_subblocks():
    br = _bridge()
    yaml_text = """
algorithm: ldlq
scale: amax
rules:
  - match: [""]
    policy: nvfp4
    options: {awq: true, input_scale: true}
calibration:
  mode: sequential
  steps: 8
  clip: {path: qwen_3_06b_base.safetensors, type: qwen_image}
  sequential: {per_block: 4}
  ptq: {actorder: true, damp: 0.02}
  gptaq: {alpha: 0.5, trust: false}
  awq: {alpha_step: 0.05}
"""
    info = br.inspect_config_text(REPO, yaml_text, ".yaml")
    assert info["ok"] is True
    assert info["algorithm"] == "ldlq"
    assert info["policies"] == ["nvfp4"]
    assert info["needs_hessian"] is True
    assert info["rule_only_needs_hessian"] is False
    assert info["uses_awq"] is True
    assert info["uses_input_scale"] is True
    assert info["has_clip"] is True
    eff = info["calibration_effective"]
    assert eff["mode"] == "sequential"
    assert eff["steps"] == 8
    assert eff["per_block"] == 4
    assert eff["actorder"] is True
    assert eff["alpha"] == pytest.approx(0.5)
    assert eff["trust"] is False
    assert eff["awq"]["alpha_step"] == pytest.approx(0.05)


def test_bridge_flag_scoping_by_mode_and_tristate_actorder():
    br = _bridge()
    # Global mode omits --per-block; keeps --hessian-dir & --hessian-dtype
    g = br.build_flag_args({
        "mode": "global", "hessian_dir": "/tmp/h", "hessian_dtype": "fp32",
        "per_block": "4", "actorder": "true", "verify": True,
    })
    assert "--mode" in g and "global" in g
    assert "--hessian-dir" in g and "--hessian-dtype" in g
    assert "--per-block" not in g
    assert "--actorder" in g and "--verify" in g

    # Sequential mode omits global-only flags; keeps --per-block & --no-actorder
    s = br.build_flag_args({
        "mode": "sequential", "hessian_dir": "/tmp/h", "hessian_dtype": "fp32",
        "calibration_groups": "2", "per_block": "8", "actorder": "false",
    })
    assert "--per-block" in s and "8" in s
    assert "--hessian-dir" not in s and "--hessian-dtype" not in s and "--calibration-groups" not in s
    assert "--no-actorder" in s


def test_bridge_t2_preview_and_progress_normalization(tmp_path):
    br = _bridge()
    cfg = br.BridgeConfig(
        repo_root=REPO,
        models_dir=tmp_path,
        results_dir=tmp_path / "res",
        comfyui=tmp_path / "ComfyUI",
    )
    argv = br.preview_t2_argv(cfg, {
        "models": ["orig.safetensors", "q1.safetensors"],
        "input": "webui/samples/anima-basic.json",
        "pixels": "final",
        "images": True,
        "images_steps": "final",
        "steps": 8,
    })
    assert "--pixels" in argv and "final" in argv
    assert "--images-steps" in argv
    assert "--steps" in argv and "8" in argv

    # Rich progress.py event
    n1 = br.normalize_progress({
        "phase": "prompts", "i": 2, "n": 8, "step": 2, "steps": 4,
        "label": "prompt 3", "elapsed_s": 5.0, "eta_s": 11.0,
    })
    assert n1["phase"] == "prompts"
    assert n1["pct"] == pytest.approx(31.2, abs=0.1)
    assert n1["eta_s"] == 11.0

    # Legacy compare_latents event
    n2 = br.normalize_progress({"done": 3, "total": 6, "model": "q1", "sample": "fox", "seconds": 1.4})
    assert n2["phase"] == "samples" and n2["pct"] == pytest.approx(50.0) and n2["label"] == "q1/fox"


def test_progress_bars_emit_json_only_when_env_opt_in(monkeypatch):
    from ditquant.ptq.progress import Bar, Bars

    # Default (env unset): zero PROGRESS output when piped
    monkeypatch.delenv("DITQUANT_PROGRESS_JSON", raising=False)
    buf = io.StringIO()
    bar = Bar(4, desc="quantize", stream=buf)
    bar.set_desc("layer0")
    for _ in range(4):
        bar.step()
    bar.close()
    assert buf.getvalue() == ""

    # Opt-in (WebUI sets DITQUANT_PROGRESS_JSON=1): emits structured JSON lines
    monkeypatch.setenv("DITQUANT_PROGRESS_JSON", "1")
    buf2 = io.StringIO()
    bar2 = Bar(2, desc="pixels", stream=buf2)
    bar2.set_desc("m1/s0")
    bar2.step()
    bar2.step()
    bar2.close()
    lines = [ln for ln in buf2.getvalue().splitlines() if ln.startswith("PROGRESS ")]
    assert len(lines) >= 2
    last = json.loads(lines[-1][len("PROGRESS "):])
    assert last["phase"] == "pixels" and last["i"] == 2 and last["n"] == 2

    buf3 = io.StringIO()
    bars = Bars(2, 4, desc="prompts", stream=buf3)
    bars.begin()
    bars.callback(1, None, None, 4)
    bars.end()
    bars.outer()
    bars.close()
    blines = [ln for ln in buf3.getvalue().splitlines() if ln.startswith("PROGRESS ")]
    assert len(blines) >= 2
    blast = json.loads(blines[-1][len("PROGRESS "):])
    assert blast["phase"] == "prompts" and blast["i"] == 1 and blast["n"] == 2


# ---------------------------------------------------------------------------
# Live HTTP endpoint smoke test (real ThreadingHTTPServer on ephemeral port)
# ---------------------------------------------------------------------------
def test_http_server_endpoints_and_static_assets(tmp_path):
    srv_mod = _server()
    br = _bridge()

    res_dir = tmp_path / "results"
    res_dir.mkdir()
    # Create a sample T2 run with PNGs to exercise /api/t2/runs, /result, /image
    img_dir = res_dir / "demo-run.images"
    img_dir.mkdir()
    Image.new("RGB", (16, 16), (40, 120, 200)).save(img_dir / "orig__s0__s007.png")
    (res_dir / "demo-run.json").write_text(json.dumps({
        "reference": "orig",
        "created": "2026-12-23",
        "models": [{"name": "orig"}, {"name": "q1"}],
        "samples": [{"name": "s0", "steps": 8}],
        "summary": [{"model": "q1", "snr_db": 15.2}],
        "pixel_summary": [{"model": "q1", "px_lpips": 0.081, "px_lpips_patch": 0.21}],
        "images": {"orig": {"s0": ["orig__s0__s007.png"]}},
    }), encoding="utf-8")

    srv_mod.CFG = argparse.Namespace(
        repo_root=REPO,
        models_dir=tmp_path,
        results_dir=res_dir,
        comfyui=None,
        gpu="Test GPU",
        _bridge=br.BridgeConfig(
            repo_root=REPO,
            models_dir=tmp_path,
            results_dir=res_dir,
            comfyui=None,
            gpu="Test GPU",
        ),
    )

    httpd = ThreadingHTTPServer(("127.0.0.1", 0), srv_mod.Handler)
    port = httpd.server_address[1]
    t = threading.Thread(target=httpd.serve_forever, daemon=True)
    t.start()
    base = f"http://127.0.0.1:{port}"
    try:
        # Static shell + decoupled assets
        for path, ct in (
            ("/", "text/html"),
            ("/static/style.css", "text/css"),
            ("/static/api.js", "application/javascript"),
            ("/static/app.js", "application/javascript"),
        ):
            with urlopen(base + path) as r:
                assert r.status == 200
                assert ct in r.headers.get("Content-Type", "")

        # Env + schema
        with urlopen(base + "/api/env") as r:
            env = json.loads(r.read().decode("utf-8"))
        assert env["gpu"] == "Test GPU"
        assert "schema" in env and "calibration_defaults" in env["schema"]

        # Config inspect POST
        req = Request(
            base + "/api/config/inspect",
            data=json.dumps({"name": "all-int8-convrot-ldlq.yaml"}).encode("utf-8"),
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        with urlopen(req) as r:
            insp = json.loads(r.read().decode("utf-8"))
        assert insp["ok"] is True and insp["algorithm"] == "ldlq"

        # T2 runs, result, and image serving
        with urlopen(base + "/api/t2/runs") as r:
            runs = json.loads(r.read().decode("utf-8"))
        assert len(runs) == 1 and runs[0]["name"] == "demo-run" and runs[0]["has_images"] is True

        with urlopen(base + "/api/t2/image?run=demo-run&file=orig__s0__s007.png") as r:
            assert r.status == 200 and r.headers.get("Content-Type") == "image/png"
            assert r.read()[:4] == b"\x89PNG"

        # Path traversal must be rejected (404)
        with pytest.raises(HTTPError) as exc:
            urlopen(base + "/api/t2/image?run=demo-run&file=../../etc/passwd")
        assert exc.value.code == 404
    finally:
        httpd.shutdown()
        httpd.server_close()
