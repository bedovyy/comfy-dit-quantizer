"""Tests for the WebUI bridge adapter, progress telemetry, and HTTP/SSE server."""
from __future__ import annotations

import argparse
import io
import json
import sys
import threading
from http.server import ThreadingHTTPServer
from pathlib import Path
from urllib.error import HTTPError
from urllib.request import Request, urlopen

import pytest
from PIL import Image

from webui import bridge as _WEBUI_BRIDGE
from webui import server as _WEBUI_SERVER

REPO = Path(__file__).resolve().parents[1]


def _server():
    _WEBUI_SERVER.CFG = argparse.Namespace(repo_root=REPO, comfyui=None)
    _WEBUI_SERVER.JOBS = _WEBUI_SERVER.JobManager()
    return _WEBUI_SERVER


def _bridge():
    return _WEBUI_BRIDGE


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
    assert schema["calibration_defaults"]["hessian_dtype"] == "fp32"
    assert schema["hessian_dtypes"] == ["fp32", "corr16"]
    assert schema["calibration_defaults"]["alpha"] == pytest.approx(0.25)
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


def test_bridge_flag_scoping_by_mode_and_tristate_actorder(tmp_path):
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

    # Group-preserving actorder mode emits --actorder-group and validates cleanly in inspect_config_text
    gg = br.build_flag_args({"mode": "global", "actorder": "group"})
    assert "--actorder-group" in gg and "--actorder" not in gg
    info = br.inspect_config_text(
        REPO,
        "algorithm: ldlq\ncalibration:\n  ptq: {actorder: group}\nrules:\n  - {match: [''], policy: nvfp4}\n",
        ".yaml",
    )
    assert info["ok"] and not info["schema_errors"]
    assert info["calibration_effective"]["actorder"] == "group"

    # Multi-resolution + aspect_ratios schema inspection & CLI flag emission
    mr = br.build_flag_args({"mode": "global", "calib_resolution": "1024,1536", "calib_ratios": "1:1,2:3,3:2"})
    assert "--calib-resolution" in mr and "1024,1536" in mr
    assert "--calib-ratios" in mr and "1:1,2:3,3:2" in mr
    mr_info = br.inspect_config_text(
        REPO,
        "algorithm: ldlq\ncalibration:\n  resolution: [1024, 1536]\n  aspect_ratios: ['1:1', '2:3', '3:2']\nrules:\n  - {match: [''], policy: nvfp4}\n",
        ".yaml",
    )
    assert mr_info["ok"] and not mr_info["schema_errors"]
    assert mr_info["calibration_effective"]["resolution"] == [1024, 1536]
    assert mr_info["calibration_effective"]["aspect_ratios"] == ["1:1", "2:3", "3:2"]
    bad_mr = br.inspect_config_text(
        REPO,
        "algorithm: ldlq\ncalibration:\n  resolution: [1024, 8]\n  aspect_ratios: ['bad']\nrules:\n  - {match: [''], policy: nvfp4}\n",
        ".yaml",
    )
    assert any("resolution" in e for e in bad_mr["schema_errors"])
    assert any("aspect_ratios" in e for e in bad_mr["schema_errors"])
    bad_info = br.inspect_config_text(
        REPO,
        "algorithm: ldlq\ncalibration:\n  ptq: {actorder: bogus}\nrules:\n  - {match: [''], policy: nvfp4}\n",
        ".yaml",
    )
    assert any("actorder" in e for e in bad_info["schema_errors"])

    # Schema exposes format_capabilities and inspect_config_text reports predictable fallbacks
    schema = br.get_schema(REPO)
    assert "format_capabilities" in schema
    assert schema["format_capabilities"]["mxfp8"]["fit_group"] is None
    assert schema["format_capabilities"]["nvfp4"]["fit_group"]["size"] == 16
    assert schema["format_capabilities"]["nvfp4"]["refit_channel"] is False
    assert schema["format_capabilities"]["int8_tensorwise"]["refit_channel"]["when"] == "per_channel"

    fb_info = br.inspect_config_text(
        REPO,
        "algorithm: ldlq\ncalibration:\n  ptq: {actorder: group, refit_channel: ls}\nrules:\n  - {match: [''], policy: mxfp8}\n",
        ".yaml",
    )
    assert fb_info["ok"]
    fb_codes = {x["code"] for x in fb_info["fallbacks"]}
    assert fb_codes == {"actorder_group_fallback", "refit_channel_unsupported"}

    # nvfp4 with actorder: group has no actorder fallback
    assert info["fallbacks"] == []

    # CLI --validate-only JSON carries identical fallback advisories
    import json
    import subprocess
    import sys

    tmp_cfg = tmp_path / "fb_validate.yaml"
    tmp_cfg.write_text(
        "algorithm: ldlq\ncalibration:\n  ptq: {actorder: group}\nrules:\n  - {match: [''], policy: mxfp8}\n",
        encoding="utf-8",
    )
    proc = subprocess.run(
        [sys.executable, str(REPO / "main.py"), "quantize", "--validate-only", str(tmp_cfg)],
        capture_output=True,
        text=True,
    )
    assert proc.returncode == 0, proc.stderr
    parsed = json.loads(proc.stdout)
    assert parsed["ok"] is True
    assert [x["code"] for x in parsed["fallbacks"]] == ["actorder_group_fallback"]


def test_bridge_compare_preview_and_progress_normalization(tmp_path):
    br = _bridge()
    cfg = br.BridgeConfig(
        repo_root=REPO,
        models_dir=tmp_path,
        results_dir=tmp_path / "res",
        comfyui=tmp_path / "ComfyUI",
    )
    argv = br.preview_compare_argv(cfg, {
        "models": ["orig.safetensors", "q1.safetensors"],
        "input": "samples/default-64.json",
        "clip": "qwen_3_06b_base.safetensors",
        "clip_type": "qwen_image",
        "vae": "qwen_image_vae.safetensors",
        "max_samples": 12,
        "sample_order": "random",
        "pixels": "final",
        "images": True,
        "images_steps": "final",
        "steps": 8,
    })
    assert "--pixels" in argv and "final" in argv
    assert "--cache-dir" in argv
    assert "--images" in argv and "cache" in argv
    assert "--images-steps" in argv
    assert "--clip" in argv and "qwen_3_06b_base.safetensors" in argv
    assert "--clip-type" in argv and "qwen_image" in argv
    assert "--vae" in argv and "qwen_image_vae.safetensors" in argv
    assert "--max-samples" in argv and "12" in argv
    assert "--sample-order" in argv and "random" in argv
    assert "--steps" in argv and "8" in argv
    assert "--no-cache" not in argv

    argv_nc = br.preview_compare_argv(cfg, {
        "models": ["orig.safetensors", "q1.safetensors"],
        "input": "samples/default-64.json",
        "no_cache": True,
    })
    assert "--no-cache" in argv_nc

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
        # Static shell + modular ES assets
        for path, ct in (
            ("/", "text/html"),
            ("/static/style.css", "text/css"),
            ("/static/api.js", "application/javascript"),
            ("/static/js/main.js", "application/javascript"),
            ("/static/js/state.js", "application/javascript"),
            ("/static/js/modals.js", "application/javascript"),
            ("/static/js/jobs.js", "application/javascript"),
            ("/static/js/quantize.js", "application/javascript"),
            ("/static/js/compare.js", "application/javascript"),
            ("/static/js/results.js", "application/javascript"),
            ("/static/js/ab_viewer.js", "application/javascript"),
            ("/static/js/inspector.js", "application/javascript"),
        ):
            with urlopen(base + path) as r:
                assert r.status == 200
                assert ct in r.headers.get("Content-Type", "")

        # Env + schema
        with urlopen(base + "/api/env") as r:
            env = json.loads(r.read().decode("utf-8"))
        assert env["gpu"] == "Test GPU"
        assert "schema" in env and "calibration_defaults" in env["schema"]

        # Config inspect + dump POST round-trip
        req = Request(
            base + "/api/config/inspect",
            data=json.dumps({"name": "all-int8-convrot-ldlq.yaml"}).encode("utf-8"),
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        with urlopen(req) as r:
            insp = json.loads(r.read().decode("utf-8"))
        assert insp["ok"] is True and insp["algorithm"] == "ldlq" and isinstance(insp["raw"], dict)

        req_dump = Request(
            base + "/api/config/dump",
            data=json.dumps({"raw": insp["raw"], "format": "yaml"}).encode("utf-8"),
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        with urlopen(req_dump) as r:
            dumped = json.loads(r.read().decode("utf-8"))
        assert "algorithm: ldlq" in dumped["text"]

        req_dump_json = Request(
            base + "/api/config/dump",
            data=json.dumps({"raw": insp["raw"], "format": "json"}).encode("utf-8"),
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        with urlopen(req_dump_json) as r:
            dumped_j = json.loads(r.read().decode("utf-8"))
        assert json.loads(dumped_j["text"])["algorithm"] == "ldlq"

        # Compare runs, result, and image serving
        with urlopen(base + "/api/compare/runs") as r:
            runs = json.loads(r.read().decode("utf-8"))
        assert len(runs) == 1 and runs[0]["name"] == "demo-run" and runs[0]["has_images"] is True

        with urlopen(base + "/api/compare/image?run=demo-run&file=orig__s0__s007.png") as r:
            assert r.status == 200 and r.headers.get("Content-Type") == "image/png"
            assert r.read()[:4] == b"\x89PNG"

        # Path traversal must be rejected (404)
        with pytest.raises(HTTPError) as exc:
            urlopen(base + "/api/compare/image?run=demo-run&file=../../etc/passwd")
        assert exc.value.code == 404

        # /api/files/refresh clears ComfyUI path cache cleanly
        req_ref = Request(
            base + "/api/files/refresh",
            data=b"{}",
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        with urlopen(req_ref) as r:
            assert json.loads(r.read().decode("utf-8"))["ok"] is True

        # /api/files?kind=prompts and /api/prompt GET
        with urlopen(base + "/api/files?kind=prompts") as r:
            prompts = json.loads(r.read().decode("utf-8"))
        assert any(p["name"] == "default-64.txt" and p["count"] == 64 for p in prompts)
        with urlopen(base + "/api/prompt?name=default-64.txt") as r:
            assert r.status == 200 and len(r.read()) > 100

        # /api/compare/delete removes run JSON + images dir cleanly
        req_del = Request(
            base + "/api/compare/delete",
            data=json.dumps({"names": ["demo-run"]}).encode("utf-8"),
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        with urlopen(req_del) as r:
            dres = json.loads(r.read().decode("utf-8"))
        assert dres["ok"] is True and dres["deleted"] == ["demo-run"]
        assert not (res_dir / "demo-run.json").exists()
        assert not (res_dir / "demo-run.images").exists()

        # /api/check-dst: auto-appends .safetensors and detects existing files
        existing = tmp_path / "existing.safetensors"
        existing.write_bytes(b"1234")
        req_dst = Request(
            base + "/api/check-dst",
            data=json.dumps({"dst": "existing"}).encode("utf-8"),
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        with urlopen(req_dst) as r:
            st = json.loads(r.read().decode("utf-8"))
        assert st["valid"] is True and st["exists"] is True and st["normalized"] == "existing.safetensors"
        assert st["rename_normalized"] == "existing_1.safetensors"
        assert st["rename_suffix"] == "_1"

        # Collision chain: existing.safetensors + existing_1.safetensors -> existing_2.safetensors
        (tmp_path / "existing_1.safetensors").write_bytes(b"5678")
        with urlopen(req_dst) as r:
            st2 = json.loads(r.read().decode("utf-8"))
        assert st2["rename_normalized"] == "existing_2.safetensors"
        assert st2["rename_suffix"] == "_2"

        # Already-numbered dst with nested dir: quantized/m_1 -> quantized/m_3 when _1 and _2 exist
        qdir = tmp_path / "quantized"
        qdir.mkdir()
        (qdir / "m_1.safetensors").write_bytes(b"1")
        (qdir / "m_2.safetensors").write_bytes(b"2")
        req_dst_num = Request(
            base + "/api/check-dst",
            data=json.dumps({"dst": "quantized/m_1.safetensors"}).encode("utf-8"),
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        with urlopen(req_dst_num) as r:
            st3 = json.loads(r.read().decode("utf-8"))
        assert st3["exists"] is True
        assert st3["rename_normalized"] == "quantized/m_3.safetensors"
        assert st3["rename_suffix"] == "_3"
    finally:
        httpd.shutdown()
        httpd.server_close()
        t.join(timeout=2.0)


def test_bridge_comfyui_validation_and_models_dir_resolution(tmp_path, monkeypatch):
    br = _bridge()
    # Non-existent dir fails
    p, src, notice, err = br.resolve_comfyui_arg(tmp_path / "missing")
    assert p is None and err is not None

    # Dir without comfy/ & folder_paths.py fails
    fake = tmp_path / "not_comfy"
    fake.mkdir()
    p, src, notice, err = br.resolve_comfyui_arg(fake)
    assert p is None and err is not None and "folder_paths.py" in err

    # Real-looking checkout passes; --comfyui overrides COMFYUI_PATH with notice
    real = tmp_path / "ComfyUI"
    (real / "comfy").mkdir(parents=True)
    (real / "folder_paths.py").write_text("# stub\n")
    (real / "models" / "diffusion_models").mkdir(parents=True)

    other = tmp_path / "OtherComfy"
    (other / "comfy").mkdir(parents=True)
    (other / "folder_paths.py").write_text("# stub\n")
    monkeypatch.setenv("COMFYUI_PATH", str(other))

    p, src, notice, err = br.resolve_comfyui_arg(real)
    assert err is None and p == real.resolve() and src == "cli" and notice is not None

    # Env fallback works when --comfyui is None
    p2, src2, notice2, err2 = br.resolve_comfyui_arg(None)
    assert err2 is None and p2 == other.resolve() and src2 == "env" and notice2 is None

    # Auto models_dir from ComfyUI vs explicit --models-dir vs default
    mdir, msrc = br.resolve_models_dir(REPO, real, None)
    assert mdir == (real / "models").resolve() and msrc == "comfyui"
    explicit = tmp_path / "custom_models"
    mdir2, msrc2 = br.resolve_models_dir(REPO, real, explicit)
    assert mdir2 == explicit.resolve() and msrc2 == "cli"
    mdir3, msrc3 = br.resolve_models_dir(REPO, None, None)
    assert mdir3 == (REPO / "models").resolve() and msrc3 == "default"


def test_bridge_inspect_catches_v1_unknown_keys_and_counts_prompts():
    br = _bridge()
    v1_yaml = """
algorithm: ldlq
rules:
  - {match: [""], policy: int8_convrot}
calibration:
  mode: global
  actorder: false
"""
    info = br.inspect_config_text(REPO, v1_yaml, ".yaml")
    assert info["ok"] is True
    assert any("actorder" in e for e in info["schema_errors"])
    assert any("int8_convrot" in e for e in info["schema_errors"])
    assert isinstance(info["prompt_count"], int) and info["prompt_count"] > 0


def test_validate_plan_rejects_bad_comfyui_before_calibration(tmp_path, monkeypatch):
    from ditquant.config import ConfigError, parse
    from ditquant.pipeline import validate_plan

    monkeypatch.setenv("COMFYUI_PATH", str(tmp_path / "nonexistent_comfy"))
    cfg = parse({
        "algorithm": "ldlq",
        "rules": [{"match": [""], "policy": "int8_tensorwise"}],
    })
    with pytest.raises(ConfigError, match="ComfyUI checkout not found"):
        validate_plan(cfg)


def test_compare_latents_load_spec_negative_fallback(tmp_path):
    from tools.compare_latents import load_spec

    sp = tmp_path / "s.json"
    sp.write_text(json.dumps({
        "negative": "global neg",
        "steps": 10,
        "width": 768,
        "height": 768,
        "samples": [
            {"name": "a", "prompt": "cat"},
            {"name": "b", "prompt": "dog", "negative": "override neg"},
        ],
    }), encoding="utf-8")
    _, samples = load_spec(str(sp))
    assert samples[0]["negative"] == "global neg" and samples[0]["steps"] == 10
    assert samples[1]["negative"] == "override neg"


def test_bridge_comfyui_index_falls_back_on_broken_config(tmp_path):
    """A broken/v1 config must still resolve models from ComfyUI's default folders."""
    br = _bridge()
    (tmp_path / "configs").mkdir()
    (tmp_path / "configs" / "broken.yaml").write_text("calibration:\n  actorder: false\n", encoding="utf-8")

    comfy = tmp_path / "ComfyUI"
    (comfy / "models" / "diffusion_models").mkdir(parents=True)
    (comfy / "models" / "text_encoders").mkdir(parents=True)
    (comfy / "models" / "vae").mkdir(parents=True)
    m_p = comfy / "models" / "diffusion_models" / "m.safetensors"
    c_p = comfy / "models" / "text_encoders" / "c.safetensors"
    v_p = comfy / "models" / "vae" / "v.safetensors"
    for p in (m_p, c_p, v_p):
        p.write_bytes(b"0")

    cfg = br.BridgeConfig(
        repo_root=tmp_path,
        models_dir=tmp_path / "empty_models",
        results_dir=tmp_path / "res",
        comfyui=comfy,
    )
    assert br.list_model_items(cfg, "diffusion", "broken.yaml") == [{"name": "m.safetensors", "path": str(m_p.resolve())}]
    assert br.list_model_items(cfg, "clip", "broken.yaml") == [{"name": "c.safetensors", "path": str(c_p.resolve())}]
    assert br.list_model_items(cfg, "vae", "broken.yaml") == [{"name": "v.safetensors", "path": str(v_p.resolve())}]


def test_bridge_refresh_invalidates_comfyui_index_cache(tmp_path):
    """After files are moved/added on disk, clearing cache must rescan folders cleanly."""
    br = _bridge()
    comfy = tmp_path / "ComfyUI"
    diff = comfy / "models" / "diffusion_models"
    diff.mkdir(parents=True)
    (diff / "a.safetensors").write_bytes(b"1")

    cfg = br.BridgeConfig(
        repo_root=REPO,
        models_dir=tmp_path / "empty",
        results_dir=tmp_path / "res",
        comfyui=comfy,
    )
    assert [m["name"] for m in br.list_model_items(cfg, "diffusion")] == ["a.safetensors"]
    # Add a second model after startup
    (diff / "moved.safetensors").write_bytes(b"2")
    assert len(br.list_model_items(cfg, "diffusion")) == 1  # cached
    br.clear_path_cache(cfg)
    refreshed = br.list_model_items(cfg, "diffusion")
    assert [m["name"] for m in refreshed] == ["a.safetensors", "moved.safetensors"]


def test_bridge_save_dir_and_combined_model_discovery(tmp_path, monkeypatch):
    """Quantized models in save_dir/quantized and models_dir/quantized merge with ComfyUI without duplicates."""
    br = _bridge()
    comfy = tmp_path / "ComfyUI"
    diff = tmp_path / "ext" / "diffusion_models"
    (diff / "quantized").mkdir(parents=True)
    orig = diff / "orig.safetensors"
    orig.write_bytes(b"1")
    q_in_diff = diff / "quantized" / "q1.safetensors"
    q_in_diff.write_bytes(b"2")
    legacy_q = tmp_path / "ext" / "quantized"
    legacy_q.mkdir(parents=True)
    q_legacy = legacy_q / "q_old.safetensors"
    q_legacy.write_bytes(b"3")

    import ditquant.paths as pathsmod

    monkeypatch.setattr(pathsmod, "model_dirs", lambda _root, kind, _folders=None: [diff] if kind == "diffusion" else [])
    save_dir = br.resolve_save_dir(tmp_path / "ext", comfy, None, REPO)
    assert save_dir == diff.resolve()

    cfg = br.BridgeConfig(
        repo_root=REPO,
        models_dir=tmp_path / "ext",
        results_dir=tmp_path / "res",
        comfyui=comfy,
        save_dir=save_dir,
    )
    items = br.list_model_items(cfg, "diffusion")
    names = [i["name"] for i in items]
    # q1 appears ONCE (deduped), and legacy q_old in sibling quantized/ is also discovered
    assert names == ["orig.safetensors", "quantized/q1.safetensors", "quantized/q_old.safetensors"]


def test_compare_latents_select_samples_sequential_random_and_explicit():
    from tools.compare_latents import select_samples

    items = [{"name": f"s{i}", "prompt": f"p{i}"} for i in range(64)]
    seq = select_samples(items, max_samples=16, order="sequential", seed=0)
    assert [x["name"] for x in seq] == [f"s{i}" for i in range(16)]
    r1 = select_samples(items, max_samples=16, order="random", seed=42)
    r2 = select_samples(items, max_samples=16, order="random", seed=42)
    assert len(r1) == 16 and r1 == r2 and r1 != seq
    assert len(select_samples(items, max_samples=None)) == 64

    picked = select_samples(items, only_names=["s5", "s1", "s10", "s5"])
    assert [x["name"] for x in picked] == ["s5", "s1", "s10"]
    with pytest.raises(SystemExit, match="unknown sample"):
        select_samples(items, only_names=["s0", "does_not_exist"])


def test_bridge_short_run_id_layers_and_hessian_check_http(tmp_path):
    """Compact compare run IDs never overflow 255 bytes; /api/model/layers & /api/hessians/check work."""
    import struct
    srv_mod = _server()
    br = _bridge()

    models_dir = tmp_path / "models"
    diff_dir = models_dir / "diffusion_models"
    diff_dir.mkdir(parents=True)
    res_dir = tmp_path / "results"
    res_dir.mkdir()
    hess_dir = tmp_path / "hessians"
    hess_dir.mkdir()

    # Create 7 models with very long names -> auto run name must stay short (<80 chars)
    long_models = []
    hdr_json = json.dumps({
        "blocks.0.self_attn.q_proj.weight": {"dtype": "BF16", "shape": [16, 256], "data_offsets": [0, 8192]},
        "blocks.0.adaln_modulation.weight": {"dtype": "BF16", "shape": [16, 256], "data_offsets": [8192, 16384]},
        "time_embed.0.weight": {"dtype": "F32", "shape": [16, 256], "data_offsets": [16384, 32768]},
        "blocks.0.norm.weight": {"dtype": "F32", "shape": [64], "data_offsets": [32768, 33024]},
    }).encode("utf-8")
    blob = struct.pack("<Q", len(hdr_json)) + hdr_json + (b"\x00" * 33024)
    for i in range(7):
        p = diff_dir / f"very-long-model-name-quantized-experiment-arm-{i}-nvfp4mixed-ldlq-awq.safetensors"
        p.write_bytes(blob)
        long_models.append(str(p))

    spec = tmp_path / "spec.json"
    spec.write_text(json.dumps({"samples": [{"name": "a", "prompt": "p"}]}), encoding="utf-8")
    cfg_b = br.BridgeConfig(
        repo_root=REPO,
        models_dir=models_dir,
        results_dir=res_dir,
        hessians_dir=hess_dir,
        comfyui=tmp_path / "ComfyUI",
    )
    argv, run_name, err = br.build_compare_argv(
        cfg_b,
        {"models": long_models, "input": "samples/default-64.json", "samples_selected": ["portrait-00", "crowd-01"]},
        spec_override_path=spec,
    )
    assert err is None and argv is not None and run_name is not None
    assert len(run_name) < 80
    assert "--samples" in argv and "portrait-00,crowd-01" in argv

    # HTTP smoke test for /static/js/layers.js, /api/model/layers, and /api/hessians/check
    srv_mod.CFG = argparse.Namespace(
        repo_root=REPO, models_dir=models_dir, results_dir=res_dir, hessians_dir=hess_dir,
        comfyui=None, gpu=None, _bridge=cfg_b,
    )
    httpd = ThreadingHTTPServer(("127.0.0.1", 0), srv_mod.Handler)
    port = httpd.server_address[1]
    t = threading.Thread(target=httpd.serve_forever, daemon=True)
    t.start()
    base = f"http://127.0.0.1:{port}"
    try:
        with urlopen(base + "/static/js/layers.js") as r:
            assert r.status == 200 and "application/javascript" in r.headers.get("Content-Type", "")

        req_lay = Request(
            base + "/api/model/layers",
            data=json.dumps({"model": long_models[0]}).encode("utf-8"),
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        with urlopen(req_lay) as r:
            ldata = json.loads(r.read().decode("utf-8"))
        assert ldata["ok"] is True
        assert ldata["weight_count"] == 4 and ldata["base_quantizable"] == 1
        by_name = {x["n"]: x for x in ldata["layers"]}
        assert "r" not in by_name["blocks.0.self_attn.q_proj"]
        assert by_name["blocks.0.adaln_modulation"]["r"] == "denylist"
        assert "adaln" in by_name["blocks.0.adaln_modulation"]["t"]
        assert by_name["blocks.0.norm"]["r"] == "not-2d"

        req_chk = Request(
            base + "/api/hessians/check",
            data=json.dumps({
                "config": "all-int8-convrot-ldlq.yaml",
                "src": [long_models[0]],
            }).encode("utf-8"),
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        with urlopen(req_chk) as r:
            cdata = json.loads(r.read().decode("utf-8"))
        assert cdata["status"] == "miss" and cdata["base_layers"] == 1 and cdata["total_prompts"] == 32
    finally:
        httpd.shutdown()
        httpd.server_close()
        t.join(timeout=2.0)


def test_bridge_discovers_comfyui_clip_types_and_recipes(tmp_path):
    br = _bridge()
    comfy = tmp_path / "ComfyUI"
    (comfy / "comfy").mkdir(parents=True)
    (comfy / "comfy" / "sd.py").write_text(
        "from enum import Enum\nclass CLIPType(Enum):\n    STABLE_DIFFUSION = 1\n    FLUX2 = 2\n    CUSTOM_NEXT = 3\n",
        encoding="utf-8",
    )
    (comfy / "nodes.py").write_text(
        'class CLIPLoader:\n    DESCRIPTION = "Recipes:\\ncustom_next: gemma 9B"\n',
        encoding="utf-8",
    )
    types, recipes = br.discover_comfyui_clip_info(comfy)
    assert types == ["custom_next", "flux2", "sdxl", "stable_diffusion"]
    assert "custom_next: gemma 9B" in recipes
    schema = br.get_schema(REPO, comfy)
    assert schema["clip_types"] == ["custom_next", "flux2", "sdxl", "stable_diffusion"]


def test_http_validate_supports_unsaved_config_text(tmp_path):
    """Passing `config_text` runs --validate-only against a temporary file without touching disk."""
    srv_mod = _server()
    br = _bridge()
    res_dir = tmp_path / "res"
    res_dir.mkdir()
    srv_mod.CFG = argparse.Namespace(
        repo_root=REPO,
        models_dir=tmp_path,
        results_dir=res_dir,
        comfyui=None,
        gpu=None,
        _bridge=br.BridgeConfig(repo_root=REPO, models_dir=tmp_path, results_dir=res_dir),
    )
    httpd = ThreadingHTTPServer(("127.0.0.1", 0), srv_mod.Handler)
    port = httpd.server_address[1]
    t = threading.Thread(target=httpd.serve_forever, daemon=True)
    t.start()
    try:
        req = Request(
            f"http://127.0.0.1:{port}/api/validate",
            data=json.dumps({
                "config": "all-int8-convrot.yaml",
                "config_text": "algorithm: rtn\nscale: mse\nrules:\n  - {match: [''], policy: float8_e4m3fn}\n",
                "src": [],
                "overrides": {},
            }).encode("utf-8"),
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        with urlopen(req) as r:
            out = json.loads(r.read().decode("utf-8"))
        assert out["ok"] is True
        assert out["config"]["scale"] == "mse"
        assert out["config"]["rules"][0]["policy"] == "float8_e4m3fn"
    finally:
        httpd.shutdown()
        httpd.server_close()
        t.join(timeout=2.0)


def test_bridge_resolve_models_dir_prefers_populated_diffusion_root(tmp_path, monkeypatch):
    br = _bridge()
    comfy = tmp_path / "ComfyUI"
    empty_diff = comfy / "models" / "diffusion_models"
    empty_diff.mkdir(parents=True)
    ext_diff = tmp_path / "external_store" / "diffusion_models"
    ext_diff.mkdir(parents=True)
    (ext_diff / "demo.safetensors").write_bytes(b"x")

    import ditquant.paths as pathsmod

    monkeypatch.setattr(pathsmod, "model_dirs", lambda _root, kind: [empty_diff, ext_diff] if kind == "diffusion" else [])
    mdir, src = br.resolve_models_dir(REPO, comfy, None)
    assert mdir == (tmp_path / "external_store").resolve()
    assert src == "comfyui"


def test_bridge_schema_format_options_and_dump_roundtrip():
    br = _bridge()
    schema = br.get_schema(REPO)
    assert set(schema["format_options"].keys()) == set(schema["catalog"]["policies"])
    raw = {
        "algorithm": "ldlq",
        "scale": "amax",
        "rules": [{"match": [""], "policy": "nvfp4", "options": {"awq": True, "four_over_six": True}}],
        "calibration": {"mode": "sequential", "steps": 8, "ptq": {"actorder": False}},
    }
    for fmt, suffix in (("yaml", ".yaml"), ("json", ".json")):
        dumped = br.dump_config_text(raw, fmt)
        insp = br.inspect_config_text(REPO, dumped, suffix)
        assert insp["ok"] is True
        assert insp["schema_errors"] == []
        assert insp["algorithm"] == "ldlq"
        assert insp["uses_awq"] is True


def test_bridge_injects_default_hessians_dir_only_for_global_calibrated(tmp_path):
    br = _bridge()
    hdir = tmp_path / "my_hessians"
    cfg = br.BridgeConfig(
        repo_root=REPO,
        models_dir=tmp_path,
        results_dir=tmp_path / "res",
        hessians_dir=hdir,
    )
    # Global LDLQ without explicit hessian_dir -> WebUI injects --hessian-dir
    g_argv = br.preview_quantize_argv(cfg, {"config": "all-int8-convrot-ldlq.yaml"})
    assert "--hessian-dir" in g_argv
    assert str(hdir.resolve()) in g_argv

    # RTN config -> no --hessian-dir injected
    rtn_argv = br.preview_quantize_argv(cfg, {"config": "all-int8-convrot.yaml"})
    assert "--hessian-dir" not in rtn_argv

    # Sequential override -> no --hessian-dir injected
    seq_argv = br.preview_quantize_argv(
        cfg, {"config": "all-int8-convrot-ldlq.yaml", "flags": {"mode": "sequential"}}
    )
    assert "--hessian-dir" not in seq_argv


def test_http_hessians_api_and_job_manager_reconnect(tmp_path):
    import struct

    srv_mod = _server()
    br = _bridge()
    res_dir = tmp_path / "res"
    hess_dir = tmp_path / "hessians"
    res_dir.mkdir()
    hess_dir.mkdir()

    # Write a minimal valid safetensors file with ditquant Hessian manifest metadata
    manifest = json.dumps({
        "source": {"name": "demo-dit.safetensors"},
        "n_prompts": 16,
        "steps": 8,
        "resolution": 1024,
        "dtype": "fp16",
        "layers": ["b0.q", "b0.k"],
    })
    hdr = json.dumps({"__metadata__": {"ditquant": manifest}}).encode("utf-8")
    bundle = hess_dir / "abcd-1234-cum.safetensors"
    bundle.write_bytes(struct.pack("<Q", len(hdr)) + hdr)

    srv_mod.CFG = argparse.Namespace(
        repo_root=REPO,
        models_dir=tmp_path,
        results_dir=res_dir,
        hessians_dir=hess_dir,
        comfyui=None,
        gpu=None,
        _bridge=br.BridgeConfig(
            repo_root=REPO,
            models_dir=tmp_path,
            results_dir=res_dir,
            hessians_dir=hess_dir,
        ),
    )

    httpd = ThreadingHTTPServer(("127.0.0.1", 0), srv_mod.Handler)
    port = httpd.server_address[1]
    t = threading.Thread(target=httpd.serve_forever, daemon=True)
    t.start()
    base = f"http://127.0.0.1:{port}"
    try:
        # 1. GET /api/hessians reads manifest metadata cleanly
        with urlopen(base + "/api/hessians") as r:
            hdata = json.loads(r.read().decode("utf-8"))
        assert hdata["count"] == 1
        f0 = hdata["files"][0]
        assert f0["name"] == "abcd-1234-cum.safetensors"
        assert f0["model"] == "demo-dit.safetensors"
        assert f0["n_prompts"] == 16 and f0["steps"] == 8 and f0["layers"] == 2

        # 2. POST /api/hessians/delete removes the bundle
        req_hdel = Request(
            base + "/api/hessians/delete",
            data=json.dumps({"names": ["abcd-1234-cum.safetensors"]}).encode("utf-8"),
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        with urlopen(req_hdel) as r:
            dres = json.loads(r.read().decode("utf-8"))
        assert dres["ok"] is True and dres["deleted"] == ["abcd-1234-cum.safetensors"]
        assert not bundle.exists()

        # 3. JobManager background execution + /api/job/status + /api/job/stream replay
        job = srv_mod.JOBS.start(
            "quantize",
            [
                sys.executable,
                "-c",
                'import json, time; '
                'print("PROGRESS " + json.dumps({"phase": "quantize", "i": 1, "n": 2, "label": "l0"}), flush=True); '
                'print("hello from job", flush=True); '
                'time.sleep(0.05)',
            ],
            REPO,
            br.subprocess_env(),
            meta={"dst": "quantized/demo.safetensors"},
        )
        # Reconnect stream from after=0 (simulates page reload attaching to a running/finished job)
        with urlopen(base + "/api/job/stream?after=0") as r:
            body = r.read().decode("utf-8")
        assert "event: cmd" in body
        assert "event: progress" in body
        assert "hello from job" in body
        assert "event: done" in body

        with urlopen(base + "/api/job/status") as r:
            st = json.loads(r.read().decode("utf-8"))
        assert st["id"] == job.id and st["status"] == "done" and st["exit_code"] == 0

        # 4. /api/validate supports unsaved prompt_text alongside config_text
        req_val = Request(
            base + "/api/validate",
            data=json.dumps({
                "config": "all-int8-convrot.yaml",
                "config_text": "algorithm: rtn\nscale: amax\nrules:\n  - {match: [''], policy: float8_e4m3fn}\n",
                "prompt_text": "a sunlit portrait\n",
                "src": [],
                "overrides": {},
            }).encode("utf-8"),
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        with urlopen(req_val) as r:
            vout = json.loads(r.read().decode("utf-8"))
        assert vout["ok"] is True
    finally:
        httpd.shutdown()
        httpd.server_close()
        t.join(timeout=2.0)


def test_http_compare_cache_refcount_delete_and_prune(tmp_path):
    """Compare Cache APIs: shared image serving, delete-preview, keep vs delete-orphans, prune."""
    srv_mod = _server()
    br = _bridge()

    res_dir = tmp_path / "results"
    cache_dir = tmp_path / "compare_cache"
    res_dir.mkdir()
    cache_dir.mkdir()

    # Seed two cached models (m1 shared by run1+run2; m2 only in run2)
    rel_m1_img = "aaaa1111bbbb2222/images/11223344__sample000001__s008.png"
    rel_m2_img = "cccc3333dddd4444/images/11223344__sample000001__s008.png"
    rel_m2_lat = "cccc3333dddd4444/latents/sample000001.safetensors"
    for rel, is_png in ((rel_m1_img, True), (rel_m2_img, True), (rel_m2_lat, False)):
        p = cache_dir / rel
        p.parent.mkdir(parents=True, exist_ok=True)
        if is_png:
            Image.new("RGB", (16, 16), (20, 80, 160)).save(p)
        else:
            p.write_bytes(b"0" * 4096)
    (cache_dir / "aaaa1111bbbb2222" / "meta.json").write_text(json.dumps({"name": "orig-model"}), encoding="utf-8")
    (cache_dir / "cccc3333dddd4444" / "meta.json").write_text(json.dumps({"name": "cand-model"}), encoding="utf-8")

    (res_dir / "run1.json").write_text(json.dumps({
        "reference": "orig",
        "models": [{"name": "orig", "sha16": "aaaa1111bbbb2222"}],
        "samples": [{"name": "s0", "steps": 8}],
        "images_storage": "cache",
        "images": {"orig": {"s0": [rel_m1_img]}},
        "cache_refs": [rel_m1_img],
    }), encoding="utf-8")
    (res_dir / "run2.json").write_text(json.dumps({
        "reference": "orig",
        "models": [
            {"name": "orig", "sha16": "aaaa1111bbbb2222"},
            {"name": "cand", "sha16": "cccc3333dddd4444"},
        ],
        "samples": [{"name": "s0", "steps": 8}],
        "images_storage": "cache",
        "images": {"orig": {"s0": [rel_m1_img]}, "cand": {"s0": [rel_m2_img]}},
        "cache_refs": [rel_m1_img, rel_m2_img, rel_m2_lat],
    }), encoding="utf-8")

    srv_mod.CFG = argparse.Namespace(
        repo_root=REPO,
        models_dir=tmp_path,
        results_dir=res_dir,
        compare_cache_dir=cache_dir,
        comfyui=None,
        gpu=None,
        _bridge=br.BridgeConfig(
            repo_root=REPO,
            models_dir=tmp_path,
            results_dir=res_dir,
            compare_cache_dir=cache_dir,
        ),
    )

    httpd = ThreadingHTTPServer(("127.0.0.1", 0), srv_mod.Handler)
    port = httpd.server_address[1]
    t = threading.Thread(target=httpd.serve_forever, daemon=True)
    t.start()
    base = f"http://127.0.0.1:{port}"
    try:
        # 1. Image serving from compare_cache_dir + path traversal blocked
        with urlopen(f"{base}/api/compare/image?run=run2&file={rel_m1_img}") as r:
            assert r.status == 200 and r.read()[:4] == b"\x89PNG"
        with pytest.raises(HTTPError) as exc:
            urlopen(f"{base}/api/compare/image?run=run2&file=../../etc/passwd")
        assert exc.value.code == 404

        # 2. GET /api/compare-cache reports accurate refcounts
        with urlopen(base + "/api/compare-cache") as r:
            cc = json.loads(r.read().decode("utf-8"))
        assert cc["count"] == 2 and cc["unused_files"] == 0
        by_sha = {m["sha16"]: m for m in cc["models"]}
        assert by_sha["aaaa1111bbbb2222"]["ref_count"] == 2
        assert by_sha["cccc3333dddd4444"]["ref_count"] == 1

        # 3. POST /api/compare/delete-preview for run2 finds ONLY m2's files as orphans
        req_prev = Request(
            base + "/api/compare/delete-preview",
            data=json.dumps({"names": ["run2"]}).encode("utf-8"),
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        with urlopen(req_prev) as r:
            prev = json.loads(r.read().decode("utf-8"))
        assert set(prev["orphan_files"]) == {rel_m2_img, rel_m2_lat}
        assert prev["orphan_count"] == 2 and prev["orphan_bytes"] > 4096

        # 4. Delete run2 with delete_orphans=False (default Keep Cache) -> m2 stays reusable
        req_del2 = Request(
            base + "/api/compare/delete",
            data=json.dumps({"names": ["run2"], "delete_orphans": False}).encode("utf-8"),
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        with urlopen(req_del2) as r:
            d2 = json.loads(r.read().decode("utf-8"))
        assert d2["ok"] is True and d2["cache_deleted_files"] == 0
        assert (cache_dir / rel_m2_lat).is_file() and (cache_dir / rel_m1_img).is_file()

        # 5. GET /api/compare-cache now marks m2 as unused; Prune Unused removes ONLY m2
        with urlopen(base + "/api/compare-cache") as r:
            cc2 = json.loads(r.read().decode("utf-8"))
        assert cc2["unused_files"] == 2
        req_prune = Request(
            base + "/api/compare-cache/delete",
            data=json.dumps({"prune_unused": True}).encode("utf-8"),
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        with urlopen(req_prune) as r:
            pr = json.loads(r.read().decode("utf-8"))
        assert pr["ok"] is True and pr["deleted_files"] == 2
        assert not (cache_dir / "cccc3333dddd4444").exists()
        assert (cache_dir / rel_m1_img).is_file()  # still referenced by run1!

        # 6. Delete run1 with delete_orphans=True removes m1 cleanly too
        req_del1 = Request(
            base + "/api/compare/delete",
            data=json.dumps({"names": ["run1"], "delete_orphans": True}).encode("utf-8"),
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        with urlopen(req_del1) as r:
            d1 = json.loads(r.read().decode("utf-8"))
        assert d1["ok"] is True and d1["cache_deleted_files"] == 1
        assert not (cache_dir / "aaaa1111bbbb2222").exists()
    finally:
        httpd.shutdown()
        httpd.server_close()
        t.join(timeout=2.0)


def test_webui_layout_sidebar_side_by_side_and_fullscreen_contracts():
    """Guard static UI contracts for collapsible sidebar, synced side-by-side, fullscreen & dark theme."""
    html = (REPO / "webui" / "index.html").read_text(encoding="utf-8")
    css = (REPO / "webui" / "static" / "style.css").read_text(encoding="utf-8")
    ab_js = (REPO / "webui" / "static" / "js" / "ab_viewer.js").read_text(encoding="utf-8")

    # Collapsible sidebar
    assert 'id="sidebarToggle"' in html
    assert "nav.sidebar.collapsed" in css

    # Independent clipped side-by-side panes outside single abTransformLayer
    assert 'id="abSidePaneA"' in html and 'id="abSideLayerA"' in html
    assert 'id="abSidePaneB"' in html and 'id="abSideLayerB"' in html
    assert "abSideLayerA" in ab_js and "abSideLayerB" in ab_js

    # A/B fullscreen controls & styles
    assert 'id="abFullscreenBtn"' in html and 'class="ab-top-bars"' in html
    assert "#abSection.ab-fullscreen" in css

    # No leftover fixed viewport height gaps on desktop A/B stage
    assert "calc(100vh - 188px)" not in css

    # Explicit dark-theme placeholder & theme-aware layer tree tokens
    assert "--placeholder:" in css and "::placeholder" in css
    assert "--lt-nvfp4:" in css and "--lt-leaf-alpha:" in css

    # Segmented radio-style GUI/Raw boxes + standalone Back button (no outer tool-group)
    assert 'class="seg-toggle" role="radiogroup" aria-label="Config editor view mode"' in html
    assert 'class="seg-toggle" role="radiogroup" aria-label="Sample editor view mode"' in html
    assert '<div class="ab-toolbar">\n                <button class="xs ab-fs-hide" id="abBackBtn"' in html
    assert 'id="cmpApplySamplingHints"' in html and 'id="cmpScheduler"' in html
    assert 'id="renameCfg"' in html and 'id="deleteCfg"' in html


def test_http_user_dir_copy_on_write_rename_and_delete(tmp_path):
    """`--user-dir` isolates user configs/prompts/samples with Copy-on-Write, Rename, and Delete."""
    srv_mod = _server()
    br = _bridge()
    u_dir = tmp_path / "custom_user"
    res_dir = tmp_path / "res"
    res_dir.mkdir()

    srv_mod.CFG = argparse.Namespace(
        repo_root=REPO,
        models_dir=tmp_path,
        user_dir=u_dir,
        results_dir=res_dir,
        comfyui=None,
        gpu=None,
        _bridge=br.BridgeConfig(
            repo_root=REPO,
            models_dir=tmp_path,
            results_dir=res_dir,
            user_dir=u_dir,
        ),
    )

    httpd = ThreadingHTTPServer(("127.0.0.1", 0), srv_mod.Handler)
    port = httpd.server_address[1]
    t = threading.Thread(target=httpd.serve_forever, daemon=True)
    t.start()
    base = f"http://127.0.0.1:{port}"
    try:
        # 1. /api/env reports user_dir and lists built-in presets
        with urlopen(base + "/api/env") as r:
            env = json.loads(r.read().decode("utf-8"))
        assert env["user_dir"] == str(u_dir.resolve())
        assert "anima-int8.yaml" in env["configs"]

        # 2. Copy-on-Write: saving a built-in preset name writes into user/configs/, never mutating repo preset
        preset_before = (REPO / "configs" / "anima-int8.yaml").read_text(encoding="utf-8")
        req_cow = Request(
            base + "/api/config",
            data=json.dumps({
                "name": "anima-int8.yaml",
                "text": "algorithm: rtn\nrules:\n  - {match: [''], policy: mxfp8}\n",
            }).encode("utf-8"),
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        with urlopen(req_cow) as r:
            cres = json.loads(r.read().decode("utf-8"))
        assert cres["ok"] is True and cres["name"] == "user/anima-int8.yaml"
        assert (u_dir / "configs" / "anima-int8.yaml").is_file()
        assert (REPO / "configs" / "anima-int8.yaml").read_text(encoding="utf-8") == preset_before

        # Both user copy and original preset coexist in the listing
        with urlopen(base + "/api/files?kind=config") as r:
            cfgs = json.loads(r.read().decode("utf-8"))
        assert "user/anima-int8.yaml" in cfgs and "anima-int8.yaml" in cfgs
        assert cfgs.index("user/anima-int8.yaml") < cfgs.index("anima-int8.yaml")

        # 3. Rename user config works; renaming a built-in preset is rejected (400)
        req_ren = Request(
            base + "/api/user-file/rename",
            data=json.dumps({"kind": "config", "from": "user/anima-int8.yaml", "to": "my-anima.yaml"}).encode("utf-8"),
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        with urlopen(req_ren) as r:
            rres = json.loads(r.read().decode("utf-8"))
        assert rres["ok"] is True and rres["name"] == "user/my-anima.yaml"
        assert (u_dir / "configs" / "my-anima.yaml").is_file()
        assert not (u_dir / "configs" / "anima-int8.yaml").exists()

        req_ren_preset = Request(
            base + "/api/user-file/rename",
            data=json.dumps({"kind": "config", "from": "anima-int8.yaml", "to": "hacked.yaml"}).encode("utf-8"),
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        with pytest.raises(HTTPError) as exc:
            urlopen(req_ren_preset)
        assert exc.value.code == 400

        # 4. Delete built-in preset is rejected (400); deleting user config succeeds
        req_del_preset = Request(
            base + "/api/user-file/delete",
            data=json.dumps({"kind": "config", "name": "anima-int8.yaml"}).encode("utf-8"),
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        with pytest.raises(HTTPError) as exc:
            urlopen(req_del_preset)
        assert exc.value.code == 400

        req_del = Request(
            base + "/api/user-file/delete",
            data=json.dumps({"kind": "config", "name": "user/my-anima.yaml"}).encode("utf-8"),
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        with urlopen(req_del) as r:
            dres = json.loads(r.read().decode("utf-8"))
        assert dres["ok"] is True and dres["deleted"] == "user/my-anima.yaml"
        assert not (u_dir / "configs" / "my-anima.yaml").exists()

        # 5. Prompts & samples Copy-on-Write + traversal guard
        req_p = Request(
            base + "/api/prompt",
            data=json.dumps({"name": "default-64.txt", "text": "one prompt\ntwo prompt\n"}).encode("utf-8"),
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        with urlopen(req_p) as r:
            pres = json.loads(r.read().decode("utf-8"))
        assert pres["name"] == "user/default-64.txt" and pres["count"] == 2
        assert (u_dir / "prompts" / "default-64.txt").is_file()

        req_s = Request(
            base + "/api/sample",
            data=json.dumps({"name": "my-eval.json", "text": json.dumps({"samples": [{"name": "a", "prompt": "hi"}]})}).encode("utf-8"),
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        with urlopen(req_s) as r:
            sres = json.loads(r.read().decode("utf-8"))
        assert sres["name"] == "user/my-eval.json"
        assert (u_dir / "samples" / "my-eval.json").is_file()

        req_bad = Request(
            base + "/api/config",
            data=json.dumps({"name": "../escape.yaml", "text": "algorithm: rtn\n"}).encode("utf-8"),
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        with pytest.raises(HTTPError) as exc:
            urlopen(req_bad)
        assert exc.value.code == 400
    finally:
        httpd.shutdown()
        httpd.server_close()
        t.join(timeout=2.0)


def test_model_hints_include_sampling_and_compare_passes_sampler_scheduler(tmp_path):
    import struct

    br = _bridge()
    meta = json.dumps({
        "calibration": {
            "clip": {"name": "qwen_3_06b_base.safetensors"},
            "clip_type": "qwen_image",
            "vae": {"name": "qwen_image_vae.safetensors"},
            "steps": 4,
            "cfg": 1.0,
            "resolution": 1024,
            "sampler": "euler",
            "scheduler": "beta",
        }
    })
    hdr = json.dumps({"__metadata__": {"ditquant": meta}}).encode("utf-8")
    ckpt = tmp_path / "demo.safetensors"
    ckpt.write_bytes(struct.pack("<Q", len(hdr)) + hdr)

    cfg = br.BridgeConfig(repo_root=REPO, models_dir=tmp_path, results_dir=tmp_path)
    hints = br.read_model_hints(cfg, [str(ckpt)])
    assert hints["sampling"] == {
        "steps": 4,
        "cfg": 1.0,
        "width": 1024,
        "height": 1024,
        "sampler": "euler",
        "scheduler": "beta",
    }
    argv = br.preview_compare_argv(
        cfg,
        {"models": ["a.safetensors", "b.safetensors"], "input": "samples/default-64.json", "sampler": "dpmpp_2m", "scheduler": "beta"},
    )
    assert "--sampler" in argv and argv[argv.index("--sampler") + 1] == "dpmpp_2m"
    assert "--scheduler" in argv and argv[argv.index("--scheduler") + 1] == "beta"


def test_webui_js_imports_api_methods_and_dom_ids_integrity():
    """Catch missing ES-module imports, unknown `api.*` calls, and missing DOM IDs without a browser."""
    import re

    js_dir = REPO / "webui" / "static" / "js"
    html = (REPO / "webui" / "index.html").read_text(encoding="utf-8")
    html_ids = set(re.findall(r'\bid="([^"]+)"', html))

    exports_by_file = {}
    for p in sorted(js_dir.glob("*.js")):
        txt = p.read_text(encoding="utf-8")
        exps = set(re.findall(r"export\s+(?:async\s+)?(?:function|const|let|var|class)\s+([A-Za-z0-9_$]+)", txt))
        for m in re.finditer(r"export\s*\{([^}]*)\}", txt, re.S):
            for tok in m.group(1).split(","):
                tok = tok.strip()
                if not tok:
                    continue
                exps.add(tok.split()[-1])
        exports_by_file[p.name] = exps
    state_exports = exports_by_file["state.js"]

    api_txt = (REPO / "webui" / "static" / "api.js").read_text(encoding="utf-8")
    api_methods = set(re.findall(r"^\s+([A-Za-z0-9_$]+)\s*[:(]", api_txt.split("export const api = {", 1)[1], re.M))

    for p in sorted(js_dir.glob("*.js")):
        txt = p.read_text(encoding="utf-8")
        # 1. Cross-module relative imports exist in target exports
        state_imported: set[str] = set()
        for m in re.finditer(r'import\s*\{([^}]*)\}\s*from\s*"\.\/([^"]+\.js)"', txt, re.S):
            names = re.findall(r"[A-Za-z0-9_$]+", m.group(1))
            target = m.group(2)
            assert target in exports_by_file, f"{p.name}: unknown module ./{target}"
            for n in names:
                assert n in exports_by_file[target], f"{p.name}: {n!r} not exported by ./{target}"
            if target == "state.js":
                state_imported.update(names)
        # 2. Every state.js helper called directly must be imported
        if p.name != "state.js":
            local_defs = set(re.findall(r"(?:function|const|let|var)\s+([A-Za-z0-9_$]+)", txt))
            for sym in state_exports - {"$", "state", "hooks"}:
                if re.search(rf"(?<![.\w$]){re.escape(sym)}\s*\(", txt):
                    assert sym in state_imported or sym in local_defs, (
                        f"{p.name}: calls {sym}() without importing it from ./state.js"
                    )
        # 3. Every api.<method>() exists in api.js
        for m in re.finditer(r"\bapi\.([A-Za-z0-9_$]+)\s*\(", txt):
            assert m.group(1) in api_methods, f"{p.name}: unknown api.{m.group(1)}()"
        # 4. Every $("id") exists in index.html or is created dynamically in the module
        for m in re.finditer(r'\$\("([^"]+)"\)', txt):
            eid = m.group(1)
            assert eid in html_ids or f'id="{eid}"' in txt or f"id='{eid}'" in txt, (
                f"{p.name}: missing DOM id #{eid}"
            )

    # 5. Every console bound via bindConsoleScroll(..., key) starts sticky in state.js
    state_txt = (js_dir / "state.js").read_text(encoding="utf-8")
    stick_m = re.search(r"const\s+stickMap\s*=\s*\{([^}]+)\}", state_txt)
    assert stick_m, "state.js missing stickMap"
    stick_keys = set(re.findall(r"""(?:["']([^"']+)["']|\b([A-Za-z0-9_]+))\s*:\s*true""", stick_m.group(1)))
    stick_names = {a or b for a, b in stick_keys}
    main_txt = (js_dir / "main.js").read_text(encoding="utf-8")
    for m in re.finditer(r'bindConsoleScroll\([^,]+,\s*"([^"]+)"\)', main_txt):
        assert m.group(1) in stick_names, f"stickMap in state.js missing initial key {m.group(1)!r}"


# ---------------------------------------------------------------------------
# Model Compare (Phase 1 checkpoint inspector)
# ---------------------------------------------------------------------------
def _write_tiny_safetensors(path, tensors, metadata=None):
    import struct as _struct

    header = {}
    data = bytearray()
    for name, (dtype, shape, raw) in tensors.items():
        header[name] = {"dtype": dtype, "shape": list(shape), "data_offsets": [len(data), len(data) + len(raw)]}
        data.extend(raw)
    if metadata:
        header["__metadata__"] = metadata
    hb = json.dumps(header).encode("utf-8")
    Path(path).write_bytes(_struct.pack("<Q", len(hb)) + hb + bytes(data))
    return Path(path)


def test_model_compare_inspect_bridge_and_endpoint(tmp_path):
    import struct

    srv_mod = _server()
    br = _bridge()
    res_dir = tmp_path / "results"
    res_dir.mkdir()

    def _bf16(n):
        return struct.pack(f"<{n}H", *([0x3F80] * n))  # 1.0

    ref = _write_tiny_safetensors(tmp_path / "orig.safetensors", {
        "blocks.0.mlp.layer1.weight": ("BF16", [4, 8], _bf16(32)),
        "blocks.0.attn.q_proj.weight": ("BF16", [4, 8], _bf16(32)),
    })
    cq = json.dumps({"format": "float8_e4m3fn"}).encode("utf-8")
    quant = _write_tiny_safetensors(tmp_path / "q.safetensors", {
        "blocks.0.mlp.layer1.weight": ("F8_E4M3", [4, 8], bytes([0x38] * 32)),
        "blocks.0.mlp.layer1.weight_scale": ("F32", [1], struct.pack("<f", 0.5)),
        "blocks.0.mlp.layer1.input_scale": ("F32", [], struct.pack("<f", 0.25)),
        "blocks.0.mlp.layer1.comfy_quant": ("U8", [len(cq)], bytes(cq)),
        "blocks.0.attn.q_proj.weight": ("BF16", [4, 8], _bf16(32)),
    })

    cfg = br.BridgeConfig(repo_root=REPO, models_dir=tmp_path, results_dir=res_dir, comfyui=None)

    # reference + candidate
    res = br.compare_model_metadata(cfg, str(ref), [str(quant)])
    assert res["ok"] is True
    assert [m["is_ref"] for m in res["models"]] == [True, False]
    row = next(L for L in res["layers"] if L["name"] == "blocks.0.mlp.layer1")
    assert row["diff"] is True
    assert row["per_model"][1]["format"] == "float8_e4m3fn"
    assert row["per_model"][1]["granularity"] == "per-tensor"
    assert row["per_model"][1]["act_quant"] == "static"
    assert res["models"][1]["format_counts"]["float8_e4m3fn"]["layers"] == 1
    q_row = next(L for L in res["layers"] if L["name"] == "blocks.0.attn.q_proj")
    assert q_row["diff"] is False

    # single-model inspection (no reference)
    res2 = br.compare_model_metadata(cfg, None, [str(quant)])
    assert res2["ok"] is True and len(res2["models"]) == 1 and res2["models"][0]["is_ref"] is False

    # validation
    assert br.compare_model_metadata(cfg, None, []) == {"ok": False, "error": "select at least one model"}
    miss = br.compare_model_metadata(cfg, None, ["nope.safetensors"])
    assert miss["ok"] is False and "not found" in miss["error"]
    miss_ref = br.compare_model_metadata(cfg, "nope.safetensors", [str(quant)])
    assert miss_ref["ok"] is False and "reference model not found" in miss_ref["error"]

    # HTTP round-trip
    srv_mod.CFG = argparse.Namespace(
        repo_root=REPO, models_dir=tmp_path, results_dir=res_dir, comfyui=None,
        _bridge=br.BridgeConfig(repo_root=REPO, models_dir=tmp_path, results_dir=res_dir, comfyui=None),
    )
    httpd = ThreadingHTTPServer(("127.0.0.1", 0), srv_mod.Handler)
    threading.Thread(target=httpd.serve_forever, daemon=True).start()
    base = f"http://127.0.0.1:{httpd.server_address[1]}"
    try:
        req = Request(
            base + "/api/model-compare/inspect",
            data=json.dumps({"ref": str(ref), "models": [str(quant)], "all_tensors": False}).encode("utf-8"),
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        with urlopen(req) as r:
            payload = json.loads(r.read().decode("utf-8"))
        assert payload["ok"] is True and len(payload["models"]) == 2
        assert payload["summary"]["diff"] >= 1
        assert payload["layers"] and "per_model" in payload["layers"][0]

        bad = Request(
            base + "/api/model-compare/inspect",
            data=json.dumps({"models": ["missing.safetensors"]}).encode("utf-8"),
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        with pytest.raises(HTTPError) as exc:
            urlopen(bad)
        assert exc.value.code == 404

        empty = Request(
            base + "/api/model-compare/inspect",
            data=json.dumps({"models": []}).encode("utf-8"),
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        with pytest.raises(HTTPError) as exc2:
            urlopen(empty)
        assert exc2.value.code == 400
    finally:
        httpd.shutdown()
        httpd.server_close()


def test_build_weight_compare_argv(tmp_path):
    br = _bridge()
    cfg = br.BridgeConfig(repo_root=REPO, models_dir=tmp_path, results_dir=tmp_path / "results", comfyui=None)
    argv = br.build_weight_compare_argv(
        cfg, "/m/orig.safetensors", ["/m/q1.safetensors", "/m/q2.safetensors"],
        bundle="/h/b.safetensors", json_out=tmp_path / "out.json",
    )
    assert argv[1] == str(REPO / "main.py") and argv[2] == "compare-weights"
    assert argv[argv.index("--orig") + 1] == "/m/orig.safetensors"
    assert argv[argv.index("--bundle") + 1] == "/h/b.safetensors"
    i = argv.index("--ckpts")
    assert argv[i + 1:i + 3] == ["/m/q1.safetensors", "/m/q2.safetensors"]
    assert argv[argv.index("--json") + 1] == str(tmp_path / "out.json")
    argv2 = br.build_weight_compare_argv(cfg, "/m/orig.safetensors", ["/m/q1.safetensors"], json_out=tmp_path / "o2.json")
    assert "--bundle" not in argv2


def test_model_compare_weights_endpoint_validation_and_result(tmp_path, monkeypatch):
    import struct

    srv_mod = _server()
    br = _bridge()
    res_dir = tmp_path / "results"
    res_dir.mkdir()
    hess_dir = tmp_path / "hessians"
    hess_dir.mkdir()
    work_dir = tmp_path / "work"
    save_dir = tmp_path / "models_save"
    save_dir.mkdir()

    def _bf16(n):
        return struct.pack(f"<{n}H", *([0x3F80] * n))

    ref = _write_tiny_safetensors(tmp_path / "orig.safetensors", {
        "blocks.0.mlp.layer1.weight": ("BF16", [4, 8], _bf16(32)),
    })
    quant = _write_tiny_safetensors(tmp_path / "q.safetensors", {
        "blocks.0.mlp.layer1.weight": ("BF16", [4, 8], _bf16(32)),
    })

    captured = {}

    class _FakeJob:
        def __init__(self, meta):
            self.meta = meta

        def snapshot(self):
            return {"id": 7, "kind": "weight-compare", "status": "running", "meta": self.meta}

    def _fake_start(kind, argv, cwd, env, *, meta=None, cleanup=None):
        captured.update({"kind": kind, "argv": argv, "cwd": cwd, "meta": meta or {}})
        return _FakeJob(meta or {})

    srv_mod.CFG = argparse.Namespace(
        repo_root=REPO, models_dir=tmp_path, results_dir=res_dir, comfyui=None,
        hessians_dir=hess_dir, work_dir=work_dir,
        _bridge=br.BridgeConfig(
            repo_root=REPO, models_dir=tmp_path, results_dir=res_dir, comfyui=None,
            save_dir=save_dir, hessians_dir=hess_dir, work_dir=work_dir,
        ),
    )
    monkeypatch.setattr(srv_mod.JOBS, "start", _fake_start)

    httpd = ThreadingHTTPServer(("127.0.0.1", 0), srv_mod.Handler)
    threading.Thread(target=httpd.serve_forever, daemon=True).start()
    base = f"http://127.0.0.1:{httpd.server_address[1]}"

    def _post(payload):
        req = Request(
            base + "/api/model-compare/weights",
            data=json.dumps(payload).encode("utf-8"),
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        with urlopen(req) as r:
            return json.loads(r.read().decode("utf-8"))

    try:
        # missing orig / missing ckpts -> 400
        for payload in ({"ckpts": [str(quant)]}, {"orig": str(ref), "ckpts": []}):
            req = Request(
                base + "/api/model-compare/weights",
                data=json.dumps(payload).encode("utf-8"),
                headers={"Content-Type": "application/json"},
                method="POST",
            )
            with pytest.raises(HTTPError) as exc:
                urlopen(req)
            assert exc.value.code == 400

        # missing model / missing bundle -> 404
        for payload in (
            {"orig": "missing.safetensors", "ckpts": [str(quant)]},
            {"orig": str(ref), "ckpts": ["missing.safetensors"]},
            {"orig": str(ref), "ckpts": [str(quant)], "bundle": "nope.safetensors"},
        ):
            req = Request(
                base + "/api/model-compare/weights",
                data=json.dumps(payload).encode("utf-8"),
                headers={"Content-Type": "application/json"},
                method="POST",
            )
            with pytest.raises(HTTPError) as exc:
                urlopen(req)
            assert exc.value.code == 404

        # valid request starts a weight-compare job and returns its meta
        res = _post({"orig": str(ref), "ckpts": [str(quant)]})
        assert res["ok"] is True and res["job"]["kind"] == "weight-compare"
        rid = res["result_id"]
        assert res["job"]["meta"]["result_id"] == rid
        assert captured["kind"] == "weight-compare"
        assert captured["argv"][2] == "compare-weights"
        assert "--orig" in captured["argv"] and "--ckpts" in captured["argv"]
        json_arg = captured["argv"][captured["argv"].index("--json") + 1]
        assert json_arg == str((work_dir / "inspect_cache" / f"{rid}.json").resolve())
        assert not (save_dir / "_inspect_cache").exists()

        # result endpoint: unknown id -> 404, bad id -> 400
        with pytest.raises(HTTPError) as exc:
            urlopen(base + "/api/model-compare/weights/result?id=unknown-1")
        assert exc.value.code == 404
        with pytest.raises(HTTPError) as exc:
            urlopen(base + "/api/model-compare/weights/result?id=../../etc/passwd")
        assert exc.value.code == 400

        # once the JSON exists, the endpoint returns it parsed
        payload = {"orig": str(ref), "bundle": None, str(quant): {
            "layers": 1, "kept": 0, "scored": 1,
            "mean_sqnr_db": 41.2, "min_sqnr_db": 41.2, "mean_rel_l2": 0.0087,
            "max_abs": 0.01, "mean_cos_sim": 0.99999,
            "per_layer": [{"layer": "blocks.0.mlp.layer1", "sqnr_db": 41.2, "rel_l2": 0.0087}],
        }}
        from pathlib import Path as _P
        out = _P(json_arg)
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(json.dumps(payload), encoding="utf-8")
        with urlopen(base + "/api/model-compare/weights/result?id=" + rid) as r:
            got = json.loads(r.read().decode("utf-8"))
        assert got["orig"] == str(ref) and got[str(quant)]["mean_sqnr_db"] == 41.2

        # .gguf is rejected cleanly when server has no --comfyui configured (400)
        gguf = tmp_path / "model-Q4_K_M.gguf"
        gguf.write_bytes(b"GGUF")
        req_gguf = Request(
            base + "/api/model-compare/weights",
            data=json.dumps({"orig": str(ref), "ckpts": [str(gguf)]}).encode("utf-8"),
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        with pytest.raises(HTTPError) as exc_g:
            urlopen(req_gguf)
        assert exc_g.value.code == 400
    finally:
        httpd.shutdown()
        httpd.server_close()


def test_model_compare_weights_endpoint_custom_loader_and_gguf_with_comfyui(tmp_path, monkeypatch):
    import struct

    srv_mod = _server()
    br = _bridge()
    res_dir = tmp_path / "results"
    res_dir.mkdir()
    hess_dir = tmp_path / "hessians"
    hess_dir.mkdir()
    work_dir = tmp_path / "work"
    fake_comfy = tmp_path / "ComfyUI"
    (fake_comfy / "custom_nodes" / "ComfyUI-GGUF").mkdir(parents=True)
    (fake_comfy / "custom_nodes" / "ComfyUI-GGUF" / "__init__.py").write_text("", encoding="utf-8")

    hdr = json.dumps({"blocks.0.w.weight": {"dtype": "BF16", "shape": [4, 4], "data_offsets": [0, 32]}}).encode("utf-8")
    ref = tmp_path / "ref.safetensors"
    ref.write_bytes(struct.pack("<Q", len(hdr)) + hdr + b"\x00" * 32)
    gguf = tmp_path / "cand-Q5_K_M.gguf"
    gguf.write_bytes(b"GGUF\x03\x00\x00\x00" + b"\x00" * 16)

    captured = {}

    def _fake_start(kind, argv, *args, meta=None, **kwargs):
        captured["kind"] = kind
        captured["argv"] = list(argv)
        return type("_J", (), {"id": 9, "snapshot": lambda self: {"id": 9, "kind": kind, "meta": meta or {}}})()

    monkeypatch.setattr(
        srv_mod,
        "_bridge_cfg",
        lambda: br.BridgeConfig(
            repo_root=REPO, models_dir=tmp_path, results_dir=res_dir, comfyui=fake_comfy,
            save_dir=tmp_path, hessians_dir=hess_dir, work_dir=work_dir,
        ),
    )
    monkeypatch.setattr(srv_mod.JOBS, "start", _fake_start)

    httpd = ThreadingHTTPServer(("127.0.0.1", 0), srv_mod.Handler)
    threading.Thread(target=httpd.serve_forever, daemon=True).start()
    base = f"http://127.0.0.1:{httpd.server_address[1]}"

    def _post(payload):
        req = Request(
            base + "/api/model-compare/weights",
            data=json.dumps(payload).encode("utf-8"),
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        with urlopen(req) as r:
            return json.loads(r.read().decode("utf-8"))

    try:
        # Auto mode accepts .gguf and appends --comfyui + --loader auto
        res = _post({"orig": str(ref), "ckpts": [str(gguf)], "loader_mode": "auto"})
        assert res["ok"] is True
        assert "--comfyui" in captured["argv"]
        assert captured["argv"][captured["argv"].index("--comfyui") + 1] == str(fake_comfy)
        assert "--loader" in captured["argv"]
        assert captured["argv"][captured["argv"].index("--loader") + 1] == "auto"

        # Native mode rejects .gguf (400)
        with pytest.raises(HTTPError) as exc_nat:
            _post({"orig": str(ref), "ckpts": [str(gguf)], "loader_mode": "native"})
        assert exc_nat.value.code == 400

        # Custom mode validates spec and passes it through
        res_c = _post({
            "orig": str(ref),
            "ckpts": [str(gguf)],
            "loader_mode": "custom",
            "loaders": "*.gguf=ComfyUI-GGUF:UnetLoaderGGUF",
        })
        assert res_c["ok"] is True
        assert "*.gguf=ComfyUI-GGUF:UnetLoaderGGUF" in captured["argv"]

        # Custom mode rejects invalid spec (400)
        with pytest.raises(HTTPError) as exc_bad:
            _post({
                "orig": str(ref),
                "ckpts": [str(gguf)],
                "loader_mode": "custom",
                "loaders": "../escape:Bad",
            })
        assert exc_bad.value.code == 400
    finally:
        httpd.shutdown()
        httpd.server_close()


def test_compare_argv_and_model_listing_support_custom_loaders_and_gguf(tmp_path):
    br = _bridge()
    models_dir = tmp_path / "models"
    (models_dir / "diffusion_models").mkdir(parents=True)
    ref = models_dir / "diffusion_models" / "orig.safetensors"
    gguf = models_dir / "diffusion_models" / "cand-Q4_K_M.gguf"
    ref.write_bytes(b"sft")
    gguf.write_bytes(b"GGUF")

    cfg = br.BridgeConfig(
        repo_root=REPO,
        models_dir=models_dir,
        models_dir_source="cli",
        results_dir=tmp_path / "results",
        comfyui=tmp_path / "ComfyUI",
        save_dir=models_dir,
    )
    items = br.list_model_items(cfg, "diffusion")
    by_name = {it["name"]: it for it in items}
    assert "orig.safetensors" in by_name and by_name["orig.safetensors"].get("quantizable", True) is True
    assert "cand-Q4_K_M.gguf" in by_name and by_name["cand-Q4_K_M.gguf"]["quantizable"] is False

    # No loaders -> no --loader flags
    argv_plain = br.preview_compare_argv(
        cfg, {"models": [str(ref), str(gguf)], "input": "samples/default-64.json"}
    )
    assert "--loader" not in argv_plain

    # Multiple loaders with `;` + kwargs preserved
    loaders_str = "ComfyUI-FITQ; *.gguf=ComfyUI-GGUF:UnetLoaderGGUFAdvanced:dequant_dtype=float16,patch_on_device=true"
    argv_prev = br.preview_compare_argv(
        cfg, {"models": [str(ref), str(gguf)], "input": "samples/default-64.json", "loaders": loaders_str}
    )
    loader_vals = [argv_prev[i + 1] for i, tok in enumerate(argv_prev) if tok == "--loader"]
    assert loader_vals == [
        "ComfyUI-FITQ",
        "*.gguf=ComfyUI-GGUF:UnetLoaderGGUFAdvanced:dequant_dtype=float16,patch_on_device=true",
    ]

    argv_run, _run, err = br.build_compare_argv(
        cfg, {"models": [str(ref), str(gguf)], "input": "samples/default-64.json", "loaders": loaders_str}
    )
    assert err is None and argv_run is not None
    run_loaders = [argv_run[i + 1] for i, tok in enumerate(argv_run) if tok == "--loader"]
    assert run_loaders == loader_vals

    # loader_mode="auto" emits --loader auto only when needed; "native" emits none even with stale loaders
    argv_auto_none = br.preview_compare_argv(
        cfg, {"models": [str(ref), str(ref)], "input": "samples/default-64.json", "loader_mode": "auto", "auto_loader_needed": False}
    )
    assert "--loader" not in argv_auto_none
    argv_auto_yes = br.preview_compare_argv(
        cfg, {"models": [str(ref), str(gguf)], "input": "samples/default-64.json", "loader_mode": "auto", "auto_loader_needed": True}
    )
    assert [argv_auto_yes[i + 1] for i, tok in enumerate(argv_auto_yes) if tok == "--loader"] == ["auto"]
    argv_native = br.preview_compare_argv(
        cfg, {"models": [str(ref), str(gguf)], "input": "samples/default-64.json", "loader_mode": "native", "loaders": loaders_str}
    )
    assert "--loader" not in argv_native


def test_http_compare_detect_loaders_endpoint(tmp_path):
    import struct

    srv_mod = _server()
    br = _bridge()
    comfy = tmp_path / "ComfyUI"
    (comfy / "custom_nodes" / "ComfyUI-GGUF").mkdir(parents=True)
    (comfy / "custom_nodes" / "ComfyUI-GGUF" / "__init__.py").write_text("", encoding="utf-8")

    ref = _write_tiny_safetensors(tmp_path / "orig.safetensors", {
        "blocks.0.q.weight": ("BF16", [4, 4], struct.pack("<16H", *([0x3F80] * 16))),
    })
    gguf = tmp_path / "cand-Q4_K_M.gguf"
    gguf.write_bytes(b"GGUF\x03\x00\x00\x00")

    srv_mod.CFG = argparse.Namespace(
        repo_root=REPO, models_dir=tmp_path, results_dir=tmp_path / "res", comfyui=comfy,
        _bridge=br.BridgeConfig(repo_root=REPO, models_dir=tmp_path, results_dir=tmp_path / "res", comfyui=comfy),
    )
    httpd = ThreadingHTTPServer(("127.0.0.1", 0), srv_mod.Handler)
    threading.Thread(target=httpd.serve_forever, daemon=True).start()
    base = f"http://127.0.0.1:{httpd.server_address[1]}"
    try:
        req = Request(
            base + "/api/compare/detect-loaders",
            data=json.dumps({"models": [str(ref), str(gguf)]}).encode("utf-8"),
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        with urlopen(req) as r:
            got = json.loads(r.read().decode("utf-8"))
        assert got["ok"] is True and got["needs_auto"] is True
        by_name = {it["name"]: it for it in got["items"]}
        assert by_name["orig.safetensors"]["detected"] is False
        assert by_name["cand-Q4_K_M.gguf"]["detected"] is True
        assert by_name["cand-Q4_K_M.gguf"]["spec"] == "ComfyUI-GGUF:UnetLoaderGGUF"
        assert by_name["cand-Q4_K_M.gguf"]["installed"] is True
    finally:
        httpd.shutdown()
        httpd.server_close()


def test_bridge_schema_and_inspect_support_drop_policy():
    br = _bridge()
    schema = br.get_schema(REPO)
    assert "drop" in schema["special_policies"]
    assert "drop" not in schema["defaults"]

    ok_yaml = """
scope: ["blocks."]
rules:
  - {match: ["last.down", "last.up"], policy: drop}
  - {match: [""], policy: int8_tensorwise}
"""
    info = br.inspect_config_text(REPO, ok_yaml, ".yaml")
    assert info["ok"] is True
    assert info["schema_errors"] == []
    assert info["has_drop"] is True
    assert info["policies"] == ["int8_tensorwise"]

    bad_yaml = """
rules:
  - {match: ["last.down"], policy: drop, scale: mse}
"""
    bad_info = br.inspect_config_text(REPO, bad_yaml, ".yaml")
    assert bad_info["ok"] is True
    assert any("takes no scale/algorithm/options" in e for e in bad_info["schema_errors"])

    html = (REPO / "webui" / "index.html").read_text(encoding="utf-8")
    assert 'id="cfgFilter"' in html
    assert 'id="cmpModelFilter"' in html and 'id="cmpRefFilter"' not in html
    assert 'id="insModelFilter"' in html and 'id="insRefFilter"' not in html


def test_webui_hessian_cache_tags_and_skips_awq_files(tmp_path):
    from ditquant import provenance

    br = _bridge()
    models_dir = tmp_path / "models"
    hdir = tmp_path / "hessians"
    models_dir.mkdir()
    hdir.mkdir()
    src = _write_tiny_safetensors(
        models_dir / "toy.safetensors",
        {"blocks.0.attn.wq.weight": ("BF16", [16, 32], bytes(16 * 32 * 2))},
    )
    sha = provenance.file_sha16(src)
    awq_meta = json.dumps({
        "kind": "awq",
        "dtype": "awq",
        "source": {"name": "toy.safetensors", "sha256_16": sha},
        "layers": ["blocks.0.attn.wq"],
        "n_prompts": 4,
        "steps": 8,
        "cfg": 1.0,
    })
    _write_tiny_safetensors(
        hdir / f"{sha}-deadbeef1234-awq.safetensors",
        {"blocks.0.attn.wq.act_scale": ("F32", [32], bytes(32 * 4))},
        metadata={"ditquant": awq_meta},
    )
    cfg = br.BridgeConfig(
        repo_root=REPO,
        models_dir=models_dir,
        results_dir=tmp_path / "results",
        hessians_dir=hdir,
        comfyui=None,
    )
    listed = br.list_hessian_bundles(cfg)
    assert listed["count"] == 1
    assert listed["files"][0]["is_awq"] is True
    assert listed["files"][0]["dtype"] == "awq"

    checked = br.check_hessian_cache(cfg, {
        "src": "toy.safetensors",
        "config_text": "algorithm: ldlq\nrules:\n  - {match: [''], policy: nvfp4}\n",
        "config_ext": ".yaml",
        "flags": {"mode": "global"},
    })
    assert checked["status"] == "miss"
    assert checked["same_model_count"] == 0
    assert checked["closest"] is None


def test_http_patch_inspect_preview_and_run_endpoints(tmp_path):
    import struct

    srv_mod = _server()
    br = _bridge()
    models_dir = tmp_path / "models"
    save_dir = models_dir / "quantized"
    hdir = tmp_path / "hessians"
    res_dir = tmp_path / "results"
    save_dir.mkdir(parents=True)
    hdir.mkdir()
    res_dir.mkdir()

    cq_raw = json.dumps({"format": "nvfp4"}).encode("utf-8")
    src = _write_tiny_safetensors(
        models_dir / "demo-nvfp4.safetensors",
        {
            "blocks.0.attn.q.weight": ("U8", [16, 16], bytes(256)),
            "blocks.0.attn.q.weight_scale": ("F8_E4M3", [16, 2], bytes([0x38] * 32)),
            "blocks.0.attn.q.weight_scale_2": ("F32", [1], struct.pack("<f", 0.25)),
            "blocks.0.attn.q.input_scale": ("F32", [1], struct.pack("<f", 0.02)),
            "blocks.0.attn.q.pre_quant_scale": ("BF16", [32], bytes([0x80, 0x3F] * 32)),
            "blocks.0.attn.q.comfy_quant": ("U8", [len(cq_raw)], cq_raw),
        },
    )
    bcfg = br.BridgeConfig(
        repo_root=REPO,
        models_dir=models_dir,
        save_dir=models_dir,
        results_dir=res_dir,
        hessians_dir=hdir,
        comfyui=None,
    )
    srv_mod.CFG = argparse.Namespace(
        repo_root=REPO,
        models_dir=models_dir,
        save_dir=models_dir,
        results_dir=res_dir,
        hessians_dir=hdir,
        comfyui=None,
        gpu=None,
        _bridge=bcfg,
    )
    httpd = ThreadingHTTPServer(("127.0.0.1", 0), srv_mod.Handler)
    threading.Thread(target=httpd.serve_forever, daemon=True).start()
    base = f"http://127.0.0.1:{httpd.server_address[1]}"
    try:
        # 1. /api/patch/inspect reports AWQ lock and capabilities
        req_ins = Request(
            base + "/api/patch/inspect",
            data=json.dumps({"src": str(src)}).encode("utf-8"),
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        with urlopen(req_ins) as r:
            insp = json.loads(r.read().decode("utf-8"))
        assert insp["ok"] is True
        assert insp["summary"]["awq_layers"] == 1
        assert insp["layers"][0]["capabilities"]["input_scale_inject"]["source_needed"] == "awq_only"

        # 2. /api/patch/preview dry-runs full_precision_mm + input_scale_mult
        ops = [
            {"op": "input_scale_mult", "match": ["attn.q"], "factor": 2.0},
            {"op": "full_precision_mm", "match": ["attn.q"], "value": True},
        ]
        req_prev = Request(
            base + "/api/patch/preview",
            data=json.dumps({"src": str(src), "dst": "quantized/demo-patched.safetensors", "ops": ops}).encode("utf-8"),
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        with urlopen(req_prev) as r:
            prev = json.loads(r.read().decode("utf-8"))
        assert prev["ok"] is True
        assert prev["summary"]["modified_layers"] == 1
        assert prev["layer_diffs"][0]["after"]["input_scale"] == pytest.approx(0.04, rel=1e-5)
        assert prev["layer_diffs"][0]["after"]["full_precision_matrix_mult"] is True

        # 3. /api/patch/run starts job (JSON) and GET /api/job/stream streams SSE to completion
        req_run = Request(
            base + "/api/patch/run",
            data=json.dumps({"src": str(src), "dst": "quantized/demo-patched.safetensors", "ops": ops}).encode("utf-8"),
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        with urlopen(req_run, timeout=30) as r:
            started = json.loads(r.read().decode("utf-8"))
        assert started["ok"] is True and started["job"]["kind"] == "patch"
        with urlopen(base + "/api/job/stream?after=0", timeout=30) as r:
            sse_text = r.read().decode("utf-8")
        assert "event: done" in sse_text
        assert '"exit_code": 0' in sse_text
        # Static asset ETag / 304 Not Modified under HTTP/1.1
        with urlopen(base + "/static/api.js") as r:
            etag = r.headers.get("ETag")
            assert etag and r.status == 200
        req_304 = Request(base + "/static/api.js", headers={"If-None-Match": etag})
        with pytest.raises(HTTPError) as exc_304:
            urlopen(req_304)
        assert exc_304.value.code == 304
        # Last-Event-ID header skips already-seen SSE events
        req_resume = Request(base + "/api/job/stream", headers={"Last-Event-ID": "999999"})
        with urlopen(req_resume, timeout=10) as r:
            resumed = r.read().decode("utf-8")
        assert resumed == ""
        out_p = models_dir / "quantized" / "demo-patched.safetensors"
        assert out_p.is_file()
        # Re-inspect output to verify patch landed
        out_insp = br.inspect_patch_checkpoint(bcfg, {"src": str(out_p)})
        assert out_insp["ok"] is True
        assert out_insp["layers"][0]["full_precision_matrix_mult"] is True
        assert out_insp["layers"][0]["input_scale_value"] == pytest.approx(0.04, rel=1e-5)
    finally:
        httpd.shutdown()
        httpd.server_close()

    html = (REPO / "webui" / "index.html").read_text(encoding="utf-8")
    assert 'id="navPatch"' in html and 'id="viewPatch"' in html
    assert "Model Patch" in html
    assert 'id="patchExpandBtn"' in html and 'id="patchCollapseBtn"' in html
    assert "patch-tree" in html
    assert (REPO / "webui" / "static" / "js" / "patch.js").is_file()


def test_http_preview_endpoints_return_timing_estimates(tmp_path):
    import struct

    srv_mod = _server()
    br = _bridge()
    models_dir = tmp_path / "models"
    work_dir = tmp_path / "work"
    res_dir = work_dir / "results"
    hdir = work_dir / "hessians"
    cdir = work_dir / "compare_cache"
    for d in (models_dir, res_dir, hdir, cdir):
        d.mkdir(parents=True)

    cq = json.dumps({"format": "nvfp4"}).encode("utf-8")
    orig = _write_tiny_safetensors(
        models_dir / "orig.safetensors",
        {"blocks.0.attn.q.weight": ("BF16", [16, 32], bytes(16 * 32 * 2))},
    )
    quant = _write_tiny_safetensors(
        models_dir / "quant.safetensors",
        {
            "blocks.0.attn.q.weight": ("U8", [16, 16], bytes(256)),
            "blocks.0.attn.q.weight_scale": ("F8_E4M3", [16, 2], bytes(32)),
            "blocks.0.attn.q.weight_scale_2": ("F32", [1], struct.pack("<f", 0.2)),
            "blocks.0.attn.q.comfy_quant": ("U8", [len(cq)], cq),
        },
    )
    bcfg = br.BridgeConfig(
        repo_root=REPO,
        models_dir=models_dir,
        save_dir=models_dir,
        work_dir=work_dir,
        results_dir=res_dir,
        hessians_dir=hdir,
        compare_cache_dir=cdir,
        comfyui=None,
        gpu="NVIDIA GeForce RTX 5090, 32607 MiB",
    )
    srv_mod.CFG = argparse.Namespace(
        repo_root=REPO,
        models_dir=models_dir,
        save_dir=models_dir,
        work_dir=work_dir,
        results_dir=res_dir,
        hessians_dir=hdir,
        compare_cache_dir=cdir,
        comfyui=None,
        gpu=bcfg.gpu,
        _bridge=bcfg,
    )
    httpd = ThreadingHTTPServer(("127.0.0.1", 0), srv_mod.Handler)
    threading.Thread(target=httpd.serve_forever, daemon=True).start()
    base = f"http://127.0.0.1:{httpd.server_address[1]}"
    try:
        # 1. Quantize preview returns timing estimate
        req_q = Request(
            base + "/api/preview",
            data=json.dumps({
                "config": "all-int8-convrot-ldlq.yaml",
                "src": [str(orig)],
                "dst": "out.safetensors",
                "hessian_status": "miss",
            }).encode("utf-8"),
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        with urlopen(req_q) as r:
            q_out = json.loads(r.read().decode("utf-8"))
        assert "timing" in q_out and q_out["timing"]["display"]
        assert any(s["name"] == "calibration" for s in q_out["timing"]["stages"])

        # 2. Compare preview returns cache-aware timing estimate
        req_c = Request(
            base + "/api/compare/preview",
            data=json.dumps({
                "models": [str(orig), str(quant)],
                "input": "default-64.json",
                "max_samples": 8,
            }).encode("utf-8"),
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        with urlopen(req_c) as r:
            c_out = json.loads(r.read().decode("utf-8"))
        assert "timing" in c_out and c_out["timing"]["total_pairs"] == 16
        assert c_out["timing"]["cache_hits"] == 0

        # 3. Patch preview returns timing estimate
        req_p = Request(
            base + "/api/patch/preview",
            data=json.dumps({
                "src": str(quant),
                "dst": "patched.safetensors",
                "ops": [{"op": "full_precision_mm", "value": True}],
            }).encode("utf-8"),
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        with urlopen(req_p) as r:
            p_out = json.loads(r.read().decode("utf-8"))
        assert "timing" in p_out and p_out["timing"]["display"]
    finally:
        httpd.shutdown()
        httpd.server_close()

    html = (REPO / "webui" / "index.html").read_text(encoding="utf-8")
    for dom_id in ("qTimeEstBox", "cmpTimeEstBox", "patchTimeEstBox", "owTimingBox", "patchConfirmModal"):
        assert f'id="{dom_id}"' in html


def test_schema_defaults_and_nonblocking_sha_cache(tmp_path):
    """Schema `defaults` includes all policies; large files hash in background without stalling."""
    import time

    from ditquant.safetensors_meta import sha16_cached_or_background

    br = _bridge()
    schema = br.get_schema(REPO, None)
    assert "keep" in schema["defaults"] and "error" in schema["defaults"]
    assert "nvfp4" in schema["defaults"] and "int8_tensorwise" in schema["defaults"]

    big_dummy = tmp_path / "model.safetensors"
    big_dummy.write_bytes(b"hello world" * 100)
    idx_dir = tmp_path / "cache"

    # Force async background path with sync_max_bytes=0: returns immediately with is_hashing=True
    sha, hashing = sha16_cached_or_background(big_dummy, idx_dir, sync_max_bytes=0)
    assert sha is None and hashing is True

    # Wait briefly for daemon worker to persist into _sha_index.json, then re-query -> instant hit
    for _ in range(50):
        sha2, hashing2 = sha16_cached_or_background(big_dummy, idx_dir, sync_max_bytes=0)
        if sha2 is not None:
            assert hashing2 is False and len(sha2) == 16
            break
        time.sleep(0.02)
    else:
        raise AssertionError("background sha worker did not populate _sha_index.json")


def test_http11_keepalive_unread_post_bodies_and_dump_inspect(tmp_path):
    """HTTP/1.1 Keep-Alive sockets stay clean after POST /api/files/refresh, /api/cancel, 404, and 413."""
    import http.client

    srv_mod = _server()
    br = _bridge()

    models_dir = tmp_path / "models"
    (models_dir / "diffusion_models").mkdir(parents=True)
    res_dir = tmp_path / "results"
    res_dir.mkdir()
    bcfg = br.BridgeConfig(
        repo_root=REPO,
        models_dir=models_dir,
        save_dir=models_dir,
        work_dir=tmp_path / "work",
        results_dir=res_dir,
        hessians_dir=tmp_path / "hess",
        compare_cache_dir=tmp_path / "ccache",
        comfyui=None,
    )
    srv_mod.CFG = argparse.Namespace(
        repo_root=REPO,
        models_dir=models_dir,
        save_dir=models_dir,
        work_dir=bcfg.work_dir,
        results_dir=res_dir,
        hessians_dir=bcfg.hessians_dir,
        compare_cache_dir=bcfg.compare_cache_dir,
        comfyui=None,
        gpu=None,
        _bridge=bcfg,
    )
    httpd = ThreadingHTTPServer(("127.0.0.1", 0), srv_mod.Handler)
    port = httpd.server_address[1]
    threading.Thread(target=httpd.serve_forever, daemon=True).start()
    try:
        conn = http.client.HTTPConnection("127.0.0.1", port, timeout=5)
        try:
            # 1. POST /api/files/refresh with {} body -> immediate GET on SAME Keep-Alive socket
            conn.request("POST", "/api/files/refresh", body="{}", headers={"Content-Type": "application/json"})
            r1 = conn.getresponse()
            assert r1.status == 200 and json.loads(r1.read())["ok"] is True

            conn.request("GET", "/api/files?kind=models")
            r2 = conn.getresponse()
            assert r2.status == 200 and isinstance(json.loads(r2.read()), list)

            # 2. POST /api/cancel (404 idle, unread {}) -> immediate GET on SAME Keep-Alive socket
            conn.request("POST", "/api/cancel", body="{}", headers={"Content-Type": "application/json"})
            r3 = conn.getresponse()
            assert r3.status == 404
            r3.read()

            conn.request("GET", "/api/job/status")
            r4 = conn.getresponse()
            assert r4.status == 200 and json.loads(r4.read())["active"] is False

            # 3. Unknown POST 404 with JSON body -> immediate GET on SAME Keep-Alive socket
            conn.request("POST", "/api/does-not-exist", body='{"a":1}', headers={"Content-Type": "application/json"})
            r5 = conn.getresponse()
            assert r5.status == 404
            r5.read()

            conn.request("GET", "/api/schema")
            r6 = conn.getresponse()
            assert r6.status == 200 and "defaults" in json.loads(r6.read())

            # 4. Single-roundtrip POST /api/config/dump with inspect=True
            dump_body = json.dumps({
                "raw": {"scale": "amax", "algorithm": "rtn", "rules": [{"match": [""], "policy": "int8_tensorwise"}]},
                "format": "yaml",
                "inspect": True,
                "name": "t.yaml",
            })
            conn.request("POST", "/api/config/dump", body=dump_body, headers={"Content-Type": "application/json"})
            r7 = conn.getresponse()
            d7 = json.loads(r7.read())
            assert r7.status == 200 and "int8_tensorwise" in d7["text"]
            assert d7["info"]["ok"] is True and d7["info"]["algorithm"] == "rtn"

            # 5. Oversize Content-Length -> 413 with Connection: close
            conn.putrequest("POST", "/api/config/inspect")
            conn.putheader("Content-Type", "application/json")
            conn.putheader("Content-Length", str(srv_mod.MAX_BODY + 128))
            conn.endheaders()
            r8 = conn.getresponse()
            assert r8.status == 413
            assert (r8.getheader("Connection") or "").lower() == "close"
            r8.read()
        finally:
            conn.close()
    finally:
        httpd.shutdown()
        httpd.server_close()


def test_job_stream_explicit_id_pinning(tmp_path):
    """GET /api/job/stream?id=<job_id> pins to the exact job and rejects invalid/missing IDs."""
    import http.client
    import os

    srv_mod = _server()
    br = _bridge()
    bcfg = br.BridgeConfig(
        repo_root=REPO,
        models_dir=tmp_path / "m",
        results_dir=tmp_path / "r",
        comfyui=None,
    )
    srv_mod.CFG = argparse.Namespace(
        repo_root=REPO, models_dir=bcfg.models_dir, results_dir=bcfg.results_dir, comfyui=None, gpu=None, _bridge=bcfg
    )
    httpd = ThreadingHTTPServer(("127.0.0.1", 0), srv_mod.Handler)
    port = httpd.server_address[1]
    threading.Thread(target=httpd.serve_forever, daemon=True).start()
    try:
        conn = http.client.HTTPConnection("127.0.0.1", port, timeout=5)
        try:
            conn.request("GET", "/api/job/stream?id=notanint")
            r_bad = conn.getresponse()
            assert r_bad.status == 400
            r_bad.read()

            conn.request("GET", "/api/job/stream?id=999999")
            r_miss = conn.getresponse()
            assert r_miss.status == 404
            r_miss.read()
        finally:
            conn.close()

        j1 = srv_mod.JOBS.start("test", [sys.executable, "-c", "print('FIRST_JOB_TOKEN')"], REPO, dict(os.environ))
        j1.proc.wait(timeout=5)
        j2 = srv_mod.JOBS.start("test", [sys.executable, "-c", "print('SECOND_JOB_TOKEN')"], REPO, dict(os.environ))
        j2.proc.wait(timeout=5)

        # Even after j2 became JOBS.current, ?id=<j1.id> still streams j1's exact log!
        with urlopen(f"http://127.0.0.1:{port}/api/job/stream?id={j1.id}&after=0", timeout=5) as resp:
            body = resp.read().decode("utf-8")
        assert "FIRST_JOB_TOKEN" in body and "SECOND_JOB_TOKEN" not in body
        assert "event: done" in body
    finally:
        httpd.shutdown()
        httpd.server_close()


def test_provenance_and_sha_index_bidirectional_sync(tmp_path, monkeypatch):
    """Streaming register_sha16 writes _sha_index.json and provenance.file_sha16 reads it back."""
    from ditquant import provenance
    from ditquant.safetensors_meta import sha16_cached_or_background

    work_dir = tmp_path / "work"
    monkeypatch.setenv("DITQUANT_WORK_DIR", str(work_dir))
    monkeypatch.delenv("DITQUANT_COMPARE_CACHE_DIR", raising=False)

    ckpt = tmp_path / "dummy.safetensors"
    ckpt.write_bytes(b"synthetic checkpoint payload")
    fake_sha = "0123456789abcdef"

    provenance._REGISTERED_SHA.clear()
    provenance.register_sha16(ckpt, fake_sha)

    # WebUI singleflight lookup hits immediately without background hashing (sync_max_bytes=0)
    idx_dir = work_dir / "compare_cache"
    got_sha, hashing = sha16_cached_or_background(ckpt, idx_dir, sync_max_bytes=0)
    assert got_sha == fake_sha and hashing is False

    # Clear both in-memory caches: provenance.file_sha16 reads from _sha_index.json instead of rehashing
    provenance._REGISTERED_SHA.clear()
    provenance._sha16_cached.cache_clear()
    assert provenance.file_sha16(ckpt) == fake_sha
    provenance._REGISTERED_SHA.clear()
    provenance._sha16_cached.cache_clear()


def test_hessian_cache_check_disjoint_merge_and_overlay(tmp_path):
    """check_hessian_cache detects Strategy-3 disjoint multi-bundle merge and -x<hash> overlays."""
    import struct

    from ditquant.safetensors_meta import (
        arch_hash16,
        hashes_hash16,
        hessian_exact_key,
        hessian_settings_key,
        hessian_settings_parts,
        prompt_hash16,
        prompts_hash16,
        shapes_signature16,
    )

    br = _bridge()
    models_dir = tmp_path / "models"
    diff_dir = models_dir / "diffusion_models"
    diff_dir.mkdir(parents=True)
    hdir = tmp_path / "hessians"
    hdir.mkdir()
    ccache = tmp_path / "compare_cache"
    ccache.mkdir()

    def _write_st(path: Path, hdr: dict, payload_len: int = 0) -> None:
        raw_h = json.dumps(hdr).encode("utf-8")
        path.write_bytes(struct.pack("<Q", len(raw_h)) + raw_h + (b"\x00" * payload_len))

    ckpt = diff_dir / "tiny.safetensors"
    _write_st(
        ckpt,
        {
            "blocks.0.attn.q.weight": {"dtype": "BF16", "shape": [16, 256], "data_offsets": [0, 8192]},
            "blocks.0.adaln_modulation.weight": {"dtype": "BF16", "shape": [16, 256], "data_offsets": [8192, 16384]},
        },
        payload_len=16384,
    )

    cfg_b = br.BridgeConfig(
        repo_root=REPO,
        models_dir=models_dir,
        results_dir=tmp_path / "res",
        hessians_dir=hdir,
        compare_cache_dir=ccache,
        comfyui=None,
    )

    prompts = ["alpha", "beta", "gamma", "delta"]
    p_hashes = [prompt_hash16(p) for p in prompts]
    prompt_text = "\n".join(prompts) + "\n"

    from ditquant.safetensors_meta import compute_file_sha16

    src_sha = compute_file_sha16(ckpt)
    base_shapes = {"blocks.0.attn.q": (16, 256)}
    extra_shapes = {"blocks.0.adaln_modulation": (16, 256)}
    arch = arch_hash16(base_shapes)
    extras_sig = shapes_signature16(extra_shapes)

    parts = hessian_settings_parts(src_sha, arch, None, 8, 1024, 5.0, 39, "euler", "simple", "", "auto")
    skey = hessian_settings_key(parts)
    ekey = hessian_exact_key(parts, prompts_hash16(prompts))

    def _bundle_meta(ph_slice: list[str], layers: list[str], extras: str | None = None, exact_p_hash: str | None = None) -> dict:
        m = {
            "source": {"name": ckpt.name, "bytes": ckpt.stat().st_size, "sha256_16": src_sha},
            "arch": arch,
            "clip": None,
            "steps": 8,
            "resolution": 1024,
            "cfg": 5.0,
            "seed": 39,
            "sampler": "euler",
            "scheduler": "simple",
            "negative": "",
            "compute_dtype": "auto",
            "prompts": exact_p_hash if exact_p_hash is not None else hashes_hash16(ph_slice),
            "prompt_hashes": ph_slice,
            "n_prompts": len(ph_slice),
            "layers": layers,
        }
        if extras:
            m["extras"] = extras
        return m

    # Two disjoint cumulative-format bundles covering [alpha, beta] and [gamma, delta]
    b1 = hdir / f"{src_sha}-seed1.safetensors"
    b2 = hdir / f"{src_sha}-seed2.safetensors"
    _write_st(b1, {"__metadata__": {"ditquant": json.dumps(_bundle_meta(p_hashes[:2], ["blocks.0.attn.q"]))}})
    _write_st(b2, {"__metadata__": {"ditquant": json.dumps(_bundle_meta(p_hashes[2:], ["blocks.0.attn.q"]))}})

    base_cfg_yaml = "algorithm: ldlq\ncalibration:\n  negative: ''\nrules:\n  - {match: [''], policy: int8_tensorwise}\n"
    res_merged = br.check_hessian_cache(cfg_b, {
        "config": "test.yaml",
        "config_text": base_cfg_yaml,
        "src": [str(ckpt)],
        "prompt_text": prompt_text,
    })
    assert res_merged["status"] == "merged"
    assert res_merged["covered_prompts"] == 4 and res_merged["missing_prompts"] == 0
    assert len(res_merged["merged_files"]) == 2 and res_merged["settings_key"] == skey

    # Config explicitly naming denylisted adaln_modulation requires an overlay -> base cached, overlay missing
    ov_cfg_yaml = (
        "algorithm: ldlq\n"
        "calibration:\n"
        "  negative: ''\n"
        "rules:\n"
        "  - {match: ['adaln_modulation'], policy: int8_tensorwise}\n"
        "  - {match: [''], policy: int8_tensorwise}\n"
    )
    res_ov_miss = br.check_hessian_cache(cfg_b, {
        "config": "test.yaml",
        "config_text": ov_cfg_yaml,
        "src": [str(ckpt)],
        "prompt_text": prompt_text,
    })
    assert res_ov_miss["overlay_layers"] == 1
    assert res_ov_miss["overlay_miss"] is True
    assert res_ov_miss["status"] == "partial"

    # Once the exact overlay bundle exists -> full merged hit + overlay exact!
    ov_file = hdir / f"{src_sha}-{ekey}-x{extras_sig}.safetensors"
    _write_st(
        ov_file,
        {"__metadata__": {"ditquant": json.dumps(
            _bundle_meta(p_hashes, ["blocks.0.adaln_modulation"], extras=extras_sig, exact_p_hash=prompts_hash16(prompts))
        )}},
    )
    res_ov_hit = br.check_hessian_cache(cfg_b, {
        "config": "test.yaml",
        "config_text": ov_cfg_yaml,
        "src": [str(ckpt)],
        "prompt_text": prompt_text,
    })
    assert res_ov_hit["status"] == "merged"
    assert res_ov_hit["overlay_status"] == "exact"
    assert not res_ov_hit.get("overlay_miss")

    # list_hessian_bundles marks overlay bundle with is_overlay=True
    listed = br.list_hessian_bundles(cfg_b)
    by_name = {it["name"]: it for it in listed["files"]}
    assert by_name[ov_file.name]["is_overlay"] is True
    assert by_name[b1.name]["is_overlay"] is False


def test_hessian_cache_target_rules_parity_and_overlay_only(tmp_path):
    """WebUI zero-torch target split matches core Plan/selection across deny, scope, regex, shape, and overlay-only."""
    import struct

    from ditquant.safetensors_meta import (
        arch_hash16,
        compute_file_sha16,
        hessian_exact_key,
        hessian_settings_parts,
        prompt_hash16,
        prompts_hash16,
        shapes_signature16,
    )

    br = _bridge()
    models_dir = tmp_path / "models"
    diff_dir = models_dir / "diffusion_models"
    diff_dir.mkdir(parents=True)
    hdir = tmp_path / "hessians"
    hdir.mkdir()
    ccache = tmp_path / "compare_cache"
    ccache.mkdir()

    def _write_st(path: Path, hdr: dict, payload_len: int = 0) -> None:
        raw_h = json.dumps(hdr).encode("utf-8")
        path.write_bytes(struct.pack("<Q", len(raw_h)) + raw_h + (b"\x00" * payload_len))

    ckpt = diff_dir / "flux_like.safetensors"
    _write_st(
        ckpt,
        {
            "model.diffusion_model.double_blocks.0.attn.q.weight": {
                "dtype": "BF16", "shape": [16, 256], "data_offsets": [0, 8192],
            },
            "model.diffusion_model.double_blocks.0.adaln_modulation.weight": {
                "dtype": "BF16", "shape": [16, 256], "data_offsets": [8192, 16384],
            },
            # Unaligned K=48 for int8_tensorwise (convrot_groupsize=256) -> must never enter extras
            "model.diffusion_model.double_blocks.0.adaln_small.weight": {
                "dtype": "BF16", "shape": [16, 48], "data_offsets": [16384, 17920],
            },
        },
        payload_len=17920,
    )

    cfg_b = br.BridgeConfig(
        repo_root=REPO,
        models_dir=models_dir,
        results_dir=tmp_path / "res",
        hessians_dir=hdir,
        compare_cache_dir=ccache,
        comfyui=None,
    )

    prompts = ["p0", "p1"]
    p_hashes = [prompt_hash16(p) for p in prompts]
    prompt_text = "\n".join(prompts) + "\n"
    src_sha = compute_file_sha16(ckpt)
    base_shapes = {"model.diffusion_model.double_blocks.0.attn.q": (16, 256)}
    extra_shapes = {"model.diffusion_model.double_blocks.0.adaln_modulation": (16, 256)}
    arch = arch_hash16(base_shapes)
    extras_sig = shapes_signature16(extra_shapes)

    parts = hessian_settings_parts(src_sha, arch, None, 8, 1024, 5.0, 39, "euler", "simple", "", "auto")
    ekey = hessian_exact_key(parts, prompts_hash16(prompts))

    def _meta(layers: list[str], extras: str | None = None) -> dict:
        m = {
            "source": {"name": ckpt.name, "bytes": ckpt.stat().st_size, "sha256_16": src_sha},
            "arch": arch,
            "clip": None,
            "steps": 8,
            "resolution": 1024,
            "cfg": 5.0,
            "seed": 39,
            "sampler": "euler",
            "scheduler": "simple",
            "negative": "",
            "compute_dtype": "auto",
            "prompts": prompts_hash16(prompts),
            "prompt_hashes": p_hashes,
            "n_prompts": len(prompts),
            "layers": layers,
        }
        if extras:
            m["extras"] = extras
        return m

    base_bundle = hdir / f"{src_sha}-{ekey}.safetensors"
    _write_st(base_bundle, {"__metadata__": {"ditquant": json.dumps(_meta(list(base_shapes)))}})

    # 1. `match: ["double_blocks"]` must NOT override denylist (`adaln_*`) -> exact base hit, 0 overlay layers!
    cfg_block_match = (
        "algorithm: ldlq\n"
        "calibration:\n  negative: ''\n"
        "rules:\n  - {match: ['double_blocks'], policy: int8_tensorwise}\n"
    )
    r1 = br.check_hessian_cache(cfg_b, {
        "config": "t.yaml", "config_text": cfg_block_match, "src": [str(ckpt)], "prompt_text": prompt_text,
    })
    assert r1["status"] == "exact" and r1["overlay_layers"] == 0 and not r1.get("overlay_miss")

    # 2. Top-level prefix `scope: ["model.diffusion_model.double_blocks."]` matches `model.diffusion_model.double_blocks.0.*`
    #    (while non-top-level `double_blocks.` does NOT), and inline `/regex/` in scope also works.
    cfg_non_top_scope = (
        "algorithm: ldlq\n"
        "scope: ['double_blocks.']\n"
        "calibration:\n  negative: ''\n"
        "rules:\n  - {match: [''], policy: int8_tensorwise}\n"
    )
    r2_miss = br.check_hessian_cache(cfg_b, {
        "config": "t.yaml", "config_text": cfg_non_top_scope, "src": [str(ckpt)], "prompt_text": prompt_text,
    })
    assert r2_miss["status"] == "none"

    cfg_prefix_scope = (
        "algorithm: ldlq\n"
        "regex: true\n"
        "scope: ['model.diffusion_model.double_blocks.']\n"
        "calibration:\n  negative: ''\n"
        "rules:\n"
        "  - {match: ['adaln_.*'], policy: int8_tensorwise}\n"
        "  - {match: ['.*'], policy: int8_tensorwise}\n"
    )
    r2 = br.check_hessian_cache(cfg_b, {
        "config": "t.yaml", "config_text": cfg_prefix_scope, "src": [str(ckpt)], "prompt_text": prompt_text,
    })
    assert r2["overlay_layers"] == 1 and r2["overlay_miss"] is True and r2["status"] == "partial"

    cfg_re_scope = (
        "algorithm: ldlq\n"
        "scope: ['/diffusion_model\\.double_blocks\\./']\n"
        "calibration:\n  negative: ''\n"
        "rules:\n"
        "  - {match: ['adaln_modulation'], policy: int8_tensorwise}\n"
        "  - {match: [''], policy: int8_tensorwise}\n"
    )
    r2_re = br.check_hessian_cache(cfg_b, {
        "config": "t.yaml", "config_text": cfg_re_scope, "src": [str(ckpt)], "prompt_text": prompt_text,
    })
    assert r2_re["overlay_layers"] == 1 and r2_re["overlay_miss"] is True and r2_re["status"] == "partial"

    # Invalid `/regex/` in scope is caught by zero-torch inspect_config_text
    bad_scope_info = br.inspect_config_text(
        REPO, "scope: ['/[unclosed/']\nrules:\n  - {match: [''], policy: keep}\n", ".yaml"
    )
    assert any("scope: bad regex" in e for e in bad_scope_info.get("schema_errors") or ())

    # 3. Empty `scope: []` allows all layers (does NOT filter everything out)
    cfg_empty_scope = (
        "algorithm: ldlq\n"
        "scope: []\n"
        "calibration:\n  negative: ''\n"
        "rules:\n"
        "  - {match: ['adaln_modulation'], policy: int8_tensorwise}\n"
        "  - {match: [''], policy: int8_tensorwise}\n"
    )
    r3 = br.check_hessian_cache(cfg_b, {
        "config": "t.yaml", "config_text": cfg_empty_scope, "src": [str(ckpt)], "prompt_text": prompt_text,
    })
    assert r3["overlay_layers"] == 1 and r3["overlay_miss"] is True and r3["status"] == "partial"

    # 4. Zero calibrated layers (all matched rules keep/rtn) -> status="none"
    cfg_no_cal = (
        "algorithm: ldlq\n"
        "calibration:\n  negative: ''\n"
        "rules:\n  - {match: [''], policy: int8_tensorwise, algorithm: rtn}\n"
    )
    r4 = br.check_hessian_cache(cfg_b, {
        "config": "t.yaml", "config_text": cfg_no_cal, "src": [str(ckpt)], "prompt_text": prompt_text,
    })
    assert r4["status"] == "none"

    # 5. Overlay-only config (no base layers calibrated) hits -x<hash> even with NO base bundle!
    base_bundle.unlink()
    ov_bundle = hdir / f"{src_sha}-{ekey}-x{extras_sig}.safetensors"
    _write_st(ov_bundle, {"__metadata__": {"ditquant": json.dumps(_meta(list(extra_shapes), extras=extras_sig))}})
    cfg_ov_only = (
        "algorithm: ldlq\n"
        "default: keep\n"
        "calibration:\n  negative: ''\n"
        "rules:\n  - {match: ['adaln_modulation'], policy: int8_tensorwise}\n"
    )
    r5 = br.check_hessian_cache(cfg_b, {
        "config": "t.yaml", "config_text": cfg_ov_only, "src": [str(ckpt)], "prompt_text": prompt_text,
    })
    assert r5["status"] == "exact" and r5.get("overlay_only") is True and r5["overlay_layers"] == 1


def test_server_main_respects_work_and_compare_cache_env(tmp_path, monkeypatch):
    """webui/server.py falls back to $DITQUANT_WORK_DIR and $DITQUANT_COMPARE_CACHE_DIR when flags omitted."""
    srv_mod = _server()
    work = tmp_path / "custom_work"
    cc = tmp_path / "custom_ccache"
    monkeypatch.setenv("DITQUANT_WORK_DIR", str(work))
    monkeypatch.setenv("DITQUANT_COMPARE_CACHE_DIR", str(cc))

    captured = {}

    class _DummyServer:
        def __init__(self, addr, _handler):
            captured["addr"] = addr

        def serve_forever(self):
            raise KeyboardInterrupt

        def server_close(self):
            captured["closed"] = True

    monkeypatch.setattr(srv_mod, "ThreadingHTTPServer", _DummyServer)
    prev_cfg = srv_mod.CFG
    try:
        rc = srv_mod.main(["--port", "0"])
        assert rc == 0
        assert srv_mod.CFG.work_dir == work.resolve()
        assert srv_mod.CFG.results_dir == (work / "results").resolve()
        assert srv_mod.CFG.hessians_dir == (work / "hessians").resolve()
        assert srv_mod.CFG.compare_cache_dir == cc.resolve()
        assert captured.get("closed") is True
    finally:
        srv_mod.CFG = prev_cfg


def test_schema_exposes_format_shape_rules_and_csrf_post_guard(tmp_path):
    """Schema exposes FORMAT_SHAPE_RULES from catalog, and cross-site/non-JSON POSTs are blocked."""
    import http.client

    from ditquant.catalog import FORMAT_SHAPE_RULES

    srv_mod = _server()
    br = _bridge()
    schema = br.get_schema(REPO, None)
    assert schema["format_shape_rules"] == {k: dict(v) for k, v in FORMAT_SHAPE_RULES.items()}

    bcfg = br.BridgeConfig(
        repo_root=REPO,
        models_dir=tmp_path / "m",
        results_dir=tmp_path / "r",
        comfyui=None,
    )
    srv_mod.CFG = argparse.Namespace(
        repo_root=REPO, models_dir=bcfg.models_dir, results_dir=bcfg.results_dir, comfyui=None, gpu=None, _bridge=bcfg
    )
    httpd = ThreadingHTTPServer(("127.0.0.1", 0), srv_mod.Handler)
    port = httpd.server_address[1]
    threading.Thread(target=httpd.serve_forever, daemon=True).start()
    try:
        # 1. Cross-site Sec-Fetch-Site -> 403
        conn = http.client.HTTPConnection("127.0.0.1", port, timeout=5)
        try:
            conn.request(
                "POST", "/api/files/refresh", body="{}",
                headers={"Content-Type": "application/json", "Sec-Fetch-Site": "cross-site"},
            )
            r1 = conn.getresponse()
            assert r1.status == 403
            r1.read()
        finally:
            conn.close()

        # 2. Mismatched Origin -> 403
        conn = http.client.HTTPConnection("127.0.0.1", port, timeout=5)
        try:
            conn.request(
                "POST", "/api/files/refresh", body="{}",
                headers={"Content-Type": "application/json", "Origin": "https://evil.example"},
            )
            r2 = conn.getresponse()
            assert r2.status == 403
            r2.read()
        finally:
            conn.close()

        # 3. text/plain Content-Type -> 415
        conn = http.client.HTTPConnection("127.0.0.1", port, timeout=5)
        try:
            conn.request(
                "POST", "/api/files/refresh", body="{}",
                headers={"Content-Type": "text/plain"},
            )
            r3 = conn.getresponse()
            assert r3.status == 415
            r3.read()
        finally:
            conn.close()

        # 4. Matching same-origin Host + Origin + application/json -> 200
        conn = http.client.HTTPConnection("127.0.0.1", port, timeout=5)
        try:
            conn.request(
                "POST", "/api/files/refresh", body="{}",
                headers={
                    "Content-Type": "application/json",
                    "Sec-Fetch-Site": "same-origin",
                    "Origin": f"http://127.0.0.1:{port}",
                },
            )
            r4 = conn.getresponse()
            assert r4.status == 200 and json.loads(r4.read())["ok"] is True
        finally:
            conn.close()
    finally:
        httpd.shutdown()
        httpd.server_close()


def test_compare_attention_argv_and_cache_timing(tmp_path):
    """WebUI compare argv emits --attention for non-default backends and isolates cache timing hits."""
    from tools import compare_cache as cc

    br = _bridge()
    models_dir = tmp_path / "models"
    diff_dir = models_dir / "diffusion_models"
    diff_dir.mkdir(parents=True)
    m1 = diff_dir / "ref.safetensors"
    m2 = diff_dir / "cand.safetensors"
    m1.write_bytes(b"ref-bytes")
    m2.write_bytes(b"cand-bytes")
    ccache = tmp_path / "compare_cache"
    ccache.mkdir()
    user_dir = tmp_path / "user"
    (user_dir / "samples").mkdir(parents=True)
    spec_text = json.dumps({
        "steps": 8, "width": 512, "height": 512, "cfg": 1.0, "sampler": "euler",
        "samples": [{"name": "s0", "prompt": "a red fox", "seed": 0}],
    })
    spec_p = user_dir / "samples" / "spec.json"
    spec_p.write_text(spec_text, encoding="utf-8")

    cfg_b = br.BridgeConfig(
        repo_root=REPO,
        models_dir=models_dir,
        results_dir=tmp_path / "res",
        user_dir=user_dir,
        compare_cache_dir=ccache,
        comfyui=tmp_path / "ComfyUI",
    )

    # default omits --attention; ck / flash emit --attention <backend>
    argv_def = br.preview_compare_argv(cfg_b, {"models": [str(m1), str(m2)], "input": "user/samples/spec.json"})
    assert "--attention" not in argv_def
    argv_ck = br.preview_compare_argv(
        cfg_b, {"models": [str(m1), str(m2)], "input": "user/samples/spec.json", "attention": "ck"}
    )
    assert "--attention" in argv_ck and argv_ck[argv_ck.index("--attention") + 1] == "ck"

    # Populate SDPA cache entry -> default hits 2/2, ck hits 0/2
    id1 = cc.model_cache_id(m1, cache_dir=ccache)
    id2 = cc.model_cache_id(m2, cache_dir=ccache)
    clip_spec = {"path": "qwen.safetensors", "type": "qwen_image"}
    skey_sdpa = cc.sample_cache_key(
        {"prompt": "a red fox", "negative": "", "seed": 0, "steps": 8, "cfg": 1.0, "sampler": "euler", "width": 512, "height": 512},
        clip_spec,
    )
    for mid in (id1, id2):
        p = ccache / mid / "latents" / f"{skey_sdpa}.safetensors"
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_bytes(b"stub")

    est_sdpa = br.estimate_compare_preview(
        cfg_b,
        {"models": [str(m1), str(m2)], "input": "user/samples/spec.json", "clip": "qwen.safetensors", "clip_type": "qwen_image"},
    )
    est_ck = br.estimate_compare_preview(
        cfg_b,
        {"models": [str(m1), str(m2)], "input": "user/samples/spec.json", "clip": "qwen.safetensors", "clip_type": "qwen_image", "attention": "ck"},
    )
    assert est_sdpa is not None and est_sdpa["cache_hits"] == 2
    assert est_ck is not None and est_ck["cache_hits"] == 0


def test_list_compare_runs_sorts_newest_first_and_exposes_mtime(tmp_path):
    """Saved runs sort by created timestamp (falling back to mtime), newest first."""
    import os

    from webui import bridge as br

    res_dir = tmp_path / "results"
    res_dir.mkdir()
    # Custom-named run created newer than timestamped run must still sort first.
    (res_dir / "20261227-100000-old.json").write_text(
        json.dumps({"created": "2026-12-27T10:00:00", "reference": "orig", "models": ["orig"], "samples": []}),
        encoding="utf-8",
    )
    (res_dir / "anima-custom-newest.json").write_text(
        json.dumps({"created": "2026-12-29T00:30:00", "reference": "orig", "models": ["orig"], "samples": []}),
        encoding="utf-8",
    )
    no_ts = res_dir / "legacy-no-created.json"
    no_ts.write_text(json.dumps({"reference": "orig", "models": ["orig"], "samples": []}), encoding="utf-8")
    os.utime(no_ts, (1700000000, 1700000000))

    cfg_b = br.BridgeConfig(repo_root=REPO, models_dir=tmp_path, results_dir=res_dir)
    runs = br.list_compare_runs(cfg_b)
    assert [r["name"] for r in runs] == [
        "anima-custom-newest",
        "20261227-100000-old",
        "legacy-no-created",
    ]
    assert all(isinstance(r["mtime"], float) and r["mtime"] > 0 for r in runs)


def test_compare_preview_resolves_random_sample_selection_matching_cli(tmp_path):
    """WebUI random sample selection preview matches compare_latents.select_samples bit-for-bit."""
    from tools.compare_latents import select_samples
    from webui import bridge as br

    samples = [{"name": f"s{i:02d}", "prompt": f"prompt {i}", "seed": 100 + i} for i in range(20)]
    spec_path = tmp_path / "user" / "samples" / "mix.json"
    spec_path.parent.mkdir(parents=True)
    spec_path.write_text(json.dumps({"samples": samples}), encoding="utf-8")

    cfg_b = br.BridgeConfig(
        repo_root=REPO, models_dir=tmp_path, results_dir=tmp_path / "results", user_dir=tmp_path / "user"
    )
    for seed_val, expected_seed in ((None, 0), (0, 0), (42, 42)):
        payload = {"input": "user/samples/mix.json", "max_samples": 6, "sample_order": "random"}
        if seed_val is not None:
            payload["seed"] = seed_val
        _, chosen = br.resolve_compare_selected_samples(cfg_b, payload)
        cli_chosen = select_samples(samples, max_samples=6, order="random", seed=expected_seed)
        assert [n for n, _ in chosen] == [s["name"] for s in cli_chosen]


def test_browser_url_and_gui_session_guards(monkeypatch):
    """--auto-launch maps wildcard hosts to loopback and skips SSH/CI sessions."""
    srv = _server()
    assert srv._browser_url("0.0.0.0", 8239) == "http://127.0.0.1:8239"
    assert srv._browser_url("", 8239) == "http://127.0.0.1:8239"
    assert srv._browser_url("::", 8239) == "http://[::1]:8239"
    assert srv._browser_url("127.0.0.1", 8239) == "http://127.0.0.1:8239"
    assert srv._browser_url("192.168.1.5", 9000) == "http://192.168.1.5:9000"

    monkeypatch.setenv("SSH_CONNECTION", "1.2.3.4 12345 5.6.7.8 22")
    assert srv._has_gui_session() is False
    monkeypatch.delenv("SSH_CONNECTION", raising=False)
    monkeypatch.setenv("CI", "true")
    assert srv._has_gui_session() is False


def test_calibration_modes_global_first_and_utf8_subprocess_env(monkeypatch):
    """Schema puts global calibration mode first and subprocess_env forces UTF-8."""
    br = _bridge()
    schema = br.get_schema(REPO)
    assert schema["calibration_modes"][0] == "global"
    assert set(schema["calibration_modes"]) == {"global", "sequential"}

    monkeypatch.delenv("PYTHONUTF8", raising=False)
    env = br.subprocess_env(None)
    assert env["PYTHONUTF8"] == "1"


def test_detect_gpu_falls_back_to_amd_smi(monkeypatch):
    """detect_gpu() falls back to amd-smi JSON when nvidia-smi is unavailable."""
    import subprocess as sp

    from webui.services import env as env_mod

    amd_json = json.dumps({
        "gpu_data": [
            {"asic": {"market_name": "AMD Radeon AI PRO R9700"}, "vram": {"size": {"value": 32624, "unit": "MB"}}},
        ]
    })

    def fake_run(cmd, **kw):
        if cmd[0] == "nvidia-smi":
            raise FileNotFoundError("nvidia-smi")
        if cmd[0] == "amd-smi":
            return sp.CompletedProcess(cmd, 0, stdout=amd_json, stderr="")
        raise AssertionError(f"unexpected command: {cmd}")

    monkeypatch.setattr(env_mod.subprocess, "run", fake_run)
    assert env_mod.detect_gpu() == "AMD Radeon AI PRO R9700, 32624 MB"


def test_webui_quantize_clears_stale_clip_vae_on_rtn_and_algo_switch():
    """Switching from a calibrated preset to RTN then PTQ must never leak prior CLIP/VAE."""
    quant_js = (REPO / "webui" / "static" / "js" / "quantize.js").read_text(encoding="utf-8")
    main_js = (REPO / "webui" / "static" / "js" / "main.js").read_text(encoding="utf-8")

    # 1. renderCalibrationGui() (called by renderConfigGui) must reset cfgClipPath/cfgClipType/cfgVaePath
    #    unconditionally (before returning on `!s.needsCal`), so hidden DOM inputs never keep a prior preset's values.
    assert "renderCalibrationGui(raw, s, rules);" in quant_js
    rg_start = quant_js.index("function renderCalibrationGui(")
    rg_end = quant_js.index("export function renderConfigGui()", rg_start)
    rg_body = quant_js[rg_start:rg_end]
    cal_toggle_idx = rg_body.index('$("qCfgCalibCard").classList.toggle("hidden", !s.needsCal)')
    if_cal_idx = rg_body.index("if (!s.needsCal) return;", cal_toggle_idx)
    clip_fill_idx = rg_body.index('fillNamedFileSelect($("cfgClipPath")', cal_toggle_idx)
    type_fill_idx = rg_body.index('fillNamedFileSelect($("cfgClipType")', cal_toggle_idx)
    vae_fill_idx = rg_body.index('fillNamedFileSelect($("cfgVaePath")', cal_toggle_idx)
    assert cal_toggle_idx < clip_fill_idx < if_cal_idx
    assert cal_toggle_idx < type_fill_idx < if_cal_idx
    assert cal_toggle_idx < vae_fill_idx < if_cal_idx

    # 2. loadModels() must derive cfgClip/cfgVae solely from state.cfgObj.calibration (never DOM fallback).
    assert ': $("cfgClipPath").value' not in main_js
    assert ': $("cfgVaePath").value' not in main_js
    assert 'fillNamedFileSelect($("cfgClipType"), clipTypes, $("cfgClipType").value' not in main_js


def test_bridge_build_plan_argv_validation_and_full_args(tmp_path):
    """build_plan_argv validates inputs, resolves paths safely, and emits exact CLI flags."""
    br = _bridge()
    comfy_dir = tmp_path / "ComfyUI"
    comfy_dir.mkdir()
    models_dir = tmp_path / "models"
    (models_dir / "diffusion_models").mkdir(parents=True)
    model_p = models_dir / "diffusion_models" / "anima.safetensors"
    model_p.write_bytes(b"")
    gguf_p = models_dir / "diffusion_models" / "bad.gguf"
    gguf_p.write_bytes(b"")
    hess_dir = tmp_path / "hessians"
    hess_dir.mkdir()
    hess_p = hess_dir / "h.safetensors"
    hess_p.write_bytes(b"")
    json_out = tmp_path / "plan-1.json"

    cfg_no_comfy = br.BridgeConfig(repo_root=REPO, models_dir=models_dir, results_dir=tmp_path)
    argv, err = br.build_plan_argv(cfg_no_comfy, {"model": str(model_p), "clip": "c.safetensors"}, json_out=json_out)
    assert argv is None and "ComfyUI" in err["error"]

    cfg = br.BridgeConfig(
        repo_root=REPO, models_dir=models_dir, results_dir=tmp_path, comfyui=comfy_dir, hessians_dir=hess_dir
    )
    # Missing clip / bad extension / negative max_slowdown
    argv, err = br.build_plan_argv(cfg, {"model": str(model_p)}, json_out=json_out)
    assert argv is None and "CLIP" in err["error"]
    argv, err = br.build_plan_argv(cfg, {"model": str(gguf_p), "clip": "c.safetensors"}, json_out=json_out)
    assert argv is None and ".safetensors" in err["error"]
    argv, err = br.build_plan_argv(
        cfg, {"model": str(model_p), "clip": "c.safetensors", "max_slowdown": -0.1}, json_out=json_out
    )
    assert argv is None and "max_slowdown" in err["error"]

    # Valid full payload
    argv, err = br.build_plan_argv(
        cfg,
        {
            "model": str(model_p),
            "clip": "qwen_3_06b_base.safetensors",
            "clip_type": "qwen_image",
            "vae": "qwen_image_vae.safetensors",
            "profile": "both",
            "algorithm": "rtn",
            "max_slowdown": 0.05,
            "resolution": [1024, 1536],
            "aspect_ratios": ["1:1", "2:3"],
            "cfg": 1.0,
            "steps": 8,
            "attention": "ck",
            "target_bpw": 8.5,
            "max_vram_gb": 4.0,
            "prompts": "default-64.txt",
            "hessian": "h.safetensors",
        },
        json_out=json_out,
    )
    assert err is None and argv is not None
    assert argv[2] == "plan"
    assert "--comfyui" in argv and str(comfy_dir) in argv
    assert "--resolution" in argv and "1024,1536" in argv
    assert "--aspect-ratios" in argv and "1:1,2:3" in argv
    assert "--algorithm" in argv and "rtn" in argv
    assert "--attention" in argv and "ck" in argv
    assert "--target-bpw" in argv and "8.5" in argv
    assert "--max-vram-gb" in argv and "4.0" in argv
    assert "--prompts" in argv and argv[argv.index("--prompts") + 1] == "prompts/default-64.txt"
    assert "--hessian" in argv and str(hess_p) in argv
    assert "--json" in argv and str(json_out) in argv

    # Auto algorithm mode passes `--algorithm auto` cleanly
    argv_auto, err_auto = br.build_plan_argv(
        cfg,
        {"model": str(model_p), "clip": "c.safetensors", "algorithm": "auto"},
        json_out=json_out,
    )
    assert err_auto is None and argv_auto is not None
    assert argv_auto[argv_auto.index("--algorithm") + 1] == "auto"


def test_http_api_plan_and_result_endpoints(tmp_path):
    """HTTP `/api/plan` rejects invalid payloads and `/api/plan/result` serves saved JSON safely."""
    srv = _server()
    work_dir = tmp_path / "work"
    cache_dir = work_dir / "inspect_cache"
    cache_dir.mkdir(parents=True)
    srv.CFG = argparse.Namespace(repo_root=REPO, comfyui=None, work_dir=str(work_dir))

    sample_report = {
        "model": "anima.safetensors",
        "gpu": "Test GPU",
        "nvfp4_fast_matmul": True,
        "profiles": {
            "quality": {"summary": {"profile": "quality", "num_layers": 2}, "yaml": "scale: mse\nrules: []\n"},
        },
    }
    (cache_dir / "plan-20261229-abc123.json").write_text(json.dumps(sample_report), encoding="utf-8")

    httpd = ThreadingHTTPServer(("127.0.0.1", 0), srv.Handler)
    port = httpd.server_address[1]
    t = threading.Thread(target=httpd.serve_forever, daemon=True)
    t.start()
    try:
        # POST /api/plan without comfyui -> 400
        req = Request(
            f"http://127.0.0.1:{port}/api/plan",
            data=json.dumps({"model": "x.safetensors", "clip": "c.safetensors"}).encode(),
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        with pytest.raises(HTTPError) as ei:
            urlopen(req)
        assert ei.value.code == 400

        # GET /api/plan/result with invalid id -> 400
        with pytest.raises(HTTPError) as ei:
            urlopen(f"http://127.0.0.1:{port}/api/plan/result?id=../secret")
        assert ei.value.code == 400

        # GET /api/plan/result with missing id -> 404
        with pytest.raises(HTTPError) as ei:
            urlopen(f"http://127.0.0.1:{port}/api/plan/result?id=plan-missing")
        assert ei.value.code == 404

        # GET /api/plan/result with valid id -> 200
        with urlopen(f"http://127.0.0.1:{port}/api/plan/result?id=plan-20261229-abc123") as resp:
            assert resp.status == 200
            data = json.loads(resp.read().decode("utf-8"))
            assert data["gpu"] == "Test GPU"
            assert "scale: mse" in data["profiles"]["quality"]["yaml"]

        # Index HTML exposes Auto-Plan button & modal cleanly
        with urlopen(f"http://127.0.0.1:{port}/") as resp:
            html = resp.read().decode("utf-8")
            assert 'id="openAutoPlanBtn"' in html
            assert 'id="autoPlanModal"' in html
    finally:
        httpd.shutdown()
        httpd.server_close()


def test_webui_auto_plan_never_inherits_preset_clip_vae():
    """Auto-Plan modal must never inherit CLIP/VAE from `1 · Config` or leak stale selections."""
    plan_js = (REPO / "webui" / "static" / "js" / "plan_modal.js").read_text(encoding="utf-8")
    assert "cfgClipPath" not in plan_js
    assert "cfgClipType" not in plan_js
    assert "cfgVaePath" not in plan_js
    assert "getQuantizePlanDefaults" not in plan_js
    assert 'const curClip = resetFields ? "" : ($("planClip")?.value || "");' in plan_js
    assert 'const curClipType = resetFields ? "" : ($("planClipType")?.value || "");' in plan_js
    assert 'const curVae = resetFields ? "" : ($("planVae")?.value || "");' in plan_js


def test_http_compare_image_serves_webp_and_png_with_correct_mime(tmp_path):
    """WebUI /api/compare/image and /api/compare-cache seamlessly serve & list both PNG and WebP."""
    srv_mod = _server()
    br = _bridge()

    res_dir = tmp_path / "results"
    cache_dir = tmp_path / "compare_cache"
    res_dir.mkdir()
    cache_dir.mkdir()

    rel_png = "aaaa1111bbbb2222/images/11223344__sample000001__s008.png"
    rel_webp = "cccc3333dddd4444/images/11223344__sample000001__s008.webp"
    p_png = cache_dir / rel_png
    p_webp = cache_dir / rel_webp
    p_png.parent.mkdir(parents=True, exist_ok=True)
    p_webp.parent.mkdir(parents=True, exist_ok=True)
    Image.new("RGB", (16, 16), (40, 120, 200)).save(p_png, format="PNG")
    Image.new("RGB", (16, 16), (200, 120, 40)).save(p_webp, format="WEBP", lossless=True)

    (res_dir / "mixed.json").write_text(json.dumps({
        "reference": "orig",
        "models": [
            {"name": "orig", "sha16": "aaaa1111bbbb2222"},
            {"name": "cand", "sha16": "cccc3333dddd4444"},
        ],
        "samples": [{"name": "s0", "steps": 8}],
        "images_storage": "cache",
        "images": {"orig": {"s0": [rel_png]}, "cand": {"s0": [rel_webp]}},
        "cache_refs": [rel_png, rel_webp],
    }), encoding="utf-8")

    srv_mod.CFG = argparse.Namespace(
        repo_root=REPO,
        models_dir=tmp_path,
        results_dir=res_dir,
        compare_cache_dir=cache_dir,
        comfyui=None,
        gpu=None,
        _bridge=br.BridgeConfig(
            repo_root=REPO,
            models_dir=tmp_path,
            results_dir=res_dir,
            compare_cache_dir=cache_dir,
        ),
    )

    httpd = ThreadingHTTPServer(("127.0.0.1", 0), srv_mod.Handler)
    port = httpd.server_address[1]
    t = threading.Thread(target=httpd.serve_forever, daemon=True)
    t.start()
    base = f"http://127.0.0.1:{port}"
    try:
        with urlopen(f"{base}/api/compare/image?run=mixed&file={rel_png}") as r:
            assert r.status == 200
            assert r.headers.get("Content-Type") == "image/png"
            assert r.read()[:4] == b"\x89PNG"

        with urlopen(f"{base}/api/compare/image?run=mixed&file={rel_webp}") as r:
            assert r.status == 200
            assert r.headers.get("Content-Type") == "image/webp"
            body = r.read()
            assert body[:4] == b"RIFF" and body[8:12] == b"WEBP"

        with urlopen(f"{base}/api/compare-cache") as r:
            cc = json.loads(r.read().decode("utf-8"))
        assert cc["count"] == 2
        assert cc["unused_files"] == 0
        by_sha = {m["sha16"]: m for m in cc["models"]}
        assert by_sha["aaaa1111bbbb2222"]["image_count"] == 1
        assert by_sha["cccc3333dddd4444"]["image_count"] == 1
    finally:
        httpd.shutdown()
        httpd.server_close()


def test_detect_gpu_respects_visible_devices_env(monkeypatch):
    """detect_gpu() filters reported GPUs by CUDA/HIP/ROCR_VISIBLE_DEVICES."""
    import subprocess as sp

    from webui.services import env as env_mod

    for var in ("HIP_VISIBLE_DEVICES", "ROCR_VISIBLE_DEVICES", "CUDA_VISIBLE_DEVICES"):
        monkeypatch.delenv(var, raising=False)

    amd_json = json.dumps({
        "gpu_data": [
            {"gpu": i, "asic": {"market_name": f"R9700-{i}"}, "vram": {"size": {"value": 32624, "unit": "MB"}}}
            for i in range(4)
        ]
    })

    def fake_run(cmd, **kw):
        if cmd[0] == "nvidia-smi":
            raise FileNotFoundError("nvidia-smi")
        if cmd[0] == "amd-smi":
            return sp.CompletedProcess(cmd, 0, stdout=amd_json, stderr="")
        raise AssertionError(f"unexpected command: {cmd}")

    monkeypatch.setattr(env_mod.subprocess, "run", fake_run)

    assert env_mod.detect_gpu() == " | ".join(f"R9700-{i}, 32624 MB" for i in range(4))

    monkeypatch.setenv("HIP_VISIBLE_DEVICES", "2,3")
    assert env_mod.detect_gpu() == "R9700-2, 32624 MB | R9700-3, 32624 MB"
    assert env_mod.detect_gpu_ids() == ("2", "3")

    monkeypatch.setenv("HIP_VISIBLE_DEVICES", "1")
    assert env_mod.detect_gpu() == "R9700-1, 32624 MB"
    assert env_mod.detect_gpu_ids() == ("1",)

    monkeypatch.setenv("HIP_VISIBLE_DEVICES", "")
    assert env_mod.detect_gpu() is None
    assert env_mod.detect_gpu_ids() == ()


def test_webui_auto_gpus_for_hessian_and_compare(tmp_path):
    """When >=2 GPUs are visible, WebUI emits --gpus for global Hessian PTQ and compare only."""
    br = _bridge()
    comfy = tmp_path / "ComfyUI"
    comfy.mkdir()
    models_dir = tmp_path / "models"
    (models_dir / "diffusion_models").mkdir(parents=True)
    m_ref = models_dir / "diffusion_models" / "ref.safetensors"
    m_cand = models_dir / "diffusion_models" / "cand.safetensors"
    m_ref.write_bytes(b"")
    m_cand.write_bytes(b"")
    hess_dir = tmp_path / "hessians"
    hess_dir.mkdir()
    res_dir = tmp_path / "results"
    res_dir.mkdir()

    def _cfg(gpu_ids: tuple[str, ...]):
        return br.BridgeConfig(
            repo_root=REPO,
            models_dir=models_dir,
            results_dir=res_dir,
            comfyui=comfy,
            hessians_dir=hess_dir,
            compare_cache_dir=tmp_path / "cmp_cache",
            gpu_ids=gpu_ids,
        )

    ldlq_yaml = "algorithm: ldlq\nrules:\n  - {match: [\"\"], policy: int8_tensorwise}\n"
    gptq_yaml = "algorithm: gptq\nrules:\n  - {match: [\"\"], policy: int8_tensorwise}\n"
    seq_yaml = "algorithm: ldlq\ncalibration:\n  mode: sequential\nrules:\n  - {match: [\"\"], policy: int8_tensorwise}\n"
    gptaq_yaml = "algorithm: gptaq\nrules:\n  - {match: [\"\"], policy: int8_tensorwise}\n"
    rtn_yaml = "algorithm: rtn\nrules:\n  - {match: [\"\"], policy: int8_tensorwise}\n"
    rtn_awq_yaml = "algorithm: rtn\nrules:\n  - {match: [\"\"], policy: nvfp4, options: {awq: true}}\n"

    # Multi-GPU (4 GPUs): global LDLQ / GPTQ -> emits --gpus 0,1,2,3
    c4 = _cfg(("0", "1", "2", "3"))
    argv = br.preview_quantize_argv(c4, {"config": "a.yaml", "config_text": ldlq_yaml, "src": ["ref.safetensors"], "dst": "out.safetensors"})
    assert "--gpus" in argv and argv[argv.index("--gpus") + 1] == "0,1,2,3"

    argv_g = br.preview_quantize_argv(c4, {"config": "a.yaml", "config_text": gptq_yaml, "src": ["ref.safetensors"], "dst": "out.safetensors"})
    assert "--gpus" in argv_g and argv_g[argv_g.index("--gpus") + 1] == "0,1,2,3"

    # Subset of GPUs (e.g. HIP_VISIBLE_DEVICES=2,3) -> emits --gpus 2,3
    c2 = _cfg(("2", "3"))
    argv_2 = br.preview_quantize_argv(c2, {"config": "a.yaml", "config_text": ldlq_yaml, "src": ["ref.safetensors"], "dst": "out.safetensors"})
    assert "--gpus" in argv_2 and argv_2[argv_2.index("--gpus") + 1] == "2,3"

    # Single GPU -> no --gpus emitted
    c1 = _cfg(("0",))
    argv_1 = br.preview_quantize_argv(c1, {"config": "a.yaml", "config_text": ldlq_yaml, "src": ["ref.safetensors"], "dst": "out.safetensors"})
    assert "--gpus" not in argv_1

    # Non-global-Hessian quantize modes -> no --gpus emitted even with 4 GPUs
    for label, text, flags in (
        ("rtn", rtn_yaml, {}),
        ("rtn+awq", rtn_awq_yaml, {}),
        ("sequential", seq_yaml, {}),
        ("gptaq", gptaq_yaml, {}),
        ("ldlq overridden to rtn", ldlq_yaml, {"algorithm": "rtn"}),
        ("ldlq overridden to sequential", ldlq_yaml, {"mode": "sequential"}),
        ("ldlq --test", ldlq_yaml, {"test": True}),
    ):
        a = br.preview_quantize_argv(c4, {"config": "a.yaml", "config_text": text, "src": ["ref.safetensors"], "dst": "out.safetensors", "flags": flags})
        assert "--gpus" not in a, f"{label} should not emit --gpus: {a}"

    # RTN config overridden to --algorithm ldlq -> emits --gpus
    argv_ovr = br.preview_quantize_argv(c4, {"config": "a.yaml", "config_text": rtn_yaml, "src": ["ref.safetensors"], "dst": "out.safetensors", "flags": {"algorithm": "ldlq"}})
    assert "--gpus" in argv_ovr and argv_ovr[argv_ovr.index("--gpus") + 1] == "0,1,2,3"

    # --calibrate-only on global LDLQ -> emits --gpus
    argv_cal = br.preview_quantize_argv(c4, {"config": "a.yaml", "config_text": ldlq_yaml, "src": ["ref.safetensors"], "flags": {"calibrate_only": True}})
    assert "--gpus" in argv_cal and argv_cal[argv_cal.index("--gpus") + 1] == "0,1,2,3"

    # Compare: >=2 GPUs emits --gpus, 1 GPU does not
    cmp_4 = br.preview_compare_argv(c4, {"models": ["ref.safetensors", "cand.safetensors"], "input": "samples/natural-32.json"})
    assert "--gpus" in cmp_4 and cmp_4[cmp_4.index("--gpus") + 1] == "0,1,2,3"

    cmp_2 = br.preview_compare_argv(c2, {"models": ["ref.safetensors", "cand.safetensors"], "input": "samples/natural-32.json"})
    assert "--gpus" in cmp_2 and cmp_2[cmp_2.index("--gpus") + 1] == "2,3"

    cmp_1 = br.preview_compare_argv(c1, {"models": ["ref.safetensors", "cand.safetensors"], "input": "samples/natural-32.json"})
    assert "--gpus" not in cmp_1

    # /api/env exposes gpus list
    srv_mod = _server()
    srv_mod.CFG = argparse.Namespace(
        repo_root=REPO,
        models_dir=models_dir,
        results_dir=res_dir,
        comfyui=comfy,
        gpu="R9700, 32624 MB | R9700, 32624 MB",
        gpu_ids=("2", "3"),
        _bridge=c2,
    )
    httpd = ThreadingHTTPServer(("127.0.0.1", 0), srv_mod.Handler)
    port = httpd.server_address[1]
    t = threading.Thread(target=httpd.serve_forever, daemon=True)
    t.start()
    try:
        with urlopen(f"http://127.0.0.1:{port}/api/env") as r:
            env_data = json.loads(r.read().decode("utf-8"))
        assert env_data["gpus"] == ["2", "3"]
    finally:
        httpd.shutdown()
        httpd.server_close()


def test_webui_compare_buckets_argv_hints_and_cache_timing(tmp_path):
    """Compare WebUI supports --resolution / --aspect-ratios, multi-bucket hints, and cache hits."""
    import torch
    from safetensors.torch import save_file

    from ditquant.safetensors_meta import bucket_for_prompt, resolution_buckets
    from tools import compare_cache as cc

    br = _bridge()
    comfy = tmp_path / "ComfyUI"
    comfy.mkdir()
    models_dir = tmp_path / "models"
    diff_dir = models_dir / "diffusion_models"
    diff_dir.mkdir(parents=True)
    m_ref = diff_dir / "ref.safetensors"
    m_cand = diff_dir / "cand.safetensors"
    save_file({"w": torch.zeros(2, 2)}, str(m_ref))
    save_file(
        {"w": torch.zeros(2, 2)},
        str(m_cand),
        metadata={
            "ditquant": json.dumps({
                "calibration": {
                    "clip": {"name": "qwen.safetensors"},
                    "clip_type": "qwen_image",
                    "vae": {"name": "vae.safetensors"},
                    "steps": 8,
                    "cfg": 5.0,
                    "resolution": [1024, 1536],
                    "aspect_ratios": ["1:1", "2:3", "3:2"],
                    "sampler": "euler",
                    "scheduler": "simple",
                }
            })
        },
    )
    user_dir = tmp_path / "user"
    (user_dir / "samples").mkdir(parents=True)
    spec_p = user_dir / "samples" / "s.json"
    spec_obj = {
        "steps": 8,
        "width": 1024,
        "height": 1024,
        "cfg": 5.0,
        "sampler": "euler",
        "samples": [{"name": f"s{i}", "prompt": f"p{i}", "seed": i} for i in range(6)],
    }
    spec_p.write_text(json.dumps(spec_obj), encoding="utf-8")
    cmp_cache = tmp_path / "cmp_cache"
    cfg = br.BridgeConfig(
        repo_root=REPO,
        models_dir=models_dir,
        results_dir=tmp_path / "results",
        comfyui=comfy,
        user_dir=user_dir,
        compare_cache_dir=cmp_cache,
    )

    # 1. read_model_hints exposes multi-bucket resolution & aspect_ratios alongside width/height
    hints = br.read_model_hints(cfg, [str(m_cand)])
    assert hints["sampling"]["width"] == 1024
    assert hints["sampling"]["height"] == 1024
    assert hints["sampling"]["resolution"] == [1024, 1536]
    assert hints["sampling"]["aspect_ratios"] == ["1:1", "2:3", "3:2"]

    # 2. preview_compare_argv emits --resolution / --aspect-ratios and suppresses --width/--height
    argv = br.preview_compare_argv(cfg, {
        "models": ["ref.safetensors", "cand.safetensors"],
        "input": "user/samples/s.json",
        "width": 512,
        "height": 512,
        "resolution": "1024, 1536",
        "aspect_ratios": ["1:1", "2:3", "3:2"],
    })
    assert "--resolution" in argv and argv[argv.index("--resolution") + 1] == "1024, 1536"
    assert "--aspect-ratios" in argv and argv[argv.index("--aspect-ratios") + 1] == "1:1,2:3,3:2"
    assert "--width" not in argv and "--height" not in argv

    # Square-only ratio with explicit resolution omits redundant --aspect-ratios 1:1
    argv_sq = br.preview_compare_argv(cfg, {
        "models": ["ref.safetensors", "cand.safetensors"],
        "input": "user/samples/s.json",
        "resolution": "1024,1536",
        "aspect_ratios": ["1:1"],
    })
    assert "--resolution" in argv_sq and "--aspect-ratios" not in argv_sq

    # 3. estimate_compare_preview matches bucketed sample_cache_key hits
    ref_sha = cc.model_cache_id(m_ref, cache_dir=cmp_cache)
    buckets = resolution_buckets([1024, 1536], ["1:1", "2:3", "3:2"])
    bw, bh = bucket_for_prompt(buckets, 4)
    s4_key = cc.sample_cache_key(
        {
            "name": "s4", "prompt": "p4", "negative": "", "seed": 4,
            "steps": 8, "width": bw, "height": bh, "cfg": 5.0,
            "sampler": "euler", "scheduler": "simple",
        },
        {"path": "qwen.safetensors", "type": "qwen_image"},
    )
    lat_p = cmp_cache / ref_sha / "latents" / f"{s4_key}.safetensors"
    lat_p.parent.mkdir(parents=True, exist_ok=True)
    lat_p.write_bytes(b"")
    est = br.estimate_compare_preview(cfg, {
        "models": [str(m_ref), str(m_cand)],
        "input": "user/samples/s.json",
        "samples_selected": ["s4"],
        "clip": "qwen.safetensors",
        "clip_type": "qwen_image",
        "resolution": "1024,1536",
        "aspect_ratios": ["1:1", "2:3", "3:2"],
    })
    assert est is not None
    assert est["cache_hits"] == 1
    assert est["total_pairs"] == 2


def test_job_manager_collapses_carriage_return_progress_lines(tmp_path):
    """tqdm-style \\r updates emit log_replace live and collapse to one line in replay backlog."""
    import os

    from webui.jobs import JobManager

    jm = JobManager()
    script = (
        "import sys, time\n"
        "time.sleep(0.08)\n"
        "sys.stderr.write('Downloading weights...\\n'); sys.stderr.flush()\n"
        "for pct in (10, 50, 100):\n"
        "    sys.stderr.write(f'\\r{pct:3d}%|####| {pct}M/100M'); sys.stderr.flush()\n"
        "    time.sleep(0.01)\n"
        "sys.stderr.write('\\n'); sys.stderr.flush()\n"
        "sys.stderr.write('step 1/2\\r'); sys.stderr.flush()\n"
        "sys.stderr.write('step 2/2\\r'); sys.stderr.flush()\n"
        "sys.stderr.write('\\nDone\\n'); sys.stderr.flush()\n"
    )
    job = jm.start("compare", [sys.executable, "-c", script], tmp_path, dict(os.environ))
    backlog, q = jm.subscribe(job, after_seq=0)
    live_events = list(backlog)
    if q is not None:
        while True:
            item = q.get(timeout=10.0)
            if item is None:
                break
            live_events.append(item)

    assert job.status == "done" and job.exit_code == 0
    # Replay buffer contains only the 4 clean final lines (no spam frames, no blank overwrite)
    replay_logs = [json.loads(data) for _, ev, data in job.events if ev == "log"]
    assert replay_logs == [
        "Downloading weights...",
        "100%|####| 100M/100M",
        "step 2/2",
        "Done",
    ]
    # Live stream used log_replace for the overwritten carriage-return updates
    assert any(ev == "log_replace" for _, ev, _ in live_events)


def test_convrot_w4a4_linear_dtype_option_schema_and_webui_inspect():
    br = _bridge()
    schema = br.get_schema(REPO)
    w4_opts = {sp["key"]: sp for sp in schema["format_options"]["convrot_w4a4"]}
    assert w4_opts["linear_dtype"] == {
        "key": "linear_dtype",
        "type": "enum",
        "default": "int4",
        "choices": ["int4", "int8"],
    }

    ok_info = br.inspect_config_text(
        REPO,
        "rules:\n  - {match: [''], policy: convrot_w4a4, options: {linear_dtype: int8}}\n",
        ".yaml",
    )
    assert ok_info["ok"] is True and not ok_info["schema_errors"]

    bad_info = br.inspect_config_text(
        REPO,
        "rules:\n  - {match: [''], policy: convrot_w4a4, options: {linear_dtype: fp8}}\n",
        ".yaml",
    )
    assert bad_info["ok"] is True
    assert any("linear_dtype" in e for e in bad_info["schema_errors"])

    qjs = (REPO / "webui" / "static" / "js" / "quantize.js").read_text(encoding="utf-8")
    assert 'sp.type === "enum"' in qjs
    assert 'rtype === "enum"' in qjs


def test_cli_vae_flag_and_webui_runtime_asset_flags():
    from ditquant import config as cfgmod
    from ditquant.cli import _overrides, build_parser

    args = build_parser().parse_args([
        "--policy", "int8_tensorwise",
        "--clip", "qwen_3_4b.safetensors",
        "--clip-type", "qwen_image",
        "--vae", "qwen_image_vae.safetensors",
        "src.safetensors", "dst.safetensors",
    ])
    cfg = _overrides(cfgmod.single_policy("int8_tensorwise", "amax", "ldlq"), args)
    assert cfg.calibration["clip"] == {"path": "qwen_3_4b.safetensors", "type": "qwen_image"}
    assert cfg.calibration["vae"] == {"path": "qwen_image_vae.safetensors"}

    br = _bridge()
    argv = br.build_flag_args({
        "clip": "qwen_3_4b.safetensors",
        "clip_type": "qwen_image",
        "vae": "qwen_image_vae.safetensors",
    })
    assert argv[argv.index("--clip") + 1] == "qwen_3_4b.safetensors"
    assert argv[argv.index("--clip-type") + 1] == "qwen_image"
    assert argv[argv.index("--vae") + 1] == "qwen_image_vae.safetensors"


def test_model_assets_store_family_backfill_and_endpoint(tmp_path):
    br = _bridge()
    srv_mod = _server()
    user_dir = tmp_path / "user"
    res_dir = tmp_path / "results"
    hess_dir = tmp_path / "hessians"
    res_dir.mkdir()
    hess_dir.mkdir()

    cfg = br.BridgeConfig(
        repo_root=REPO,
        models_dir=tmp_path,
        results_dir=res_dir,
        user_dir=user_dir,
        hessians_dir=hess_dir,
        comfyui=None,
    )

    # 1. Family key normalization avoids Flux 1 / Flux 2 collision while matching quant/version siblings
    assert br.model_family_keys("anima-turbo-v1.2b.safetensors") == ["anima-turbo", "anima"]
    assert br.model_family_keys("MossYume_v02-int8-ldlq64g-mse.safetensors") == ["mossyume"]
    assert br.model_family_keys("flux-2-klein-4b-bf16.safetensors") == ["flux-2-klein-4b", "flux-2-klein"]
    assert "flux" not in br.model_family_keys("flux-2-klein-4b-bf16.safetensors")

    # 2. Historical Compare result & Hessian manifest read-only backfill
    (res_dir / "old-run.json").write_text(json.dumps({
        "models": [{"name": "orig", "path": "/models/MossTard_v1_bf16.safetensors"}],
        "clip": {"path": "qwen3.5_9b_bf16.safetensors", "type": "moss_image"},
        "vae": {"path": "flux2-vae.safetensors"},
    }), encoding="utf-8")
    _write_tiny_safetensors(
        hess_dir / "aaaa-bbbb-cum.safetensors",
        {"blocks.0.attn.q": ("F32", [4], b"\x00" * 16)},
        metadata={
            "ditquant": json.dumps({
                "source": {"name": "anima-preview3.safetensors"},
                "clip": {"name": "qwen_3_4b.safetensors", "type": "qwen_image"},
            })
        },
    )

    # 3. Record + partial update preserves VAE; changing CLIP clears stale clip_type
    assert br.record_model_assets(
        cfg, "/some/dir/anima-turbo-v1.2b.safetensors",
        clip="qwen_3_4b.safetensors", clip_type="qwen_image", vae="qwen_image_vae.safetensors",
        source="compare",
    )
    assert br.record_model_assets(
        cfg, "anima-turbo-v1.2b.safetensors",
        clip="qwen_3_4b.safetensors", clip_type="qwen_image",
        source="quantize",
    )
    listed = br.list_model_assets(cfg)
    assert listed["exact"]["anima-turbo-v1.2b.safetensors"]["vae"] == "qwen_image_vae.safetensors"
    assert listed["exact"]["MossTard_v1_bf16.safetensors"]["clip"] == "qwen3.5_9b_bf16.safetensors"
    assert listed["exact"]["MossTard_v1_bf16.safetensors"]["vae"] == "flux2-vae.safetensors"
    assert listed["exact"]["anima-preview3.safetensors"]["clip"] == "qwen_3_4b.safetensors"
    assert listed["families"]["anima"]["clip"] == "qwen_3_4b.safetensors"
    assert listed["families"]["anima"]["vae"] == "qwen_image_vae.safetensors"

    # Changing CLIP without passing clip_type resets old clip_type rather than leaking it
    br.record_model_assets(cfg, "anima-turbo-v1.2b.safetensors", clip="other_clip.safetensors", source="quantize")
    listed2 = br.list_model_assets(cfg)
    assert listed2["exact"]["anima-turbo-v1.2b.safetensors"]["clip"] == "other_clip.safetensors"
    assert listed2["exact"]["anima-turbo-v1.2b.safetensors"]["clip_type"] == ""
    assert listed2["exact"]["anima-turbo-v1.2b.safetensors"]["vae"] == "qwen_image_vae.safetensors"

    # 5. Asset recorder callbacks record only when job.status == "done"
    rec_q = br.make_quantize_asset_recorder(cfg, {
        "src": ["/m/fresh_model_v1.safetensors"],
        "config": "all-int8-convrot-ldlq.yaml",
        "flags": {"clip": "qwen_3_4b.safetensors", "clip_type": "qwen_image", "vae": "qwen_image_vae.safetensors"},
    })
    assert rec_q is not None
    rec_q(argparse.Namespace(status="error"))
    assert "fresh_model_v1.safetensors" not in br.list_model_assets(cfg)["exact"]
    rec_q(argparse.Namespace(status="done"))
    got_q = br.list_model_assets(cfg)["exact"]["fresh_model_v1.safetensors"]
    assert got_q["clip"] == "qwen_3_4b.safetensors" and got_q["vae"] == "qwen_image_vae.safetensors"

    # 4. GET /api/model-assets & /api/env expose model_assets
    srv_mod.CFG = argparse.Namespace(
        repo_root=REPO, models_dir=tmp_path, results_dir=res_dir, user_dir=user_dir,
        hessians_dir=hess_dir, comfyui=None, _bridge=cfg,
    )
    httpd = ThreadingHTTPServer(("127.0.0.1", 0), srv_mod.Handler)
    threading.Thread(target=httpd.serve_forever, daemon=True).start()
    base = f"http://127.0.0.1:{httpd.server_address[1]}"
    try:
        with urlopen(base + "/api/model-assets") as r:
            ma = json.loads(r.read().decode("utf-8"))
        assert "anima-turbo-v1.2b.safetensors" in ma["exact"]
        assert "mosstard" in ma["families"]
        with urlopen(base + "/api/env") as r:
            env_obj = json.loads(r.read().decode("utf-8"))
        assert "model_assets" in env_obj
        assert "MossTard_v1_bf16.safetensors" in env_obj["model_assets"]["exact"]
    finally:
        httpd.shutdown()
        httpd.server_close()


def test_check_hessian_cache_projected_best_cached_and_runtime_clip(tmp_path):
    """Idea A+B: WebUI check_hessian_cache reports projected hit, best_cached, apply_settings, and runtime flags.clip."""
    import hashlib
    import struct

    from ditquant.safetensors_meta import (
        arch_hash16,
        hashes_hash16,
        hessian_settings_key,
        hessian_settings_parts,
        prompt_hash16,
    )

    def sha16_file(p: Path) -> str:
        return hashlib.sha256(p.read_bytes()).hexdigest()[:16]

    br = _bridge()
    models_dir = tmp_path / "diffusion_models"
    clips_dir = tmp_path / "text_encoders"
    hess_dir = tmp_path / "hessians"
    user_dir = tmp_path / "user"
    cmp_cache = tmp_path / "compare_cache"
    for d in (models_dir, clips_dir, hess_dir, user_dir / "prompts", cmp_cache):
        d.mkdir(parents=True)

    # Tiny unquantized checkpoint + CLIP (256x256 passes selection.rejected & convrot shape check)
    w_bytes = struct.pack(f"<{256 * 256}H", *([0x3F80] * (256 * 256)))
    src_p = _write_tiny_safetensors(models_dir / "tiny_dit.safetensors", {
        "blocks.0.attn.q.weight": ("BF16", [256, 256], w_bytes),
    })
    clip_p = _write_tiny_safetensors(clips_dir / "tiny_clip.safetensors", {
        "enc.weight": ("BF16", [4, 4], struct.pack("<16H", *([0x3F80] * 16))),
    })
    (user_dir / "prompts" / "p4.txt").write_text("alpha\nbeta\ngamma\ndelta\n", encoding="utf-8")

    src_sha = sha16_file(src_p)
    clip_sha = sha16_file(clip_p)
    clip_rec = {"name": clip_p.name, "bytes": clip_p.stat().st_size, "sha256_16": clip_sha, "type": "qwen_image"}
    arch = arch_hash16({"blocks.0.attn.q": (256, 256)})
    phashes = [prompt_hash16(p) for p in ("alpha", "beta", "gamma", "delta")]
    full_parts = hessian_settings_parts(
        src_sha, arch, clip_rec, 8, 1024, 1.0, 39, "euler", "simple",
        "worst quality, blurry, jittery, artifacts, distorted", "auto",
        aspect_ratios=["1:1"], hessian_block=None,
    )
    full_sk = hessian_settings_key(full_parts)
    full_manifest = {
        "source": {"name": src_p.name, "bytes": src_p.stat().st_size, "sha256_16": src_sha},
        "arch": arch,
        "clip": clip_rec,
        "steps": 8,
        "resolution": 1024,
        "aspect_ratios": ["1:1"],
        "cfg": 1.0,
        "seed": 39,
        "sampler": "euler",
        "scheduler": "simple",
        "negative": "worst quality, blurry, jittery, artifacts, distorted",
        "compute_dtype": "auto",
        "dtype": "corr16",
        "hessian_block": None,
        "prompts": hashes_hash16(phashes),
        "n_prompts": 4,
        "prompt_hashes": phashes,
        "extras": None,
        "layers": ["blocks.0.attn.q"],
    }
    _write_tiny_safetensors(
        hess_dir / f"{src_sha}-{full_sk}-cum.safetensors",
        {"blocks.0.attn.q": ("I16", [16], b"\x00" * 32)},
        metadata={"ditquant": json.dumps(full_manifest)},
    )

    cfg = br.BridgeConfig(
        repo_root=REPO,
        models_dir=tmp_path,
        results_dir=tmp_path / "results",
        user_dir=user_dir,
        hessians_dir=hess_dir,
        compare_cache_dir=cmp_cache,
        comfyui=None,
    )

    # 1. Requesting B=256 + corr16 with runtime flags.clip (template YAML has NO clip!) -> status="projected"
    yaml_b256 = (
        "algorithm: ldlq\n"
        "rules: [{match: [''], policy: int8_tensorwise}]\n"
        "calibration:\n"
        "  prompts: user/prompts/p4.txt\n"
        "  cfg: 1.0\n"
        "  steps: 8\n"
        "  global:\n"
        "    hessian_block: 256\n"
        "    hessian_dtype: corr16\n"
    )
    res_proj = br.check_hessian_cache(cfg, {
        "config": "all-int8-convrot-ldlq.yaml",
        "config_text": yaml_b256,
        "src": [str(src_p)],
        "flags": {"clip": str(clip_p), "clip_type": "qwen_image"},
    })
    assert res_proj["status"] == "projected"
    assert res_proj["projected_from"] == "full" and res_proj["projected_to"] == "B=256"
    assert res_proj["best_cached"] is not None
    assert res_proj["best_cached"]["apply_settings"]["label"] == "Full 4p×8s"

    # 2. Requesting diag 4p×4s (steps differ!) -> status="miss" with closest.apply_settings & best_cached
    yaml_diag_4s = (
        "algorithm: ldlq\n"
        "rules: [{match: [''], policy: int8_tensorwise}]\n"
        "calibration:\n"
        "  prompts: user/prompts/p4.txt\n"
        "  cfg: 1.0\n"
        "  steps: 4\n"
        "  global:\n"
        "    hessian_block: diag\n"
    )
    res_miss = br.check_hessian_cache(cfg, {
        "config": "all-int8-convrot-ldlq.yaml",
        "config_text": yaml_diag_4s,
        "src": [str(src_p)],
        "flags": {"clip": str(clip_p), "clip_type": "qwen_image"},
    })
    assert res_miss["status"] == "miss"
    assert res_miss["closest"] is not None
    apply_s = res_miss["closest"]["apply_settings"]
    assert apply_s["steps"] == 8 and apply_s["hessian_block"] is None and apply_s["max_prompts"] == 4
    assert res_miss["best_cached"]["apply_settings"]["steps"] == 8


def test_apply_settings_strips_prompt_slice_suffix():
    """Apply Cached must pass the real prompt filename (without `[:N]`) alongside `max_prompts`."""
    from ditquant.safetensors_meta import (
        prompt_hash16,
        prompt_hashes_for_buckets,
        resolution_buckets,
    )
    from webui.services.inspect import _build_apply_settings, _identify_prompt_preset

    lines = [f"anime prompt line {i}" for i in range(16)]
    plain_phs = [prompt_hash16(p) for p in lines]
    known = [("user/anime-prompt-64.txt", lines, plain_phs)]

    # 1. Single-bucket prefix slice (8 of 16 lines)
    assert _identify_prompt_preset(plain_phs[:8], known) == "user/anime-prompt-64.txt[:8]"
    # Reordered prefix slice (e.g. merged cumulative shards) still matches
    assert _identify_prompt_preset(list(reversed(plain_phs[:8])), known) == "user/anime-prompt-64.txt[:8]"

    manifest = {
        "dtype": "corr16",
        "hessian_block": 256,
        "n_prompts": 8,
        "steps": 8,
        "resolution": 1024,
        "aspect_ratios": ["1:1", "2:3", "3:2"],
        "cfg": 1.0,
        "seed": 39,
        "sampler": "euler",
        "scheduler": "simple",
        "compute_dtype": "auto",
        "prompt_hashes": prompt_hashes_for_buckets(
            lines[:8], resolution_buckets(1024, ["1:1", "2:3", "3:2"])
        ),
    }
    assert _identify_prompt_preset(
        manifest["prompt_hashes"], known, buckets=resolution_buckets(1024, ["1:1", "2:3", "3:2"])
    ) == "user/anime-prompt-64.txt[:8]"

    apply_cfg = _build_apply_settings(manifest, known)
    assert apply_cfg is not None
    assert apply_cfg["prompts"] == "user/anime-prompt-64.txt"
    assert apply_cfg["max_prompts"] == 8
    assert apply_cfg["label"] == "B=256 8p×8s"


def test_compare_multi_input_argv_and_balanced_selection(tmp_path):
    """WebUI compare backend accepts multiple `inputs`, emits repeated --input flags, and balances max_samples."""
    br = _bridge()
    models_dir = tmp_path / "diffusion_models"
    user_dir = tmp_path / "user"
    comfy_dir = tmp_path / "comfy"
    for d in (models_dir, user_dir / "samples", comfy_dir):
        d.mkdir(parents=True)
    ref_p = models_dir / "ref.safetensors"
    cand_p = models_dir / "cand.safetensors"
    ref_p.write_bytes(b"ref")
    cand_p.write_bytes(b"cand")

    spec_a = user_dir / "samples" / "set_a.json"
    spec_b = user_dir / "samples" / "set_b.json"
    spec_a.write_text(
        json.dumps({"samples": [{"name": f"portrait-{i}", "prompt": f"a {i}", "seed": i} for i in range(64)]}),
        encoding="utf-8",
    )
    spec_b.write_text(
        json.dumps({"samples": [{"name": f"portrait-{i}", "prompt": f"b {i}", "seed": i} for i in range(32)]}),
        encoding="utf-8",
    )

    cfg = br.BridgeConfig(
        repo_root=REPO,
        models_dir=tmp_path,
        results_dir=tmp_path / "results",
        user_dir=user_dir,
        hessians_dir=tmp_path / "hessians",
        compare_cache_dir=tmp_path / "compare_cache",
        comfyui=comfy_dir,
    )
    payload = {
        "models": [str(ref_p), str(cand_p)],
        "inputs": ["user/samples/set_a.json", "user/samples/set_b.json"],
        "max_samples": 50,
        "sample_order": "sequential",
    }
    argv, _run, err = br.build_compare_argv(cfg, payload)
    assert err is None and argv is not None
    input_vals = [argv[i + 1] for i, a in enumerate(argv) if a == "--input"]
    assert input_vals == [str(spec_a), str(spec_b)]

    merged_spec, chosen = br.resolve_compare_selected_samples(cfg, payload)
    assert merged_spec is not None and len(chosen) == 50
    cnt_a = sum(1 for nm, _ in chosen if nm.startswith("set_a/"))
    cnt_b = sum(1 for nm, _ in chosen if nm.startswith("set_b/"))
    assert (cnt_a, cnt_b) == (25, 25)
    # Original per-file indices preserved in _spec_indices
    assert merged_spec["_spec_indices"]["set_b/portrait-0"] == 0
    assert merged_spec["_spec_indices"]["set_b/portrait-24"] == 24


def test_discover_comfyui_samplers_and_schema(tmp_path):
    """AST discovery reads ComfyUI KSampler.SAMPLERS & SCHEDULERS dynamically and returns [] without ComfyUI."""
    from webui.services import env as wenv

    # Without ComfyUI -> empty lists so inputs render as plain text fields
    assert wenv.discover_comfyui_samplers(None) == ([], [])
    schema_no_comfy = wenv.get_schema(REPO, None)
    assert schema_no_comfy["samplers"] == []
    assert schema_no_comfy["schedulers"] == []

    # Synthetic ComfyUI samplers.py matching real ComfyUI structure + future additions
    comfy = tmp_path / "ComfyUI"
    (comfy / "comfy").mkdir(parents=True)
    (comfy / "comfy" / "samplers.py").write_text(
        'KSAMPLER_NAMES = ["euler", "dpmpp_2m", "res_multistep"]\n'
        'SAMPLER_NAMES = KSAMPLER_NAMES + ["ddim", "uni_pc"]\n'
        'SAMPLER_NAMES += ["future_sampler_v2", "euler"]\n'
        'SCHEDULER_HANDLERS = {\n'
        '    "simple": object(),\n'
        '    "sgm_uniform": object(),\n'
        '    "beta": object(),\n'
        '    "future_sched": object(),\n'
        '}\n'
        'SCHEDULER_NAMES = list(SCHEDULER_HANDLERS)\n'
        'class KSampler:\n'
        '    SAMPLERS = SAMPLER_NAMES\n'
        '    SCHEDULERS = SCHEDULER_NAMES\n',
        encoding="utf-8",
    )

    samplers, schedulers = wenv.discover_comfyui_samplers(comfy)
    assert samplers == ["euler", "dpmpp_2m", "res_multistep", "ddim", "uni_pc", "future_sampler_v2"]
    assert schedulers == ["simple", "sgm_uniform", "beta", "future_sched"]

    schema = wenv.get_schema(REPO, comfy)
    assert schema["samplers"] == samplers
    assert schema["schedulers"] == schedulers









