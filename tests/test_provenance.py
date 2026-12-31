"""The provenance block says what built a file without saying where it lived."""
import json
import sys
import types

from ditquant import config as cfgmod
from ditquant import provenance


def _cfg(tmp_path, **cal):
    raw = {
        "scale": "amax",
        "algorithm": "gptq",
        "calibration": {"steps": 4, "resolution": 1024, "ptq": {"actorder": True}, **cal},
        "rules": [{"match": ["blocks"], "policy": "int8_tensorwise"}],
    }
    return cfgmod.parse(raw)


def test_settings_and_calibration_are_recorded(tmp_path):
    src = tmp_path / "anima-base-v1.0.safetensors"
    src.write_bytes(b"weights")
    meta = provenance.build(_cfg(tmp_path), src)
    payload = json.loads(meta["ditquant"])

    assert meta["format"] == "pt"
    assert payload["settings"]["algorithm"] == "gptq"
    assert payload["settings"]["scale"] == "amax"
    assert payload["settings"]["actorder"] is True
    assert payload["calibration"]["steps"] == 4
    assert payload["calibration"]["hessian_dtype"] == "fp32"


def test_the_source_is_named_and_hashed_but_not_located(tmp_path):
    src = tmp_path / "private" / "anima.safetensors"
    src.parent.mkdir()
    src.write_bytes(b"weights")
    payload = json.loads(provenance.build(_cfg(tmp_path), src)["ditquant"])

    assert payload["source"]["name"] == "anima.safetensors"
    assert len(payload["source"]["sha256_16"]) == 16
    assert payload["source"]["bytes"] == 7
    # No absolute path may leak into the record.
    assert str(tmp_path) not in json.dumps(payload)


def test_a_missing_prompt_file_still_records_its_name(tmp_path):
    payload = json.loads(
        provenance.build(_cfg(tmp_path, prompts="/nowhere/calib-tag.txt"))["ditquant"]
    )
    assert payload["calibration"]["prompts"]["name"] == "calib-tag.txt"
    assert "/nowhere" not in json.dumps(payload)


def test_every_metadata_value_is_a_string(tmp_path):
    """safetensors requires string values in __metadata__."""
    meta = provenance.build(_cfg(tmp_path), None)
    assert all(isinstance(k, str) and isinstance(v, str) for k, v in meta.items())


def test_the_attention_backend_is_recorded_when_comfyui_is_loaded(tmp_path, monkeypatch):
    """A different backend moves the Hessians, so a build has to say which ran."""
    def attention_sage(*args, **kwargs):
        return None

    fake = types.SimpleNamespace(optimized_attention=attention_sage)
    monkeypatch.setitem(sys.modules, "comfy.ldm.modules.attention", fake)

    payload = json.loads(provenance.build(_cfg(tmp_path), None)["ditquant"])
    assert payload["settings"]["attention"] == "sage"


def test_a_build_that_never_loaded_comfyui_records_no_attention(tmp_path, monkeypatch):
    monkeypatch.delitem(sys.modules, "comfy.ldm.modules.attention", raising=False)

    payload = json.loads(provenance.build(_cfg(tmp_path), None)["ditquant"])
    assert payload["settings"]["attention"] is None


def test_a_resolved_per_block_is_recorded_instead_of_null(tmp_path):
    """per_block is omitted on global mode and recorded on sequential / explicit override."""
    src = tmp_path / "anima.safetensors"
    src.write_bytes(b"weights")
    cfg = _cfg(tmp_path)
    assert "per_block" not in json.loads(provenance.build(cfg, src)["ditquant"])["calibration"]
    payload = json.loads(
        provenance.build(cfg, src, calibration={"per_block": 30})["ditquant"]
    )
    assert payload["calibration"]["per_block"] == 30


def test_ditquant_config_yaml_records_active_defaults_and_prunes_inactive(tmp_path):
    """__metadata__['ditquant_config'] expands active defaults and omits unused subsystems."""
    import yaml

    cfg = cfgmod.parse(
        {
            "scope": ["layers."],
            "algorithm": "ldlq",
            "rules": [
                {"match": ["layers.0."], "policy": "keep"},
                {"match": [""], "policy": "int8_tensorwise"},
            ],
            "calibration": {
                "prompts": "/secret/path/noob2prompt-64.txt",
                "clip": {"path": "/secret/models/qwen.safetensors", "type": "moss_image"},
                "vae": {"path": "/secret/models/vae.safetensors"},
                "global": {"hessian_dir": "/secret/hessians"},
                "steps": 16,
                "cfg": 1.0,
                "resolution": [1024, 1536],
            },
        }
    )
    meta = provenance.build(cfg, tmp_path / "model.safetensors")
    yaml_text = meta["ditquant_config"]
    assert "/secret" not in yaml_text

    parsed_dict = yaml.safe_load(yaml_text)
    # Explicit active defaults expanded even though omitted in input config
    assert parsed_dict["container"] == "comfy_quant"
    assert parsed_dict["default"] == "keep"
    assert parsed_dict["rules"][0] == {"match": ["layers.0."], "policy": "keep"}
    assert parsed_dict["rules"][1]["options"] == {
        "per_channel": True,
        "convrot": True,
        "convrot_groupsize": 256,
    }
    cal_y = parsed_dict["calibration"]
    assert cal_y["prompts"] == "noob2prompt-64.txt"
    assert cal_y["clip"] == {"path": "qwen.safetensors", "type": "moss_image"}
    assert cal_y["vae"] == {"path": "vae.safetensors"}
    assert cal_y["global"]["hessian_dir"] is None
    assert cal_y["aspect_ratios"] == ["1:1"]
    assert cal_y["ptq"]["damp"] == 0.01
    assert cal_y["ptq"]["actorder"] is False
    # Inactive blocks/keys are pruned cleanly (global+ldlq+int8+cfg=1.0)
    assert "sequential" not in cal_y
    assert "gptaq" not in cal_y
    assert "awq" not in cal_y
    assert "negative" not in cal_y
    assert "block" not in cal_y["ptq"]
    assert "carry" not in cal_y["ptq"]

    jcal = json.loads(meta["ditquant"])["calibration"]
    for unused in ("per_block", "alpha", "trust", "awq", "block", "carry", "negative"):
        assert unused not in jcal

    # Must round-trip cleanly through config.parse()!
    reparsed = cfgmod.parse(parsed_dict)
    assert reparsed.algorithm == "ldlq"
    assert reparsed.rules[1].options["convrot_groupsize"] == 256
    assert reparsed.calibration["resolution"] == [1024, 1536]

    # Pure RTN (no AWQ / input_scale) omits calibration completely
    cfg_rtn = cfgmod.parse({"rules": [{"match": [""], "policy": "int8_tensorwise"}]})
    m_rtn = provenance.build(cfg_rtn, tmp_path / "model.safetensors")
    assert "calibration" not in json.loads(m_rtn["ditquant"])
    assert "calibration" not in yaml.safe_load(m_rtn["ditquant_config"])

    # GPTAQ sequential includes sequential + ptq(block,carry) + gptaq, omits global & awq
    cfg_gptaq = cfgmod.parse(
        {
            "algorithm": "gptaq",
            "rules": [{"match": [""], "policy": "int8_tensorwise"}],
            "calibration": {"mode": "sequential", "cfg": 5.0},
        }
    )
    y_gptaq = yaml.safe_load(provenance.build(cfg_gptaq)["ditquant_config"])["calibration"]
    assert "sequential" in y_gptaq and "gptaq" in y_gptaq
    assert y_gptaq["ptq"]["block"] == 128 and y_gptaq["ptq"]["carry"] is True
    assert "negative" in y_gptaq
    assert "global" not in y_gptaq and "awq" not in y_gptaq

    # NVFP4 + AWQ + RTN includes calibration + awq, omits ptq/global/sequential/gptaq
    cfg_awq = cfgmod.parse(
        {
            "algorithm": "rtn",
            "rules": [{"match": [""], "policy": "nvfp4", "options": {"awq": True}}],
            "calibration": {"cfg": 1.0},
        }
    )
    y_awq = yaml.safe_load(provenance.build(cfg_awq)["ditquant_config"])["calibration"]
    assert "awq" in y_awq
    for unused in ("ptq", "global", "sequential", "gptaq", "negative"):
        assert unused not in y_awq

    # Global diag omits hessian_shrinkage (no-op on diag)
    cfg_diag = cfgmod.parse(
        {
            "algorithm": "ldlq",
            "rules": [{"match": [""], "policy": "int8_tensorwise"}],
            "calibration": {"mode": "global", "global": {"hessian_block": "diag"}, "ptq": {"hessian_shrinkage": "auto"}},
        }
    )
    y_diag = yaml.safe_load(provenance.build(cfg_diag)["ditquant_config"])["calibration"]
    assert y_diag["global"]["hessian_block"] == "diag"
    assert "hessian_shrinkage" not in y_diag["ptq"]
    assert "hessian_shrinkage" not in json.loads(provenance.build(cfg_diag)["ditquant"])["calibration"]

