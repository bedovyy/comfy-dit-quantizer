import pytest

from ditquant.config import ConfigError, calibration_settings, load, parse
from ditquant.quant_type import UnsupportedError


def test_minimal():
    cfg = parse({"rules": [{"match": [""], "policy": "nvfp4"}]}, "t")
    assert cfg.container == "comfy_quant"
    assert cfg.scale == "amax"
    assert cfg.algorithm == "rtn"
    assert len(cfg.rules) == 1


def test_metadata_container():
    assert parse({"container": "metadata"}, "t").container == "metadata"


def test_unknown_top_key():
    with pytest.raises(ConfigError, match="bogus"):
        parse({"bogus": 1}, "t")


def test_unknown_calibration_key():
    # A typo in this block used to be read as "unset" and ignored.
    with pytest.raises(ConfigError, match="per-block"):
        parse({"calibration": {"per-block": 2}}, "t")


def test_clip_type_is_not_a_calibration_key():
    # It was allowed and never read; the type belongs under clip.type.
    with pytest.raises(ConfigError, match="clip_type"):
        parse({"calibration": {"clip_type": "qwen_image"}}, "t")


def test_calibration_mode_defaults_to_global():
    cfg = parse({"calibration": {"steps": 4}}, "t")
    assert calibration_settings(cfg)["mode"] == "global"
    # None means "auto": all prompts in the resolved prompt file.
    assert calibration_settings(cfg)["per_block"] is None


def test_calibration_mode_is_checked():
    with pytest.raises(ConfigError):
        parse({"calibration": {"mode": "blocks"}}, "t")


def test_skip_key_is_rejected():
    with pytest.raises(ConfigError, match="skip"):
        parse({"skip": ["embed"]}, "t")


def test_calibration_per_block_must_be_positive():
    for bad in (0, -1, True, 1.5, "2"):
        with pytest.raises(ConfigError):
            parse({"calibration": {"sequential": {"per_block": bad}}}, "t")
    # null is "auto": all prompts in the resolved prompt file.
    cfg = parse({"calibration": {"sequential": {"per_block": None}}}, "t")
    assert cfg.calibration["sequential"]["per_block"] is None
    assert (
        parse({"calibration": {"sequential": {"per_block": 3}}}, "t")
        .calibration["sequential"]["per_block"]
        == 3
    )


def test_the_sampling_defaults_are_the_run_settings():
    """A Hessian describes the settings the model is used with."""
    cal = calibration_settings(parse({}, "t"))
    assert cal["cfg"] == 5.0
    assert cal["steps"] == 30
    assert cal["resolution"] == 1024
    assert cal["sampler"] == "euler"
    assert cal["scheduler"] == "simple"
    assert cal["negative"] == "worst quality, blurry, jittery, artifacts, distorted"


def test_the_sampling_keys_are_checked():
    for bad in ({"cfg": "high"}, {"cfg": -1}, {"steps": 0}, {"steps": 8.5},
                {"resolution": 8}, {"sampler": 3}, {"scheduler": ""},
                {"negative": ["a"]}):
        with pytest.raises(ConfigError) as cm:
            parse({"calibration": bad}, "t")
        assert next(iter(bad)) in str(cm.value)


def test_mode_blocks_are_flattened():
    """`hessian_dir` belongs to global, `per_block` to sequential."""
    cfg = parse(
        {"calibration": {
            "mode": "sequential",
            "sequential": {"per_block": 2},
            "global": {"hessian_dir": "/hess"},
        }},
        "t",
    )
    cal = calibration_settings(cfg)
    assert cal["per_block"] == 2
    assert cal["hessian_dir"] == "/hess"


def test_flat_subblock_keys_are_refused():
    for key, val in (("hessian_dir", "/hess"), ("per_block", 4), ("actorder", True), ("damp", 0.01), ("alpha", 0.5)):
        with pytest.raises(ConfigError, match=key):
            parse({"calibration": {key: val}}, "t")


def test_a_mode_block_takes_only_its_own_key():
    with pytest.raises(ConfigError, match="per_block"):
        parse({"calibration": {"global": {"per_block": 2}}}, "t")
    with pytest.raises(ConfigError):
        parse({"calibration": {"global": "yes"}}, "t")


def test_rtn_frozen_is_a_calibration_key():
    cfg = parse({"calibration": {"ptq": {"rtn_frozen": True}}}, "t")
    assert calibration_settings(cfg)["rtn_frozen"] is True


def test_calibration_booleans_are_checked():
    for key in ("rtn_frozen", "actorder", "carry", "refit_channel"):
        with pytest.raises(ConfigError, match=key):
            parse({"calibration": {"ptq": {key: "yes"}}}, "t")
    with pytest.raises(ConfigError, match="trust"):
        parse({"calibration": {"gptaq": {"trust": "yes"}}}, "t")


def test_unknown_policy():
    with pytest.raises(ConfigError, match="nvfp5"):
        parse({"rules": [{"match": ["a"], "policy": "nvfp5"}]}, "t")


def test_dead_rule():
    with pytest.raises(ConfigError):
        parse({"rules": [{"match": [], "policy": "nvfp4"}]}, "t")


def test_mxfp8_rejects_mse():
    with pytest.raises(UnsupportedError):
        parse({"rules": [{"match": ["a"], "policy": "mxfp8", "scale": "mse"}]}, "t")


def test_mxfp8_accepts_gptq():
    parse({"rules": [{"match": ["a"], "policy": "mxfp8", "algorithm": "gptq"}]}, "t")


def test_uniform_w5a8_accepts_gptq():
    # 5/6-bit storage decodes to the uniform integers -L..L; the loop freezes
    # that table (no codebook is stored), so the family is allowed.
    parse({"rules": [{"match": ["a"], "policy": "w5a8_int8", "algorithm": "gptq"}]}, "t")
    parse({"rules": [{"match": ["a"], "policy": "w6a8_int8", "algorithm": "ldlq"}]}, "t")


def test_offline_policy_rejected():
    with pytest.raises(UnsupportedError):
        parse({"rules": [{"match": ["a"], "policy": "awq_w4a16"}]}, "t")


def test_bad_regex():
    with pytest.raises(ConfigError):
        parse({"rules": [{"match": ["("], "regex": True, "policy": "nvfp4"}]}, "t")


def test_empty_string_matches_everything():
    cfg = parse({"rules": [{"match": [""], "policy": "nvfp4"}]}, "t")
    assert cfg.rules[0].match == ("",)


# -- load --


def test_a_missing_file_is_a_config_error():
    with pytest.raises(ConfigError, match="No such file"):
        load("/nonexistent/preset.yaml")


def test_broken_yaml_is_a_config_error(tmp_path):
    p = tmp_path / "bad.yaml"
    p.write_text("rules: [\n", encoding="utf-8")
    with pytest.raises(ConfigError):
        load(p)


# -- rules[].options --


def test_an_unknown_option_is_a_config_error():
    # A typo used to be read as "unset" and silently run the default.
    with pytest.raises(UnsupportedError, match="conv_rot"):
        parse({"rules": [{"match": ["a"], "policy": "int8_tensorwise",
                          "options": {"conv_rot": False}}]}, "t")


def test_option_types_are_checked():
    for policy, opts in (("int8_tensorwise", {"convrot": "yes"}),
                         ("int8_tensorwise", {"convrot_groupsize": True}),
                         ("asym_w4a8_int8", {"group_size": True})):
        with pytest.raises(UnsupportedError, match=next(iter(opts))):
            parse({"rules": [{"match": ["a"], "policy": policy, "options": opts}]}, "t")


def test_the_symmetric_option_keeps_its_own_message():
    with pytest.raises(UnsupportedError, match="symmetric"):
        parse({"rules": [{"match": ["a"], "policy": "asym_w4a8_int8",
                          "options": {"symmetric": False}}]}, "t")


# -- calibration.clip / vae / folders --


def test_clip_and_vae_keys_are_checked():
    for cal in ({"clip": {"path": "c.safetensors", "tpye": "qwen_image"}},
                {"clip": {"type": "qwen_image"}},
                {"clip": {"path": "c.safetensors", "type": 3}},
                {"vae": {"path": 4}},
                {"vae": {"file": "v.safetensors"}}):
        with pytest.raises(ConfigError):
            parse({"calibration": cal}, "t")


def test_folders_are_checked():
    parse({"calibration": {"folders": {"diffusion": ["diffusion_models"]}}}, "t")
    for folders in ({"video": ["video"]}, {"clip": 3}, ["clip"]):
        with pytest.raises(ConfigError):
            parse({"calibration": {"folders": folders}}, "t")


# -- calibration.max_prompts --


def test_max_prompts_must_be_a_positive_integer():
    for bad in (0, -1, True, 1.5, "8"):
        with pytest.raises(ConfigError, match="max_prompts"):
            parse({"calibration": {"max_prompts": bad}}, "t")
    cfg = parse({"calibration": {"max_prompts": 32}}, "t")
    assert calibration_settings(cfg)["max_prompts"] == 32
    assert calibration_settings(parse({}, "t"))["max_prompts"] is None


def test_max_prompts_slices_the_prompt_file():
    from ditquant.ptq import inputs

    full = inputs.calibration_prompts({"prompts": None})
    cut = inputs.calibration_prompts({"prompts": None, "max_prompts": 8})
    assert len(full) > 8
    assert cut == full[:8]


def test_inline_slash_regex_mixed_with_substrings():
    from ditquant.policy import Plan

    cfg = parse({
        "rules": [
            {"match": ["blocks.0", r"/.*mlp.*[0-9]/"], "policy": "keep"},
            {"match": [""], "policy": "int8_tensorwise"},
        ]
    })
    plan = Plan(cfg)
    assert plan.resolve("net.blocks.0.self_attn.q_proj")[0] is None  # substring match -> keep
    assert plan.resolve("net.blocks.5.mlp.fc1")[0] is None  # /regex/ match -> keep
    assert plan.resolve("net.blocks.5.mlp.fc_out")[0].name == "int8_tensorwise"  # no digit -> falls through
    assert plan.resolve("net.blocks.5.MLP.fc1")[0].name == "int8_tensorwise"  # case-sensitive

    with pytest.raises(ConfigError, match="bad regex"):
        parse({"rules": [{"match": ["/[unclosed/"], "policy": "keep"}]})
