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
    assert calibration_settings(cfg)["per_block"] == 4
    # Explicit null means "all prompts in the resolved prompt file".
    cfg_all = parse({"calibration": {"sequential": {"per_block": None}}}, "t")
    assert calibration_settings(cfg_all)["per_block"] is None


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
    assert cal["steps"] == 8
    assert cal["per_block"] == 4
    assert cal["max_prompts"] is None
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
    cfg = parse({"calibration": {"ptq": {"actorder": "group"}}}, "t")
    assert calibration_settings(cfg)["actorder"] == "group"


def test_multi_resolution_and_aspect_ratios_validation_and_bucketing():
    from ditquant.safetensors_meta import (
        bucket_counts,
        bucket_for_prompt,
        canonical_resolution_key,
        effective_resolution_stats,
        hessian_settings_key,
        hessian_settings_parts,
        resolution_buckets,
    )

    # Valid single & multi-res configs
    cfg_single = parse({"calibration": {"resolution": 1024}}, "t")
    assert calibration_settings(cfg_single)["resolution"] == 1024
    assert calibration_settings(cfg_single)["aspect_ratios"] == ["1:1"]

    cfg_multi = parse(
        {"calibration": {"resolution": [1024, 1536], "aspect_ratios": ["1:1", "2:3", "3:2"]}},
        "t",
    )
    cal = calibration_settings(cfg_multi)
    assert cal["resolution"] == [1024, 1536]
    assert cal["aspect_ratios"] == ["1:1", "2:3", "3:2"]

    # Reject invalid resolutions & aspect ratios
    for bad in ([], [1024, 8], [True], "1024"):
        with pytest.raises(ConfigError, match="resolution"):
            parse({"calibration": {"resolution": bad}}, "t")
    for bad_r in (["bad"], ["0:1"], ["2:0"], [123]):
        with pytest.raises(ConfigError, match="aspect_ratios"):
            parse({"calibration": {"aspect_ratios": bad_r}}, "t")

    # Bucket dimensions are area-preserving and 64px aligned; 1:1 is exact
    buckets = resolution_buckets([1024, 1536], ["1:1", "2:3", "3:2"])
    assert buckets == [
        (1024, 1024),
        (832, 1280),
        (1280, 832),
        (1536, 1536),
        (1280, 1856),
        (1856, 1280),
    ]
    assert resolution_buckets(32, ["1:1"]) == [(32, 32)]

    # Rotated round-robin balances 32 prompts across 6 buckets to +-1 and stays prefix-invariant
    c32 = dict(bucket_counts(buckets, 32))
    assert sum(c32.values()) == 32
    assert min(c32.values()) == 5 and max(c32.values()) == 6
    seq16 = [bucket_for_prompt(buckets, i) for i in range(16)]
    seq32 = [bucket_for_prompt(buckets, i) for i in range(32)]
    assert seq32[:16] == seq16

    # Single square resolution keeps exact legacy cache key token ("1024")
    assert canonical_resolution_key(1024) == "1024"
    assert canonical_resolution_key([1024], ["1:1"]) == "1024"
    assert canonical_resolution_key([1024, 1536], ["1:1", "2:3", "3:2"]) == "1024,1536@1:1,2:3,3:2"

    p_legacy = hessian_settings_parts("sha", "arch", None, 8, 1024, 1.0, 39, "euler", "simple", "")
    p_list1 = hessian_settings_parts(
        "sha", "arch", None, 8, [1024], 1.0, 39, "euler", "simple", "", aspect_ratios=["1:1"]
    )
    p_multi = hessian_settings_parts(
        "sha", "arch", None, 8, [1024, 1536], 1.0, 39, "euler", "simple", "", aspect_ratios=["1:1", "2:3", "3:2"]
    )
    assert hessian_settings_key(p_legacy) == hessian_settings_key(p_list1)
    assert hessian_settings_key(p_legacy) != hessian_settings_key(p_multi)

    max_eff, mean_eff, _ = effective_resolution_stats([1024, 1536], ["1:1", "2:3", "3:2"])
    assert max_eff >= 1536 and 1200 < mean_eff < 1400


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
                         ("int8_tensorwise", {"convrot_groupsize": 0}),
                         ("int8_tensorwise", {"convrot_groupsize": 1}),
                         ("int8_tensorwise", {"convrot_groupsize": -16}),
                         ("int8_tensorwise", {"convrot_groupsize": 12}),
                         ("convrot_w4a4", {"convrot_groupsize": 1}),
                         ("convrot_w4a4", {"convrot_groupsize": 8}),
                         ("convrot_w4a4", {"linear_dtype": "fp8"}),
                         ("convrot_w4a4", {"linear_dtype": 8}),
                         ("convrot_w4a4", {"linear_dtype": True}),
                         ("asym_w4a8_int8", {"group_size": True}),
                         ("asym_w4a8_int8", {"group_size": 0}),
                         ("asym_w4a8_int8", {"group_size": -4})):
        with pytest.raises(UnsupportedError, match=next(iter(opts))):
            parse({"rules": [{"match": ["a"], "policy": policy, "options": opts}]}, "t")

    for ldt in ("int4", "int8"):
        cfg = parse({"rules": [{"match": ["a"], "policy": "convrot_w4a4", "options": {"linear_dtype": ldt}}]}, "t")
        assert cfg.rules[0].options["linear_dtype"] == ldt


def test_default_policy_is_checked_against_scale_and_algorithm():
    with pytest.raises(UnsupportedError, match="mxfp8"):
        parse({"default": "mxfp8", "scale": "mse"}, "t")
    cfg = parse({"default": "mxfp8", "scale": "amax"}, "t")
    assert cfg.default == "mxfp8"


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

    with pytest.raises(ConfigError, match="scope: bad regex"):
        parse({"scope": ["/[unclosed/"], "rules": [{"match": [""], "policy": "keep"}]})


def test_as_dict_preserves_replace_names():
    cfg = parse({
        "replace_names": {"model.language_model.": ""},
        "rules": [{"match": [""], "policy": "float8_e4m3fn"}],
    })
    d = cfg.as_dict()
    assert d["replace_names"] == {"model.language_model.": ""}


def test_main_missing_checkout_package_explains_editable_install(monkeypatch, capsys):
    import importlib

    from ditquant import __main__ as entry

    real_import = importlib.import_module

    def fake_import(name, *a, **kw):
        if name == "webui.server":
            err = ModuleNotFoundError("No module named 'webui'")
            err.name = "webui"
            raise err
        return real_import(name, *a, **kw)

    monkeypatch.setattr(importlib, "import_module", fake_import)
    rc = entry.main(["webui"])
    assert rc == 2
    err_out = capsys.readouterr().err
    assert "editable install" in err_out and "python main.py" in err_out


def test_user_dir_asset_resolution_priority(tmp_path, monkeypatch):
    from ditquant.sample_input import resolve_config_path, resolve_prompts_path, resolve_sample_path

    repo = tmp_path / "repo"
    udir = tmp_path / "user"
    (repo / "configs").mkdir(parents=True)
    (repo / "prompts").mkdir(parents=True)
    (repo / "samples").mkdir(parents=True)
    (udir / "configs").mkdir(parents=True)
    (udir / "prompts").mkdir(parents=True)
    (udir / "samples").mkdir(parents=True)

    (repo / "configs" / "a.yaml").write_text("default: keep\n", encoding="utf-8")
    (udir / "configs" / "a.yaml").write_text("default: keep\n", encoding="utf-8")
    (repo / "configs" / "preset_only.yaml").write_text("default: keep\n", encoding="utf-8")
    (udir / "prompts" / "mine.txt").write_text("hello\n", encoding="utf-8")
    (udir / "samples" / "eval.json").write_text('{"samples":[{"prompt":"hi"}]}', encoding="utf-8")

    monkeypatch.setenv("DITQUANT_USER_DIR", str(udir))

    # Bare name prefers user/ over repo preset, while explicit prefix selects exact layer
    assert resolve_config_path("a.yaml", repo_root=repo) == (udir / "configs" / "a.yaml").resolve()
    assert resolve_config_path("a", repo_root=repo) == (udir / "configs" / "a.yaml").resolve()
    assert resolve_config_path("configs/a.yaml", repo_root=repo) == (repo / "configs" / "a.yaml").resolve()
    assert resolve_config_path("user/a.yaml", repo_root=repo) == (udir / "configs" / "a.yaml").resolve()
    assert resolve_config_path("preset_only.yaml", repo_root=repo) == (repo / "configs" / "preset_only.yaml").resolve()

    # Prompts & samples resolve user/ prefixes even when user_dir is external
    assert resolve_prompts_path("user/prompts/mine.txt", repo_root=repo) == (udir / "prompts" / "mine.txt").resolve()
    assert resolve_prompts_path("mine.txt", repo_root=repo) == (udir / "prompts" / "mine.txt").resolve()
    assert resolve_sample_path("user/samples/eval.json", repo_root=repo) == (udir / "samples" / "eval.json").resolve()
    assert resolve_sample_path("eval.json", repo_root=repo) == (udir / "samples" / "eval.json").resolve()


def test_drop_policy_validation():
    from ditquant import cli
    from ditquant.config import single_policy

    cfg = parse({
        "scope": ["blocks."],
        "rules": [
            {"match": ["last.down", "last.up"], "policy": "drop"},
            {"match": [""], "policy": "int8_tensorwise"},
        ],
    }, "t")
    assert cfg.rules[0].policy == "drop"

    with pytest.raises(ConfigError, match="default"):
        parse({"default": "drop"}, "t")
    with pytest.raises(ConfigError):
        single_policy("drop")
    for bad in ({"scale": "mse"}, {"algorithm": "ldlq"}, {"options": {"convrot": False}}):
        with pytest.raises(ConfigError, match="takes no scale/algorithm/options"):
            parse({"rules": [{"match": ["last.down"], "policy": "drop", **bad}]}, "t")

    # CLI overrides must skip special policies like `drop` without calling get_type("drop")
    ns = cli.build_parser().parse_args(["--scale", "mse", "c.yaml", "s.safetensors", "d.safetensors"])
    overridden = cli._overrides(cfg, ns)
    assert overridden.scale == "mse"


def test_drop_policy_pipeline_cpu_end_to_end(tmp_path, write_checkpoint):
    import json

    import torch

    from ditquant.pipeline import run
    from ditquant.source import Source

    src = write_checkpoint({
        "blocks.0.mlp.weight": torch.randn(16, 16, dtype=torch.bfloat16),
        "last.down.weight": torch.randn(16, 16, dtype=torch.float32),
        "last.down.bias": torch.zeros(16, dtype=torch.float32),
        "last.up.weight": torch.randn(16, 16, dtype=torch.float32),
        "last.linear.weight": torch.randn(16, 16, dtype=torch.bfloat16),
    })
    dst = tmp_path / "out.safetensors"
    dump = tmp_path / "resolved.json"
    cfg = parse({
        "scope": ["blocks."],
        "rules": [
            {"match": ["last.down", "last.up"], "policy": "drop"},
            {"match": [""], "policy": "keep"},
        ],
    }, "t")
    assert run(cfg, [str(src)], str(dst), dump=str(dump), verify=True, quiet=True) == 0
    with Source(dst) as s:
        assert sorted(s.keys) == ["blocks.0.mlp.weight", "last.linear.weight"]
    dumped = json.loads(dump.read_text(encoding="utf-8"))
    assert dumped["layers"]["last.down"] == {"policy": "drop"}
    assert dumped["layers"]["last.up"] == {"policy": "drop"}



