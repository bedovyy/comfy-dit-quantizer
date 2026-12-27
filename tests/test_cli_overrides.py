"""A config carries the model's best settings; the command line may add to them."""
import pytest

from ditquant import cli
from ditquant.config import ConfigError


def _load(tmp_path, *extra):
    cfg = tmp_path / "preset.yaml"
    cfg.write_text(
        "scale: amax\n"
        "algorithm: gptq\n"
        "calibration:\n"
        "  steps: 8\n"
        "  resolution: 1024\n"
        "  ptq:\n"
        "    actorder: false\n"
        "  prompts: calib-tag.txt\n"
        "  clip: {path: qwen_3_06b_base.safetensors, type: qwen_image}\n"
        "rules:\n"
        "  - {match: ['q_proj'], policy: int8_tensorwise}\n",
        encoding="utf-8",
    )
    src = tmp_path / "base.safetensors"
    src.write_bytes(b"")
    dst = tmp_path / "out" / "quant.safetensors"
    args = cli.build_parser().parse_args([str(cfg), str(src), str(dst), *extra])
    return cli._load(args)[0]


def test_the_preset_stands_on_its_own(tmp_path):
    cfg = _load(tmp_path)
    assert cfg.calibration["steps"] == 8
    assert cfg.calibration["ptq"]["actorder"] is False
    assert cfg.calibration["clip"]["type"] == "qwen_image"


def test_flags_override_the_preset(tmp_path):
    cfg = _load(tmp_path, "--calib-steps", "4", "--calib-resolution", "768", "--actorder")
    assert cfg.calibration["steps"] == 4
    assert cfg.calibration["resolution"] == 768
    assert cfg.calibration["ptq"]["actorder"] is True
    assert "actorder" not in cfg.calibration

    cfg_g = _load(tmp_path, "--actorder-group")
    assert cfg_g.calibration["ptq"]["actorder"] == "group"
    cfg_no = _load(tmp_path, "--no-actorder")
    assert cfg_no.calibration["ptq"]["actorder"] is False

    cfg_multi = _load(tmp_path, "--calib-resolution", "1024,1536", "--calib-ratios", "1:1,2:3,3:2")
    assert cfg_multi.calibration["resolution"] == [1024, 1536]
    assert cfg_multi.calibration["aspect_ratios"] == ["1:1", "2:3", "3:2"]

    with pytest.raises(ConfigError, match="resolution"):
        _load(tmp_path, "--calib-resolution", "1024,abc")
    with pytest.raises(ConfigError, match="aspect_ratios"):
        _load(tmp_path, "--calib-ratios", "notaratio")


def test_flags_extend_the_preset_without_erasing_it(tmp_path):
    cfg = _load(tmp_path, "--prompts", "calib-nl.txt", "--mode", "sequential",
                 "--per-block", "4")
    assert cfg.calibration["prompts"] == "calib-nl.txt"
    assert cfg.calibration["mode"] == "sequential"
    # per_block belongs to the sequential mode: the flag writes the nested form.
    assert cfg.calibration["sequential"]["per_block"] == 4
    assert cfg.calibration["clip"]["type"] == "qwen_image"  # untouched
    assert cfg.calibration["steps"] == 8  # untouched


def test_quantization_flags_override_the_preset(tmp_path):
    cfg = _load(tmp_path, "--scale", "percentile", "--algorithm", "rtn")
    assert cfg.scale == "percentile"
    assert cfg.algorithm == "rtn"


def test_short_flags_s_for_scale_and_m_for_mode(tmp_path):
    cfg = _load(tmp_path, "-s", "mse", "-m", "sequential")
    assert cfg.scale == "mse"
    assert cfg.calibration["mode"] == "sequential"


def test_scale_has_no_method_alias(tmp_path):
    with pytest.raises(SystemExit):
        _load(tmp_path, "--method", "mse")


def _paths(tmp_path, *paths):
    cfg = tmp_path / "preset.yaml"
    cfg.write_text(
        "scale: amax\n"
        "algorithm: gptq\n"
        "calibration:\n"
        "  steps: 8\n"
        "  resolution: 1024\n"
        "rules:\n"
        "  - {match: ['q_proj'], policy: int8_tensorwise}\n",
        encoding="utf-8",
    )
    src = tmp_path / "base.safetensors"
    src.write_bytes(b"")
    args = cli.build_parser().parse_args([str(cfg), str(src), *paths])
    return cli._load(args)


def test_calibrate_only_needs_no_destination(tmp_path):
    """It writes no checkpoint, so a DST name was only ever a placeholder."""
    _, srcs, dst = _paths(tmp_path, "--calibrate-only")
    assert dst is None
    assert srcs == [str(tmp_path / "base.safetensors")]


def test_calibrate_only_refuses_a_second_path(tmp_path):
    from ditquant.config import ConfigError

    with pytest.raises(ConfigError, match="exactly one SRC"):
        _paths(tmp_path, "out.safetensors", "--calibrate-only")


def test_a_normal_build_still_needs_a_destination(tmp_path):
    from ditquant.config import ConfigError

    with pytest.raises(ConfigError, match="SRC and one DST"):
        _paths(tmp_path)


def test_a_missing_config_prints_only_the_error(tmp_path, capsys):
    rc = cli.main([str(tmp_path / "nope.yaml"), "base.safetensors", "out.safetensors"])
    err = capsys.readouterr().err
    assert rc == 2
    assert err.startswith("error: ")
    assert "Traceback" not in err


def test_hessian_flags_are_merged_into_the_config(tmp_path):
    cfg = _load(tmp_path, "--hessian-dir", "/tmp/h", "--hessian-dtype", "fp32",
                "--calibration-groups", "3")
    assert cfg.calibration["global"]["hessian_dir"] == "/tmp/h"
    assert cfg.calibration["global"]["hessian_dtype"] == "fp32"
    assert cfg.calibration["global"]["groups"] == 3
    for flat in ("hessian_dir", "hessian_dtype", "groups"):
        assert flat not in cfg.calibration


def test_a_nested_hessian_dir_is_overridden_cleanly(tmp_path):
    cfg = tmp_path / "nested.yaml"
    cfg.write_text(
        "calibration:\n  global:\n    hessian_dir: /old\n"
        "rules:\n  - {match: ['q_proj'], policy: int8_tensorwise}\n",
        encoding="utf-8",
    )
    src = tmp_path / "base.safetensors"
    src.write_bytes(b"")
    dst = tmp_path / "out" / "q.safetensors"
    args = cli.build_parser().parse_args([str(cfg), str(src), str(dst), "--hessian-dir", "/new"])
    got = cli._load(args)[0]
    assert got.calibration["global"]["hessian_dir"] == "/new"


def test_validate_only_sees_the_hessian_dir_conflict(tmp_path, capsys):
    cfg = tmp_path / "preset.yaml"
    cfg.write_text("rules:\n  - {match: ['q_proj'], policy: int8_tensorwise}\n", encoding="utf-8")
    rc = cli.main(
        [str(cfg), "--mode", "sequential", "--hessian-dir", str(tmp_path / "h"), "--validate-only"]
    )
    out = capsys.readouterr().out
    assert rc == 2
    assert '"ok": false' in out
    assert "hessian_dir" in out


def test_a_bad_fail_under_value_is_a_config_error():
    from ditquant.config import ConfigError

    with pytest.raises(ConfigError):
        cli._fail_under("sqnr=abc")


def test_a_bad_cli_calibration_value_is_rejected(tmp_path):
    from ditquant.config import ConfigError

    for flag in (("--calib-steps", "0"), ("--calib-resolution", "8"), ("--per-block", "0")):
        with pytest.raises(ConfigError):
            _load(tmp_path, *flag)
