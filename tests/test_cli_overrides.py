"""A config carries the model's best settings; the command line may add to them."""
from ditquant import cli


def _load(tmp_path, *extra):
    cfg = tmp_path / "preset.yaml"
    cfg.write_text(
        "scale: amax\n"
        "algorithm: gptq\n"
        "calibration:\n"
        "  steps: 8\n"
        "  resolution: 1024\n"
        "  actorder: false\n"
        "  prompts: calib-tag.txt\n"
        "  clip: {path: qwen_3_06b_base.safetensors, type: qwen_image}\n"
        "rules:\n"
        "  - {match: ['q_proj'], policy: int8_convrot}\n",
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
    assert cfg.calibration["actorder"] is False
    assert cfg.calibration["clip"]["type"] == "qwen_image"


def test_flags_override_the_preset(tmp_path):
    cfg = _load(tmp_path, "--calib-steps", "4", "--calib-resolution", "768", "--actorder")
    assert cfg.calibration["steps"] == 4
    assert cfg.calibration["resolution"] == 768
    assert cfg.calibration["actorder"] is True


def test_flags_extend_the_preset_without_erasing_it(tmp_path):
    cfg = _load(tmp_path, "--prompts", "calib-nl.txt", "--clip", "qwen_3_4b.safetensors")
    assert cfg.calibration["prompts"] == "calib-nl.txt"
    assert cfg.calibration["clip"]["path"] == "qwen_3_4b.safetensors"
    assert cfg.calibration["clip"]["type"] == "qwen_image"  # untouched
    assert cfg.calibration["steps"] == 8  # untouched


def test_quantization_flags_override_the_preset(tmp_path):
    cfg = _load(tmp_path, "--scale", "percentile", "--algorithm", "rtn")
    assert cfg.scale == "percentile"
    assert cfg.algorithm == "rtn"
