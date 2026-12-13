"""Sampling settings: the spec carries defaults, the command line may retune them."""
import sys
from argparse import Namespace
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tools"))

import compare_latents as cl  # noqa: E402


def _args(**kw):
    base = dict(steps=None, cfg=None, sampler=None, size=None, calib_prompts=None)
    base.update(kw)
    return Namespace(**base)


def _samples():
    return [{"name": "a", "prompt": "p", "steps": 30, "cfg": 4.5,
             "sampler": "euler", "width": 1024, "height": 1024}]


def test_without_flags_the_spec_stands():
    s = cl.apply_overrides(_samples(), _args())[0]
    assert (s["steps"], s["cfg"], s["sampler"], s["width"]) == (30, 4.5, "euler", 1024)


def test_flags_retune_every_sample():
    s = cl.apply_overrides(_samples(), _args(steps=4, cfg=1.0, sampler="dpmpp_2m", size=768))[0]
    assert (s["steps"], s["cfg"], s["sampler"]) == (4, 1.0, "dpmpp_2m")
    assert (s["width"], s["height"]) == (768, 768)


def test_a_leaking_prompt_set_is_reported(tmp_path, capsys):
    calib = tmp_path / "calib.txt"
    calib.write_text("# a comment\nshared prompt\nother prompt\n", encoding="utf-8")
    samples = [{"name": "leaky", "prompt": "shared prompt"},
               {"name": "clean", "prompt": "unseen prompt"}]
    cl.check_leak(samples, str(calib))
    err = capsys.readouterr().err
    assert "1 of 2" in err and "leaky" in err and "clean" not in err


def test_a_disjoint_set_is_silent(tmp_path, capsys):
    calib = tmp_path / "calib.txt"
    calib.write_text("only this one\n", encoding="utf-8")
    cl.check_leak([{"name": "a", "prompt": "something else"}], str(calib))
    assert capsys.readouterr().err == ""


def test_no_json_flag_means_no_file():
    assert cl.result_path(Namespace(json=None)) is None


def test_an_explicit_path_is_used_verbatim(tmp_path):
    exact = tmp_path / "mine.json"
    assert cl.result_path(Namespace(json=str(exact))) == exact


def test_an_existing_file_is_not_overwritten(tmp_path):
    """Losing last week's numbers to a rerun is the failure this guards."""
    import pytest

    p = tmp_path / "results.json"
    p.write_text("{}", encoding="utf-8")
    with pytest.raises(SystemExit, match="--force"):
        cl.ensure_writable(p, force=False)
    cl.ensure_writable(p, force=True)  # explicit permission passes


def test_a_fresh_path_is_writable(tmp_path):
    cl.ensure_writable(tmp_path / "new.json", force=False)  # no raise


def test_the_overwrite_check_happens_before_any_work(tmp_path):
    """A refused target must fail at once, not after an hour of sampling."""
    import pytest

    existing = tmp_path / "taken.json"
    existing.write_text("{}", encoding="utf-8")
    with pytest.raises(SystemExit, match="--force"):
        cl.main([
            "--input", str(tmp_path / "missing.json"),   # would fail later
            "--comfyui", str(tmp_path),
            "--json", str(existing),
            "a.safetensors", "b.safetensors",
        ])
