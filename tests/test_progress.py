"""Progress lines: the calibration bars and the quantization bar."""
import io

from ditquant.ptq.progress import Bar, Bars


class _Tty(io.StringIO):
    def isatty(self):
        return True


def test_a_run_fills_its_steps_and_the_outer_bar_counts():
    bars = Bars(total=2, steps=4, desc="prompts", stream=_Tty())
    assert bars.enabled
    for _ in range(2):
        bars.begin()
        bars.callback(0, None, None, 4)
        bars.callback(1, None, None, 4)
        bars.end()  # steps 2 and 3 never reported: end() fills them
        assert bars.steps_done == 4
        bars.outer()
        bars.reset_inner()
    assert bars.units_done == 2
    assert bars.steps_done == 0
    bars.close()


def test_the_step_bar_continues_across_runs_in_one_outer_unit():
    """Sequential mode: per_block prompts share one inner bar per block."""
    bars = Bars(total=1, steps=2, desc="blocks", stream=_Tty())
    bars.reset_inner(total=4)  # 2 prompts x 2 steps
    bars.begin()
    bars.callback(0, None, None, 2)
    bars.callback(1, None, None, 2)
    bars.end()
    bars.begin()  # second prompt of the same block
    bars.callback(0, None, None, 2)
    bars.end()
    assert bars.steps_done == 4
    bars.outer()
    assert bars.units_done == 1
    bars.close()


def test_piped_output_gets_no_bars():
    """A pipe (WebUI, log file) cannot redraw lines: callers log plain lines."""
    bars = Bars(total=2, steps=3, desc="prompts", stream=io.StringIO())
    assert not bars.enabled
    bars.begin()
    bars.callback(1, None, None, 3)
    bars.end()
    bars.outer()
    bars.reset_inner()
    bars.write("a line")
    bars.close()


def test_end_fills_the_step_bar_to_the_reset_total():
    """compare_latents gives each sample its own step count via reset_inner."""
    out = _Tty()
    bars = Bars(total=2, steps=3, desc="samples", stream=out)
    bars.reset_inner(5)
    bars.begin()
    bars.callback(0, None, None, 5)
    bars.end()
    assert bars.steps_done == 5
    bars.close()


def test_disabled_bars_are_no_ops():
    bars = Bars(total=2, steps=3, desc="prompts", enabled=False, stream=_Tty())
    assert not bars.enabled
    bars.begin()
    bars.callback(1, None, None, 3)
    bars.end()
    bars.outer()
    bars.reset_inner()
    bars.write("a line")
    bars.close()


def test_the_quantize_bar_counts_and_names_the_layer():
    out = _Tty()
    bar = Bar(total=3, stream=out)
    assert bar.enabled
    bar.set_desc("blocks.0.mlp")
    bar.step()
    assert bar.done == 1
    bar.write("a line")
    bar.step()
    bar.close()
    assert bar.done == 0  # closed: the bar is gone


def test_a_piped_quantize_bar_is_off_and_writes_plain_lines():
    out = io.StringIO()
    bar = Bar(total=3, stream=out)
    assert not bar.enabled
    bar.set_desc("blocks.0.mlp")
    bar.step()
    bar.write("a line")
    bar.close()
    assert bar.done == 0
    assert "a line" in out.getvalue()


def test_json_progress_bars_outer_resets_inner_step_without_jump(monkeypatch):
    """Progress percentage must stay monotonically non-decreasing across `end() -> outer() -> next`."""
    import json

    monkeypatch.setenv("DITQUANT_PROGRESS_JSON", "1")
    out = io.StringIO()
    bars = Bars(total=3, steps=3, desc="samples", stream=out)
    for i in range(3):
        bars.reset_inner(3)
        bars.begin()
        for st in range(3):
            bars.callback(st, None, None, 3)
        bars.end()
        bars.outer()
    bars.close()

    events = [
        json.loads(ln[len("PROGRESS "):])
        for ln in out.getvalue().splitlines()
        if ln.startswith("PROGRESS ")
    ]
    assert len(events) >= 4
    fracs = []
    for ev in events:
        if ev["i"] < ev["n"]:
            frac = (ev["i"] + ev["step"] / max(1, ev["steps"])) / ev["n"]
        else:
            frac = 1.0
        fracs.append(frac)
    # Never jumps ahead past the next unit and rewinds!
    for prev, cur in zip(fracs, fracs[1:]):
        assert cur >= prev - 1e-9, f"progress rewound: {prev} -> {cur} in {events}"
    # Outer completion resets step to 0 before the next unit starts
    outer1 = next(ev for ev in events if ev["i"] == 1)
    assert outer1["step"] == 0
