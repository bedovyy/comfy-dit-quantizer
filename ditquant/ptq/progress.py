"""Progress lines for calibration sampling and the quantization pass.

ComfyUI's sampler draws a tqdm bar of its own for every call, so a 64-prompt
calibration scrolls 64 bars past the log. `inputs.sample(..., disable_pbar=True)`
turns that bar off; the sampler's step callback drives the inner bar here
instead. One line counts the outer work (prompts, or blocks in sequential
mode), the other the steps of the pass that is running; both are reused, so
the display stays at two lines. The quantization pass gets a line of its own
(`Bar`, one weight at a time) in rtn and global mode; sequential mode quantizes
each block inside its `Bars` loop, so the block line is its progress.
"""
from __future__ import annotations

import json
import os
import sys
import time

try:
    from tqdm import tqdm as _tqdm
except ImportError:  # tqdm ships with ComfyUI; without it the bars are no-ops
    _tqdm = None

_ACTIVE: "Bars | Bar | None" = None


def _want_json_progress() -> bool:
    return os.environ.get("DITQUANT_PROGRESS_JSON") == "1"


def _emit_json_progress(stream, payload: dict) -> None:
    print(f"PROGRESS {json.dumps(payload, separators=(',', ':'))}", file=stream, flush=True)


def write(msg: str) -> None:
    """Print a log line: through the live bars when there are any, so the
    bars are redrawn around it instead of being torn by a bare print."""
    bars = _ACTIVE
    if bars is None:
        print(msg, flush=True)
    else:
        bars.write(msg)


class Bars:
    """Outer bar over `total` units, inner bar over sampler steps.

    `steps` is the length of one sampler run; `inner_total` lets sequential
    mode put several runs in one inner bar (per_block prompts per block).
    """

    def __init__(self, total: int, steps: int, desc: str = "prompts", enabled: bool = True,
                 stream=None):
        bar = _tqdm
        stream = sys.stdout if stream is None else stream
        self._stream = stream
        # Two fixed lines only make sense on a terminal; piped output (the
        # WebUI, a log file) gets the callers' plain per-unit lines instead.
        use = bool(enabled) and bar is not None and stream.isatty()
        self.enabled = use
        self.json_progress = bool(enabled) and not use and _want_json_progress()
        self._phase = desc
        self._label = desc
        self._outer_total = max(0, int(total))
        self._outer_n = 0
        self._steps = max(1, int(steps))
        self._inner_total = self._steps
        self._inner_n = 0
        self._base = 0
        self._t0 = time.monotonic()
        self._last_emit = 0.0
        self._outer = None
        self._inner = None
        if bar is not None and use:
            self._outer = bar(
                total=total, desc=desc, position=0, leave=True, file=stream,
                dynamic_ncols=True,
            )
            self._inner = bar(
                total=self._steps, desc="steps", position=1, leave=False, file=stream,
                dynamic_ncols=True,
            )
            global _ACTIVE
            _ACTIVE = self
        if self.json_progress:
            self._emit(force=True)

    def _emit(self, *, force: bool = False) -> None:
        if not self.json_progress:
            return
        now = time.monotonic()
        if not force and (now - self._last_emit) < 0.25:
            return
        self._last_emit = now
        elapsed = max(0.0, now - self._t0)
        in_frac = min(1.0, self._inner_n / max(1, self._inner_total)) if self._outer_n < self._outer_total else 0.0
        frac = min(1.0, (self._outer_n + in_frac) / max(1, self._outer_total)) if self._outer_total > 0 else 1.0
        eta = round(elapsed * (1.0 - frac) / frac, 1) if 0.005 < frac < 1.0 else (0.0 if frac >= 1.0 else None)
        _emit_json_progress(
            self._stream,
            {
                "phase": self._phase,
                "i": self._outer_n,
                "n": self._outer_total,
                "step": self._inner_n,
                "steps": self._inner_total,
                "label": self._label,
                "elapsed_s": round(elapsed, 1),
                "eta_s": eta,
            },
        )

    @property
    def steps_done(self) -> int:
        inner = self._inner
        return int(inner.n or 0) if inner is not None else 0

    @property
    def units_done(self) -> int:
        outer = self._outer
        return int(outer.n or 0) if outer is not None else 0

    def _target(self, want: int) -> None:
        inner = self._inner
        if inner is not None:
            want = min(want, int(inner.total or 0))
            have = int(inner.n or 0)
            if want > have:
                inner.update(want - have)
            self._inner_n = int(inner.n or 0)
        else:
            want = min(want, self._inner_total)
            if want > self._inner_n:
                self._inner_n = want
                self._emit(force=False)

    def begin(self) -> None:
        """A sampler run starts; the step bar counts on from where it is."""
        inner = self._inner
        self._base = int(inner.n or 0) if inner is not None else self._inner_n

    def callback(self, step, x0, x, total) -> None:
        """The sampler's per-step callback: `step` is 0-based."""
        self._target(self._base + int(step) + 1)

    def end(self) -> None:
        """The sampler run finished; fill its steps even if the last one was skipped."""
        inner = self._inner
        steps = int(inner.total or self._steps) if inner is not None else self._steps
        self._target(self._base + steps)

    def outer(self) -> None:
        """One outer unit finished."""
        self._outer_n += 1
        outer = self._outer
        if outer is not None:
            outer.update(1)
        else:
            # Reset inner step counter before emitting so `(outer_n + inner/total)/N`
            # never momentarily jumps a full unit ahead before `reset_inner()` runs.
            self._inner_n = 0
            self._base = 0
            if self.json_progress:
                self._emit(force=True)

    def set_desc(self, desc: str) -> None:
        """Name what is running now (sequential mode: the block)."""
        self._label = desc
        outer = self._outer
        if outer is not None:
            outer.set_description(desc, refresh=False)

    def reset_inner(self, total: int | None = None) -> None:
        """Start the step bar over (sequential mode: next block)."""
        self._inner_total = max(1, self._steps if total is None else int(total))
        self._inner_n = 0
        self._base = 0
        inner = self._inner
        if inner is not None:
            inner.reset(total=self._inner_total)

    def write(self, msg: str) -> None:
        """A log line that does not break the bars."""
        if self._outer is None or _tqdm is None:
            print(msg, file=self._stream, flush=True)
        else:
            _tqdm.write(msg, file=self._stream)

    def close(self) -> None:
        global _ACTIVE
        if _ACTIVE is self:
            _ACTIVE = None
        if self._inner is not None:
            self._inner.close()
        if self._outer is not None:
            self._outer.close()
        self._inner = self._outer = None


class Bar:
    """One tqdm line for a straight loop: the quantization pass.

    On a terminal the description is the item being worked on (the layer, or
    the block in sequential mode, where `Bars` counts the blocks instead);
    piped output (the WebUI, a log file) gets the caller's plain lines.
    """

    def __init__(self, total: int, desc: str = "quantize", enabled: bool = True,
                 stream=None):
        bar = _tqdm
        stream = sys.stdout if stream is None else stream
        self._stream = stream
        self.enabled = bool(enabled) and bar is not None and stream.isatty()
        self.json_progress = bool(enabled) and not self.enabled and _want_json_progress()
        self._phase = desc
        self._label = desc
        self._total = max(0, int(total))
        self._done = 0
        self._t0 = time.monotonic()
        self._last_emit = 0.0
        self._bar = None
        if self.enabled and bar is not None:
            self._bar = bar(total=total, desc=desc, position=0, leave=True, file=stream,
                            dynamic_ncols=True)
            global _ACTIVE
            _ACTIVE = self
        if self.json_progress:
            self._emit(force=True)

    def _emit(self, *, force: bool = False) -> None:
        if not self.json_progress:
            return
        now = time.monotonic()
        if not force and (now - self._last_emit) < 0.20:
            return
        self._last_emit = now
        elapsed = max(0.0, now - self._t0)
        frac = min(1.0, self._done / max(1, self._total)) if self._total > 0 else 1.0
        eta = round(elapsed * (1.0 - frac) / frac, 1) if 0.005 < frac < 1.0 else (0.0 if frac >= 1.0 else None)
        _emit_json_progress(
            self._stream,
            {
                "phase": self._phase,
                "i": self._done,
                "n": self._total,
                "label": self._label,
                "elapsed_s": round(elapsed, 1),
                "eta_s": eta,
            },
        )

    def set_desc(self, desc: str) -> None:
        """Name what is running now (the layer being quantized)."""
        self._label = desc
        if self._bar is not None:
            self._bar.set_description(desc, refresh=False)

    @property
    def done(self) -> int:
        return int(self._bar.n or 0) if self._bar is not None else 0

    def step(self) -> None:
        """One unit done."""
        self._done += 1
        if self._bar is not None:
            self._bar.update(1)
        elif self.json_progress:
            self._emit(force=(self._done >= self._total))

    def write(self, msg: str) -> None:
        """A log line that does not break the bar."""
        if self._bar is None or _tqdm is None:
            print(msg, file=self._stream, flush=True)
        else:
            _tqdm.write(msg, file=self._stream)

    def close(self) -> None:
        global _ACTIVE
        if _ACTIVE is self:
            _ACTIVE = None
        if self._bar is not None:
            self._bar.close()
        self._bar = None
