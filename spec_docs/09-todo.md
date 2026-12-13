# TODO

Architecture review follow-ups and the open questions behind them. Lives here
rather than at the repo root so the decisions and the work left are read together.

## Done

- [x] Algorithm axis split from the format axis (`rtn` / `gptq` / `ldlq` / `gptaq`)
- [x] LDLQ, verified against `quip-sharp` (16.57 dB on int8, best of the four)
- [x] GPTAQ with the staged calibration, the square-root `L`, a trust region and
      an accept-if-better gate
- [x] Every format on the algorithm axis except w5a8/w6a8 (see
      `spec_docs/08-format-algorithm-matrix.md`)
- [x] w4a8 group-crossing fix: GPTQ 7.18 → 7.66 dB, level with RTN
- [x] Profiling (`tools/profile_quantize.py`) and golden fixtures
      (`tools/quant_fixtures.py`)
- [x] Paper-vs-implementation audit (`spec_docs/05-paper-deltas.md`)

## Next

- [ ] **w4a4 with the three algorithms.** Nothing blocks it; the formats matrix
      says it already runs. Build rtn/gptq/ldlq/gptaq, 32 prompts, same protocol
      as w4a8, and store metrics + images under `t2runs/t2-w4a4/`.
- [ ] **Automatic quantization-type selection** (`spec_docs/06-mixed-plan.md`).
      Per-block sensitivity first (26 blocks × 8 prompts), then 3-4 candidate
      allocations on 32 prompts. Do not ship an allocation that only the layer
      proxy likes.
- [ ] **Measure the speed claim.** 4-bit activations only pay off if the runtime
      dispatches to a 4-bit kernel. Same prompt, timed, int8 vs w4a4 vs nvfp4.
      Byte counts are not a speed argument.

## Open questions

- [ ] w5a8/w6a8: needs the kernel's scale convention for uniform storage before
      a grid can be frozen. Do not guess.
- [ ] Is the `refit_channel` gain worth keeping? Its multipliers land within a
      couple of percent, so it may be inert. Compare with it off on 32 prompts.
- [ ] GPTAQ's `alpha`: 0.25 is the reference default and 1.0 won the synthetic
      sweep. With the accept-if-better gate the risk is bounded, but the value
      is untuned on real layers.
- [ ] int8_convrot is rowwise (per-channel). If a tensorwise comparison is
      wanted, that is `int8_tensorwise`, not a change to convrot.
- [ ] `tools/quant_fixtures.py` covers int8-gptq only; ldlq and gptaq have no
      golden set, so a regression in those paths is not caught by `--check`.

## Method notes

- Rank algorithms on the full prompt set. On the four lowest-SNR prompts the
  ordering inverted (rtn 4.89 > gptaq 4.33 > gptq 3.89 > ldlq 3.29) while the
  32-prompt result was the opposite; at 3-6 dB the sampler diverges chaotically
  and the metric measures which trajectory it fell into. RTN's output is
  bit-identical across runs, so that is divergence, not measurement noise.
- Keep `rtn` in every comparison. It is the only model whose weights are
  untouched by the flags under test, so it doubles as the harness control.
