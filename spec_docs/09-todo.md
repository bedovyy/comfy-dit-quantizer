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

## Queued last: compare against other people's int8 checkpoints

`/ai/ditquant/others/` holds three third-party int8 convrot checkpoints. The
requested comparison is bf16 vs theirs vs ours, where ours is int8 rowwise convrot
at `scale: amax` and at `scale: percentile` (`p=0.999995`, the convrot default).

What the headers already say, so the plan does not have to guess:

| file | scale | algorithm | metadata |
|---|---|---|---|
| `anima-base-v1.0_int8_gptq` | **tensorwise** (no `per_row`) | GPTQ, `act_order: true`, `block 128`, `ls_damp 1e-4` | 224/1133 layers quantized, calibration 182 images / 364 samples / 1.49M tokens per linear |
| `anima-aesthetic-v1.1-int8convrot-gptaq` | **rowwise** (`per_row: true`) | GPTAQ, `alpha 1.000` | 280/1245 layers quantized |
| `anima-aesthetic-v1.1-int8convrot-ldlq-all280` | rowwise | LDLQ | still being copied at the time of writing; header read failed mid-copy |

Three things that change the shape of the task:

1. **The two third-party models are not the same format.** Base is tensorwise,
   aesthetic is rowwise. Ours is rowwise, so only the aesthetic one is
   apples-to-apples on scale granularity; the base comparison measures their
   tensorwise choice against our rowwise one, which is still worth knowing but is
   a format difference, not an algorithm difference.
2. **Our comparison harness hardcodes `cfg=1.0` and `euler`** (`ptq/inputs.py`).
   That is right for the turbo model; base 1.0 and aesthetic 1.1 are not turbo
   models and will need a cfg argument before any number means anything. The
   sample spec JSON carries `steps`/`width`/`height`/`seed` but no cfg.
3. **Two bases, two scales = four builds**, not two, if both bases are to be
   compared. Needs confirming before spending the time.

Their calibration is worth noting on its own: 182 images, 364 samples, 1.49M
tokens per linear, sigma schedule of 28 steps. Ours is one prompt per block, 8
sampling steps, ~32k tokens. That is a 45x difference in calibration volume, and
it is the most likely reason their checkpoints differ from ours regardless of
algorithm.

**Generation settings for the two non-turbo bases** (from the model card): 30-50
steps at CFG 4-5, resolutions 512^2 to 1536^2. `euler` is the sampler the card
calls out for the Aesthetic version, `er_sde` is the neutral default, `euler_a`
runs softer and tolerates higher CFG. So the comparison spec is **30 steps, CFG
5.0, euler, 1024x1024** — `prompts/anima-eval16-base.json`, the first 16 prompts
of the turbo set at half the count, because CFG 5 doubles the cost of every step
and 30 steps is nearly 4x the turbo schedule.

`compare_latents.py` used to hardcode `cfg=1.0` and `euler`; both are now spec
fields (`steps`/`cfg`/`sampler`, per sample or per file) with the old values as
defaults, so the turbo runs are unchanged.

## Next

- [ ] **w4a4 with the three algorithms.** Nothing blocks it; the formats matrix
      says it already runs. Build rtn/gptq/ldlq/gptaq, 32 prompts, same protocol
      as w4a8, and store metrics + images under `t2runs/t2-w4a4/`.
- [x] ~~**Automatic quantization-type selection.**~~ Dropped. Both routes were
      measured and both failed: w4a4 is slower than int8 even in pure form
      (`13`), and ranking layers by their own output error scores 3 dB below a
      hand-written list at equal bytes (`14`). Class-level sensitivity would have
      to be re-measured per architecture, which is a preset, not an automation.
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
