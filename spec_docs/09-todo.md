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
- [x] Three third-party int8 checkpoints compared against ours (`12`)
- [x] Speed gate for 4-bit activations: w4a4 is slower than int8 even in pure
      form, and mixed precision inherits that (`13`)
- [x] Keep-list automation: ranking layers by their own output error loses 3 dB
      to a hand-written list at equal bytes; keeping `adaln_modulation` alone
      beats it by 0.88 dB (`14`)
- [x] Hessian accumulators stay on the GPU when they fit: 24.4s → 1.2s per
      calibration forward on Anima (254 layers), same arithmetic, fp32 rounding
- [x] Selection needs no architecture table: a layer counts as a block member
      when an integer segment has structure after it, and the denylist covers
      rope, embedders, gate/router logits, timestep MLPs, output heads,
      `adaln`/`modulation` and norms. ComfyOrg's `quant_int8_convrot.py` landed
      on the same two rules. `_ROOT_ALIASES` is gone -- names resolve by suffix
      plus weight shape against the loaded model, which is what Anima's
      `llm_adapter.blocks.N` twin names needed
- [x] Attention backend recorded in provenance. Measured on Anima: `sage` is
      1.12x and `ck_int8` 1.11x on an 8-step sample, `flash` is 1.01x (SDPA
      already dispatches a flash-class kernel). Calibration gains nothing —
      it was the PCIe copy, not the kernel. Both quantized backends move the
      Hessians by ~4e-3 and the final latent by 3e-2, so the backend has to be
      pinned and recorded, not chosen per run

## Dropped

- [x] ~~**Automatic quantization-type selection.**~~ Both routes were measured
      and both failed: w4a4 is slower than int8 (`13`), and the per-layer error
      ranking loses to a preset (`14`). Class-level sensitivity has to be
      re-measured per architecture, which is a preset, not an automation.
- [x] ~~**w4a4 with the three algorithms.**~~ Superseded by the speed gate: the
      format is slower than int8, so there is nothing to tune it for.
- [x] ~~**Mixed precision w4a4 + int8.**~~ Same reason. The two formats coexist
      correctly (dispatch verified), but coexistence is not speed.

## Open

- [ ] **w5a8/w6a8 on the algorithm axis.** Blocked on information, not effort: the
      GPTQ loop needs the exact levels the kernel decodes each code to, and
      comfy_kitchen's codebook only exists for 3/4 bits (8 and 16 levels). The
      5/6-bit decode is uniform and lives in the kernel. The code would be about
      fifteen lines; a wrong guess would produce a silently corrupt checkpoint,
      so they declare `rtn` only. Do not guess.
- [ ] **Is the `refit_channel` gain worth keeping?** Its multipliers land within a
      couple of percent, so it may be inert. Compare with it off on 32 prompts.
- [ ] **GPTAQ's `alpha`.** 0.25 is the reference default and 1.0 won the synthetic
      sweep. With the accept-if-better gate the risk is bounded, but the value is
      untuned on real layers.
- [ ] **Fixtures for gptaq.** `tools/quant_fixtures.py` pins gptq and ldlq (the
      format and the knobs come from a config, per layer), but gptaq needs a
      delta cross-product that a fixture of (w, H) cannot carry; both tools
      refuse it rather than measure a stand-in. A fixture could carry `dXXT`
      alongside `H` -- it is one more k x k matrix -- if gptaq regressions start
      mattering enough to pay for it.
- [ ] **Base (non-turbo) keep-list.** `configs/anima-base.yaml` still carries the
      older hand-written list. The adaln-only preset was measured on Turbo only;
      applying it to base without measuring would be a guess.
- [ ] **Cumulative bundle with subset reuse.** H is a sum over samples, so a
      calibration for prompts `old + new` only has to measure the new ones:
      record the prompt hashes in the manifest, look for a bundle whose
      settings match and whose prompt set is a subset of this run's, load its
      H as the starting point and add the missing prompts. Per-prompt files are
      not the way — one prompt's fp16 triangle is `ΣK²` bytes (2.6 GiB on Anima,
      14 GiB on krea2), so 64 prompts is hundreds of GiB; merging per-prompt
      fp16 is as accurate as the single fp16 bundle (4e-5 vs 2e-4 relative),
      but one cumulative bundle keeps the disk cost at one file. Keep the
      cumulative master in fp32 (`hessian_dtype: fp32`, twice the disk): an
      fp16 master that is re-saved on every incremental add compounds its
      rounding error, growing as the square root of the number of updates
      (~1.7e-4 one-shot to ~8.7e-4 after 64 adds in a synthetic check). The
      TF32 error of each measurement does not compound that way — it stays at
      its one-shot level in the sum. Does not reduce VRAM — peak is the k×k
      accumulators whatever the prompt count.

## Settled

- `awq_w4a16`, `svdquant_w4a4`, `mxfp4` stay unproducible. comfy_kitchen has the
  kernels for the first two (`TensorCoreAWQW4A16Layout`, `TensorCoreSVDQuantW4A4Layout`,
  both with `dequantize`), so the ComfyUI side is one `QUANT_ALGOS` entry plus a
  loader branch away — but the tensors they need are AWQ's per-group zero points
  and SVDQuant's low-rank branch, which are calibration features this tool does
  not have. `mxfp4` has no kernel on either side. The names are registered so a
  config that asks for one fails with the reason.

- `int8_convrot` is rowwise (per-channel). A tensorwise comparison is
  `int8_tensorwise`, not a change to convrot.
- `int8_tensorwise` in a checkpoint is ComfyUI's legacy name for the int8 layout
  family, not a statement about granularity; the scale tensor's shape is what
  decides (`12-third-party-comparison.md`).

## Method notes

- Rank algorithms on the full prompt set. On the four lowest-SNR prompts the
  ordering inverted (rtn 4.89 > gptaq 4.33 > gptq 3.89 > ldlq 3.29) while the
  32-prompt result was the opposite; at 3-6 dB the sampler diverges chaotically
  and the metric measures which trajectory it fell into. RTN's output is
  bit-identical across runs, so that is divergence, not measurement noise.
- Keep `rtn` in every comparison. It is the only model whose weights are
  untouched by the flags under test, so it doubles as the harness control.
