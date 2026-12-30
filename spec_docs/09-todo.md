# TODO

Architecture review follow-ups and the open questions behind them. Lives here
rather than at the repo root so the decisions and the work left are read together.

## Done

- [x] Algorithm axis split from the format axis (`rtn` / `gptq` / `ldlq` / `gptaq`)
- [x] LDLQ, verified against `quip-sharp` (16.57 dB on int8, best of the four)
- [x] GPTAQ with the staged calibration, the square-root `L`, a trust region and
      an accept-if-better gate
- [x] Every format on the algorithm axis (see
      `spec_docs/08-format-algorithm-matrix.md`)
- [x] w5a8_int8/w6a8_int8 on the algorithm axis: comfy_kitchen's eager decoder
      (`backends/eager/w4a8_int8.py`) defines the uniform levels (`q -
      2^(bits-1)` on -L..L); `freeze` builds that table, the stored code is the
      level index + 1 and no `weight_codebook` is written. Rounding on the
      frozen grid reproduces the kernel's own quantizer (GPU-verified).
- [x] asym_w4a8_int8 group-crossing fix: GPTQ 7.18 → 7.66 dB, level with RTN
- [x] Policy names equal the `comfy_quant` format strings: one `int8_tensorwise`
      policy (rowwise scale + 256-wide ConvRot by default) instead of
      `int8_rowwise`/`int8_convrot`/`int8_tensorwise`, and the w4a8 family as
      `w3a8_int8` / `asym_w4a8_int8` / `w5a8_int8` / `w6a8_int8`. The old sizes
      are experimental rule options: `per_channel`, `convrot`,
      `convrot_groupsize` (int8, w4a8, convrot_w4a4) and `group_size` (w4a8) —
      defaults are the measured configuration, see `08-format-algorithm-matrix.md`
- [x] Review fixes: LDLQ `actorder` direction (ascending; the loop walks
      last-to-first), NVFP4 frozen block scales (`freeze` → `quantize_block` →
      `quantize(prepared=True)`), block cap only for block-local (`carry: false`)
      runs, GPTAQ single factorization, CLI overrides merged into the config
      (validate-only/dump/provenance see them), `rules[].options` key/type
      validation, `clip`/`vae`/`folders` validation, cross-platform host RAM
      probe, `NativeCapture` RAM cap, sequential single-source guard
- [x] Cheap-calibration sweep (`benchmarks.md`): global at steps 4 with
      cumulative 8/16/32 prompts beats RTN at every count (+1.0–1.2 dB at 8p,
      +1.7 dB at 32p); LDLQ `actorder` re-measured end to end — no gain, stays
      off; nvfp4 LDLQ +1.4 dB over RTN; sequential `per_block: 1` at steps 4
      (15.81/15.93) sits below global 16p/32p; `hessian.pack/unpack` switched
      to int64 `tril_indices` (a torch 2.15 bool-mask IndexError on 8192²)
- [x] Test tooling: `check_matrix` moved to `tools/` and runs the pipeline
      defaults (`--no-carry`, `--actorder`, `--refit-channel`, `--alpha` for
      variants), H-rel in the original basis; merged metrics and
      compare_latents tests, conftest fixtures, `gpu` marker, pytest-style
      tests throughout, integration tests for checkpoint/source and `run()`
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
- [x] Real-model A/B validation, `malloc_graph`/DynamicVRAM multi-pass fixes, and evaluation metrics
      upgrade (`hooks.py`, `calibration.py`, `tools/compare_latents.py`, `ditquant/metrics.py`,
      `spec_docs/benchmarks.md`):
      wrapped `HessianCollector` and `NativeCapture` hooks in `comfy.model_prefetch.pause_malloc_graph()`
      so `malloc_graph_scope` architectures (Krea2, Flux3, Qwen-Image-2.1, etc.) run cleanly under
      `cudaMallocAsync`; counted evictable `comfy-aimdo` VBAR pages (`vbars_analyze()`) and reusable
      PyTorch cache in `hooks._free_vram()` so multi-pass DynamicVRAM calibration keeps passes 2..N on
      GPU; upgraded `compare_latents.py` with tail stability (`snr_p10`, `snr_min`, `var_ratio`,
      `px_lpips_max`, `px_dists_max`, `px_ms_ssim_min`) and paired head-to-head prompt win-rates
      (`compute_pairwise`), plus `mean_w_err`/`max_w_err` in `ditquant/metrics.py` summary.
- [x] Streaming I/O, cold page eviction, and sequential-mode memory optimizations (`40eef68`)
      (`streaming.py`, `checkpoint.py`, `source.py`, `hessian.py`, `hooks.py`, `sequential.py`, `comfy_env.py`, `pipeline.py`):
      `StreamingSafetensorsWriter` (pre-reserved padded header, bounded background writer thread,
      atomic rename, overflow rewrite fallback) eliminates output-checkpoint RAM buffering;
      `ColdSafetensorsReader` replaces `mmap` in `Source` and `Bundle` with offset reads +
      `POSIX_FADV_DONTNEED`, pass-through streaming SHA-256 (`provenance.py`), and direct
      Disk->GPU streaming (`comfy_aimdo.host_buffer.read_file_to_device` with `mark_cold=True`
      and automatic fallback to a single reusable pinned staging buffer);
      header-only gating avoids a full redundant source read in sequential mode;
      `NativeCapture` keeps native dtypes and weakref-deduplicates shared inputs (~70% less RAM,
      bit-exact `dXXT`); sequential mode extracted to `sequential.py`, uses `finish_packed("fp32")`
      + GPU unpack, and enables DynamicVRAM safely via `comfy_env.install_quantized_weight`
      (with automatic capability fallback and `DITQUANT_DISABLE_DYNAMIC_VRAM=1` escape hatch).
- [x] Triton packed SYRK, shared-input dedup, & fused PTQ block kernels (`c2942f2`, `kernels/`, `dedup.py`):
      packed lower-triangle SYRK (`~2×K²` VRAM, zero BF16->FP32 activation cast,
      IEEE FP32 preserved for FP32 layers under `compute_dtype=auto/fp32`);
      Copy-on-Divergence shared-input Hessian deduplication (Q/K/V, gate/up);
      GPU-side `finish_packed()` and 1-D packed `_sum_bundles`/`cumulative.merge`
      + `Bundle.get_on_device()` GPU triangle unpack (eliminating dense `K×K`
      host RAM spikes and CPU int64 `_lower_index` cache on GPU); fused Triton
      block kernels for GPTQ, LDLQ, and GPTAQ across all built-in formats
      (including `actorder`) with automatic PyTorch fallback.
- [x] Speed/memory optimization pass (`499d7fd`, targeting ≥16 GB VRAM / 32 GB RAM):
      pre-torch `backend:cudaMallocAsync` (`ditquant/gpu_env.py`), full
      ComfyUI/aimdo cleanup in `ComfyEnv.unload()`/`__exit__()` and
      `torch.inference_mode()`; `compare_latents` GPU pixel metrics fix,
      single-decode reference framing, tiled-VAE OOM latch, single-load
      perceptual metrics, and CLIP prompt deduplication; flip-Cholesky +
      in-place `solve_triangular` (FP32-first with FP64 fallback; FP64
      preserved for FP32 layers via `calibration.compute_dtype`); block-diagonal
      ConvRot (`O(K² g)` with 256 KB cached block, single weight rotation);
      blocked LDLQ (`addmm_`) and host index lists; branchless bit-exact GPU
      E2M1 for NVFP4, cached scales/levels for MXFP8/W4A8; single `hess.get()`
      per layer in `pipeline.py`, batched `metrics.compare`/`weighted` syncs,
      and stat-cached `file_sha16`.
- [x] Attention backend recorded in provenance. Measured on Anima: `sage` is
      1.12x and `ck_int8` 1.11x on an 8-step sample, `flash` is 1.01x (SDPA
      already dispatches a flash-class kernel). Calibration gains nothing —
      it was the PCIe copy, not the kernel. Both quantized backends move the
      Hessians by ~4e-3 and the final latent by 3e-2, so the backend has to be
      pinned and recorded, not chosen per run

## Dropped

- [x] ~~**Automatic quantization-type selection (layer-local `auto:` key).**~~ Layer-local error ranking alone failed (`14`). Reopened and solved via standalone `main.py plan` (`tools/plan_mixed.py`, decision 52): 1-Backward Fisher gradient saliency + real target-GPU latency microbenchmarks emitting explicit YAML configs (`--profile quality|speed|both`).
- [x] ~~**w4a4 with the three algorithms.**~~ Superseded by the speed gate: the
      format is slower than int8, so there is nothing to tune it for.
- [x] ~~**Mixed precision w4a4 + int8.**~~ Same reason. The two formats coexist
      correctly (dispatch verified), but coexistence is not speed.

## Open

- [ ] **Is the `refit_channel` gain worth keeping?** Its multipliers land within a
      couple of percent, so it may be inert. Compare with it off on 32 prompts.
- [x] **GPTAQ's `alpha`.** Default changed from `1.0` to `0.25` (matching
      reference GPTAQ `fasterquant(..., alpha=0.25)` and `GPTQModel`
      `GPTAQConfig.alpha = 0.25`) after auto-chained dual-stream `FP+Q`
      benchmarks on Anima Turbo 1.2B and Flux 2 Klein 4B confirmed `1.0`
      over-corrects while `0.25`–`0.5` is robust.
- [ ] **Fixtures for gptaq.** `tools/quant_fixtures.py` pins gptq and ldlq (the
      format and the knobs come from a config, per layer), but gptaq needs a
      delta cross-product that a fixture of (w, H) cannot carry; both tools
      refuse it rather than measure a stand-in. A fixture could carry `dXXT`
      alongside `H` -- it is one more k x k matrix -- if gptaq regressions start
      mattering enough to pay for it.
- [ ] **Base (non-turbo) keep-list.** The `adaln_modulation`-only preset
      (`configs/anima-int8.yaml`) was measured on Turbo only; whether base
      (non-turbo) Anima needs additional kept layers remains unmeasured.

## Settled

- **Cumulative bundle with subset reuse.** H is a sum over prompts, so a
  calibration for prompts `old + new` only has to measure the new ones. A run
  with a `hessian_dir` keeps one cumulative bundle per settings
  (`<model>-<settings_key>[-x<extras>]-cum.safetensors`, the key without the
  prompts) whose manifest records `prompt_hashes` (per-prompt 16-hex hashes;
  `prompts` then hashes that list). Lookup: prompt-keyed bundle first
  (unchanged), then the cumulative one when its hashes are a multiset subset of
  the run's — sample only the missing prompts and rewrite the same file
  (every prompt uses `calibration.seed`, default 39, so for a single resolution
  its H does not depend on its position in the list; when multi-bucket
  `resolution` / `aspect_ratios` are active, `prompt_hashes` bind
  `"{w}x{h}\n{prompt}"` via `prompt_hashes_for_buckets` so prefix extensions
  still hit while reordering/inserting prompts cannot reuse wrong-bucket H); otherwise sum the existing same-settings bundles
  whose `prompt_hashes` cover disjoint parts of the run's prompts (greedy,
  largest first; a legacy prompt-keyed bundle counts only as a prefix found by
  the old key formula), sample what is still missing, and write the cumulative
  path — two bundles that cover the list measure nothing. A cumulative bundle
  covering prompts the run does not ask for is
  left alone (nothing can be subtracted back out of a sum) and the run writes
  the sum of exact bundles to a prompt-keyed bundle; prompt-keyed bundles are
  never rewritten.
  Keep the cumulative master in fp32 (`hessian_dtype: fp32`, twice the disk): an
  fp16 master re-rounded on every add compounds its error (sqrt of the number of
  adds, ~1.7e-4 one-shot to ~8.7e-4 after 64 adds in a synthetic check); the
  extension logs a note when it re-saves an fp16 master. TF32 error per
  measurement does not compound in the sum. Measured on Anima base (1 step,
  384 px, fp32): extending a 1-prompt legacy seed with one more prompt is
  bit-identical to a full 2-prompt measurement (280/280 layers). Merges now
  read and sum 1-D packed lower triangles directly (`~2×ΣK²` bytes instead of
  `4×ΣK²` dense), halving host RAM and avoiding CPU `unpack`/`pack` overhead.

- `awq_w4a16`, `svdquant_w4a4`, `mxfp4` stay unproducible. comfy_kitchen has the
  kernels for the first two (`TensorCoreAWQW4A16Layout`, `TensorCoreSVDQuantW4A4Layout`,
  both with `dequantize`), so the ComfyUI side is one `QUANT_ALGOS` entry plus a
  loader branch away — but the tensors they need are AWQ's per-group zero points
  and SVDQuant's low-rank branch, which are calibration features this tool does
  not have. `mxfp4` has no kernel on either side. The names are registered so a
  config that asks for one fails with the reason.

- `int8_tensorwise` is rowwise (per-channel) + 256-wide ConvRot by default; the
  tensorwise comparison is the `per_channel: false` option on the same policy.
- `int8_tensorwise` in a checkpoint is ComfyUI's legacy name for the int8 layout
  family, not a statement about granularity; the scale tensor's shape is what
  decides (`history/12-third-party-comparison.md`).

## Method notes

- Rank algorithms on the full prompt set. On the four lowest-SNR prompts the
  ordering inverted (rtn 4.89 > gptaq 4.33 > gptq 3.89 > ldlq 3.29) while the
  32-prompt result was the opposite; at 3-6 dB the sampler diverges chaotically
  and the metric measures which trajectory it fell into. RTN's output is
  bit-identical across runs, so that is divergence, not measurement noise.
- Keep `rtn` in every comparison. It is the only model whose weights are
  untouched by the flags under test, so it doubles as the harness control.
