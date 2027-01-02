# 04 — PTQ (Hessian calibration + GPTQ)

## Flow

```
Phase 0  calibrate()
  gpu_env: set PYTORCH_CUDA_ALLOC_CONF=backend:cudaMallocAsync before torch import (NVIDIA CUDA)
  ComfyEnv: sys.path insertion, comfy.options.args_parsing=False, aimdo DynamicVRAM init
  load_diffusion_model(src, dtype=compute_dtype)  # auto: fp32 ckpt -> fp32, bf16/quant -> bf16
  load_clip(path, CLIPType.<type>)
  encode unique negative and prompts, then unload_clip()  # its VRAM is free for sampling
  HessianCollector.attach(model)          # forward_pre_hook (pause_malloc_graph): packed lower-triangle SYRK + shared-input dedup
  for prompt in prompts:
      latent = empty_latent(model, resolution)
      sample(model, positive, negative, latent, steps, seed,   # comfy.sample.sample (inference_mode)
             cfg, sampler, scheduler)
  H = collector.finish_packed(dtype)      # GPU tiles -> 1-D packed lower triangle on CPU (no dense K x K)
  del model; env.unload()                 # aimdo prefetch/cast/VBAR cleanup + unload_all_models + soft_empty_cache

Phase 1  quantize()
  H is transferred as a compact 1-D triangle and unpacked on GPU once per layer (reused for metrics)
```

The accumulator **lives on the GPU when it fits `hooks.gpu_budget`**, otherwise it
stays on the host as before (`hooks._fits_vram`). On CUDA with Triton, `HessianCollector`
stores only the lower-triangular `128×128` tiles (`~2 × K²` bytes instead of `4 × K²` dense)
and runs a fused Triton SYRK (`kernels.syrk.syrk_packed_tiles`) that reads BF16/FP16
activations directly without allocating an FP32 copy (for FP32 activations under
`compute_dtype: auto`/`fp32`, it preserves full IEEE FP32 precision). Layers sharing an
identical input tensor in a block (Q/K/V, gate/up) share a single accumulator via
Copy-on-Divergence deduplication, cutting both accumulator VRAM and SYRK compute by
~30–40%. `finish_packed()` converts each layer directly on GPU to a 1-D packed lower
triangle (`~1 × K²` bytes fp16 / `~2 × K²` fp32) without materializing dense `K×K` host
buffers or the CPU int64 `_lower_index` cache. `max_ram_gb` applies only when accumulators stay on the host.

`gpu_budget` is half the free VRAM, or free VRAM minus a 2 GiB reserve when ComfyUI's
DynamicVRAM (comfy-aimdo) is on: `ComfyEnv` initializes it the way ComfyUI's `main.py` does
(`aimdo.init`, `init_devices`, `CoreModelPatcher = ModelPatcherDynamic`, `aimdo_enabled`), so
the weights are evictable VBAR pages and the accumulators can take their VRAM. `hooks._free_vram()`
adds PyTorch's cached-but-inactive blocks and evictable VBAR pages (`comfy_aimdo.model_vbar.vbars_analyze()`)
so passes 2..N of multi-pass calibration stay on the GPU instead of falling back to CPU once pass 1
has faulted VBAR pages into VRAM. Both `HessianCollector` and `NativeCapture` forward pre-hooks wrap
their body in `comfy.model_prefetch.pause_malloc_graph()` so architectures using `malloc_graph_scope()`
(e.g. Krea2, Flux3, Qwen-Image-2.1) do not route persistent hook allocations into graph-scoped VBAR
addresses under `cudaMallocAsync`. Sequential mode
enables DynamicVRAM (`dynamic=True`) for standard (BF16/FP16/FP32) checkpoints as well:
`comfy_env.install_quantized_weight` replaces `module.weight` with a new writable `nn.Parameter`,
refreshes any host-pinned copy (`_pins`), updates force-loaded backups, and clears `_v_signature`
(and any `_combined_linear` peer signatures) instead of mutating read-only safetensors mmaps in
place (`ComfyEnv(..., require_weight_update=True)` automatically falls back to `dynamic=False` if
a future ComfyUI build removes/renames its internal pin-gathering helper, and
`DITQUANT_DISABLE_DYNAMIC_VRAM=1` forces `dynamic=False` at any time). Already-quantized `--requantize` sequential runs keep `dynamic=False` so dequantized
weights cannot overflow compact `QuantizedTensor` VBAR slots. Non-delta sequential blocks also
collect `finish_packed("fp32")` triangles and unpack each layer directly on GPU. In GPTAQ mode,
`NativeCapture` stores activations in their native dtype (BF16/FP16 stays 2 B/elem, FP32 stays
4 B/elem) and deduplicates shared live inputs (Q/K/V, gate/up) via weakrefs; `HessianCollector`
casts to FP32 on the GPU when forming `dXXT`, remaining bit-exact with eager FP32 capture. The
fallback CPU/delta matmul is
`H.addmm_(part.T, part)` over fp32 chunks of `chunk_bytes` rows (the product is k×k whatever
the chunking), and on the GPU it runs in TF32 (`hooks._tf32`), whose 10-bit mantissa stays
below the fp16 the bundle stores. The negative is encoded even at `cfg: 1.0`: the sampler
never evaluates it there, but ComfyUI's guider walks both conds when the patcher is dynamic
(`cond_has_hooks`), and None is not iterable.

One exit hazard comes with aimdo: its CUDA allocator logs through a ctypes callback into Python.
At interpreter exit the cuBLAS/cuSOLVER static destructors free their workspaces through that
allocator, the log reaches a finalising interpreter and segfaults — after the output is written and
the metrics printed, so the run looks like it failed for no reason (exit code 139). `ComfyEnv`
registers an `atexit` handler that calls `aimdo.set_log_none()`, so the callback is never entered
during exit; a process that initialised aimdo but never quantized in the same process did not hit
it because cuSOLVER's handle pool was never created.

ComfyUI code is not modified. The sampler runs with the config's `calibration.cfg`,
`sampler` and `scheduler` (`5.0`, `euler`, `simple` by default) and its
`calibration.negative` as the unconditional prompt. At `cfg: 1.0`
`comfy.sample.sample(...)` runs in a single pass, calling `apply_model`, and its
input is captured by the hook; above 1 the unconditional pass runs as well, so
each step costs two evaluations.

## Bundles

```
<hessian_dir>/<model sha16>-<key12>.safetensors            base set
<hessian_dir>/<model sha16>-<key12>-x<extras16>.safetensors  overlay: base-set misses the config names
    __metadata__["ditquant"]   source (name, bytes, sha16), arch, layers, clip (name, bytes, sha16, type), steps, resolution, cfg, sampler, scheduler, negative, prompts hash, layout, dtype; nonlinear when the model runs a base layer as something other than a linear; overlays add base_key, extras
    "<layer>.H"                lower triangle (K(K+1)/2), fp16 + "<layer>.H_scale"
```

The file name is the cache key: the model half is the checkpoint's first 16 sha256 hex digits for human eyes, and the second half is 12 hex digits of a hash over the checkpoint's bytes, the base set (`arch`: layer names and shapes, plus `BASE_RULES_VERSION` from calibration.py), the text encoder (file and `type`), the prompts and the sampling settings (`steps`, `resolution`, `cfg`, `seed`, `sampler`, `scheduler` and the `negative` prompt) — everything that changes the matrices. `damp`, `max_ram_gb` and `groups` are not in it: they change how the numbers are used, not the numbers. The config's rules, policy and algorithm are not in it either: the base bundle holds every layer a config can ask for without naming a denylisted one (`selection.rejected`: 2-D, inside a block, N >= 8, not denylisted — 280 on Anima). `arch` in the key also means a code change to those default rules — or to `hooks.linear_like`, via the rules version — lands on a new file rather than failing verification against the old one. Layers a config names past the base set — a denylisted one (e.g. `adaln_modulation`) or a named 2-D layer outside an indexed block — go in an overlay file whose name adds a hash of that extra layer set; the overlay must record `extras` and the base key (`base_key`) it was measured for. Only what the config needs is measured: a config whose calibrated rules all resolve to `rtn`/`keep` calibrates nothing, and an extras-only config never touches the base bundle. A base layer the loaded model runs as a non-linear (`hooks.linear_like` false: an embedding or a table) is recorded in `nonlinear`, stays at plain precision and is skipped by the collector; a bundle whose every target is non-linear holds no Hessians, only that record. The filter needs the loaded model, so it covers the calibrated path only: a plain `rtn` run loads no model and reads no bundle.

With a `hessian_dir` the run also keeps a **cumulative** bundle `<model>-<settings_key>[-x<extras>]-cum.safetensors` (the key without the prompts) whose manifest records `prompt_hashes`, the 16-hex hash of every prompt the H sums over (`prompts` then hashes that list, not the texts): a run whose prompts are a multiset superset of the bundle's samples only the missing prompts and rewrites the same file; a run whose prompts are all covered reuses it without measuring. Otherwise the run sums the existing same-settings bundles whose `prompt_hashes` cover disjoint parts of its prompt list (greedy, largest first; a legacy prompt-keyed bundle counts only when its prompt list is a prefix of the run's — the old key formula finds it), samples what is still missing, and writes the cumulative path; two bundles that together cover the list mean no sampling at all, just the sum. Every prompt uses the configured `calibration.seed` (default 39), so for a single resolution its H does not depend on its place in the list: a subset measured alone, appended or summed gives the same H one run over the combined list would give. When multi-bucket `resolution` / `aspect_ratios` (`len(buckets) > 1`) are active, `prompt_hashes` bind each prompt's assigned `"{w}x{h}\n{prompt}"` (`prompt_hashes_for_buckets`) so prefix extensions still hit while inserting/reordering prompts cannot silently reuse Hessians from another size bucket. A cumulative bundle that covers prompts the run does not ask for is left alone (nothing can be subtracted back out of a sum) and the run sums exact bundles into a prompt-keyed file as before; prompt-keyed bundles are never rewritten. Keep a cumulative master in fp32 — an fp16 one is re-rounded on every add and the error grows with the square root of the number of extensions (the extension logs a note when it re-saves one). Merges (`_sum_bundles` / `cumulative.merge`) read and sum 1-D packed lower triangles directly (`~2 × ΣK²` bytes instead of `4 × ΣK²` dense), halving host RAM and avoiding dense `K × K` unpacking on the host.

- H is symmetric, so only the lower triangle is stored. The file becomes exactly half, and is mirrored on load.
- The BLAS covariance is asymmetric by as much as floating-point noise, so the upper triangle is made by copying the lower
  triangle. Measured: quantizing from the full bundle (13.17GB) and the lower-triangle bundle (6.66GB) gives results
  **identical bit for bit** (int8 code diff 0, float diff 0.0). Peak RSS 20.3GB → 14.0GB.
- The default storage dtype is fp32 (switch to half-size storage with `--hessian-dtype fp16` when disk or host RAM is tight). In `fp16` mode, per-layer scales are stored along with it,
  normalizing so that the maximum element is 1.0.

| bundle | size | NMSE mean | NMSE max | int8 code diff |
|---|---|---|---|---|
| **fp32 lower-triangular (default)** | **6.66GB** | 2.618e-05 | 1.220e-04 | — |
| fp16 lower-triangular | 3.33GB | 2.622e-05 | 1.151e-04 | 1.27% |
| bf16 lower-triangular | 3.33GB | 2.723e-05 | 5.598e-04 | 2.63% |

On Anima, single-shot fp16 is effectively on par with fp32 (mean +0.15%). However, on high-dynamic-range DiTs (e.g. Moss with `max(diag)/mean(diag)` up to 775×) single-scalar fp16 quantization introduces negative eigenvalues that force FP64 Cholesky fallback and 10×–100× damping escalation on 18–20 layers (vs 0 in fp32), and extending fp16 cumulative bundles compounds rounding error. Therefore fp32 is the default (2026-12-29).
bf16 is not used: its 8-bit mantissa makes it 2.2x worse on K=4096 layers.

Older bundles without a `layout` key are read as full-matrix fp32.

### Group splitting

On CUDA with Triton, GPU accumulators store packed lower-triangular `128×128` tiles (`~2 × K²` bytes via `packed_tile_bytes`, falling back to `4 × K²` dense without Triton), and `finish_packed()` streams each layer directly to a 1-D packed triangle on the host.
At calibration start the pass count is the larger of what the GPU budget (`hooks.gpu_budget`, including evictable VBAR pages under DynamicVRAM)
needs for the accumulators (`_estimate_gpu_bytes`) and what `MemAvailable − model size − 2GiB`
needs for the bundle (`2 × ΣK²` for fp32 default, `ΣK²` for fp16); groups are split evenly by
K². The console prints the pass count and the rationale.

The results are **bit-for-bit identical** even when split. Measured (blocks.0-1, 32 layers): `-g 1` 22.6s,
`-g 2` 21.2s, `h.safetensors` sha256 identical. Each pass only runs the sampling once more; only the hook set differs.

- The default is automatic. You can set it directly with `-g N` (when you want to leave headroom).
- Measured auto decisions (anima, 2.97GiB needed): 64GiB→1 pass, 8GiB→2 passes, 5GiB→6 passes.

### Cholesky damping (important)

H's condition number is enormous (max element 3.5e7), so **even fp16/bf16 rounding alone makes a damped matrix
lose positive definiteness.** The old code fell back to `pinv` in this case, but pinv's off-diagonal entries
exploded, the GPTQ column updates diverged, and the output was completely broken (measured sqnr 40.1dB → 15.7dB,
elapsed 9s → 187s). Now the damping is raised 10x at a time and retried, and if it still fails an error is raised.
This bug could also silently apply to ill-conditioned layers even in fp32.

- `source.sha256_16` = sha256 of the checkpoint's bytes. A renamed copy still matches; another model never does.
- Format-independent: H collected with int8 is also used for nvfp4/convrot. Rotation families convert via `H' = Aᵀ H A`.
- With `--hessian-dir DIR`, Phase 0 is skipped when the key names a file that exists; the cumulative bundle there can cover part of the prompt set (see above). `--calibrate-only` produces just the bundle.

## GPTQ

```python
# Upper-triangular factor U with U^T U = (H + damp * mean(diag(H)) * I)^-1,
# computed via flip-Cholesky + in-place solve_triangular (fp32 first with fp64
# fallback for bf16/fp16 weights; fp64 for fp32 weights or compute_dtype=fp32).
U = hessian_factor(H, damp)
for block of 128 columns:
    for j in block:
        q  = qtype.quantize_block(col, grid, at)   # fixed grid
        err = (col - q) / U[j, j]
        W1[:, j+1:] -= err ⊗ U[j, j+1:]
        W1[:, j] = q
    if carry:
        W[:, i1:] -= Err1 @ U[i0:i1, i1:]
```

- The grid is fixed **before** the loop (`freeze`). GPTQ only changes the codes.
- Re-quantize via `quantize(..., scale=grid, prepared=True)` → idempotent.
- convrot: `W ← W A`, `H ← Aᵀ H A`, then the same loop. Because ConvRot is block-diagonal (`I_G ⊗ B` with `g=256`), `convrot_block(g)` caches only the single `g × g` block (256 KB) obtained by rotating an identity through `rotate_int8_convrot_weight` and applies `rotate_weight` / `rotate_matrix` in `O(K² g)` instead of materializing a dense `K × K` matrix.
- ck 0.2.43 has `quantize_int8_convrot_weight` via the `TensorWiseINT8Layout(convrot=True)` path. There is no top-level export.

## Measured (Anima Turbo 1.2B, all 515 layers, 20 prompts × 4 steps, 384px)

> **Historical study (pre-optimization `≤ 13063fc`, 2026-12-12 ~ 2026-12-16).**
> The calibration/quantization durations, memory footprints, and per-layer timings in the
> study sections below were measured before Phases 1–3 (`499d7fd` → `c2942f2` → `40eef68`
> + `malloc_graph`/VBAR fixes: packed Triton SYRK, shared-input dedup, flip-Cholesky,
> fused Triton PTQ kernels, streaming cold I/O). See `spec_docs/benchmarks.md`
> (`2026-12-22` section) for post-optimization timings, VRAM/RAM footprints, and
> multi-metric (LPIPS/DISTS/MS-SSIM/tail/paired) quality results.

Calibration 8.4 min / bundle 13.2GB. Full-model GPTQ 82 s *(pre-optimization)*.

| variant | NMSE (mean) | median | vs RTN |
|---|---|---|---|
| int8_tensorwise (convrot off) RTN | 3.430e-05 | 3.037e-05 | — |
| int8_tensorwise (convrot off) GPTQ | 2.618e-05 | 2.400e-05 | **−24%** |
| int8_tensorwise (convrot) RTN | 2.990e-05 | 2.356e-05 | — |
| int8_tensorwise (convrot) GPTQ | **2.536e-05** | 1.829e-05 | **−15%** |

Average NMSE per K:

| K | rowwise RTN | rowwise GPTQ | convrot RTN | convrot GPTQ |
|---|---|---|---|---|
| 1024 (adaln) | 5.31e-05 | 4.01e-05 | 5.36e-05 | 4.02e-05 |
| 2048 | 3.39e-05 | 2.56e-05 | 2.81e-05 | 2.68e-05 |
| 4096 | 7.87e-05 | 6.81e-05 | 7.89e-05 | 6.53e-05 |
| 8192 | 4.80e-05 | 4.42e-05 | **2.51e-05** | **2.02e-05** |

- The rotation gain grows with K (−54% at K=8192). GPTQ already absorbs much of the error that rotation used to fix,
  so overlapping the two shrinks the gain, but the final NMSE is still lowest for convrot+GPTQ.
- K=1024 is the adaln module, so H is rank-1 (a single token). It must not be compared with other layers using the same statistics.
- Weight SQNR is not a decision criterion (rowwise GPTQ 42.02dB > convrot GPTQ 41.66dB, but NMSE is the opposite).

The GPTQ objective is not weight MSE but `Tr(ΔW H ΔWᵀ)/Tr(W H Wᵀ)`, so the NMSE above is the decision criterion.
Reproduce it with `tools/compare_weights.py ORIG BUNDLE CKPT...`.

## CLIP types

TE architectures are auto-detected with `comfy.sd.detect_te_model(sd)`, but `CLIPType` (tokenizer/conditioning semantics) is
not in the diffusion model config. `ModelConfig` currently has `clip_target`, but that only gives the TE **class**.
Therefore `clip.type` is specified explicitly in the config.

| model | type |
|---|---|
| Anima (Qwen3-0.6B) | `qwen_image` |
| Flux / SD3 | `flux` / `sd3` |
| Wan / HiDream | `wan` / `hidream` |

Verification procedure: `load_clip` → `encode_from_tokens_scheduled` → confirm the cond dict keys are normal.

## convrot + scale approach measured (anima-turbo, 1024², seed 39, 8 steps)

Result of changing only the scale method and format, with the same Hessian (`anima-full-fp16`)
and the same layer policy. T2 = final latent vs the original.

| policy | algorithm | scale | snr_db | cos |
|---|---|---|---|---|
| int8_tensorwise (convrot) | gptq | percentile 0.999995 | **39.64** | 0.9974 |
| int8_tensorwise (convrot) | gptq | amax | 39.52 | 0.9964 |
| int8_tensorwise (convrot) | gptq | mse | 36.38 | 0.9926 |
| int8_tensorwise (convrot) | rtn | amax | 35.78 | 0.9937 |
| int8_tensorwise (convrot off) | gptq | amax | 26.77 | 0.9673 |
| mxfp8 | rtn | (kernel) | 26.92 | 0.9719 |
| asym_w4a8_int8 | rtn | (kernel) | 26.69 | 0.9755 |

- **Rotation is the biggest variable**: rowwise 26.77 → convrot 39.52 (+12.8dB). Rotation spreads
  outliers out, so per-row amax shrinks.
- **GPTQ is fine**: on the same convrot, rtn 35.78 → gptq 39.52 (+3.7dB).
- **percentile is all about p**: p=0.999 clips the top 0.1% to ±127 and drops it to 26.43dB, but
  at p=0.999995 (convrot) it equals amax (39.64). After rotation the distribution is already Gaussian,
  so barely clipping is right. Defaults were set to 0.99999 / convrot 0.999995.
- **mse is a loss** (36.38): its objective directly reduces per-row weight error, which overlaps with
  GPTQ's output-error correction, and it is actually worse on rotated weights.
- **mxfp8 / asym_w4a8_int8 are still RTN-only**: `quantize()` builds the scales inside the kernel and accepts no injection.
  The Hessian itself is format-independent (XᵀX of the input activations X), so it can be used as-is, but
  GPTQ requires a format-specific fixed-grid quantizer first (v2 item).

## GPTQ for mxfp8 / asym_w4a8_int8 (same conditions, 1024², seed 39)

`freeze()` fixes the grid from the original weights first, and GPTQ only moves within it.

| policy | bits | rtn | gptq |
|---|---|---|---|
| int8_tensorwise | 8 | 35.78 dB | **39.52 dB** |
| mxfp8 | 8 | 26.92 dB | **30.80 dB** |
| asym_w4a8_int8 | 4 | 26.69 dB | 24.00 dB |
| convrot_w4a4 | 4 | 21.19 dB | 18.62 dB |

- **mxfp8 works**: it freezes the block (E8M0, 32-element) scales from the original and
  rounds each column to E4M3. Our column quantizer **reproduces ck's RTN bit for bit** (validation error 0.0).
  Re-quantizing GPTQ results with ck leaves the values unchanged (error 0.0) — they are already on the grid.
- **asym_w4a8_int8 is still a loss**: ck's packer picks the codes and then refits the group scales with ALS
  (`_quantize_rotated_w4a8_int8_weight`). So the grid GPTQ assumes is not the grid that gets stored.
  GPTQ only makes sense once there is a packer that accepts fixed scales.


## VRAM

| stage | peak |
|---|---|
| Phase 0 | Managed by ComfyUI (bf16 model + H accumulation). With DynamicVRAM (comfy-aimdo) the weights are evictable VBAR pages and the accumulators can take their VRAM; the text encoder is unloaded after the prompts are encoded. Unloaded when done |
| Phase 1 | 1 layer (fp32-equivalent) + H (K²) + kernel workspace |
| H cap | `calibration.max_ram_gb` (default 8GB), abort if exceeded — host accumulators only |

## v2 (resolved — see `09-todo.md`)

- ~~nvfp4/mxfp8/convrot_w4a4/asym_w4a8_int8 GPTQ~~ — done (`08-format-algorithm-matrix.md`)
- ~~`auto`: auto-promote sensitive layers by Hessian NMSE~~ — dropped (`01-decisions.md` #41, `history/14-keep-list.md`)
- ~~Sequential propagation (block mode)~~ — done (`calibration.mode: sequential`, DynamicVRAM-enabled in Phase 3)

## Why 4-bit loses to RTN

Both 4-bit formats are fully wired for GPTQ now: the codes we store are the ones
the loop chose (`_pack_codes` / `_pack_int4_row_major`, so no ALS refit stands
between the two), and a saved checkpoint holds exactly what GPTQ computed
(asym_w4a8_int8 difference 0.0). Layer by layer the objective still improves -- asym_w4a8_int8
1.70 -> 1.06%, w4a4 3.22 -> 1.90% output error on blocks.0 -- yet the sampled
latent ends up further from the original. At 8 bits the same code gains 3.7 and
3.9 dB, so the loop is not the problem; the 4-bit grid is.

Two levers were measured:

- Carrying each block's error into every later column (`carry=True`) is now the
  default and is worth **+1.42 dB at asym_w4a8_int8** and **+0.62 dB at w4a4**. The earlier
  "costs 5.8 dB end to end" reading was taken while the loop divided by a dense
  `H⁻¹` rather than the triangular factor `U`; with the wrong divisor the
  cross-block term steered the error the wrong way. See
  `history/11-gptq-hessian-factor.md`.
- The calibration distribution is the remaining suspect: one prompt, one seed,
  8 steps. The reference int8 model for this family was built from 182 images,
  both the caption and the negative prompt, and block-sequential propagation --
  each quantized block feeding the next block's calibration.

## Standing baseline: int8_tensorwise

This is the format that ships, so it gets measured every time, on both sample
sets, RTN and GPTQ:

    P=~/Servers/ComfyUI/venv/bin/python
    M=/ai/data/sd/models/diffusion_models/anima-turbo-v1.2b.safetensors
    $P tools/compare_latents.py $M \
        /ai/ditquant/anima-int8convrot-rtn.safetensors \
        /ai/ditquant/anima-int8convrot-gptq.safetensors \
        --input webui/samples/anima-basic.json --comfyui ~/Servers/ComfyUI -q

Both sample sets at 1024, which is the size the current models are trained for:

| sample set | rtn | gptq | gain |
|---|---|---|---|
| anima-basic (fox, city) | 43.70 dB | 40.31 dB | -3.4 |
| anima-cafe | 35.78 dB | **39.52 dB** | +3.7 |

The sign of the gain differs between the two, so GPTQ is not a free win yet.
Prompt matters far more than resolution: fox and city measured 42.13 and 44.95
at 512, so the size barely moved them, while cafe is 8 dB harder than either.

The Hessian bundle does not record which prompt it was collected on, and that
is the one variable that would explain the split -- a calibration distribution
that does not match the sample gives GPTQ's correlated correction nowhere
useful to go. Record the samples with the bundle, and re-measure before
trusting either sign.

## Activation width is its own cost

asym_w4a8_int8 and w4a4 hold the same 4-bit weights and differ in the activation
quantizer: 26.69 dB for A8 against 21.19 dB for A4, so dropping activations
from 8 to 4 bits costs about 5.5 dB on its own. It is not what decides whether
GPTQ pays, though -- at A8 the 8-bit formats gain 2.8-3.9 dB while the 4-bit
weights lose 2.6-2.7. The activation quantizer is identical across that split.

## Build cost, and which backend runs it *(historical pre-optimization `≤ 13063fc`)*

Every comfy_kitchen op we call resolves to the CUDA backend on this box:
quantize_w4a8_int8_weight, dequantize_w4a8_int8_weight and
rotate_int8_convrot_weight all land in comfy_kitchen.backends.cuda. ConvRot now
caches a single `256×256` block (256 KB) via `convrot_block(g)` instead of a
dense `K × K` matrix per `K`.

Per 2048x2048 layer, GPTQ *(pre-Phase 1–2 Python column loop + FP64 Cholesky;
Phase 1–2 flip-Cholesky + fused Triton block kernels sped full-model LDLQ up
8.46× end-to-end — see `benchmarks.md` 2026-12-22)*:

| policy | freeze (grid) | rotate + H | GPTQ loop |
|---|---|---|---|
| int8_tensorwise | 0.00 s | 0.00 s | 0.13 s |
| mxfp8 | 0.02 s | 0.00 s | 0.18 s |
| asym_w4a8_int8 | 0.12 s | 0.14 s | 0.27 s |

The loop is Python over columns and dominates, so swapping backends is not the
lever. asym_w4a8_int8's freeze is a real cost because ck's quantizer fits a codebook and
runs ALS there, once per layer.

## Sequential propagation

Quantizing a block changes what the next block sees, so a Hessian collected on
the clean model describes a distribution that is gone by the time the block is
actually used. Sequential propagation closes that gap: walk the blocks in model
order, and for each one collect the Hessian on a model that already holds the
earlier blocks' quantized weights, quantize it, install the result, move on.

    $P -m ditquant.cli spec_docs/benchmarks/configs/anima-int8convrot.yaml $M $DST --mode sequential --per-block 1

`--per-block N` runs N prompts through the sampler per block, rotating the
window through the prompt file so the blocks do not all see the same caption.
The install replaces `module.weight` with `dequantize()` (updating DynamicVRAM
pins and invalidating VBAR signatures via `comfy_env.install_quantized_weight`),
which keeps the weight error the quantizer chose without paying for the
activation quantizer on every calibration step; the runtime path is unchanged.

Cost is one sampling run per block *(pre-optimization `≤ 13063fc` at 8 steps and
1024 px: ~55 s/block, ~26 min for 28 blocks; after Phases 1–3 with DynamicVRAM
and packed Triton SYRK, 4-step `flux-2-klein-4b` 25 blocks completes in **63 s**
at 3.9 GiB VRAM)*. `--calibrate-only` plus `--hessian-dir` stays as the reference
path: it is how you measure what sequential buys.

The bundle we had been using (`anima-full-fp16`) came from 4 steps at 384 px
while inference runs 8 steps at 1024 px. That mismatch is the likeliest reason
the GPTQ gain changed sign between sample sets, and it is why the calibration
config now matches the inference settings.

### Prompts

Calibration and evaluation prompts come from danbooru tag captions
(`CaptionEmporium/anime-caption-danbooru-2021-sfw-5m-hq`) fetched as rows only,
never images:

    $P tools/fetch_captions.py --out /ai/ditquant/prompts --calib 64 --eval 8

The tool spreads its offsets across the dataset so the sample is not one
artist's neighbourhood, drops captions outside 12-40 tags, dedupes on the tag
set, and writes `anima-calib.txt` plus `anima-eval.json` (a normal samples file).
Keep the output outside the repo.

### What sequential buys, on 32 danbooru prompts

Same policy (int8_tensorwise), same source model, four ways. 32 held-out tag
captions at 1024 px, 8 steps, final-step SNR against the unquantized model:

| model | mean | median | p10 | p90 | wins vs rtn |
|---|---|---|---|---|---|
| sequential, 1 prompt/block | **15.33** | **14.40** | 9.78 | 24.19 | 19/32 |
| rtn | 14.55 | 14.31 | 9.00 | 23.67 | -- |
| gptq, old bundle (20 prompts, 4 steps, 384 px) | 14.46 | 14.17 | 8.87 | 22.36 | 15/32 |
| gptq, global (16 prompts, 8 steps, 1024 px) | 12.79 | 11.52 | 8.16 | 20.70 | 13/32 |

Averaged over every step instead of the last one the order is the same:
37.05 / 36.34 / 35.85 / 33.71 dB.

Sequential is the best of the four and the only GPTQ variant above RTN, which is
why it is now what `algorithm: gptq` does when no `--hessian-dir` bundle matches. The
margin is thin though -- 19 of 32 prompts, +0.8 dB on the mean, +0.1 dB on the
median -- so treat it as "the best thing we have", not "GPTQ solved".

Two things that did not go the way we expected:

- **Matching the inference resolution made the global bundle worse**, 14.46 ->
  12.79. Collecting at 1024 px with 8 steps should describe the sampler better
  than 384 px with 4 steps and it does not. Prompt diversity may be what
  actually mattered: the old bundle saw 20 prompts, the new one 16, and the
  sequential run effectively saw 26 different ones.
- **Layer error and sampled output barely talk to each other.** GPTQ lowers the
  H-weighted layer error by 10-90x -- `blocks.01.q_proj` goes 24.5% -> 0.27%,
  `blocks.25.q_proj` 9.6% -> 0.65% -- and the gain survives on a Hessian it was
  not fit on (0.25-0.60%, i.e. it is not overfitting the covariance). The
  sampled latent still moves by under a dB. Whatever the sampler is sensitive
  to, it is not the layer's L2 output error.

## LDLQ

QuIP (Chee et al. 2023) proves GPTQ is one member of a family it calls
LDLQ, and its own implementation differs from GPTQ in three ways that all
matter. Getting any of them wrong costs about 5 dB:

- the columns are quantized **last to first**, and the feedback comes from the
  columns already done, through the unit lower-triangular factor of H;
- the error propagated is `original - stored`, not `corrected - stored`;
- the factor is block-normalized with the block size of the codebook (1 here,
  since `quantize_block` handles one column at a time).

Layer objective on real layers, H-weighted relative output error:

| layer | rtn | gptq | ldlq |
|---|---|---|---|
| blocks.01 self_attn.q_proj | 24.47% | 0.269% | **0.110%** |
| blocks.09 self_attn.q_proj | 4.91% | 0.474% | **0.244%** |
| blocks.17 self_attn.q_proj | 2.81% | 0.557% | **0.344%** |
| blocks.25 self_attn.q_proj | 9.60% | 0.648% | **0.400%** |

End to end on the same 32 held-out prompts, final-step SNR:

| model | mean | median | wins vs rtn |
|---|---|---|---|
| ldlq | **16.57** | **16.66** | 24/32 |
| ldlq + actorder | 16.15 | 16.23 | 25/32 |
| gptq (sequential) | 15.33 | 14.40 | 19/32 |
| rtn | 14.55 | 14.31 | -- |

For once the layer objective and the sampler agree. The `ldlq + actorder` row was
measured while the permutation was reversed — the loop walks last-to-first and
the sort was descending, so the least important column was quantized first — and
is invalid. With the direction fixed, `actorder` was re-measured end to end on
the cheap-calibration sweep (`benchmarks.md`): no gain at any prompt count
(8 prompts 15.34 vs 15.75 dB; 16 and 32 prompts within 0.02 dB), so it stays an
option, off by default. Pick the algorithm with `algorithm: ldlq` in the config.

## Prompts per block: more is worse

The reference implementation calibrates every block on the same 128 sequences,
so raising `--per-block` looked like the obvious way to close the gap. It is
not. Sequential calibration, 32 held-out prompts, final-step SNR:

| prompts per block | mean | median | wins vs rtn |
|---|---|---|---|
| 1 | **15.33** | **14.40** | 19/32 |
| 4 | 14.52 | 13.16 | 17/32 |
| 8 | 13.76 | 12.82 | 13/32 |

Monotone in the wrong direction. Averaging the Hessian over more captions makes
the correction fit a wider distribution than any single prompt actually has.
The 1-vs-4 gap is inside the prompt-to-prompt spread, but 8 is clearly worse.
For this w4a4/turbo setting, keep `--per-block 1` (the current default is all
prompts in the file — see the next section).

### That was w4a4 on turbo. At int8 on base 1.0 it reverses.

Repeated after `carry` and `act-order` landed, on base 1.0 at int8 with 64
held-out prompts (16 prompts cannot resolve this; the per-prompt spread of paired
SNR is ~3 dB):

| build | samples per linear | distinct prompts | snr_db |
|---|---|---|---|
| `--per-block 1`, 64-prompt file | 208 | 26 | 38.53 |
| `--per-block 2` | 416 | 52 | 38.85 |
| `--per-block 4` | 832 | 64 | **39.32** |
| `--per-block 4`, 20-prompt file | 832 | 20 | 38.96 |

Paired: 4x samples +0.78 dB (40/64, p=0.060), and at a fixed sample count the
longer prompt file is +0.46 dB (40/64, p=0.060). Both are at the edge of what 64
prompts can resolve, so treat this as a direction rather than a settled number --
but it points opposite to the turbo result, and the honest reading is that the
optimum depends on bit width and model. Do not port `per_block` between them
without measuring.

One part is unambiguous **when `per_block` is set explicitly**: the prompt
file's length is then free. The sample count is `blocks x per_block x steps`;
the file only decides which prompts get drawn, because the pipeline walks it
with `(gi * per_block) % len(prompts)`. A longer file buys diversity at no
extra calibration cost, so the shipped default is 64 prompts. With `per_block`
omitted (the current default, all prompts in the file) the file length *is*
`per_block`, so it does set the calibration cost.

Also note `mean_sqnr` moved the wrong way across this sweep (39.19 -> 38.88 dB
while end-to-end went 38.53 -> 39.32). Calibration size cannot be picked by
watching the layer metric.


## Where the time goes, and what a faster loop would have to preserve

Per layer of `blocks.N.self_attn.q_proj` (2048x2048, int8_tensorwise, gptq, measured
on the calibration box **pre-optimization `≤ 13063fc`** — kept as the baseline that
motivated Phases 1–2 below):

| step | cost | note |
|---|---|---|
| `freeze` (rotation + scale) | 2.4 ms | one bf16 matmul and a quantile |
| Hessian inverse | ~35 ms | `cholesky_inverse` in float64 |
| column loop | ~159 ms | 2048 iterations of ~8 separate torch calls |

The loop is not doing 159 ms of arithmetic. One column's quantize step costs
40 us for 2048 elements — a kernel that size runs in under 2 us, so the rest is
dispatch. Multiply by 2048 columns and the layer spends most of its time telling
the GPU what to do rather than doing it.

Two easy wins (now implemented in Phase 1):

- **Flip-Cholesky + FP32-first with FP64 fallback**: `hessian_factor` computes `U = J L_rev⁻¹ J` (`L_rev L_revᵀ = J H J`) via one `cholesky_ex` + in-place `solve_triangular` instead of three dense steps, running in FP32 at base damping first for BF16/FP16 weights with automatic FP64 fallback (FP32 weights and `compute_dtype: fp32` stay on FP64 directly). Peak factorization VRAM drops from `~51 × K²` to `~13 × K²` (FP32) or `~24 × K²` (FP64).
- **GPTAQ `correction` in FP32** (with FP64 for FP32 weights, `compute_dtype: fp32`, or non-finite fallback), plus **block-diagonal ConvRot** (`256×256` block, single weight rotation), **blocked LDLQ** (`block=128` BLAS-3 `addmm_`, host permutation list), and **precomputed block scales / branchless GPU E2M1** for NVFP4/MXFP8/W4A8.

The big one — the column loop itself — is now implemented in Phase 2 (`kernels/ptq_block.py`):
a fused Triton block kernel (`_ptq_block_kernel` / `_ptq_block_w4a8_kernel`) walks all `<=128`
columns of each block inside a single GPU launch parallel over output rows, covering GPTQ,
LDLQ, and GPTAQ across all built-in formats (`int8_tensorwise`, `convrot_w4a4`, `nvfp4`,
`mxfp8`, `float8_e4m3fn`, `float8_e5m2`, `w3a8_int8`..`w6a8_int8`) including `actorder`,
with automatic PyTorch fallback on CPU or when `DITQUANT_DISABLE_TRITON=1`.

`tools/quant_fixtures.py` is how that is proven. It stores the input weight, the
Hessian and the output the current code produces for a spread of real layers,
then `--check` recomputes and reports `identical` / `within tol` / `CHANGED`
with the max and relative difference. A speed change that does not touch the
math must come back `identical`; one that does has to be argued for on the
32-prompt matrix instead.

## GPTAQ: H and stage propagation fixed, numbers pre-fix

> **Pre-stage-H-fix numbers.** The benchmark table, alpha sweep and layer trace
> below were measured with the earlier block-entry `H` described in item 3. That
> is not the paper's `H`: the current code measures `H` per dependency stage on
> the quantized-side input (`H = X_qᵀX_q`, `dXXT = (X_ref − X_q)ᵀX_q`, one pass
> per stage). Those GPTAQ numbers are not directly comparable with the current
> implementation, and the alpha optimum and quality ranking have to be
> re-measured after the fix. The separate GPU check below uses the corrected
> per-stage `H` and is not an end-to-end eval. The GPTQ and LDLQ rows are not
> affected by this change.

The `H` and the stage propagation now follow the paper: each dependency stage
measures `H = X_qᵀX_q` and `dXXT = (X_ref − X_q)ᵀX_q` in one pass on the same
quantized-side input, and is quantized with that pair. `X_ref` is still the
block-entry input, not the full-precision model's, so the delta covers
within-block drift only — the limitation described under "What the correction
is not doing" below. The pre-fix numbers showed the correction beating RTN by
0.79 dB and trailing GPTQ by 0.23 dB on this model; that ordering is exactly
what the re-measurement has to confirm.

Getting a working implementation took five historical corrections (each measured;
the current implementation in `ditquant/ptq/algo/gptaq.py` later superseded the
in-loop `P` matrix with exact target-shifted asymmetric PTQ
`W* = W + α · (W · dXXT) H⁻¹`, default `alpha: 0.25`, running the standard
GPTQ/Triton loop on `W*` with the same `fixed_obj < plain_obj` guard):

1. **`P` uses a square root of `H⁻¹`, not `H⁻¹`.** `P = α · triu(ΔXXᵀ L) Lᵀ` with
   `L Lᵀ = H⁻¹`. Substituting the plain inverse (as the reference code appears to
   do) puts `P` on 1/act² and the correction becomes inert: the output was
   bit-identical to GPTQ on a synthetic problem. With the factor, the asymmetric
   objective `‖ŴX̃ − WX‖²` improved 1.7% at α=1, and diverged by α=4.
2. **The block has to be quantized in dependency stages.** At block granularity
   the input to every layer is measured with the same weights, so `ΔX` is exactly
   zero and GPTAQ reduces to GPTQ — byte-identical checkpoints confirmed it.
3. **`H` must be the quantized-side stage input, not the block's entry.** The
   objective needs `H = X_qᵀX_q` from the same quantized-side input `X_q` that
   `dXXT = (X_ref − X_q)ᵀX_q` uses, so each dependency stage measures both in
   one pass and quantizes with its own pair. The first working version reused
   one `H` from the block-entry pass for every stage, because per-stage `H`
   had produced near-singular matrices on blocks 13-15 and the column loop ran
   away (sqnr -12 dB, min cosine 0.006). That was a stabilized deviation, not
   the paper's `H`; the trust region and damping stay. The GPU check below did
   not reproduce the near-singularity on z_image or Anima blocks 13-15; other
   models and settings remain unverified. The block-entry pass now only captures
   the native inputs and the stage order.
4. **A trust region is still needed.** Even with a clean `H`, the objective's
   minimiser sits outside the grid when the upstream shift is large, so the
   correction is capped at half a quantization step. Without the cap the same
   blocks diverged again.
5. **The correction has to reach the columns after the block.** The in-block step
   applies `- err·U + col·P` to the columns ahead of it, but at the block edge the
   loop carried only `Err @ U`: the `P` half stopped at every boundary, and
   `carry` — the default — was on. Adding `cols @ P[i0:i1, i1:]`, with each column
   recorded as the loop saw it, took the 32-prompt mean from 14.66 to 15.23 dB.
   The check is block-size invariance: a 4-column loop and a 16-column loop have
   to agree, and they do to 1e-7.

**GPU check with the corrected `H` (2026-12-16; not an eval number).** Two
smokes ran with the per-stage `H`: z_image_turbo, gptaq α=1.0, `per_block: 1`,
8 steps, 1024 px, all 180 layers — completed in 851 s, guard accepted 150/150,
trust cap hit 150/180, `mean_sqnr` 37.04 dB, min cos 0.999635, no divergence;
Anima turbo v1.2b blocks 13–15 (the blocks that went near-singular with a
per-stage `H` before), 30 layers — 6 stages each via `anima.yaml`, guard
accepted 15, skipped 15, `mean_sqnr` 38.05 dB, min cos 0.999826, per-block
worst-layer SQNR 34.91–35.57 dB. The earlier failure mode (sqnr −12 dB, min
cosine 0.006) did not reproduce. Neither smoke is an end-to-end measurement:
the table below is still pre-fix and has to be re-measured.

| model | mode | mean | median | layer mean sqnr | worst layer |
|---|---|---|---|---|---|
| gptq | global | **16.17** | **15.68** | 39.08 | 36.80 |
| ldlq | global | 15.89 | 15.07 | 39.09 | 37.00 |
| gptq | sequential | 15.46 | 14.53 | 39.21 | 36.98 |
| gptaq | sequential | 15.23 | 15.11 | 38.23 | 28.15 |
| ldlq | sequential | 14.88 | 14.27 | 39.20 | 37.00 |
| rtn | -- | 14.67 | 13.90 | 40.59 | 38.40 |

Every row above was produced with these settings; quote them with the numbers:

| knob | sequential arms | global arms |
|---|---|---|
| model | anima-turbo-v1.2b (sha256_16 `15e47432107d9786`) | same |
| selection | catch-all `int8_tensorwise`, 280 layers | same |
| scale | `amax` | `amax` |
| mode | `sequential`, `per_block: 1` | `global` |
| calibration | 1 prompt per block, sampled by the pipeline | 64 prompts, bundle `15e47432107d9786-97ed1f3e0523` |
| steps / resolution | 8 / 1024 | 8 / 1024 |
| damp / block / carry / trust / alpha | 0.01 / 128 / on / on / 1.0 | 0.01 / 128 / on / on / 1.0 |
| clip | `qwen_3_06b_base.safetensors` (`qwen_image`) | same |
| eval | `anima-eval32.json`, 32 prompts, 8 steps, 1024 px, final step | same |
| raw tables | `ab4.json`, `ab6.json` | `ab10.json`, `ab7.json` |

The global arms win, but the comparison is not a clean mode effect: global
calibrates `H` on 64 prompts once, sequential on 1 prompt per block, so the
0.71 dB mixes the source of `H` (full-precision model vs the block's quantized
entry) with the sample count. Matching `per_block: 64` would separate them and
has not been run for this model (the current default, `per_block` omitted, does
use every prompt in the file; the sequential presets pin `per_block: 1` to
reproduce these runs, and `benchmarks.md` has matched prompt-pool comparisons on
z_image and flux2 — same prompt pool, but the per-block sample count still
differs). GPTAQ has no global path -- the plan validator refuses it --
so its row is sequential by necessity, not by choice. The `ldlq` sequential arm
reproduces the 14.88 dB in [docs/calibration.md](../docs/calibration.md), which
is the same selection and the same prompts.

A row further up quotes a 16-prompt global GPTQ at 12.79 dB. That run predates
the fixes below and is not comparable with the 16.17 here; do not cite it.

Cheap-calibration follow-up (global at steps 4 with cumulative 8/16/32 prompts,
`LDLQ actorder`, nvfp4, and sequential at steps 4): see `benchmarks.md`,
"Cheap calibration".

GPTAQ has the best median of the four and not the best mean: GPTQ wins the tail.
None of the three calibrated arms beats plain rounding on a third of the prompts.

Two things in that table are worth reading twice:

- **Weight error is not the objective, and the table shows it.** RTN has the
  highest mean layer sqnr (40.59) and the worst output. GPTQ and LDLQ trade a
  little weight accuracy for a better output; GPTAQ trades the most.
- **GPTAQ still has one bad layer**: `blocks.1.mlp.layer2` at 28.15 dB against
  36.98 for GPTQ's worst. The accept/reject guard compares the asymmetric
  objective, not the weight error, so this is allowed by construction — but a
  9 dB gap on a single layer is the obvious place to look for the remaining
  0.23 dB.

`alpha` scales the correction. It is not a paper parameter: the paper has no
`alpha` anywhere in its text, the reference implementation (GPTAQ repo,
`fasterquant(..., alpha=0.25)`) and gptqmodel (`GPTAQConfig.alpha = 0.25`) both
default to 0.25, and that is an empirical setting rather than a solution of the
objective. The normal equations give `E* = W C H⁻¹`, so 1.0 is the exact
unconstrained correction (and was the earlier default here before adopting the
reference `0.25` default for cross-model stability). Same arm, same settings, only `alpha` differs
(pre-stage-H-fix: these numbers used the block-entry `H` and need re-measuring
after the fix; `mode: sequential`, `per_block: 1`, 1 prompt, 8 steps, 1024 px,
`amax`, `int8_tensorwise` 280 layers, damp 0.01, block 128, carry/trust on, eval
`anima-eval32` 32 prompts × 8 steps):

| alpha | mean | px_psnr | ssim | ms-ssim | lpips | dists |
|---|---|---|---|---|---|---|
| 0.25 | 14.86 | 20.70 | 0.8740 | 0.8903 | 0.1050 | 0.0461 |
| 0.50 | **15.44** | **21.47** | **0.8788** | **0.8970** | **0.1027** | **0.0431** |
| 1.00 | 15.23 | 21.10 | 0.8712 | 0.8852 | 0.1110 | 0.0446 |

0.5 lands 0.21 dB above 1.0 and wins every pixel metric; 0.25 is worse than 1.0.
That ordering is a property of this model and format, not a general default: the
paper reports no alpha sweep, and 0.25 is the reference implementation's default,
not a published value. Treat 0.5 as an Anima int8 finding to re-check before
using elsewhere. At 0.5 the arm ties sequential GPTQ (15.46) on the latent number
and beats it on lpips. Raw table: `/ai/ditquant/ab8.json`.

### Where the correction is too strong: `blocks.1.mlp.layer2`

`DITQUANT_TRACE=blocks.1.mlp.layer2` on a full gptaq build prints the guard's two
numbers for that layer:

    TRACE model.diffusion_model.blocks.1.mlp.layer2 plain=6.798250e+00 fixed=-4.471322e+03 delta=-4.478120e+03 accept=True

The corrected candidate wins by 4.5e3 on the proxy. `objective` is the error minus
`‖WΔ‖²`, a constant both candidates share, so the negative value is not a broken
estimate -- but it does mean the cross term dominates, and the guard accepts a
weight that moved from 0.00050 to 0.00158 in error (rel_max 0.0087 → 0.0861). The
proxy says yes; the weights and the end-to-end number say no. α=0.5 is the
measured mitigation: the correction is too strong exactly where the proxy is
least reliable.

### Historical note: pre-chain intra-block limitation (resolved 2026-12-24)

Earlier sequential GPTAQ (`≤ b157ab0`) measured `Δ` only against each block's entry
input (already perturbed by upstream quantized blocks), so later blocks did not absorb
upstream FP error. With **auto-chained block-to-block propagation**
(`BlockChainProbe` / `ChainEdge` in `ditquant/ptq/hooks.py` and `advance_block_calls`
in `ditquant/sequential.py`), contiguous transformer block chains propagate two streams
in-place (`fp_cap` through unquantized block weights via `override_linear_weights`, and
`q_cap` through quantized weights) while sharing carried conditioning tensors by
reference:

- **GPTAQ**: absorbs genuine upstream FP-vs-quantized error across all blocks in a chain
  (even on stage 0 of blocks `1..L-1`), cutting Anima Turbo NVFP4 build time **4.28×**
  (`421.6 s → 98.6 s`, `per_block=4`) and beating `gptq` sequential on tail stability
  and perceptual pixel metrics (see `spec_docs/benchmarks.md` 2026-12-24).
- **GPTQ / LDLQ sequential**: uses single-stream `q_cap` propagation (with automatic
  non-raising overflow fallback when `per_block` exceeds `max_ram_gb`), cutting build
  time **~2.1×** on Anima 1.2B (`88.6 s → 41.8 s`) and Flux2-Klein 4B (`138.8 s → 65.4 s`).
- Chain boundaries (such as Flux `double_blocks → torch.cat → single_blocks`, skipped
  `keep` blocks, or `*_out` mutating kwargs) are detected automatically at runtime via
  tensor identity probing without architecture hardcoding (`DITQUANT_DISABLE_BLOCK_CHAIN=1`
  or `DITQUANT_DISABLE_BLOCK_REPLAY=1` disable chaining/replay for debugging).

---

## Calibration option internals & resource footprint

*(Moved from `docs/calibration.md` so the user guide stays concise while preserving exact behavior notes.)*

### Bundle storage, projection & AWQ piggybacking

- **`global.hessian_dtype`**: `fp32` keeps cumulative extensions exact; `corr16` stores the exact FP32 diagonal plus 15-bit INT16 normalized correlations — halving disk size and SSD Phase 1 I/O while matching FP32 Cholesky stability and accuracy (`w_err` diff `<0.0002%`). Legacy `fp16` configs/flags automatically map to `corr16`.
- **`global.hessian_block`**: `null`/`full` (exact $K \times K$), a multiple of `32 >= 32` such as `256` (block-diagonal), or `"diag"` / `1` (SYRK-free 1-D channel energy $d_j = \sum x_j^2$; rotates `diag(d)` into exact $B^\top \mathrm{diag}(d) B$ blocks on ConvRot formats). Each mode uses an isolated cache key (`triangle` / `block_triangle` / `diag`).
- **Automatic superior-cache projection (`Full → B=256 / diag`, `B=256 → diag`)**: when no direct hit exists for a narrower `hessian_block`, if a cached wider/full bundle matches **every sampling parameter and 100% of the requested prompts**, `ditquant` projects/slices it in memory with 0 s calibration and zero extra disk usage (`corr16 → diag` reads only the 1-D FP32 `H_diag` tensor directly). If prompt count or step count differs (e.g., running `diag 4p×4s` when `Full 32p×8s` is cached), it calibrates the lightweight bundle independently instead of projecting.
- **Overlays & dormant branches**: extra layers explicitly targeted outside the default base set (e.g. `adaln_modulation`) live in a separate `-x<hash>.safetensors` overlay without invalidating the base bundle. Layers that receive 0 tokens during calibration are recorded in `unseen` and kept in original precision.
- **AWQ-Lite cache piggybacking**: in `mode: global`, AWQ stats (`act_scale`, `act_amax_ch`, and channel-normalized `int8` phase-offset strided `x_sub`) piggyback onto pass 1 of fresh Hessian calibration (0 extra diffusion passes) and are cached in `--hessian-dir` under `<model>-<key>-awq.safetensors` (keyed independently of `hessian_block`, deduplicated across shared-input siblings, and cold-streamed per sibling owner during quantization).

### Solver & precision controls

- **`compute_dtype`**: `auto` keeps FP32 layers in FP32/FP64 and uses verified IEEE FP32 Cholesky (with automatic FP64 fallback) for BF16/FP16 layers; `fp32` forces FP64 math everywhere; `bf16` downcasts FP32 layers with a warning.
- **`ptq.hessian_shrinkage`**: `0.0` (off), `"auto"`, or $\lambda \in [0, 1]$. Replaces $H$ with $(1 - \lambda) H + \lambda\,\mathrm{diag}(H)$ before rotation/Cholesky without re-calibration (preserves exact channel energies and commutes with AWQ `pre_quant_scale`; ignored on `diag` since off-diagonals are 0). On `nvfp4`, `16×16` Local-Hessian scale sweeps use unshrunk blocks while shrinkage regularizes the wider `B=256`/full factorization (dual-scope). **`"auto"`** computes closed-form per-block OAS shrinkage from off-diagonal energy and `n_prompts` (stronger on noisy attention blocks, light on structured MLPs, decaying automatically with more prompts).
- **`ptq.actorder`**: `false` (sequential), `true` (global Hessian-ordered), or `"group"` (sorts scale groups while keeping on-the-fly `fit_group` active on NVFP4 / `w*a8_int8`; falls back to global on formats without `fit_group`).
- **`ptq.damp` / `block` / `carry` / `refit_channel` / `rtn_frozen`**: `damp` adds relative diagonal damping (escalated 10× on Cholesky failure); `carry: false` caps GPTQ feedback to group width; `refit_channel` applies post-quantization per-output-row rescaling (`"ls"`, `"energy"`, `"unit_gain"`); `rtn_frozen: true` rounds RTN on PTQ's frozen grid for ablations.
- **Video `frames` edge behavior (`ditquant/ptq/inputs.py`)**:
  - `empty_latent()` delegates to `build_video_latent()` only when `frames >= 2` **and** `latent_format.latent_dimensions == 3`.
  - Setting `frames >= 2` on a 2D-latent image model (Flux, SDXL, Z-Image, Krea2, MOSS) is ignored by `empty_latent()`, **except** it splits Hessian/Compare cache keys and makes `main.py plan` treat the run as video — and on 3D-VAE image models (`latent_dimensions == 3`, such as **Anima** or **Qwen-Image 1.0** using `Wan21`), it constructs a real multi-frame 5D tensor and causes slow/broken sampling.
  - Omitting `frames` on a 3D video model builds a 4D latent that ComfyUI's `fix_empty_latent_channels` unsqueezes to `T = 1` (single still frame), losing temporal calibration/evaluation (or hitting minimum-frame shape errors on strict temporal architectures).

### Resource footprint (`global` vs `sequential`)

| Mode / Tier | Accumulator VRAM (`2B` / `12B`) | Bundle disk (`2B` / `12B`) | Notes |
|---|---:|---:|---|
| `global` + `diag` | `2 MiB` / `4 MiB` | `2.1 MiB` / `3.8 MiB` (`fp32`) | Zero 2-D SYRK; always 1-pass on any GPU ≥ 6–8 GB. |
| `global` + `B=256` (`corr16`) | `0.34 GiB` / `0.63 GiB` | `136 MiB` / `250 MiB` | Always 1-pass up to 12B (`K=16384`); matches `convrot_groupsize: 256`. |
| `global` + `Full` (`corr16` / `fp32`) | `5.0 GiB` / `21.4 GiB` *(packed Triton)* | `2.3–4.6 GiB` / `10.1–20.2 GiB` | Deduplicates shared-input siblings (`q/k/v`, `gate/up`); auto-splits `-g N` when tight. |
| `sequential` (`ldlq` / `gptaq`) | `1.8–2.2 GiB` | `0` (not cached) | Cold streaming reader/writer keeps host RAM bounded (`max_ram_gb: 8`). |

Low-level storage and kernel benchmarks live in [02-architecture.md](02-architecture.md) and [ptq-optimization-benchmarks.md](ptq-optimization-benchmarks.md).
