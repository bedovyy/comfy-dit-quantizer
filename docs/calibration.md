# Calibration

Three algorithms need calibration: `gptq`, `ldlq` and `gptaq`. They decide each
weight column using the second moment of the layer's real input — the Hessian —
instead of only the weights. `rtn` needs none of this, and neither does any
config that leaves `algorithm` at its default.

Calibration runs the model on real prompts and records those moments. It needs
a ComfyUI checkout (to load the model), a text encoder, and a source
checkpoint. Nothing else in the tool does.

## One setting for ComfyUI

```bash
export COMFYUI_PATH=/opt/ComfyUI          # Windows: set COMFYUI_PATH=C:\ComfyUI
```

`--comfyui DIR` overrides it for a single run. There is no config key for it: a
machine path in a shared file is how two people calibrate against different
checkouts without noticing. The WebUI, the calibration, and `--dump-paths` all
read the same variable.

## Two modes

`calibration.mode` decides how the Hessians are collected.

| mode | what it does | time, 1.2B on a 5090 (Phase 1–3 / pre-opt `13063fc`) | int8_tensorwise + ldlq, final-step SNR (pre-opt 64p×8s, 32-sample eval) |
|---|---|---|---|
| `rtn` | no calibration: per-row scales, no second moments | **6 s** (1.2 GiB RAM, 0 MiB cache) | 14.96 dB |
| `global` (default) | one pass over the clean model, all layers at once | **28–34 s cal + 10–12 s quantize** (16–32p×4s, 4.9 GiB VRAM) · *(pre-opt `13063fc` 64p×8s: 5.3 min cal + 1.4 min quantize)* | 15.89 dB *(post-P0/P1 16–32p×4s: **16.65–16.79 dB**, PSNR 22.26–22.40, LPIPS 0.0841–0.0871)* |
| `sequential` | one pass per block, on a model that already holds the earlier quantized blocks | **~1 min** at `per_block: 1`, 4 steps (e.g. `flux2-klein-4b` 63 s, 3.9 GiB VRAM) · *(pre-opt `13063fc` 8 steps: ~26 min at `per_block: 1`)* | 14.88 dB |

Quality column above (64p×8s, 32-sample eval) is the historical pre-optimization
baseline (`≤ 13063fc`) on `anima-turbo-v1.2b` (280-layer catch-all selection);
post-optimization A/B timings, memory footprints and 16-sample multi-metric
comparisons (SNR/p10/min, LPIPS, DISTS, MS-SSIM, paired win-rates across
`anima-turbo-v1.2b`, `flux-2-klein-4b` and `krea2-turbo`) are in
[spec_docs/benchmarks.md](../spec_docs/benchmarks.md). Earlier runs on a
254-layer selection and a 16-prompt bundle landed in a different order (global
16.71, sequential 16.57, rtn 14.55) and do not carry over. Details and the
per-prompt spread are in
[spec_docs/04-ptq.md](../spec_docs/04-ptq.md#what-sequential-buys-on-32-danbooru-prompts).

**Mode comparison needs matched prompts and noise.** Every calibration prompt
uses the configured `calibration.seed` (default `39`), so a prompt's noise is
the same wherever it sits in the list and in either mode. What the modes still
differ in is how many prompts a block sees: sequential walks the list with
`(block * per_block) % len(prompts)`, so with `per_block` omitted (its default:
every prompt in the file, N) every block sees the same prompt list as global,
while with an explicit `per_block: 1` each block sees one prompt and a
global-vs-sequential gap then mixes the source of `H` with that prompt-count
difference. The measured numbers above
used the explicit `per_block: 1` arm; `spec_docs/benchmarks.md` has matched
prompt-pool comparisons on z_image and flux2 — same prompt pool, but the
per-block sample count still differs (30/25 prompts per layer for global, 1 per
block for sequential).

What the three numbers actually say, since the means hide it:

- **Global LDLQ over RTN: +0.93 dB**, median +0.75. But it wins on only 16 of 32
  prompts and the mean is carried by the tail (best prompt 31.6 vs 26.7 dB). On
  half the prompts the calibration buys nothing you would see.
- **Sequential LDLQ is RTN.** 14.88 against 14.96 mean, 14.27 against 14.32
  median; it wins 20 of 32 prompts, which is a coin toss at this sample size.
  Whatever sequential buys, it is not visible at 280 layers.
- Per-layer error disagrees with sample quality: sequential scored slightly
  better on the layers (mean SQNR 39.20 vs 39.09 dB) and worse on the samples.
  Judge a mode by what it renders — see [evaluation.md](evaluation.md) for how
  to read perceptual (`LPIPS`/`DISTS`/`MS-SSIM`), tail (`snr_p10`/`snr_min`),
  and paired win-rate metrics.

**`gptq` and `mode: global`.** On the 280-layer selection with 64 prompts, global
gptq measures 16.17 dB against 15.46 sequential — the best int8 arm measured so
far ([spec_docs/04-ptq.md](../spec_docs/04-ptq.md)). An earlier 12.79 dB figure
in this file came from a 16-prompt, 254-layer run before the current fixes and is
not comparable; it is still quoted there only as a warning. The sequential arm
was measured with an explicit `per_block: 1` (the old implicit default), so it
saw one prompt per block while global saw all 64; with the current default
(`per_block` omitted = all prompts) the two modes use the same `(prompt, seed)`
pairs and the prompt-count difference is gone.

## What each algorithm can run in

| algorithm | `mode: global` | `mode: sequential` | Hessian bundle (`global.hessian_dir`, `--calibrate-only`) |
|---|---|---|---|
| `rtn` | n/a — no calibration | n/a — no calibration | no |
| `gptq` | yes | yes | global only |
| `ldlq` | yes | yes | global only |
| `gptaq` | refused by `validate_plan`: a global pass has no delta | yes | no — sequential builds its own per block |

- `--calibrate-only` needs `calibration.global.hessian_dir` (or `--hessian-dir`)
  and `mode: global`; the bundle key covers the inputs that change the matrices
  — the source checkpoint, the base layer set and shapes (`arch`), the text
  encoder and its type, the sampling settings (`steps`, `resolution`, `cfg`,
  `seed`, `sampler`, `scheduler`, `negative`) and the prompts — so changing any of them
  writes a new file. The policy (format), the algorithm and the rules are
  not in the key: one base bundle serves every config for that model. The base
  bundle is only measured (or verified) when the config actually quantizes a
  base layer with a calibrated algorithm; a config that names a layer the base
  set leaves out (a denylisted one like `adaln_modulation`, or a named 2-D
  layer outside an indexed block) gets an overlay file with just those extras,
  and an extras-only config never measures the base bundle at all. An existing
  bundle is verified before `--calibrate-only` returns. See "The bundle cache".
- `sequential` refuses both `--calibrate-only` and
  `calibration.global.hessian_dir`.
- `gptaq` now supports `calibration.actorder` via Target-Shifted Asymmetric PTQ
  (`W* = W + alpha * W C H⁻¹`).

**`gptaq` runs only in `sequential`.** Its correction is fitted against the input
the partially quantized model produces, which exists block by block; a global
run has no delta at all, so it is refused rather than quietly becoming `gptq`.
Sequential measures its own Hessians, so `global.hessian_dir` does not apply. Each dependency stage measures its own pair in one pass on the same
quantized-side input `X_q`: `H = X_qᵀX_q` and `dXXT = (X_ref − X_q)ᵀX_q`
(paper Alg. 2, eqs. 9–11); `H` and `dXXT` are never taken from different
inputs. `X_ref` is the block's entry input, not the full-precision model's
input, so the delta covers drift *inside* the block and not the error the block
inherited from quantized upstream layers — narrower than the paper, which
measures against full-precision inputs, because keeping those for 280 layers
would take tens of GB. The reference is stored on the host in its native activation
dtype (BF16/FP16 stays 2 B/elem, FP32 stays 4 B/elem; shared inputs like Q/K/V
and gate/up share one host copy via weakrefs) and upcast to FP32 on the GPU when
forming `dXXT`, so the delta carries full single-precision digits at ~65–70% less
host RAM. Because `gptaq` solves the exact unconstrained target shift
`W* = W + alpha * W C H⁻¹` reusing GPTQ's single `U` factor (`UᵀU = H⁻¹`, zero
second Cholesky and zero `[K, K]` shift buffer when `N < K`) with per-row L2
trust capping (`min(0.35 ‖wᵢ‖₂, 0.5 · grid_step · √K)`), it supports
`calibration.actorder` and runs on the standard GPTQ loop (including on-the-fly
`w*a8` group scales). What it cannot recover is the error the
block inherited from quantized upstream layers, and a block quantized in one
stage has a zero delta (`gptaq` is then plain `gptq`); the pipeline warns in
both cases. The capture holds `per_block x steps` unique activations per block
on the host, so `calibration.max_gb` caps it and the run stops with a
clear error asking for a lower `per_block`.

**Stages are inferred, not hardcoded.** A block is quantized stage by stage so
each stage's delta is non-zero; a block quantized in one shot has a zero delta
and `gptaq` returns plain GPTQ. The stage order comes from
`ditquant/architectures/<family>.yaml` when a file exists for the source
(`anima.yaml` pins the six Anima stages), otherwise from the execution order of
the block's linear layers recorded during the native/probe pass (layers sharing
an input tensor share a stage). A one-stage block, or a block whose delta stays
zero, logs a warning. Details: [spec_docs/15-stage-inference.md](../spec_docs/15-stage-inference.md).

## Options

Everything below lives under `calibration:` and every key is optional.

| key | default | meaning |
|---|---|---|
| `mode` | `global` | `global` or `sequential`; see above. |
| `sequential.per_block` | all prompts in the resolved file (`null` = auto) | Prompts per block in sequential mode. The sample count is `blocks x per_block x steps`. Omitted or `null` uses every prompt in the file (N), so calibration costs about N times the `per_block: 1` arm. `per_block: 1` is a measured practical trade-off — results disagree by model and bit width ([spec_docs/04-ptq.md](../spec_docs/04-ptq.md#prompts-per-block-more-is-worse), [spec_docs/10-calibration-sensitivity.md](../spec_docs/10-calibration-sensitivity.md), [spec_docs/benchmarks.md](../spec_docs/benchmarks.md)). |
| `clip.path`, `clip.type` | from the checkpoint | Text encoder and its ComfyUI CLIP type, e.g. `qwen_image` or `flux2`. |
| `vae.path` | from the checkpoint | VAE, needed only by the comparison tools that render images. |
| `prompts` | bundled 64 | Text file, one prompt per line. Blank lines and `#` comments are skipped. A relative path is resolved next to the config first. |
| `max_prompts` | unset (whole file) | Use only the first N prompts of the prompt file. |
| `cfg` | `5.0` | Classifier-free guidance the activations are collected at. Above 1 the sampler runs the unconditional pass too, so every step costs a second model evaluation: a distilled checkpoint that always runs at cfg 1 should set `cfg: 1.0`. |
| `negative` | `worst quality, blurry, jittery, artifacts, distorted` | The unconditional prompt of the same run. Ignored at `cfg: 1.0`. |
| `steps` | `30` | Sampling steps during calibration. |
| `resolution` | `1024` | Calibration resolution in pixels. |
| `sampler` | `euler` | ComfyUI sampler name; an unknown one fails when the sampler is built. |
| `scheduler` | `simple` | ComfyUI scheduler name. |
| `seed` | `39` | Noise seed for every calibration prompt (the same seed for each prompt of the list). Part of the bundle key. |
| `folders` | ComfyUI's own | Folder overrides, e.g. `{diffusion: [unet]}`. |
| `global.hessian_dir` | unset | Directory of bundles (`mode: global` only; sequential refuses it): reuse the base bundle this run's settings name and its overlay for layers the config names past the base set, measure what is missing. Unset means a temporary file, deleted when the run ends. |
| `max_gb` | `8` | Host RAM cap for the accumulators when they do not fit the GPU; above it calibration refuses and points at `groups`. |
| `groups` | automatic | Number of passes, overriding the automatic split (GPU budget and host RAM). |
| `hessian_dtype` | `fp16` | Bundle storage. `fp32` doubles the file. |
| `compute_dtype` | `auto` | Precision policy for FP32 models/layers and Hessian math (`auto` \| `fp32` \| `bf16`). `auto` loads FP32 checkpoints in FP32 and keeps FP32 layers on FP32/FP64 math while running BF16/FP16 layers through IEEE FP32 (`allow_tf32=False`) Cholesky verified by a cheap $O(K^2)$ Freivalds residual check (with automatic FP64 fallback on ill-conditioned layers, and direct FP64 on A100/H100); `fp32` forces FP64 Hessian math everywhere; `bf16` downcasts FP32 models/layers to BF16 with a warning to save VRAM/RAM. ConvRot weight rotation and PTQ algorithm outputs stay in FP32 into final packing so BF16 round-trip rounding never corrupts quantized codes. |
| `damp` | `0.01` | Damping added to the Hessian diagonal. Raised automatically if the Cholesky fails. |
| `actorder` | `false` | Quantize columns in Hessian order rather than left to right. At int8 it costs about 0.4 dB on turbo and gains about 0.7 dB on base 1.0 — measure before turning it on. |
| `block` | `128` | Columns per group for GPTQ error feedback. |
| `carry` | `true` | Carry the rounding error into the next group. |
| `alpha` | `1.0` | GPTAQ correction strength; 1.0 is the exact solution of the proxy objective, the paper defines no default and the reference implementation ships 0.25. Ignored by other algorithms. |
| `refit_channel` | `false` | Post-quantization per-channel FP32 scale refit under the calibration Gram `H`: `false` (default), `true`/`ls` (least-squares `(w H wqᵀ)/(wq H wqᵀ)`), `energy` (variance-preserving `√((w H wᵀ)/(wq H wqᵀ))`), or `unit_gain` (average of `ls` and `energy`). Supported on `w3a8~w6a8`, `convrot_w4a4`, and rowwise `int8_tensorwise`. Leave `false` unless a model shows variance collapse (`var_ratio < 0.95`). |
| `input_scale` | `false` | Calibrate and store static per-layer `<layer>.input_scale` (FP32 `[1]`) for formats that support it (`nvfp4`, `float8_e4m3fn`, `float8_e5m2`; CLI `--input-scale` / `--no-input-scale`). Accepts `false`, `true`/`"max"` (`max_amax / format_max`), or a positive headroom multiplier (e.g. `1.25`). On `nvfp4` (especially short-step/distilled models), dynamic per-16 FP8 activation block scales absorb timestep spread cleanly while skipping runtime `abs+amax`, yielding **6–12% faster inference** (`1.93×–1.97×` over BF16 at `cfg=5`) with zero quality loss (`+0.10 dB` SNR, `-0.0088` LPIPS on Anima). Recorded automatically as `meta["input_amax"]` in new Hessian bundles; legacy bundles or `rtn` runs fall back to a fast amax-only pass (~0 extra VRAM). |
| `trust` | `true` | Use the trust-region path when solving with the Hessian. |
| `rtn_frozen` | `false` | Keep the round-to-nearest solution instead of letting the algorithm move it. |

## A simple config

```yaml
scale: amax
algorithm: ldlq
rules:
  - {match: [""], policy: int8_tensorwise}

calibration:
  clip: {path: qwen_3_06b_base.safetensors, type: qwen_image}
```

```bash
python quantize.py my.yaml model.safetensors out.safetensors
```

That is the whole thing: one pass over the model, then the quantization. After
Phases 1–3 optimizations, `anima-turbo-v1.2b` at 16 prompts × 4 steps (`cfg: 1.0`,
1024 px) takes **28 s to calibrate + 14 s to quantize** (~2 min total at 64
prompts × 4 steps). *(Historical pre-optimization `13063fc` timing for 64 prompts
× 8 steps at `cfg: 1.0` was 315 s + 86 s.)* At the `cfg: 5.0` default the sampler
also runs the unconditional pass, so expect roughly twice the model evaluations.

## A config that picks everything

```yaml
scale: amax
algorithm: ldlq
rules:
  - {match: ["self_attn", ".mlp"], policy: int8_tensorwise}

calibration:
  mode: sequential            # block by block, on the quantized prefix
  sequential:
    per_block: 2              # two prompts per block
  clip: {path: qwen_3_06b_base.safetensors, type: qwen_image}
  vae: {path: qwen_image_vae.safetensors}
  prompts: prompts/anima-calib.txt
  cfg: 5.0
  steps: 30
  resolution: 1024
  sampler: euler
  scheduler: simple
  max_gb: 16
  actorder: true
```

No `global:` block here on purpose: `mode: sequential` refuses `hessian_dir`,
because each block's Hessian describes the already-quantized prefix of that run
(see "The bundle cache" below — bundles are for `mode: global`). The two
mode-bound keys are nested under the mode that reads them for that reason;
`per_block` and `hessian_dir` spelled flat are still read, in configs written
before the blocks existed, but never both spellings at once.

Anything here can be overridden for one run without editing the file:

```bash
python quantize.py my.yaml model.safetensors out.safetensors \
    --mode global --per-block 1 --calib-steps 4
```

## The bundle cache

A bundle is format-independent — one calibration serves every format and every
build of that model — so a sweep should measure once. Point
`global.hessian_dir` (or `--hessian-dir`) at a directory and each run looks for
the bundle its settings name:

```bash
# first run: nothing matches, so it measures and keeps the bundle
python quantize.py w4a4.yaml model.safetensors out-w4a4.safetensors \
    --hessian-dir hessians/

# later runs: same model, same calibration settings, no re-measurement
python quantize.py w4a8.yaml model.safetensors out-asym_w4a8_int8.safetensors \
    --hessian-dir hessians/
```

The second run reads the file the first one wrote, because nothing that changes
the matrices changed. Change `steps`, `resolution`, `cfg`, `seed`, `sampler`,
`scheduler`, `negative`, `prompts` or `clip` (its file or its `type`), or the
source checkpoint, and the prompt-keyed name changes with them:
the run measures a new bundle beside the old one rather than reusing a stale
one. `damp`, `max_gb` and `groups` are not in the name — they change how the
numbers are used, not the numbers — so tuning them is free.

Adding prompts to a set does not cost a full re-measurement. H is a sum over
prompts, so a run also keeps a **cumulative** bundle beside the prompt-keyed
one: `<model>-<settings_key>[-x<extras>]-cum.safetensors`, where `settings_key`
is the file name's hash with the prompts left out. Its manifest records the
per-prompt hashes it covers (`prompt_hashes`; `prompts` hashes that list
instead of the prompt texts). The lookup order is:

1. the prompt-keyed bundle, if it exists — unchanged behaviour;
2. the cumulative bundle, when its `prompt_hashes` are a multiset subset of
   this run's prompts: only the missing prompts are sampled (every prompt uses
   the configured `seed`, so its H does not depend on its place in the list)
   and the same file is rewritten; a run whose
   prompts are all covered reuses it without measuring;
3. otherwise the run sums the existing bundles whose `prompt_hashes` cover
   disjoint parts of this run's prompts — greedy, largest first; a legacy
   prompt-keyed bundle without `prompt_hashes` counts only when its prompt
   list is a prefix of this run's — and samples only what is still missing.
   A run whose prompts
   two existing bundles cover completely measures nothing and just writes the
   sum to the cumulative path;
4. when a cumulative bundle exists but covers prompts this run does not ask
   for, its H has terms the run cannot use (nothing can be subtracted back
   out of a sum), so the cumulative file is left alone: the run sums whatever
   exact bundles cover disjoint parts (as in 3) and writes the result to a
   prompt-keyed bundle.

The prompt-keyed bundles are never rewritten. Because every prompt is
calibrated with the same configured seed, a subset measured alone, appended
or summed from another bundle gives the same H a single run over the combined
list would give (the prompt list only decides which prompts are in the sum).
Keep a cumulative bundle in
fp32 (`hessian_dtype: fp32`, twice the disk): an fp16 master is re-rounded on
every extension and the error grows with the square root of the number of
adds; an extension that re-saves an fp16 master says so. A merge reads and sums
1-D packed lower triangles directly (`~2 × ΣK²` bytes instead of `4 × ΣK²`
dense), avoiding dense `K × K` unpacking on host RAM.

The bundle holds the **base set**: every layer a config can ask for without
naming a denylisted one (`selection.rejected`: 2-D, inside a block, N >= 8, not
denylisted — 280 layers on Anima). The base set's own hash (`arch`) is in the
key too, so a code change that alters the default rules — or a checkpoint
whose layer shapes moved — lands on a new file while the old one stays where it
is. The config's rules, policy and algorithm are not part of the key, so any
config on that model reads the same base bundle. A config that asks for a layer
the base set leaves out — a denylisted one it names (`adaln_modulation`, say),
or a named 2-D layer outside an indexed block — also gets an **overlay**: a
second file `<model>-<key>-x<extras>.safetensors` with just those extra layers,
measured once and looked up first. The base file is never copied or rewritten.

Only what the config needs is measured or checked: a config whose calibrated
rules all end up `rtn` or `keep` calibrates nothing, and an extras-only config
measures its overlay without touching the base bundle. A layer in the base set
that the loaded model runs as something other than a linear (an embedding or a
table with a 2-D weight) is recorded as `nonlinear` in the bundle and stays at
plain precision; it never costs a calibration pass. Likewise, if a conditional
or dormant branch receives **0 tokens** during calibration while other layers
capture activations normally, it is recorded under `unseen` in the bundle
metadata with a warning and automatically preserved in original precision rather
than aborting the run (if *every* hooked layer receives 0 tokens, calibration
still fails fast). If every target is
non-linear the bundle holds no Hessians, only that record. The check needs the
loaded model: a plain `rtn` run loads no model and reads no bundle, so it does
not filter non-linear layers.

When a rule selects `scale: mse`, data-free `rtn` minimizes unweighted L2 error
over 25 clipping ratios (`0.40..1.00`), while calibrated `ldlq`/`gptq` minimizes
exact post-feedback diagonal-weighted MSE (`D_jj = L_jj²` for LDLQ, `1/U_jj²`
for GPTQ) derived directly from the Cholesky state at zero extra `[K, K]` VRAM.

Measuring without quantizing is the same command:

```bash
python quantize.py w4a4.yaml model.safetensors --calibrate-only --hessian-dir hessians/
```

`--calibrate-only` needs a `hessian_dir` and writes nothing else: the base
bundle when the config needs it and it is missing, the overlay when the config
names extras. A bundle that already exists is verified, not silently accepted.
`--mode sequential` refuses one: it measures each block against the
already-quantized prefix, so its Hessians describe that run and nothing else.

## What it costs

| | |
|---|---|
| time | On a 5090 at 1024 px (`cfg: 1.0`): **~34 s cal + ~10–12 s quantize** for `anima-turbo-v1.2b` (16–32p×4s global with shared-input Cholesky caching; ~1.5 min at 64p×4s), **~63 s** for `flux-2-klein-4b` sequential (`per_block: 1`, 4 steps, DynamicVRAM), and **~183 s cal + ~91 s quantize** for 24.8 GiB `krea2-turbo` (8p×4s global, `-g 4`). *(Pre-optimization `13063fc` timings for 1.2B at 64p×8s were ~5 min global and ~26 min sequential at `per_block: 1`.)* Sequential with `per_block` omitted (all N prompts per block) scales by ~N×. Global scales with `prompts x steps x resolution`, sequential with `blocks x per_block x steps x resolution`; `cfg` above 1 roughly doubles the model evaluations per step, since the unconditional pass runs too. An overlay costs one more global pass for its extras. |
| disk | the bundle is one lower-triangular matrix per unique canonical input (`~in_features²` bytes at `hessian_dtype: fp16`, `~2 × in_features²` at `fp32`). Shared-input layers (`q/k/v_proj`, `gate/up`) are stored once on disk and referenced via `aliases` in the manifest, cutting Anima's bundle from 2.6 → **2.3 GB** (`fp16`) and 5.2 → **4.6 GB** (`fp32`). Each distinct set of calibration settings keeps its own file — the prompt-keyed one and, once prompts are added to a set, one cumulative file (`-cum`) beside it, whatever the prompt count. An overlay adds only its extras (Anima's 168 adaLN layers: ~0.36 GB). |
| RAM | Output checkpoints stream straight to disk via `StreamingSafetensorsWriter` (pre-reserved padded header + bounded background writer thread, atomic rename on finish), and `Source`/`Bundle` use `ColdSafetensorsReader` (offset reads + `POSIX_FADV_DONTNEED`, plus `comfy_aimdo.host_buffer.read_file_to_device(..., mark_cold=True)` or a single reusable pinned staging buffer on CUDA) so neither the source checkpoint, the Hessian bundle, nor the output checkpoint accumulates in Host RAM or Linux page cache. Global calibration calls `finish_packed()` layer by layer straight from GPU to compact 1-D lower triangles (`~1 × ΣK²` bytes in fp16, `~2 × ΣK²` in fp32), and GPU `Bundle.get_on_device()` unpacks directly on CUDA without caching the CPU int64 `_lower_index` table. In sequential GPTAQ mode, `NativeCapture` keeps activations in their native dtype (BF16/FP16 stays 2 B/elem; FP32 stays 4 B/elem) and deduplicates shared inputs (Q/K/V, gate/up), cutting capture RAM by ~65–70% with bit-exact deltas. `max_gb` (8 by default) caps host accumulators and `NativeCapture`. |
| VRAM | Entry points configure `PYTORCH_CUDA_ALLOC_CONF=backend:cudaMallocAsync` before importing torch (unless already configured) so `comfy-aimdo` sees freed VRAM directly. In calibration, Triton packed lower-triangle SYRK stores only the lower-triangular `128×128` tiles (`~2 × K²` bytes instead of `4 × K²`) with zero temporary FP32 activation cast for BF16/FP16 inputs (FP32 activations preserve IEEE FP32 under `compute_dtype: auto`/`fp32`), Copy-on-Divergence shared-input deduplication shares one accumulator across layers receiving the same activation (Q/K/V, gate/up), and attached hooks set ref-counted `comfy_force_forward = True` so ComfyUI's `CombinedLinear`/`linear_input_act` fast paths never bypass forward hooks. Forward pre-hooks pause ComfyUI's `comfy.model_prefetch.malloc_graph` around hook allocations so architectures using `malloc_graph_scope()` (e.g. Krea2, Flux3, Qwen-Image-2.1) stay safe under `cudaMallocAsync`. The accumulators live on the GPU when they fit `hooks.gpu_budget` (`hooks._free_vram()` counts PyTorch's cached-but-inactive blocks and evictable `comfy-aimdo` VBAR pages via `vbars_analyze()` so passes 2..N of multi-pass DynamicVRAM calibration stay on GPU; `ComfyEnv.unload()` clears aimdo cast buffers, prefetch queues, dynamic pin flags and VBAR watermark limits between phases). Sequential mode enables DynamicVRAM for standard (BF16/FP16/FP32) checkpoints too by replacing `module.weight` and invalidating VBAR/pinned caches instead of mutating read-only safetensors mmaps in place (already-quantized `--requantize` runs keep `dynamic=False`). The text encoder is unloaded after the prompts are encoded. In Phase 1, flip-Cholesky with in-place `solve_triangular` + IEEE FP32 Freivalds residual verification (`allow_tf32=False`) and 1-entry shared-input Cholesky caching (grouping siblings consecutively and freeing immediately after the group finishes) keeps peak quantization VRAM around `1.5–1.6 GiB` PyTorch (`2.46 GiB` total GPU on Anima `K=8192`), fitting 16 GB VRAM / 32 GB RAM machines comfortably even at `K=16384`. |

Without `hessian_dir` the bundle goes to a temporary directory and is deleted
when the run ends: fine for a one-off, wasteful for a sweep.

## What a bundle is

One safetensors file named `<model hash>-<key>.safetensors` (an overlay adds
`-x<extras hash>`; a cumulative bundle adds `-cum` and names the prompt-free
`settings_key` instead of `key`): the lower triangles of the Hessians as
tensors, and the
record below as JSON in `__metadata__["ditquant"]` — the same place a quantized
checkpoint keeps its own record. The key is a hash of the settings that change
the matrices, so the file name is the cache lookup, and the record is what a
run checks before using a single matrix.

A Hessian describes one model's activations; the wrong one produces finite
numbers, a successful build and a worse model, so nothing about it looks like an
error.

| field | checked how |
|---|---|
| `source.sha256_16` | hash of the checkpoint's bytes, so a renamed copy still matches — **error** if it is a different model |
| `arch` | hash of the base layer names and shapes — **in the key** and checked: a changed shape or a changed base-set definition is another file; a mismatch is an **error** |
| `extras`, `base_key` | overlay only, both required: hash of the extra layer set and the base bundle it was measured for — **error** if either is missing or differs |
| `layers` | every layer the config quantizes must be present — **error**, naming the first one missing |
| `nonlinear` | base layers the model runs as something other than a linear; they stay plain and are not expected to have a Hessian |
| `unseen` | optional list of hooked layers that received 0 tokens during calibration (dormant branches); they are omitted from `H` and automatically kept in original precision |
| `input_amax` | optional map (`layer -> float`) of calibrated maximum input activation magnitudes recorded alongside `H`; reused by `calibration.input_scale` with zero recalibration |
| `clip` | name, size, hash and `type` of the text encoder — **error** if the config names another |
| `steps`, `resolution`, `cfg`, `seed`, `sampler`, `scheduler`, `negative`, `prompts` | **note** only: they are part of the key, so a mismatch means the file was renamed or edited |
| `compute_dtype` | non-`auto` values (`fp32`, `bf16`) are part of the key so FP32 vs BF16 calibration runs do not collide |
| `prompt_hashes` | cumulative bundles only: the per-prompt hashes the H sums over — checked as a multiset subset of the run's prompts (**error** if the bundle covers prompts the run does not ask for); `prompts` then hashes that list, not the prompt texts |
| `aliases` | optional map (`alias_layer -> canonical_owner`) written by `save_bundle` when shared-input layers share identical packed storage; `Bundle` resolves aliases transparently and Phase 1 reuses their Cholesky factor |
| `damp`, `mode`, `attention`, `n_prompts`, `version`, `created`, `dtype`, `layout` | recorded, not compared |

A base bundle holds more layers than most configs quantize; that is expected
and not a warning. `tools/inspect_bundle.py` prints the record without
importing torch.

## Prompts

The bundled set is 64 natural-language captions. What the file's length costs
depends on `per_block`:

- With an explicit `per_block`, the file length is free: the sample count is
  `blocks x per_block x steps` and the file only decides which prompts get
  drawn, so a longer file buys diversity at no extra cost (which is why 64
  ship).
- With `per_block` omitted (the default, all prompts in the file), the file
  length *is* `per_block`: every block sees the whole file, so calibration
  costs about N times the `per_block: 1` arm — and GPTAQ runs that pass once
  per stage, so it costs more still. A 64-prompt file is 64x the one-prompt
  arm.

Raising `per_block` averages the Hessian over more prompts than any single one
actually has, and at w4a4 it measured worse at every step (1 > 4 > 8 prompts
per block). At int8 on base 1.0 it went the other way, +0.8 dB at
`per_block: 4`. The results disagree by model and bit width, so `per_block: 1`
is kept as an explicit practical trade-off in the sequential presets
([spec_docs/04-ptq.md](../spec_docs/04-ptq.md#prompts-per-block-more-is-worse),
[spec_docs/10-calibration-sensitivity.md](../spec_docs/10-calibration-sensitivity.md),
[spec_docs/benchmarks.md](../spec_docs/benchmarks.md)); the default is every
prompt in the file.
