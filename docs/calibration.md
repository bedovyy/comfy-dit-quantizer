# Calibration

Calibration runs the model on real prompts inside ComfyUI to measure layer
input activations. It is triggered when a config uses:

- a **Hessian PTQ algorithm** (`gptq`, `ldlq`, `gptaq`) — collects second
  moments `H = XᵀX` (plus per-stage deltas for `gptaq`);
- **NVFP4 AWQ-Lite** (`rules[].options.awq: true`) — collects lightweight
  per-channel activation stats and token subsamples at **0 Hessian VRAM**
  (works with both `rtn` and `gptq`/`ldlq`/`gptaq`);
- **static `input_scale`** (`rules[].options.input_scale: true | "max" | <float>`
  on `nvfp4` or `float8_*`) — reuses activation `amax` from the Hessian bundle
  or AWQ pass when present, or runs a fast amax-only pass at **0 Hessian VRAM**.

A plain `rtn` config without `awq` or `input_scale` needs none of this and
never loads ComfyUI. For quick-start configs, root keys, rules, and per-format
options, see [config.md](config.md).

## One setting for ComfyUI

```bash
export COMFYUI_PATH=/opt/ComfyUI          # Windows: set COMFYUI_PATH=C:\ComfyUI
```

`--comfyui DIR` overrides it for a single run. There is no config key for it: a
machine path in a shared file is how two people calibrate against different
checkouts without noticing. The WebUI, the calibration, and `--dump-paths` all
read the same variable.

## Two modes

`calibration.mode` decides how calibration passes run.

| mode | what it does | typical time on RTX 5090 | when to use |
|---|---|---|---|
| `rtn` | no Hessian calibration: weight scales only | **~6 s** (`anima-turbo-1.2b`, 1.2 GiB RAM) | fastest build; baseline or NVFP4 4/6 + `input_scale` / AWQ-Lite |
| `global` *(default)* | one pass over the clean model, all layers at once | **28–34 s cal + 10–12 s quantize** (`anima-turbo-1.2b`, 16–32p×4s, 4.9 GiB VRAM) | default for `ldlq` / `gptq`; supports reusable Hessian bundles |
| `sequential` | one pass per block, on a model holding earlier quantized blocks | **~63 s** (`flux-2-klein-4b`, `per_block: 1`, 4 steps, 3.9 GiB VRAM) | required for `gptaq`; helpful on sensitive models when block-to-block drift matters |

Multi-metric quality comparisons (SNR/p10/min, PSNR, MS-SSIM, LPIPS, DISTS,
paired win-rates) across `anima-turbo-1.2b`, `flux-2-klein-4b`, and
`krea2-turbo` — as well as historical pre-optimization baselines — live in
[spec_docs/benchmarks.md](../spec_docs/benchmarks.md) and
[spec_docs/04-ptq.md](../spec_docs/04-ptq.md). See
[evaluation.md](evaluation.md) for how to interpret perceptual and tail metrics.

**Mode comparison needs matched prompts and noise.** Every calibration prompt
uses the configured `calibration.seed` (default `39`), so a prompt's noise is
the same wherever it sits in the list and in either mode. Sequential walks the
prompt list with `(block * per_block) % len(prompts)`: omitting
`sequential.per_block` (`null`, auto) runs every prompt in the file on every
block, whereas setting `per_block: 1` runs one prompt per block at a fraction
of the time.

## What each algorithm can run in

| algorithm | `mode: global` | `mode: sequential` | Hessian bundle (`global.hessian_dir`, `--calibrate-only`) |
|---|---|---|---|
| `rtn` | n/a (no Hessian; runs 0-Hessian pass only if `options.awq` or `options.input_scale` is set) | optional (skips Hessian; runs block pass only if `options.awq` / `options.input_scale` is set) | no |
| `gptq` | yes | yes | global only |
| `ldlq` | yes | yes | global only |
| `gptaq` | refused by `validate_plan`: a global pass has no delta | yes | no — sequential builds its own per block |

- `--calibrate-only` needs `calibration.global.hessian_dir` (or `--hessian-dir`)
  and `mode: global`; the bundle key covers the inputs that change the matrices
  — the source checkpoint, the base layer set and shapes (`arch`), the text
  encoder and its type, the sampling settings (`steps`, `resolution`, `cfg`,
  `seed`, `sampler`, `scheduler`, `negative`) and the prompts — so changing any
  of them writes a new file. The policy (format), the algorithm and the rules are
  not in the key: one base bundle serves every config for that model.
- `sequential` refuses both `--calibrate-only` and
  `calibration.global.hessian_dir`.
- `gptaq` supports `calibration.ptq.actorder` via Target-Shifted Asymmetric PTQ
  (`W* = W + alpha * W C H⁻¹`).

**`gptaq` runs only in `sequential`.** Its correction is fitted against the input
the partially quantized model produces, which exists block by block; a global
run has no delta at all, so it is refused rather than quietly becoming `gptq`.
Each dependency stage measures its own pair in one pass on the same
quantized-side input `X_q`: `H = X_qᵀX_q` and `dXXT = (X_ref − X_q)ᵀX_q`
(paper Alg. 2, eqs. 9–11). `X_ref` is the block's entry input (covering drift
*inside* the block), stored on the host in its native activation dtype with
shared-input deduplication (~65–70% less host RAM) and upcast to FP32 on the
GPU when forming `dXXT`. `gptaq` solves `W* = W + alpha * W C H⁻¹` reusing
GPTQ's single `U` factor (`UᵀU = H⁻¹`) with per-row L2 trust capping
(`min(0.35 ‖wᵢ‖₂, 0.5 · grid_step · √K)`). `calibration.max_gb` caps host
capture RAM and stops cleanly asking for a lower `sequential.per_block` if
exceeded.

**Stages are inferred, not hardcoded.** The stage order comes from
`ditquant/architectures/<family>.yaml` when a file exists for the source
(`anima.yaml` pins the six Anima stages), otherwise from the execution order of
the block's linear layers recorded during the native/probe pass (layers sharing
an input tensor share a stage). A one-stage block, or a block whose delta stays
zero, logs a warning. Details: [spec_docs/15-stage-inference.md](../spec_docs/15-stage-inference.md).

## Schema at a glance

Everything below lives under `calibration:` and every key is optional. Role-specific
keys live strictly inside their own sub-block (`global:`, `sequential:`, `ptq:`,
`gptaq:`, `awq:`) so it is immediately clear which phase reads each option.

```yaml
calibration:
  # Common sampling & environment (shared by global, sequential, AWQ, input_scale)
  mode: global                  # global (default) | sequential
  prompts: null                 # null (bundled 64) | path to text file (1 prompt/line)
  max_prompts: null             # null (whole file) | int >= 1
  steps: 30                     # int >= 1 — sampling steps
  resolution: 1024              # int >= 16 — calibration resolution in px
  cfg: 5.0                      # float >= 0 — set 1.0 for distilled/turbo models
  sampler: euler                # ComfyUI sampler name
  scheduler: simple             # ComfyUI scheduler name
  negative: "worst quality, blurry, jittery, artifacts, distorted"  # ignored at cfg: 1.0
  seed: 39                      # int >= 0 — noise seed per prompt (in bundle key)
  clip:                         # optional; omit if checkpoint embeds its text encoder
    path: qwen_3_06b_base.safetensors
    type: qwen_image            # ComfyUI CLIP type (default: stable_diffusion)
  vae:                          # optional; used by image comparison tools
    path: qwen_image_vae.safetensors
  folders: {}                   # optional ComfyUI folder overrides, e.g. {diffusion: [unet]}
  max_gb: 8                     # float — host RAM cap (GiB) for CPU accumulators / NativeCapture
  compute_dtype: auto           # auto (default) | fp32 | bf16

  # (1) mode: global only (1-pass Hessian collection & bundle cache)
  global:
    hessian_dir: null           # null (temp dir) | cache directory path (--hessian-dir)
    hessian_dtype: fp16         # fp16 (default) | fp32 (--hessian-dtype)
    groups: null                # null (auto split) | int >= 1 (-g / --calibration-groups)

  # (2) mode: sequential only (block-by-block calibration)
  sequential:
    per_block: null             # null (all prompts, auto) | int >= 1 (--per-block)

  # (3) PTQ algorithms (gptq / ldlq / gptaq; rtn_frozen is for RTN comparison)
  ptq:
    damp: 0.01                  # float >= 0 — Hessian diagonal damping
    actorder: false             # false (default) | true (--actorder / --no-actorder)
    block: 128                  # int >= 1 — GPTQ/GPTAQ column block width
    carry: true                 # true (exact GPTQ) | false (block-local)
    refit_channel: false        # false | true ("ls") | "ls" | "energy" | "unit_gain"
    rtn_frozen: false           # false | true (round on PTQ's frozen grid without feedback)

  # (4) algorithm: gptaq only
  gptaq:
    alpha: 1.0                  # float >= 0 — asymmetric correction strength
    trust: true                 # true (per-row L2 trust cap) | false

  # (5) NVFP4 AWQ-Lite tuning (only read when a rule sets options.awq: true)
  awq:
    alpha_step: 0.1             # float in (0, 1] — alpha grid step across [0.0..1.0]
    tokens_per_step: 128        # int >= 1 — strided tokens kept per forward call
    max_calls: 16               # int >= 1 — max reservoir-sampled forward calls per layer
```

An inactive mode block (`sequential:` under `mode: global`) is ignored, so a
single config can be switched via `--mode` (note that `mode: sequential` still
refuses a non-empty `global.hessian_dir` because sequential never reuses bundles).

## Options reference

### Common sampling & environment

| key | default | meaning |
|---|---|---|
| `mode` | `global` | `global` or `sequential`; see "Two modes" above. |
| `clip.path`, `clip.type` | from checkpoint | Text encoder and its ComfyUI CLIP type, e.g. `qwen_image` or `flux2`. |
| `vae.path` | from checkpoint | VAE, needed only by the comparison tools that render images. |
| `prompts` | bundled 64 | Text file, one prompt per line. Blank lines and `#` comments are skipped. A relative path is resolved next to the config first. |
| `max_prompts` | unset (whole file) | Use only the first N prompts of the prompt file. |
| `cfg` | `5.0` | Classifier-free guidance used during sampling. Above 1 runs the unconditional pass too (2× evaluations); distilled/turbo checkpoints should set `cfg: 1.0`. |
| `negative` | `worst quality, blurry, jittery, artifacts, distorted` | Unconditional prompt; ignored at `cfg: 1.0`. |
| `steps` | `30` | Sampling steps during calibration. |
| `resolution` | `1024` | Calibration resolution in pixels. |
| `sampler` | `euler` | ComfyUI sampler name; an unknown name fails when the sampler is built. |
| `scheduler` | `simple` | ComfyUI scheduler name. |
| `seed` | `39` | Noise seed for every calibration prompt (same seed for each prompt). Part of the bundle key. |
| `folders` | ComfyUI's own | Folder overrides, e.g. `{diffusion: [unet]}`. |
| `max_gb` | `8` | Host RAM cap (GiB) for CPU accumulators and GPTAQ `NativeCapture`; above it calibration stops and suggests `global.groups` or lower `sequential.per_block`. |
| `compute_dtype` | `auto` | Precision policy for FP32 models/layers and Hessian math (`auto` \| `fp32` \| `bf16`). `auto` keeps FP32 checkpoints/layers in FP32/FP64 while running BF16/FP16 layers through IEEE FP32 (`allow_tf32=False`) Cholesky verified by a cheap $O(K^2)$ Freivalds residual check (automatic FP64 fallback on ill-conditioned layers, direct FP64 on A100/H100); `fp32` forces FP64 Hessian math everywhere; `bf16` downcasts FP32 models/layers to BF16 with a warning. ConvRot rotation and PTQ outputs stay in FP32 into final packing. |

### `calibration.global` (`mode: global` only)

| key | default | meaning |
|---|---|---|
| `global.hessian_dir` | unset | Directory of calibration bundles (`--hessian-dir`; refused by `mode: sequential`): reuses matching base/overlay/cumulative bundles and writes missing ones. Unset uses a temporary directory deleted on exit. |
| `global.hessian_dtype` | `fp16` | Bundle storage dtype (`fp16` or `fp32`; `--hessian-dtype`). `fp32` doubles bundle disk size; recommended when extending cumulative bundles repeatedly. |
| `global.groups` | auto | Number of calibration passes (`-g` / `--calibration-groups`), overriding automatic GPU-budget / host-RAM pass splitting. |

### `calibration.sequential` (`mode: sequential` only)

| key | default | meaning |
|---|---|---|
| `sequential.per_block` | `null` (all prompts) | Prompts per block in sequential mode (`--per-block`). Sample count is `blocks × per_block × steps`. `null` uses every prompt in the file; `1` is the practical trade-off used in sequential presets (see "Prompts" below). |

### `calibration.ptq` (PTQ algorithms)

| key | default | meaning |
|---|---|---|
| `ptq.damp` | `0.01` | Relative damping added to the Hessian diagonal. Raised automatically in 10× steps if Cholesky fails. |
| `ptq.actorder` | `false` | Quantize columns in Hessian diagonal order rather than left to right (`--actorder` / `--no-actorder`). Measure per model before enabling (helps on some base checkpoints, hurts on some turbo checkpoints; disables on-the-fly per-group refit on `nvfp4`/`w*a8`). |
| `ptq.block` | `128` | Column block size for GPTQ/GPTAQ error feedback. |
| `ptq.carry` | `true` | Carry rounding error across blocks (exact GPTQ). Setting `false` runs block-local feedback and caps `block` at the format's group size. |
| `ptq.refit_channel` | `false` | Post-quantization per-channel FP32 scale refit under `H`: `false` (default), `true`/`ls` (least-squares), `energy` (variance-preserving), or `unit_gain`. Supported on `w3a8~w6a8`, `convrot_w4a4`, and rowwise `int8_tensorwise`. Leave `false` unless a model shows variance collapse (`var_ratio < 0.95`). |
| `ptq.rtn_frozen` | `false` | Round `rtn` on the same frozen grid that PTQ uses (no feedback), for apples-to-apples RTN-vs-PTQ ablations. |

### `calibration.gptaq` (`algorithm: gptaq` only)

| key | default | meaning |
|---|---|---|
| `gptaq.alpha` | `1.0` | Asymmetric correction strength; `1.0` is the exact proxy optimum (reference implementation ships `0.25`). Ignored by other algorithms. |
| `gptaq.trust` | `true` | Per-row L2 trust-region cap on the asymmetric weight shift. |

### `calibration.awq` (when a rule sets `options.awq: true` on `nvfp4`)

| key | default | meaning |
|---|---|---|
| `awq.alpha_step` | `0.1` | Grid step across `alpha ∈ [0.0, 1.0]` when searching `pre_quant_scale` under true W4A4 NVFP4 output MSE (`0.1` evaluates 11 candidates). |
| `awq.tokens_per_step` | `128` | Maximum strided tokens retained per forward call for the W4A4 MSE search. |
| `awq.max_calls` | `16` | Maximum forward calls retained per layer (deterministic reservoir sampling across calls so all prompts and denoising timesteps are represented evenly, bounding host RAM to `~1–2 GiB`). |

> Format-specific activation switches (`options.input_scale` on `nvfp4`/`float8_*`,
> `options.awq` on `nvfp4`) are configured per rule under `rules[].options` —
> see [config.md](config.md#per-format-options) and [config.md](config.md#quick-start)
> for examples. Common calibration flags can override a config for one run:
>
> ```bash
> python main.py quantize my.yaml model.safetensors out.safetensors \
>     --mode global --calib-steps 4 --hessian-dir output/hessians/
> ```

## The bundle cache

A bundle is format-independent — one calibration serves every format and every
build of that model — so a sweep should measure once. Point
`calibration.global.hessian_dir` (or `--hessian-dir`) at a directory and each
run looks for the bundle its settings name:

```bash
# first run: nothing matches, so it measures and keeps the bundle
python main.py quantize w4a4.yaml model.safetensors out-w4a4.safetensors \
    --hessian-dir output/hessians/

# later runs: same model, same calibration settings, no re-measurement
python main.py quantize w4a8.yaml model.safetensors out-asym_w4a8_int8.safetensors \
    --hessian-dir output/hessians/
```

The second run reads the file the first one wrote, because nothing that changes
the matrices changed. Change `steps`, `resolution`, `cfg`, `seed`, `sampler`,
`scheduler`, `negative`, `prompts` or `clip` (its file or its `type`), or the
source checkpoint, and the prompt-keyed name changes with them:
the run measures a new bundle beside the old one rather than reusing a stale
one. `ptq.damp`, `max_gb` and `global.groups` are not in the name — they change
how the numbers are used, not the numbers — so tuning them is free.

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
   and the same file is rewritten; a run whose prompts are all covered reuses it
   without measuring;
3. otherwise the run sums the existing bundles whose `prompt_hashes` cover
   disjoint parts of this run's prompts — greedy, largest first — and samples
   only what is still missing;
4. when a cumulative bundle exists but covers prompts this run does not ask
   for, its H has terms the run cannot use (nothing can be subtracted back
   out of a sum), so the cumulative file is left alone: the run sums whatever
   exact bundles cover disjoint parts (as in 3) and writes the result to a
   prompt-keyed bundle.

Keep a cumulative bundle in fp32 (`global.hessian_dtype: fp32`, twice the disk):
an fp16 master is re-rounded on every extension and the error grows with the
square root of the number of adds; an extension that re-saves an fp16 master
says so. A merge reads and sums 1-D packed lower triangles directly
(`~2 × ΣK²` bytes instead of `4 × ΣK²` dense), avoiding dense `K × K` unpacking
on host RAM.

The bundle holds the **base set**: every layer a config can ask for without
naming a denylisted one (`selection.rejected`: 2-D, inside a block, N >= 8, not
denylisted — 280 layers on Anima). A config that asks for a layer the base set
leaves out — a denylisted one it names (`adaln_modulation`, say), or a named
2-D layer outside an indexed block — also gets an **overlay**: a second file
`<model>-<key>-x<extras>.safetensors` with just those extra layers, measured
once and looked up first. The base file is never copied or rewritten.

Only what the config needs is measured or checked: a config whose calibrated
rules all end up `rtn` or `keep` calibrates nothing, and an extras-only config
measures its overlay without touching the base bundle. Non-linear 2-D modules
(embeddings/tables) are recorded as `nonlinear` and stay plain. Likewise, if a
conditional or dormant branch receives **0 tokens** during calibration while
other layers capture activations normally, it is recorded under `unseen` in the
bundle metadata with a warning and automatically preserved in original
precision rather than aborting the run (if *every* hooked layer receives 0
tokens, calibration still fails fast).

When a rule selects `scale: mse`, data-free `rtn` minimizes unweighted L2 error
over 25 clipping ratios (`0.40..1.00`), while calibrated `ldlq`/`gptq` minimizes
exact post-feedback diagonal-weighted MSE (`D_jj = L_jj²` for LDLQ, `1/U_jj²`
for GPTQ) derived directly from the Cholesky state at zero extra `[K, K]` VRAM.

Measuring without quantizing is the same command:

```bash
python main.py quantize w4a4.yaml model.safetensors --calibrate-only --hessian-dir output/hessians/
```

`--calibrate-only` needs `global.hessian_dir` (or `--hessian-dir`) and writes
nothing else. `--mode sequential` refuses it.

## What it costs

| | |
|---|---|
| time | On RTX 5090 at 1024 px (`cfg: 1.0`): **~34 s cal + ~10–12 s quantize** for `anima-turbo-v1.2b` (16–32p×4s global; ~1.5 min at 64p×4s), **~19 s total** for 0-Hessian NVFP4 AWQ-Lite RTN (`13 s` AWQ collect + `6 s` quantize), **~63 s** for `flux-2-klein-4b` sequential (`per_block: 1`, 4 steps), and **~183 s cal + ~91 s quantize** for 24.8 GiB `krea2-turbo` (8p×4s global, `-g 4`). `cfg > 1` roughly doubles model evaluations per step; sequential scales linearly with `blocks × per_block × steps`. |
| disk | The bundle is one lower-triangular matrix per unique canonical input (`~in_features²` bytes at `fp16`, `~2 × in_features²` at `fp32`). Shared-input layers (`q/k/v_proj`, `gate/up`) are stored once on disk and referenced via `aliases` in the manifest, cutting Anima's bundle from 2.6 → **2.3 GB** (`fp16`) and 5.2 → **4.6 GB** (`fp32`). |
| RAM | Output checkpoints stream straight to disk via `StreamingSafetensorsWriter`, and `Source`/`Bundle` use `ColdSafetensorsReader` (`POSIX_FADV_DONTNEED` + `comfy_aimdo` / pinned staging DMA) so neither input, bundle, nor output accumulates in Host RAM or page cache. Global calibration writes 1-D packed lower triangles (`~1×ΣK²` fp16, `~2×ΣK²` fp32). Sequential GPTAQ `NativeCapture` keeps native activation dtype and deduplicates shared inputs (~65–70% less RAM). `AWQCollector` holds at most `max_calls × tokens_per_step × K × 2 B` (~1–2 GiB) and frees each layer's subsample immediately after quantizing it. |
| VRAM | Entry points configure `PYTORCH_CUDA_ALLOC_CONF=backend:cudaMallocAsync` before importing torch (unless already set) so `comfy-aimdo` sees freed VRAM directly. Calibration uses Triton packed lower-triangle SYRK (`~2×K²` bytes), Copy-on-Divergence shared-input deduplication, ref-counted `comfy_force_forward = True`, and `pause_malloc_graph` around hook allocations (safe for Krea2 / Flux3 / Qwen-Image-2.1). `hooks._free_vram()` counts evictable VBAR pages (`vbars_analyze()`) so multi-pass DynamicVRAM stays on GPU. Sequential mode enables DynamicVRAM for standard checkpoints via `install_quantized_weight`. Phase 1 flip-Cholesky + IEEE FP32 Freivalds check + 1-entry sibling Cholesky cache keeps peak quantization VRAM around `1.5–1.6 GiB` PyTorch (`2.46 GiB` total GPU on Anima `K=8192`), fitting 16 GB VRAM / 32 GB RAM machines comfortably even at `K=16384`. |

Without `global.hessian_dir` the bundle goes to a temporary directory and is
deleted when the run ends: fine for a one-off, wasteful for a sweep.

## What a bundle is

One safetensors file named `<model hash>-<key>.safetensors` (an overlay adds
`-x<extras hash>`; a cumulative bundle adds `-cum` and names the prompt-free
`settings_key` instead of `key`): the lower triangles of the Hessians as
tensors, and the record below as JSON in `__metadata__["ditquant"]`.

| field | checked how |
|---|---|
| `source.sha256_16` | hash of the checkpoint's bytes, so a renamed copy still matches — **error** if it is a different model |
| `arch` | hash of the base layer names and shapes — **in the key** and checked; mismatch is an **error** |
| `extras`, `base_key` | overlay only, both required — **error** if either is missing or differs |
| `layers` | every layer the config quantizes must be present — **error**, naming the first one missing |
| `nonlinear` | base layers the model runs as something other than a linear; they stay plain |
| `unseen` | optional list of hooked layers that received 0 tokens during calibration; omitted from `H` and automatically kept in original precision |
| `input_amax` | optional map (`layer -> float`) of calibrated maximum input activation magnitudes recorded alongside `H`; reused by `rules[].options.input_scale` with zero recalibration |
| `clip` | name, size, hash and `type` of the text encoder — **error** if the config names another |
| `steps`, `resolution`, `cfg`, `seed`, `sampler`, `scheduler`, `negative`, `prompts` | **note** only: part of the key, so a mismatch means the file was renamed or edited |
| `compute_dtype` | non-`auto` values (`fp32`, `bf16`) are part of the key so FP32 vs BF16 runs do not collide |
| `prompt_hashes` | cumulative bundles only: per-prompt hashes covered — **error** if the bundle covers prompts the run does not ask for |
| `aliases` | optional map (`alias_layer -> canonical_owner`) when shared-input layers share identical packed storage; `Bundle` resolves aliases transparently and Phase 1 reuses their Cholesky factor |
| `damp`, `mode`, `attention`, `n_prompts`, `version`, `created`, `dtype`, `layout` | recorded, not compared |

`tools/inspect_bundle.py` prints the record without importing torch.

## Prompts

The bundled set is 64 natural-language captions. What the file's length costs
depends on `sequential.per_block`:

- With an explicit `per_block`, the file length is free: the sample count is
  `blocks × per_block × steps` and the file only decides which prompts get
  drawn, so a longer file buys diversity at no extra cost.
- With `per_block` omitted (`null`, default), the file length *is* `per_block`:
  every block sees the whole file, so calibration costs about N× the
  `per_block: 1` arm (and GPTAQ runs once per stage).

Because optimal `per_block` varies by model and bit width
([spec_docs/10-calibration-sensitivity.md](../spec_docs/10-calibration-sensitivity.md),
[spec_docs/benchmarks.md](../spec_docs/benchmarks.md)), the default is all
prompts in the file (`null`), while sequential presets set `per_block: 1`
explicitly as a fast practical default.
