# Calibration

Calibration runs the model on real prompts inside ComfyUI to measure layer input activations. It is triggered when a config uses:

- a **Hessian PTQ algorithm** (`gptq`, `ldlq`, `gptaq`) — collects second moments `H = XᵀX` (plus stage deltas for `gptaq`);
- **NVFP4 AWQ-Lite** (`rules[].options.awq: true`) — collects per-channel stats and bounded token subsamples (0 Hessian VRAM; works with `rtn` and PTQ algorithms);
- **static `input_scale`** (`rules[].options.input_scale`) — reuses `input_amax` from a Hessian bundle or AWQ pass, or runs a fast amax-only pass (0 Hessian VRAM).

Plain `rtn` configs without `awq` or `input_scale` never load ComfyUI. See [config.md](config.md) for rule options and quick-start configs.

## ComfyUI path

```bash
export COMFYUI_PATH=/opt/ComfyUI          # Windows: set COMFYUI_PATH=C:\ComfyUI
```

`--comfyui DIR` overrides it per run. There is no config key for local paths.

## Calibration modes

| Mode | What it does | Typical time (RTX 5090, `anima-turbo-1.2b`, 1024 px, 8 steps) | When to use |
|---|---|---|---|
| `rtn` | No Hessian pass (weight scales only) | ~6–7 s | Fastest build or baseline |
| `global` *(default)* | One pass over the clean model; supports reusable bundles | ~76–92 s cold (32p) · **16–30 s cached** | Default for `ldlq` / `gptq` and format sweeps |
| `sequential` | Block-by-block pass over already-quantized blocks (`per_block: 4` default) | ~38–55 s (`ldlq`), ~125–152 s (`gptaq`) | Required for `gptaq`; lower VRAM (~1.8–2.2 GiB vs 4.9 GiB) |

## Recommended starting recipes

| Goal | Starting recipe | Notes |
|---|---|---|
| **8-bit balanced** (`int8_tensorwise`, `mxfp8`) | `algorithm: ldlq`, `mode: global`, `16–32` prompts, `ptq.actorder: true` | Mean quality saturates by 16p; 32p tightens worst-case tails and win-rate. |
| **4-bit balanced** (`nvfp4`, `asym_w4a8_int8`) | `algorithm: ldlq`, `mode: global`, `32` prompts, `ptq.actorder: group` | Captures ~97% of 64p SNR gain in ~63% of the time; `group` keeps on-the-fly `fit_group` active. |
| **4-bit max tail stability** | Same as above with `64` prompts | Extra time mainly improves worst-case outliers (`LPIPS max`, `SNR min`). |
| **High-step CFG models** (`steps: 20–50`, `cfg > 1`) | Keep native `cfg`, use `steps: 8–15` (fast: `4–8`) | `steps: 4–8` captures ~75–85% of full 30-step gain in 3–4× less time. Do not drop `cfg` to `1.0` to save time — cutting `steps` at native `cfg` is strictly better at the same budget. |
| **Fast low-VRAM / quality-first** (`8–24 GiB` GPUs) | `global.hessian_block: 256`, `hessian_dtype: corr16`, `8–16` prompts (`4–8` steps), `ptq.hessian_shrinkage: auto` | **`3×–7×` faster cold**, `0.3–0.6 GiB` VRAM (single pass on 8–12 GiB GPUs even up to 12B), `122–250 MiB` disk; captures `70%–95%+` of Full 64p quality (beats Full 32p on `asym_w4a8` and `convrot_w4a4` at `16p×8s`). |
| **Ultra-fast / 0 SYRK** (`6–12 GiB` GPUs or quick checks) | `global.hessian_block: diag`, `4` prompts, `steps: 4` (`int8`: `amax`; `convrot_w4a4`: `mse`; `nvfp4`: `awq: false`) | **`5×–11×` faster cold**, **`0.2–0.5 GiB` VRAM**, **`2–4 MiB` disk** (0 SYRK, zero-Cholesky fast path on unrotated formats). |
| **Automatic GPU-tuned setup** | `main.py plan --algorithm auto` (or WebUI **Auto-Plan** → check **Auto**) | Picks both mixed-precision layer rules and a concrete Pareto-optimal PTQ calibration recipe from your GPU VRAM and model size in ~10–35 s. |
| **Tight VRAM / `gptaq`** | `mode: sequential`, `sequential.per_block: 4` | Fits under default `max_ram_gb: 8` at `steps: 8` with auto-chained block propagation. |

For 3-GPU speed-vs-quality Pareto sweeps (`RTX 5090`, `RTX 3090`, `AMD R9700`), Capture % per format, and the 2B–12B × 8–32 GB VRAM pass matrix, see [spec_docs/ptq-efficiency-guide.md](../spec_docs/ptq-efficiency-guide.md). Full 64-sample per-model tables live in [spec_docs/model-benchmarks.md](../spec_docs/model-benchmarks.md) (historical ablations in [spec_docs/benchmarks.md](../spec_docs/benchmarks.md)).

## Algorithm × mode compatibility

| Algorithm | `mode: global` | `mode: sequential` | Bundle cache (`--hessian-dir`) |
|---|---|---|---|
| `rtn` | no Hessian (optional AWQ / `input_scale` pass) | optional | no |
| `gptq` | yes | yes | global only |
| `ldlq` | yes | yes | global only |
| `gptaq` | rejected (`validate_plan`) | yes | no (per-block only) |

- `sequential` rejects both `--calibrate-only` and `global.hessian_dir`.
- **Multi-GPU (`--gpus`)**: pass `--gpus all` or `--gpus 0,1,2,3` in `mode: global` to shard uncached prompts across isolated worker processes (preserving exact per-prompt seeds and multi-resolution buckets), accumulate each shard in FP32, and fold them sequentially into one identical bundle via `cumulative.merge` (`1.72×` on 2 GPUs, `2.57×` on 4 GPUs for 32p multi-res `anima-turbo` on 4× R9700; see [spec_docs/gpu-benchmarks.md](../spec_docs/gpu-benchmarks.md)). Saved `.safetensors` Hessian bundles are hardware-neutral and verified reusable across NVIDIA CUDA and AMD ROCm machines.
- In `sequential`, every prompt uses the configured `seed` (`39` by default) and walks prompts via `(block * per_block) % len(prompts)`. Blocks are ordered by forward execution when multiple block families or unindexed stem layers are present, and already-quantized layers propagate dequantized weights (`W_q`, without runtime activation fake-quant; see [spec_docs/benchmarks.md](../spec_docs/benchmarks.md) for why activation fake-quant is omitted).
- For `gptaq`, intra-block dependency stages are inferred automatically at runtime (`StageProbe`) and logged on startup (`gptaq stages: ...`). If a custom architecture ever needs manual stage grouping, place an override YAML at `user/architectures/<model_arch>.yaml` using ComfyUI's detected model name in **lowercase + `_`** (e.g. `anima.yaml`, `z_image.yaml`, `moss_image.yaml`; see [spec_docs/15-stage-inference.md](../spec_docs/15-stage-inference.md)).

## Schema at a glance

Everything below lives under `calibration:` and every key is optional:

```yaml
calibration:
  # Common sampling & environment (shared by global, sequential, AWQ, input_scale)
  mode: global                  # global (default) | sequential
  prompts: null                 # null (prompts/default-64.txt) | path to text file (1 prompt/line)
  max_prompts: null             # null (whole file) | int >= 1
  steps: 8                      # int >= 1 — sampling steps (use 8-15 even for 30-step CFG models)
  resolution: 1024              # int >= 16 — calibration resolution in px
  cfg: 5.0                      # float >= 0 — set 1.0 for distilled/turbo models
  sampler: euler                # ComfyUI sampler name
  scheduler: simple             # ComfyUI scheduler name
  negative: "worst quality, blurry, jittery, artifacts, distorted"  # ignored at cfg: 1.0
  seed: 39                      # int >= 0 — noise seed per prompt (part of bundle key)
  clip:                         # optional; override on CLI with --clip / --clip-type
    path: qwen_3_06b_base.safetensors
    type: qwen_image            # ComfyUI CLIP type (default: stable_diffusion)
  vae:                          # optional; used by image comparison tools
    path: qwen_image_vae.safetensors
  folders: {}                   # optional ComfyUI folder overrides, e.g. {diffusion: [unet]}
  max_ram_gb: 8                 # float — host CPU RAM cap (GiB) for CPU accumulators / captures
  compute_dtype: auto           # auto (default) | fp32 | bf16

  # (1) mode: global only (single-pass Hessian collection & bundle cache)
  global:
    hessian_dir: null           # null (temp dir) | cache directory path (--hessian-dir)
    hessian_dtype: fp32         # fp32 (default) | corr16 (50% size, FP32 diag + INT16 corr)
    hessian_block: null         # null (full KxK) | 256 (fast block-diagonal) | "diag" (1D channel energy, 0 SYRK)
    groups: null                # null (auto split) | 1 (force 1 pass) | N >= 2 (-g / --calibration-groups)

  # (2) mode: sequential only (block-by-block calibration)
  sequential:
    per_block: 4                # int >= 1 (default: 4) | null (all prompts) (--per-block)

  # (3) PTQ algorithms (gptq / ldlq / gptaq; rtn_frozen is for RTN comparison)
  ptq:
    damp: 0.01                  # float >= 0 — Hessian diagonal damping
    hessian_shrinkage: 0.0      # float in [0, 1] or "auto" (analytic per-block OAS shrinkage; 0 = off)
    actorder: false             # false (default) | true (global) | "group" (group-preserving + fit)
    block: 128                  # int >= 1 — column block width
    carry: true                 # true (exact GPTQ) | false (block-local)
    refit_channel: false        # false | true ("ls") | "ls" | "energy" | "unit_gain"
    rtn_frozen: false           # false | true (round on PTQ's frozen grid without feedback)

  # (4) algorithm: gptaq only
  gptaq:
    alpha: 0.25                 # float >= 0 — asymmetric correction strength
    trust: true                 # true (per-row L2 trust cap) | false

  # (5) NVFP4 AWQ-Lite tuning (only read when a rule sets options.awq: true)
  awq:
    alpha_step: 0.1             # float in (0, 1] — alpha grid step across [0.0..1.0]
    tokens_per_step: 128        # int >= 1 — strided tokens kept per forward call
    max_calls: 16               # int >= 1 — max reservoir-sampled forward calls per layer
```

Inactive mode blocks (e.g. `sequential:` under `mode: global`) are ignored.

## Options reference

### Common sampling & environment

| Key | Default | Meaning |
|---|---|---|
| `mode` | `global` | `global` or `sequential`. |
| `clip.path`, `clip.type` | from checkpoint | Text encoder and ComfyUI CLIP type (`--clip` / `--clip-type` override these). |
| `vae.path` | from checkpoint | VAE used by image comparison commands. |
| `prompts` | `prompts/default-64.txt` | Text file, one prompt per line (blank lines and `#` comments skipped). |
| `max_prompts` | whole file | Use only the first `N` prompts from the file. |
| `cfg` | `5.0` | CFG scale; values `> 1` double step evaluations. Set `1.0` for distilled/turbo models. |
| `negative` | built-in default | Unconditional prompt (ignored at `cfg: 1.0`). |
| `steps` | `8` | Sampling steps during calibration (8–15 is usually sufficient even for 20–50 step CFG models). |
| `resolution` | `1024` | Calibration resolution in pixels: single integer (e.g. `1024`) or list (e.g. `[1024, 1536]`) paired with `aspect_ratios`. |
| `aspect_ratios` | `["1:1"]` | Aspect ratio bucket list (`"W:H"`, e.g. `["1:1", "2:3", "3:2"]`). Combined with `resolution` into 64px-aligned area-preserving buckets distributed evenly across prompts. |
| `sampler` | `euler` | ComfyUI sampler name. |
| `scheduler` | `simple` | ComfyUI scheduler name. |
| `seed` | `39` | Noise seed used per prompt (included in bundle key). |
| `folders` | ComfyUI default | Folder overrides, e.g. `{diffusion: [unet]}`. |
| `max_ram_gb` | `8` | Host CPU RAM cap (GiB) for CPU accumulators and GPTAQ reference captures. |
| `compute_dtype` | `auto` | `auto` keeps FP32 checkpoints/layers in FP32/FP64 and uses verified IEEE FP32 Cholesky (with FP64 fallback) for BF16/FP16 layers; `fp32` forces FP64 math everywhere; `bf16` downcasts FP32 layers with a warning. |

### `calibration.global`

| Key | Default | Meaning |
|---|---|---|
| `global.hessian_dir` | temp dir | Bundle cache directory (`--hessian-dir`). |
| `global.hessian_dtype` | `fp32` | Bundle storage dtype (`fp32` or `corr16`; `--hessian-dtype`). `fp32` keeps cumulative extensions exact; `corr16` stores the exact FP32 diagonal plus 15-bit INT16 normalized correlations — halving disk size and SSD Phase 1 I/O while matching FP32 Cholesky stability and quantization accuracy (`w_err` diff `<0.0002%`). Legacy `fp16` configs/flags automatically map to `corr16` (existing on-disk `fp16` bundles remain readable and are cleanly rebuilt on cache reuse). |
| `global.hessian_block` | `null` | Hessian structure (`--hessian-block`): `null`/`full` for exact K×K, a multiple of 32 ≥ 32 such as `256` for block-diagonal Hessians, or `"diag"` (also accepts `1`) for SYRK-free 1-D channel energy (`d_j = Σ x_j²`). **`256`** matches `convrot_groupsize: 256`, cuts Phase 0 VRAM by ~9–35× (`0.3–0.6 GiB`, single pass on 8–12 GiB GPUs) and disk by ~18–40× (`122–250 MiB` in `corr16`), and with `max_prompts: 8..16` + `hessian_shrinkage: auto` runs `3×–7×` faster cold while capturing `70%–95%+` of Full 64p quality (see [spec_docs/ptq-efficiency-guide.md](../spec_docs/ptq-efficiency-guide.md)). **`"diag"`** eliminates 2-D SYRK completely (`2–4 MiB` FP32 disk, `0.2–0.5 GiB` VRAM, `5×–11×` faster cold at `4p×4s`), rotating `diag(d)` into exact dense `Bᵀ diag(d) B` blocks for ConvRot formats (`scale: amax` is slightly faster with tighter tails on `int8`, `scale: mse` is strongly preferred on 4-bit `convrot_w4a4`) and taking a zero-Cholesky `d`-weighted sweep fast path on unrotated formats (keep `awq: false` on `nvfp4` under `diag`). Each mode uses an isolated cache key (`triangle` / `block_triangle` / `diag`). |
| `global.groups` | auto | Force global calibration into `N` passes (`-g`; `1` forces a single pass, `null`/omitted splits automatically to fit GPU VRAM). Installing `triton` (`triton-windows` on Windows) halves GPU accumulator VRAM via packed lower-triangle SYRK. |

### `calibration.sequential`

| Key | Default | Meaning |
|---|---|---|
| `sequential.per_block` | `4` | Prompts per block (`--per-block`; pass `null` in YAML for all prompts). Auto-chained block propagation runs one full-model pass per contiguous block chain (reusing single-stream `Q` for GPTQ/LDLQ and dual-stream `FP+Q` for GPTAQ). |

### `calibration.ptq`

| Key | Default | Meaning |
|---|---|---|
| `ptq.damp` | `0.01` | Relative diagonal damping added to `H` (raised 10× on Cholesky failure). |
| `ptq.hessian_shrinkage` | `0.0` | Off-diagonal Hessian correlation shrinkage (`--hessian-shrinkage`): `0.0` (off), `"auto"`, or a float `λ ∈ [0, 1]`. Replaces `H` with `(1 − λ) H + λ diag(H)` before rotation/Cholesky on both full and `hessian_block` bundles (0 re-calibration, preserves exact channel energies, commutes with AWQ `pqs`). On `nvfp4`, `16×16` Local-Hessian scale sweeps use unshrunk local blocks while shrinkage regularizes the wider `B=256`/full error-feedback factorization (dual-scope shrinkage). **`"auto"`** computes closed-form per-block Oracle Approximating Shrinkage (OAS) from each block's off-diagonal correlation energy and `n_prompts` (automatically shrinking noisy attention blocks ~`0.15–0.22` while keeping structured MLP blocks light ~`0.02–0.06`, and decaying as prompts grow). |
| `ptq.actorder` | `false` | Column order: `false` (sequential), `true` (global Hessian-ordered), or `"group"` (sorts scale groups while keeping on-the-fly `fit_group` active for NVFP4/W4A8; falls back to global on formats without `fit_group` such as MXFP8, INT8, or FP8). CLI: `--actorder`, `--no-actorder`, `--actorder-group`. |
| `ptq.block` | `128` | Column block size for GPTQ/GPTAQ feedback. |
| `ptq.carry` | `true` | Carry error across blocks (exact GPTQ). `false` runs block-local feedback capped at group size. |
| `ptq.refit_channel` | `false` | Optional post-quantization per-channel scale refit (`false`, `true`/`"ls"`, `"energy"`, `"unit_gain"`). |
| `ptq.rtn_frozen` | `false` | Round `rtn` on PTQ's frozen grid for controlled ablations. |

### `calibration.gptaq`

| Key | Default | Meaning |
|---|---|---|
| `gptaq.alpha` | `0.25` | Asymmetric correction strength (matches reference GPTAQ / GPTQModel default; `0.25`–`0.5` is typically optimal under dual-stream `FP+Q` propagation). |
| `gptaq.trust` | `true` | Per-row L2 trust-region cap on weight shift. |

### `calibration.awq`

| Key | Default | Meaning |
|---|---|---|
| `awq.alpha_step` | `0.1` | Grid step across `alpha ∈ [0.0, 1.0]` under W4A4 NVFP4 output MSE. |
| `awq.tokens_per_step` | `128` | Strided tokens kept per forward call. |
| `awq.max_calls` | `16` | Max reservoir-sampled forward calls per layer. |

In `mode: global`, AWQ-Lite stats piggyback onto pass 1 of fresh Hessian calibration (0 extra diffusion passes) and are cached alongside Hessian bundles in `--hessian-dir` (`<model>-<key>-awq.safetensors`, deduplicated across shared-input siblings) so rule changes and `alpha_step` sweeps reuse them directly.

## Hessian bundle cache

A Hessian bundle is **format-independent**, so one calibration serves all formats for the same model and sampling settings:

```bash
python main.py quantize configs/all-int8-convrot-ldlq.yaml model.safetensors \
    --clip qwen_3_06b_base.safetensors --clip-type qwen_image \
    --calibrate-only --hessian-dir output/hessians/

python main.py quantize configs/all-nvfp4.yaml model.safetensors out-nvfp4.safetensors \
    --algorithm ldlq --clip qwen_3_06b_base.safetensors --clip-type qwen_image \
    --hessian-dir output/hessians/
```

Lookup checks (1) exact prompt-keyed bundle, (2) cumulative bundle (`-cum.safetensors`) containing a subset of requested prompts (sampling only the missing prompts), and (3) disjoint bundles that can be merged directly as packed 1-D lower triangles. Extra layers explicitly named outside the default base set (e.g. `adaln_modulation`) are stored in a separate `-x<hash>.safetensors` overlay without touching the base bundle.

Dormant branches that receive **0 tokens** during calibration (while other layers capture normally) are recorded in `unseen` and kept in original precision automatically.

Inspect a bundle without PyTorch:

```bash
python main.py inspect-bundle output/hessians/<bundle>.safetensors
```

## Resource footprint

| Resource | Typical usage |
|---|---|
| **Time** | RTX 5090 (1024 px, `cfg: 1.0`): ~34 s cal + ~10–12 s quantize for `anima-turbo-1.2b` (16–32p × 4s); ~19 s total for 0-Hessian NVFP4 AWQ-Lite RTN; ~63 s for `flux-2-klein-4b` sequential (`per_block: 1`, 4 steps); ~183 s cal + ~91 s quantize for 24.8 GiB `krea2-turbo` (`-g 4`). |
| **Disk** | Packed lower-triangle storage deduplicates shared-input layers (`q/k/v_proj`, `gate/up`): ~4.6 GB (`fp32`, default) or ~2.3 GB (`fp16`) on Anima. |
| **RAM** | Cold streaming reader/writer avoids keeping full input, bundle, or output tensors in host RAM or page cache. `AWQCollector` stays around ~1–2 GiB. |
| **VRAM** | Pre-torch `cudaMallocAsync`, DynamicVRAM page accounting, packed Triton SYRK, and fused quantization kernels keep quantization peak around ~1.5–2.5 GiB on Anima (`K=8192`) and fit 16 GB VRAM / 32 GB RAM machines up to `K=16384`. |

Low-level storage and kernel details are documented in [spec_docs/02-architecture.md](../spec_docs/02-architecture.md) and [spec_docs/benchmarks.md](../spec_docs/benchmarks.md).
