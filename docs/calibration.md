# Calibration

Calibration runs the diffusion model on real prompts inside ComfyUI to measure layer input activations. It is triggered when a config uses:

- a **Hessian PTQ algorithm** (`ldlq`, `gptq`, `gptaq`) — collects input second moments `H = XᵀX` (or block-diagonal / 1-D diagonal projections, plus stage deltas for `gptaq`);
- **NVFP4 AWQ-Lite** (`rules[].options.awq: true`) — collects per-channel stats and bounded token subsamples (0 Hessian VRAM; works with `rtn` and PTQ algorithms);
- **static `input_scale`** (`rules[].options.input_scale`) — reuses `input_amax` from a Hessian bundle or AWQ pass, or runs a fast amax-only pass (0 Hessian VRAM).

Plain `rtn` configs without `awq` or `input_scale` never load ComfyUI. See [config.md](config.md) for rule options and quick-start configs.

## ComfyUI path

```bash
export COMFYUI_PATH=/opt/ComfyUI          # Windows: set COMFYUI_PATH=C:\ComfyUI
```

`--comfyui DIR` overrides it per run. There is no config key for local paths.

## Quick-pick calibration tiers

Most users should stay in **`mode: global`** with **`algorithm: ldlq`** and pick one of the three global tiers below (available as one-click chips in WebUI **Quantize → Calibration**), or let **Auto-Plan** choose automatically:

| Tier | Settings | Typical cold time (2B `anima-turbo`, 1024px) | Phase 0 VRAM / Disk | When to use |
|---|---|---|---|---|
| **Auto-Plan** | `main.py plan --algorithm auto` *(or WebUI **Auto-Plan → Auto**)* | ~10–35 s probe → emits full YAML | Auto-sized to GPU VRAM | Easiest starting point: chooses mixed-precision layer rules + Pareto-optimal PTQ settings for your GPU & model size. |
| **Ultra-Fast (`diag`)** | `global.hessian_block: diag`, `max_prompts: 4`, `steps: 4` | **14–23 s** (`5×–11×` faster than Full 64p) | **0.2–0.5 GiB / 2–4 MiB** (always 1-pass) | **Best for 6–12 GB GPUs, 6B–12B+ models on low VRAM, or quick checks.** Zero 2-D SYRK; rotates `diag(d)` into exact `Bᵀ diag(d) B` blocks on ConvRot formats. |
| **Fast (`B=256`)** *(everyday default)* | `global.hessian_block: 256`, `hessian_dtype: corr16`, `ptq.hessian_shrinkage: auto`, `8–16p × 4–8s` | **22–42 s** (`8p×8s`) · **34–67 s** (`16p×8s`) | **0.3–0.6 GiB / 122–250 MiB** (always 1-pass up to 12B) | **Best speed-vs-quality sweet spot on 8–32 GB GPUs.** Captures `70%–95%+` of Full 64p quality (beats Full 32p on `asym_w4a8_int8` and `convrot_w4a4` at `16p×8s`). |
| **Release (`Full`)** | `global.hessian_block: null`, `hessian_dtype: corr16` (or `fp32`), `ptq.hessian_shrinkage: 0.0`, `32–64p × 8s` | **74–145 s** (`32p`) · **125–250 s** (`64p`) · **16–30 s cached** | **4.9–21.4 GiB / 2.3–10.1 GiB** | Final distribution builds: `32p` for single-resolution builds, `64p` when using multi-resolution / multi-aspect-ratio buckets or maximizing 4-bit tail stability. |

**Format-specific tips:**
- **`int8_tensorwise` (`convrot`)**: `actorder: true`; under `diag`, `scale: amax` is slightly faster with tighter tails, while under `B=256`/`Full`, `scale: mse` is strongly preferred.
- **`nvfp4` / `asym_w4a8_int8`**: `actorder: group` keeps on-the-fly `fit_group` active. Under `diag`, keep `nvfp4` `awq: false`; under `B=256` / `Full`, `input_scale: 1.25` prevents out-of-distribution clipping at zero speed cost (`awq: true` helps models with separate Q/K/V and MLP projections, while `Auto-Plan` skips AWQ automatically on fused-QKV/MLP architectures where plain `input_scale` matches or beats it).
- **`convrot_w4a4`**: always pair with `scale: mse` (even under `diag`, where `mse` adds +21 pp LPIPS capture over `amax`). Native `linear_dtype: int4` saturates by `B=256 8p×4s`; `linear_dtype: int8` benefits up to `B=256 16p×8s`.
- **High-step CFG models (`steps: 20–50`, `cfg > 1`)**: keep native `cfg`, shorten calibration `steps` to **`4–8`** (fast) or **`8–15`** (release). Never lower `cfg` to `1.0` just to save time — cutting `steps` at native `cfg` beats `cfg=1.0` at the same wall-clock budget.
- **Video & audio-video models (`calibration.frames`)**: cap calibration frames at **`~39f`** (~1.5–2 s / ≥3 temporal VAE cycles; `5f` and `22f` under-calibrate temporal correlations while `73f+` saturates at higher cost), match calibration resolution to your target inference tier (`640px` for fast 480p-ish builds; `1024px` or `[640, 1024]` when deploying primarily at 768p or on 768p-only models), use **`steps: 8`** under `B=256 + OAS auto` (`4s` misses low-noise steps on high-shift schedules like `shift=12`), set `resolution_multiple` to match native VAE×patch alignment (`32` for MiniMax H3 / Wan 2.2 / Flux.2 / LTX; `16` for Wan 2.1 / Flux.1), prefer **`w6a8_int8` (`group_size: 16`, `actorder: group`)** for 16 GB-VRAM-friendly builds at INT8-class speed across NVIDIA & AMD, and on **video NVFP4** prefer **dynamic `input_scale` (`false`)** + **`awq: false`** (never `1D diag` on unrotated NVFP4; `1D diag` + `scale: amax` works great on ConvRot INT8). See [spec_docs/video-benchmarks.md](../spec_docs/video-benchmarks.md).

For full 3-GPU Pareto tables (`RTX 5090`, `RTX 3090`, `AMD R9700`), Capture % curves, and the 2B–12B × 8–32 GB VRAM pass matrix, see [spec_docs/ptq-efficiency-guide.md](../spec_docs/ptq-efficiency-guide.md). Full 64-sample per-model tables live in [spec_docs/model-benchmarks.md](../spec_docs/model-benchmarks.md).

## Calibration modes (`global` vs `sequential`)

| Mode | What it does | VRAM footprint (2B / 12B) | Reusable cache / Multi-GPU | When to use |
|---|---|---|---|---|
| `rtn` | Weight scales only (no Hessian pass) | `~0.4 GiB` | — | Instant baseline or zero-ComfyUI build |
| `global` *(default)* | Single pass over the clean model; supports `diag`, `B=256`, or `Full` Hessians | **`diag`/`B=256`**: `0.2–0.6 GiB` (1-pass)<br>**`Full`**: `4.9–21.4 GiB` | **Yes** (`--hessian-dir`, `--gpus`) | **Recommended for almost all builds** — including low-VRAM GPUs via `diag` or `B=256`. |
| `sequential` | Block-by-block pass over already-quantized blocks (`per_block: 4` default) | `~1.8–2.2 GiB` (`ldlq`/`gptaq`) | No (per-block only) | Required only for `algorithm: gptaq` (asymmetric dual-stream residual tracking) or zero-disk-cache blockwise experiments. |

> **Why low-VRAM GPUs should prefer `global` (`diag` / `B=256`) over `sequential` (`gptaq`):**
> `global` with `hessian_block: diag` (`0.2–0.5 GiB` VRAM, ~17–23 s) or `hessian_block: 256` (`0.3–0.6 GiB` VRAM, ~22–42 s) uses **less VRAM** than `sequential` (`1.8–2.2 GiB`), runs **`3×–6×` faster** than `sequential gptaq` (~125–152 s), always fits in a single pass up to 12B models, supports `--gpus` multi-GPU sharding, and saves a reusable format-independent Hessian cache.

### Algorithm × mode compatibility

| Algorithm | `mode: global` | `mode: sequential` | Bundle cache (`--hessian-dir`) |
|---|---|---|---|
| `rtn` | no Hessian (optional AWQ / `input_scale` pass) | optional | no |
| `ldlq` *(recommended)* | yes (`diag` / `B=N` / `full`) | yes | global only |
| `gptq` | yes (`diag` / `B=N` / `full`) | yes | global only |
| `gptaq` | rejected (`validate_plan`) | yes | no (per-block only) |

- `sequential` rejects both `--calibrate-only` and `global.hessian_dir`.
- **Multi-GPU (`--gpus`)**: pass `--gpus all` or `--gpus 0,1,2,3` in `mode: global` to shard uncached prompts across isolated worker processes (sharing a single pre-encoded CLIP payload across workers while preserving exact per-prompt seeds and multi-resolution buckets), accumulate each shard in FP32, and fold them into one identical bundle (`1.72×` on 2 GPUs, `2.57×` on 4 GPUs; see [spec_docs/gpu-benchmarks.md](../spec_docs/gpu-benchmarks.md)). Saved `.safetensors` bundles are hardware-neutral across NVIDIA CUDA and AMD ROCm.
- In `sequential`, every prompt uses the configured `seed` (`39` by default) and walks prompts via `(block * per_block) % len(prompts)`. Blocks follow forward execution order and propagate dequantized weights (`W_q`). For `gptaq`, intra-block dependency stages are inferred automatically via `StageProbe` (override at `user/architectures/<model_arch>.yaml` if needed; see [spec_docs/15-stage-inference.md](../spec_docs/15-stage-inference.md)).

## Hessian bundle cache & automatic projection

A global Hessian bundle is **format-independent**, so one calibration serves `int8_tensorwise`, `nvfp4`, `asym_w4a8_int8`, `convrot_w4a4`, `mxfp8`, and algorithm/option sweeps on the same checkpoint:

```bash
# 1) Calibrate once (e.g. Fast B=256 + corr16)
python main.py quantize configs/all-int8-convrot-ldlq.yaml model.safetensors \
    --clip qwen_3_4b.safetensors --clip-type qwen_image \
    --hessian-block 256 --hessian-dtype corr16 \
    --calibrate-only --hessian-dir output/hessians/

# 2) Reuse the same bundle across formats & shrinkage values (0s calibration)
python main.py quantize configs/all-nvfp4.yaml model.safetensors out-nvfp4.safetensors \
    --algorithm ldlq --clip qwen_3_4b.safetensors --clip-type qwen_image \
    --hessian-block 256 --hessian-dtype corr16 --hessian-shrinkage auto \
    --hessian-dir output/hessians/
```

Lookup order in `--hessian-dir`:
1. **Exact prompt-keyed bundle** for the requested `hessian_block` (`full`, `B=N`, or `diag`).
2. **Cumulative bundle (`-cum.safetensors`)** covering a subset of requested prompts (runs only the missing prompts and extends in place).
3. **Disjoint merge** of multiple partial bundles directly as packed 1-D lower triangles.
4. **Automatic superior-cache projection (`Full → B=256 / diag`, `B=256 → diag`)**: when no direct hit exists for a narrower `hessian_block` (`256` or `diag`), if a cached `Full` (or wider divisor `B`) bundle matches **every sampling parameter and 100% of the requested prompts**, `ditquant` projects/slices it in memory with **0 s calibration** and zero extra disk usage (`corr16 → diag` reads only the 1-D FP32 `H_diag` tensor directly). If prompt count or step count differs (e.g., running `diag 4p×4s` when `Full 32p×8s` is cached), it calibrates the lightweight bundle independently instead of projecting.

Additional cache behaviors:
- **Overlays**: extra layers explicitly targeted outside the default base set (e.g. `adaln_modulation`) live in a separate `-x<hash>.safetensors` overlay without invalidating the base bundle.
- **Dormant branches**: layers that receive **0 tokens** during calibration are recorded in `unseen` and automatically kept in original precision.
- **WebUI cache reuse**: when a bundle exists for the selected checkpoint, Quantize shows a one-click **`✦ Cached (...)`** preset chip in the Calibration header and an **`Apply Cached`** button on cache misses.
- **Inspect without PyTorch**: `python main.py inspect-bundle output/hessians/<bundle>.safetensors`

## Schema at a glance

Everything below lives under `calibration:` and every key is optional:

```yaml
calibration:
  # Common sampling & environment (shared by global, sequential, AWQ, input_scale)
  mode: global                  # global (default) | sequential
  prompts: null                 # null (prompts/default-64.txt) | path to text file (1 prompt/line)
  max_prompts: null             # null (whole file) | int >= 1
  steps: 8                      # int >= 1 — sampling steps (4–8 fast, 8–15 release)
  resolution: 1024              # int >= 16 or list (e.g. [1024, 1536])
  aspect_ratios: ["1:1"]        # list of "W:H" ratios (e.g. ["1:1", "2:3", "3:2"])
  resolution_multiple: 64       # 16 | 32 | 64 — bucket spatial alignment (e.g. 32 for MiniMax H3/Flux.2)
  frames: null                  # null (image) | int >= 2 — video frames (cap ~39f for calibration)
  cfg: 5.0                      # float >= 0 — set 1.0 for distilled/turbo models
  sampler: euler                # ComfyUI sampler name
  scheduler: simple             # ComfyUI scheduler name
  negative: "worst quality, blurry, jittery, artifacts, distorted"  # ignored at cfg: 1.0
  seed: 39                      # int >= 0 — noise seed per prompt (part of bundle key)
  clip:                         # optional; override on CLI with --clip / --clip-type
    path: qwen_3_4b.safetensors
    type: qwen_image            # ComfyUI CLIP type (default: stable_diffusion)
  vae:                          # optional; override on CLI with --vae (reused by Compare)
    path: qwen_image_vae.safetensors
  folders: {}                   # optional ComfyUI folder overrides, e.g. {diffusion: [unet]}
  max_ram_gb: 8                 # float — host CPU RAM cap (GiB) for CPU accumulators / captures
  compute_dtype: auto           # auto (default) | fp32 | bf16

  # (1) mode: global only (single-pass Hessian collection & bundle cache)
  global:
    hessian_dir: null           # null (temp dir) | cache directory path (--hessian-dir)
    hessian_dtype: fp32         # fp32 (default) | corr16 (50% disk/IO, FP32 diag + INT16 corr)
    hessian_block: null         # null (full KxK) | 256 (fast block-diagonal) | "diag" (1D, 0 SYRK)
    groups: null                # null (auto split) | 1 (force 1 pass) | N >= 2 (-g / --calibration-groups)

  # (2) mode: sequential only (block-by-block calibration)
  sequential:
    per_block: 4                # int >= 1 (default: 4) | null (all prompts) (--per-block)

  # (3) PTQ algorithms (ldlq / gptq / gptaq; rtn_frozen is for RTN ablations)
  ptq:
    damp: 0.01                  # float >= 0 — Hessian diagonal damping
    hessian_shrinkage: 0.0      # 0.0 (off) | "auto" (per-block OAS) | float in [0, 1]
    actorder: false             # false (default) | true (global) | "group" (group-preserving + fit)
    block: 128                  # int >= 1 — column block width (GPTQ/GPTAQ)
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
    tokens_per_step: 32         # int >= 1 — phase-offset strided tokens kept per forward call
    max_calls: 16               # int >= 1 — max reservoir-sampled forward calls per layer
```

Inactive mode blocks (e.g. `sequential:` under `mode: global`) are ignored and omitted from output checkpoint metadata.

## Options reference

### Common sampling & environment

| Key | Default | Meaning |
|---|---|---|
| `mode` | `global` | `global` or `sequential`. |
| `clip.path`, `clip.type` | from checkpoint | Text encoder and ComfyUI CLIP type (`--clip` / `--clip-type` override these). |
| `vae.path` | from checkpoint | VAE recorded in metadata and reused by Compare (`--vae` overrides this). |
| `prompts` | `prompts/default-64.txt` | Text file, one prompt per line (blank lines and `#` comments skipped). |
| `max_prompts` | whole file | Use only the first `N` prompts from the file. |
| `cfg` | `5.0` | CFG scale; values `> 1` double step evaluations. Set `1.0` for distilled/turbo models. |
| `negative` | built-in default | Unconditional prompt (ignored at `cfg: 1.0`). |
| `steps` | `8` | Sampling steps during calibration (`4–8` fast, `8–15` release even for 20–50 step CFG models). |
| `resolution` | `1024` | Calibration resolution in pixels: single integer (e.g. `1024`) or list (e.g. `[1024, 1536]`). |
| `aspect_ratios` | `["1:1"]` | Aspect ratio bucket list (`"W:H"`, e.g. `["1:1", "2:3", "3:2"]`). Combined with `resolution` into aligned area-preserving buckets distributed evenly across prompts. |
| `resolution_multiple` | `64` | Spatial alignment multiple (`16`, `32`, or `64`) for non-square buckets (`--calib-multiple`). Use `32` for MiniMax H3 / Wan 2.2 / Flux.2 / LTX, `16` for Wan 2.1 / Flux.1 / Anima, `64` for SDXL / universal compatibility. |
| `frames` | `null` (image) | Video frame count for video / audio-video models (`--calib-frames`). Omit for image models; for long 5-second video models (`81–120f`), `~39f` is the empirical calibration knee. |
| `sampler` | `euler` | ComfyUI sampler name. |
| `scheduler` | `simple` | ComfyUI scheduler name. |
| `seed` | `39` | Noise seed used per prompt (included in bundle key). |
| `folders` | ComfyUI default | Folder overrides, e.g. `{diffusion: [unet]}`. |
| `max_ram_gb` | `8` | Host CPU RAM cap (GiB) for CPU accumulators and GPTAQ reference captures. |
| `compute_dtype` | `auto` | `auto` keeps FP32 layers in FP32/FP64 and uses verified IEEE FP32 Cholesky (with FP64 fallback) for BF16/FP16 layers; `fp32` forces FP64 math everywhere; `bf16` downcasts FP32 layers with a warning. |

### `calibration.global`

| Key | Default | Meaning |
|---|---|---|
| `global.hessian_dir` | temp dir | Bundle cache directory (`--hessian-dir`). |
| `global.hessian_dtype` | `fp32` | Bundle storage dtype (`fp32` or `corr16`; `--hessian-dtype`). `fp32` keeps cumulative extensions exact; `corr16` stores the exact FP32 diagonal plus 15-bit INT16 normalized correlations — halving disk size and SSD Phase 1 I/O while matching FP32 Cholesky stability and accuracy (`w_err` diff `<0.0002%`). Legacy `fp16` configs/flags automatically map to `corr16`. |
| `global.hessian_block` | `null` | Hessian structure (`--hessian-block`): `null`/`full` for exact K×K, a multiple of 32 ≥ 32 such as `256` for block-diagonal Hessians, or `"diag"` (also accepts `1`) for SYRK-free 1-D channel energy (`d_j = Σ x_j²`). Each mode uses an isolated cache key (`triangle` / `block_triangle` / `diag`) and supports automatic projection from cached superior bundles. |
| `global.groups` | auto | Force global calibration into `N` passes (`-g`; `1` forces a single pass, `null`/omitted splits automatically to fit GPU VRAM). Installing `triton` (`triton-windows` on Windows) halves GPU accumulator VRAM via packed lower-triangle SYRK. |

### `calibration.sequential`

| Key | Default | Meaning |
|---|---|---|
| `sequential.per_block` | `4` | Prompts per block (`--per-block`; pass `null` in YAML for all prompts). Auto-chained block propagation runs one full-model pass per contiguous block chain (single-stream `Q` for GPTQ/LDLQ, dual-stream `FP+Q` for GPTAQ). |

### `calibration.ptq`

| Key | Default | Meaning |
|---|---|---|
| `ptq.damp` | `0.01` | Relative diagonal damping added to `H` (escalated 10× on Cholesky failure). |
| `ptq.hessian_shrinkage` | `0.0` | Off-diagonal Hessian correlation shrinkage (`--hessian-shrinkage`): `0.0` (off), `"auto"`, or `λ ∈ [0, 1]`. Replaces `H` with `(1 − λ) H + λ diag(H)` before rotation/Cholesky without re-calibration (preserves exact channel energies and commutes with AWQ `pqs`; ignored on `diag` since off-diagonals are 0). On `nvfp4`, `16×16` Local-Hessian scale sweeps use unshrunk blocks while shrinkage regularizes the wider `B=256`/full factorization (dual-scope). **`"auto"`** computes closed-form per-block OAS from off-diagonal energy and `n_prompts` (stronger on noisy attention blocks, light on structured MLPs, decaying automatically with more prompts). |
| `ptq.actorder` | `false` | Column order: `false` (sequential), `true` (global Hessian-ordered), or `"group"` (sorts scale groups while keeping on-the-fly `fit_group` active on NVFP4/W4A8; falls back to global on formats without `fit_group`). CLI: `--actorder`, `--no-actorder`, `--actorder-group`. |
| `ptq.block` | `128` | Column block size for GPTQ/GPTAQ feedback. |
| `ptq.carry` | `true` | Carry error across blocks (exact GPTQ). `false` runs block-local feedback capped at group size. |
| `ptq.refit_channel` | `false` | Optional post-quantization per-channel scale refit (`false`, `true`/`"ls"`, `"energy"`, `"unit_gain"`). |
| `ptq.rtn_frozen` | `false` | Round `rtn` on PTQ's frozen grid for controlled ablations. |

### `calibration.gptaq` & `calibration.awq`

| Key | Default | Meaning |
|---|---|---|
| `gptaq.alpha` | `0.25` | Asymmetric correction strength (`0.25`–`0.5` typical under dual-stream `FP+Q` propagation). |
| `gptaq.trust` | `true` | Per-row L2 trust-region cap on weight shift. |
| `awq.alpha_step` | `0.1` | Grid step across `alpha ∈ [0.0, 1.0]` under W4A4 NVFP4 output MSE. |
| `awq.tokens_per_step` | `32` | Phase-offset strided tokens kept per forward call (`int8` channel-normalized on disk). |
| `awq.max_calls` | `16` | Max reservoir-sampled forward calls per layer. |

In `mode: global`, AWQ-Lite stats piggyback onto pass 1 of fresh Hessian calibration (0 extra diffusion passes) and are cached alongside Hessian bundles in `--hessian-dir` (`<model>-<key>-awq.safetensors`, deduplicated across shared-input siblings) so rule changes and `alpha_step` sweeps reuse them directly.

## Resource footprint

| Mode / Tier | Accumulator VRAM (`2B` / `12B`) | Bundle disk (`2B` / `12B`) | Notes |
|---|---:|---:|---|
| `global` + `diag` | `2 MiB` / `4 MiB` | `2.1 MiB` / `3.8 MiB` (`fp32`) | Zero 2-D SYRK; always 1-pass on any GPU ≥ 6–8 GB. |
| `global` + `B=256` (`corr16`) | `0.34 GiB` / `0.63 GiB` | `136 MiB` / `250 MiB` | Always 1-pass up to 12B (`K=16384`); matches `convrot_groupsize: 256`. |
| `global` + `Full` (`corr16` / `fp32`) | `5.0 GiB` / `21.4 GiB` *(packed Triton)* | `2.3–4.6 GiB` / `10.1–20.2 GiB` | Deduplicates shared-input siblings (`q/k/v`, `gate/up`); auto-splits `-g N` when tight. |
| `sequential` (`ldlq` / `gptaq`) | `1.8–2.2 GiB` | `0` (not cached) | Cold streaming reader/writer keeps host RAM bounded (`max_ram_gb: 8`). |

Low-level storage and kernel details are documented in [spec_docs/02-architecture.md](../spec_docs/02-architecture.md) and [spec_docs/ptq-optimization-benchmarks.md](../spec_docs/ptq-optimization-benchmarks.md).
