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

| Mode | What it does | Typical time (RTX 5090, 1024 px) | When to use |
|---|---|---|---|
| `rtn` | No Hessian pass (weight scales only) | ~6 s (`anima-turbo-1.2b`) | Fastest build or baseline |
| `global` *(default)* | One pass over the clean model; supports reusable bundles | ~28–34 s cal + ~10–12 s quantize (`anima-turbo-1.2b`, 16–32p × 4s) | Default for `ldlq` / `gptq` and format sweeps |
| `sequential` | Block-by-block pass over already-quantized blocks | ~63 s (`flux-2-klein-4b`, `per_block: 1`, 4 steps) | Required for `gptaq`; helpful when block drift matters |

Full quality and performance tables live in [spec_docs/benchmarks.md](../spec_docs/benchmarks.md).

## Algorithm × mode compatibility

| Algorithm | `mode: global` | `mode: sequential` | Bundle cache (`--hessian-dir`) |
|---|---|---|---|
| `rtn` | no Hessian (optional AWQ / `input_scale` pass) | optional | no |
| `gptq` | yes | yes | global only |
| `ldlq` | yes | yes | global only |
| `gptaq` | rejected (`validate_plan`) | yes | no (per-block only) |

- `sequential` rejects both `--calibrate-only` and `global.hessian_dir`.
- In `sequential`, every prompt uses the configured `seed` (`39` by default) and walks prompts via `(block * per_block) % len(prompts)`. Blocks are ordered by forward execution when multiple block families or unindexed stem layers are present, and already-quantized layers propagate dequantized weights (`W_q`, without runtime activation fake-quant; see [spec_docs/benchmarks.md](../spec_docs/benchmarks.md) for why activation fake-quant is omitted).
- For `gptaq` dependency-stage inference details, see [spec_docs/15-stage-inference.md](../spec_docs/15-stage-inference.md).

## Schema at a glance

Everything below lives under `calibration:` and every key is optional:

```yaml
calibration:
  # Common sampling & environment (shared by global, sequential, AWQ, input_scale)
  mode: global                  # global (default) | sequential
  prompts: null                 # null (prompts/default-64.txt) | path to text file (1 prompt/line)
  max_prompts: null             # null (whole file) | int >= 1
  steps: 30                     # int >= 1 — sampling steps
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
    hessian_dtype: fp16         # fp16 (default) | fp32 (--hessian-dtype)
    groups: null                # null (auto split) | int >= 1 (-g / --calibration-groups)

  # (2) mode: sequential only (block-by-block calibration)
  sequential:
    per_block: null             # null (all prompts, auto) | int >= 1 (--per-block)

  # (3) PTQ algorithms (gptq / ldlq / gptaq; rtn_frozen is for RTN comparison)
  ptq:
    damp: 0.01                  # float >= 0 — Hessian diagonal damping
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
| `steps` | `30` | Sampling steps during calibration. |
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
| `global.hessian_dtype` | `fp16` | Bundle storage dtype (`fp16` or `fp32`; `--hessian-dtype`). Use `fp32` for frequently extended cumulative bundles. |
| `global.groups` | auto | Force splitting global calibration into `N` passes (`-g`). |

### `calibration.sequential`

| Key | Default | Meaning |
|---|---|---|
| `sequential.per_block` | all prompts | Prompts per block (`--per-block`). Auto-chained block propagation runs one full-model pass per contiguous block chain (reusing single-stream `Q` for GPTQ/LDLQ and dual-stream `FP+Q` for GPTAQ). |

### `calibration.ptq`

| Key | Default | Meaning |
|---|---|---|
| `ptq.damp` | `0.01` | Relative diagonal damping added to `H` (raised 10× on Cholesky failure). |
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
| **Disk** | Packed lower-triangle storage deduplicates shared-input layers (`q/k/v_proj`, `gate/up`): ~2.3 GB (`fp16`) or ~4.6 GB (`fp32`) on Anima. |
| **RAM** | Cold streaming reader/writer avoids keeping full input, bundle, or output tensors in host RAM or page cache. `AWQCollector` stays around ~1–2 GiB. |
| **VRAM** | Pre-torch `cudaMallocAsync`, DynamicVRAM page accounting, packed Triton SYRK, and fused quantization kernels keep quantization peak around ~1.5–2.5 GiB on Anima (`K=8192`) and fit 16 GB VRAM / 32 GB RAM machines up to `K=16384`. |

Low-level storage and kernel details are documented in [spec_docs/02-architecture.md](../spec_docs/02-architecture.md) and [spec_docs/benchmarks.md](../spec_docs/benchmarks.md).
