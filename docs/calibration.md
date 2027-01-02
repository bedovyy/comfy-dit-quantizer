# Calibration

Calibration runs the diffusion model on real prompts inside ComfyUI to measure layer input activations. It runs automatically when a config uses:

- a **PTQ algorithm** (`ldlq`, `gptq`, `gptaq`);
- **NVFP4 AWQ-Lite** (`rules[].options.awq: true`); or
- **static `input_scale`** (`rules[].options.input_scale`).

Plain `rtn` configs without `awq` or `input_scale` never load ComfyUI. Set `COMFYUI_PATH` (or pass `--comfyui DIR`) for calibrated runs:

```bash
export COMFYUI_PATH=/opt/ComfyUI          # Windows: set COMFYUI_PATH=C:\ComfyUI
```

## Quick-pick recipes

Most builds should use **`mode: global`** + **`algorithm: ldlq`** (available as one-click chips in WebUI **Quantize → Calibration**) or let **Auto-Plan** generate the config:

| Tier | Key settings | VRAM / Disk (2B–12B) | Best for |
|---|---|---|---|
| **Auto-Plan** | `main.py plan --algorithm auto` | Auto-sized | Easiest starting point: picks mixed-precision rules + PTQ settings for your GPU. |
| **Ultra-Fast (`diag`)** | `hessian_block: diag`, `4p × 4s` | `2–4 MiB` (1-pass) | 6–12 GB GPUs, large offloaded models, quick checks *(never on NVFP4)*. |
| **Fast (`B=256`)** *(default)* | `hessian_block: 256`, `hessian_dtype: corr16`, `hessian_shrinkage: auto`, `8–16p × 4–8s` | `0.3–0.6 GiB` / `136–250 MiB` (1-pass) | Everyday sweet spot on 8–32 GB GPUs (`70–95%+` of Full 64p quality). |
| **Release (`Full`)** | `hessian_block: null`, `hessian_dtype: corr16` or `fp32`, `32–64p × 8s` | `5–21 GiB` / `2.3–20 GiB` | Final distribution builds (`64p` for multi-resolution / multi-AR buckets). |

**Practical tips:**
- **`int8_tensorwise`**: `actorder: true` (`scale: mse` for `B=256`/`Full`; `amax` under `diag`).
- **`nvfp4` / `w*a8_int8` / `convrot_w4a4`**: `actorder: group`. For image NVFP4 under `B=256`/`Full`, use `input_scale: 1.25` (`awq: true` helps separate Q/K/V/MLP layers; keep `awq: false` under `diag`). Always pair `convrot_w4a4` with `scale: mse`.
- **High-step CFG models (`cfg > 1`, 20–50 steps)**: keep native `cfg` and shorten calibration `steps` to **`4–8`** (fast) or **`8–15`** (release) — do not drop `cfg` to `1.0`.
- **Video / audio-video models (`frames`)**: set `frames` to **`~39`** (~1.5–2 s temporal knee) with `steps: 8` (`B=256 + OAS auto`), match `resolution_multiple` (`32` for MiniMax H3 / Wan 2.2 / Flux.2 / LTX; `16` for Wan 2.1 / Flux.1) and target resolution (`640px` for 480p, `1024px` for 768p), and prefer dynamic `input_scale: false` + `awq: false` on video NVFP4 (never `diag` on NVFP4). Always omit `frames` on image models (including 3D-VAE image models like Anima / Qwen-Image) and always set `frames >= 2` on video models.

## Modes: `global` vs `sequential`

| Mode | Algorithms | Bundle cache & `--gpus` | When to use |
|---|---|---|---|
| **`global`** *(default)* | `ldlq`, `gptq`, `rtn` | **Yes** (`--hessian-dir`, `--gpus`) | **Recommended for almost all builds** — including low-VRAM GPUs via `diag` or `B=256` (`<0.6 GiB` VRAM, 1-pass). |
| **`sequential`** | `ldlq`, `gptq`, `gptaq`, `rtn` | No (per-block only) | Only needed for `algorithm: gptaq` (`per_block: 4` default) or zero-disk-cache blockwise runs. |

With 2+ GPUs, pass `--gpus all` (or `0,1`) in `mode: global` to shard prompts across workers and merge into one hardware-neutral bundle (portable between CUDA and ROCm).

## Reusable Hessian cache (`--hessian-dir`)

Global Hessian bundles are **format-independent**, so one calibration serves `int8_tensorwise`, `w6a8_int8`, `nvfp4`, `convrot_w4a4`, `mxfp8`, and shrinkage sweeps:

```bash
# 1) Calibrate once (Fast B=256 + corr16)
python main.py quantize configs/all-int8-convrot-ldlq.yaml model.safetensors \
    --clip qwen_3_4b.safetensors --clip-type qwen_image \
    --hessian-block 256 --hessian-dtype corr16 \
    --calibrate-only --hessian-dir output/hessians/

# 2) Reuse the cached bundle for other formats (0s calibration)
python main.py quantize configs/all-nvfp4.yaml model.safetensors out-nvfp4.safetensors \
    --algorithm ldlq --clip qwen_3_4b.safetensors --clip-type qwen_image \
    --hessian-block 256 --hessian-dtype corr16 --hessian-shrinkage auto \
    --hessian-dir output/hessians/
```

Cache lookup automatically reuses **exact matches**, extends **cumulative bundles (`-cum`)** by running only missing prompts, merges disjoint partials, and **projects cached superior bundles (`Full → B=256 / diag`, `B=256 → diag`)** in memory at zero extra calibration cost. Inspect any bundle without PyTorch via `python main.py inspect-bundle <bundle>.safetensors`.

## `calibration:` YAML schema

Every key below is optional; inactive mode blocks (e.g. `sequential:` under `mode: global`) are ignored and pruned from saved checkpoint metadata:

```yaml
calibration:
  mode: global                  # global (default) | sequential
  prompts: null                 # null (prompts/default-64.txt) | path to prompt file
  max_prompts: null             # null (all lines) | int >= 1
  steps: 8                      # int >= 1 (4–8 fast, 8–15 release)
  resolution: 1024              # int >= 16 or list (e.g. [1024, 1536])
  aspect_ratios: ["1:1"]        # list of "W:H" buckets (e.g. ["1:1", "2:3", "3:2"])
  resolution_multiple: 64       # 16 | 32 | 64 — bucket spatial alignment
  frames: null                  # null (image) | int >= 2 (video/AV; ~39f knee)
  cfg: 5.0                      # float >= 0 (1.0 for distilled/turbo models)
  sampler: euler                # ComfyUI sampler name
  scheduler: simple             # ComfyUI scheduler name
  negative: "..."               # unconditional prompt (ignored at cfg: 1.0)
  seed: 39                      # int >= 0 (part of bundle cache key)
  clip: {path: qwen_3_4b.safetensors, type: qwen_image}  # or --clip / --clip-type
  vae:  {path: qwen_image_vae.safetensors}               # recorded for Compare only
  folders: {}                   # optional ComfyUI folder overrides
  max_ram_gb: 8                 # host RAM cap (GiB) for CPU accumulators / captures
  compute_dtype: auto           # auto (FP32-safe) | fp32 | bf16

  global:                       # mode: global only
    hessian_dir: null           # bundle cache dir (--hessian-dir)
    hessian_dtype: fp32         # fp32 | corr16 (50% size, FP32 diag + INT16 corr)
    hessian_block: null         # null (full) | 256 (block-diag) | "diag" (1-D, 0 SYRK)
    groups: null                # null (auto split) | 1 (force 1-pass) | N >= 2

  sequential:                   # mode: sequential only
    per_block: 4                # prompts per block | null (all prompts)

  ptq:                          # ldlq / gptq / gptaq
    damp: 0.01                  # relative Hessian diagonal damping
    hessian_shrinkage: 0.0      # 0.0 (off) | "auto" (per-block OAS) | float in [0, 1]
    actorder: false             # false | true (global) | "group" (NVFP4/W4A8 fit_group)
    block: 128                  # GPTQ/GPTAQ column block width
    carry: true                 # true (exact GPTQ) | false (block-local)
    refit_channel: false        # false | true ("ls") | "energy" | "unit_gain"
    rtn_frozen: false           # round RTN on PTQ's frozen grid (ablations)

  gptaq:                        # algorithm: gptaq only
    alpha: 0.25                 # asymmetric correction strength
    trust: true                 # per-row L2 trust-region cap

  awq:                          # rules[].options.awq: true only
    alpha_step: 0.1             # alpha grid step across [0.0..1.0]
    tokens_per_step: 32         # phase-offset strided tokens per call (int8 on disk)
    max_calls: 16               # max reservoir-sampled forward calls per layer
```

## Further reading (`spec_docs/`)

- **PTQ internals, bundle cache rules, option math & VRAM/disk footprint**: [spec_docs/04-ptq.md](../spec_docs/04-ptq.md#calibration-option-internals--resource-footprint)
- **3-GPU Pareto sweeps (`RTX 5090`, `RTX 3090`, `AMD R9700`) & 2B–12B VRAM matrix**: [spec_docs/ptq-efficiency-guide.md](../spec_docs/ptq-efficiency-guide.md)
- **Video & audio-video calibration sweeps (`MiniMax H3` 20B)**: [spec_docs/video-benchmarks.md](../spec_docs/video-benchmarks.md)
- **Per-model 64-sample quality tables**: [spec_docs/model-benchmarks.md](../spec_docs/model-benchmarks.md)
