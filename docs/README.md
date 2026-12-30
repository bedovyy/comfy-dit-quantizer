# Documentation

Install, quick start, and license live in [../README.md](../README.md).

| Guide | Contents |
|---|---|
| [presets.md](presets.md) | Included configs, calibration prompts, and evaluation sample presets |
| [formats.md](formats.md) | Supported formats, reserved names, ComfyUI loadability |
| [config.md](config.md) | YAML/JSON schema, rules, per-format options, examples, provenance |
| [calibration.md](calibration.md) | `global` vs `sequential` modes, `calibration:` schema, bundle cache |
| [evaluation.md](evaluation.md) | How to run evaluations and read quality metrics |
| [webui.md](webui.md) | Local WebUI launch options, workflow, A/B viewer, shortcuts |
| [cli.md](cli.md) | All `main.py` subcommands, options, environment variables, exit codes |
| [../spec_docs/README.md](../spec_docs/README.md) | Design decisions, architecture internals, benchmarks, studies |

## Tested Environments

- **ComfyUI & Runtime**: ComfyUI **v0.48+** with `comfy_kitchen >= 0.2.43` (`w*a8_int8` requires ComfyUI **v0.32+**), Linux and Windows (ComfyUI Portable).
- **GPUs**:
  - NVIDIA **RTX 5090** (Blackwell, SM 12.0) — native `nvfp4`, `mxfp8`, `fp8`, `int8`, `w*a8_int8`
  - NVIDIA **RTX 3090 / 3060** (Ampere, SM 8.6) — native `int8`, `convrot_w4a4`, `w*a8_int8`
  - AMD **Radeon AI PRO R9700** (RDNA 4, ROCm `gfx1201`) — native `int8`, `fp8`, `convrot_w4a4`, `w*a8_int8`
  - Intel **Arc B580** (Battlemage Xe2, Windows XPU, inference via [ComfyUI-Intel-Arc-XPU](https://github.com/wildersa/ComfyUI-Intel-Arc-XPU) / `comfy-kitchen-xpu`) — native `int8` (`convrot` + `aimdo` DynamicVRAM); stock ComfyUI emulates quantized ops in BF16 and `ditquant` quantization itself currently runs on CPU on XPU hosts

## Running Tests

```bash
pytest -q -m "not gpu"   # CPU unit tests
pytest -q                # includes CUDA / comfy_kitchen tests
```

No model checkpoints are needed.
