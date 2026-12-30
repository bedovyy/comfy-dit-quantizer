# comfy-dit-quantizer

Quantize ComfyUI diffusion transformer checkpoints into `.safetensors` files that stock ComfyUI loads directly without custom nodes — with calibration, evaluation, and a local WebUI.

## Features

- **10 ComfyUI-native formats**: `int8_tensorwise` (rowwise + ConvRot), `mxfp8`, `float8_e4m3fn`, `float8_e5m2`, `nvfp4` (Four-Over-Six + FP8 scale sweep), `convrot_w4a4`, and `w3a8_int8` / `asym_w4a8_int8` / `w5a8_int8` / `w6a8_int8`.
- **PTQ & calibration**: `rtn` (data-free), `gptq`, `ldlq`, and `gptaq` (sequential asymmetric), with `global` / `sequential` modes, multi-resolution & aspect-ratio calibration buckets, optional NVFP4 AWQ-Lite (`pre_quant_scale`), and static `input_scale`.
- **Memory-efficient I/O & accumulation**: streaming safetensors read/write, packed lower-triangle Hessian storage, shared-input deduplication, multi-pass calibration, and ComfyUI DynamicVRAM support.
- **FP32-safe solver**: `compute_dtype: auto` keeps FP32 checkpoints/layers in FP32/FP64 and runs BF16/FP16 layers with FP32 Cholesky plus automatic FP64 fallback.
- **WebUI & evaluation tools**: GUI/raw config and sample editors, **Auto-Plan** (`main.py plan`, 1-Backward Fisher + target-GPU latency mixed-precision planner), Safetensors Layer Tree, **Model Compare** (header diff + weight analysis), **Model Patch** (`input_scale` / `comfy_quant` editing and layer swap/drop without re-quantizing), memory/runtime estimation, cached evaluation (`compare`) with perceptual and tail metrics (LPIPS, patch LPIPS, DISTS, MS-SSIM, SNR), and synchronized A/B image comparison.

## Requirements & Installation

- Python **3.12+**
- A ComfyUI checkout and its Python environment (provides PyTorch, `torchvision`, and `comfy_kitchen`; tested on Linux with ComfyUI **v0.48+** and `comfy_kitchen >= 0.2.43`; `w*a8_int8` requires ComfyUI **v0.32+**; optional `torchmetrics` enables full perceptual pixel metrics in `compare --pixels final`)
- CUDA or AMD ROCm GPU (tested on NVIDIA RTX 5090 Blackwell for native `nvfp4`/`mxfp8`, RTX 3090 Ampere for native `int8`/`convrot_w4a4`/`w*a8_int8`, and AMD Radeon AI PRO R9700 ROCm RDNA 4 for `int8`/`fp8`/`convrot_w4a4`/`w*a8_int8`; Triton kernels fall back to PyTorch automatically if Triton or FP8 is unavailable; data-free RTN also runs on CPU)

Run directly from a repository checkout (`python main.py ...`) or install in editable mode (`-e .`) so `configs/`, `prompts/`, `samples/`, `tools/`, and `webui/` stay resolved from the checkout:

```bash
git clone https://github.com/bedovyy/comfy-dit-quantizer.git
cd comfy-dit-quantizer

# Linux / macOS: point to your ComfyUI checkout (not needed for data-free RTN)
export COMFYUI_PATH=/path/to/ComfyUI
# Optional: enable perceptual pixel metrics (MS-SSIM, LPIPS, DISTS) in `compare`
/path/to/ComfyUI/venv/bin/pip install torchmetrics
# Optional editable install for the `ditquant` command (checkout-only, not wheel)
/path/to/ComfyUI/venv/bin/pip install --no-build-isolation --no-deps -e .
```

```powershell
# Windows (PowerShell / ComfyUI Portable — point COMFYUI_PATH to the inner ComfyUI folder)
$env:COMFYUI_PATH = "C:\path\to\ComfyUI_windows_portable\ComfyUI"
C:\path\to\ComfyUI_windows_portable\python_embeded\python.exe -s main.py webui --auto-launch
```

For double-click launching on Windows Portable, save a local `webui.bat` in the repo root (Git-ignored; adjust the path to match your install):

```bat
@echo off
set COMFYUI_PATH=C:\path\to\ComfyUI_windows_portable\ComfyUI
"C:\path\to\ComfyUI_windows_portable\python_embeded\python.exe" -s "%~dp0main.py" webui --auto-launch %*
pause
```

## Quick Start

```bash
# 1. Data-free RTN quantization (no calibration; uses comfy_kitchen from ComfyUI's venv)
python main.py quantize configs/all-int8-convrot.yaml model.safetensors out.safetensors

# 2. Calibrated LDLQ quantization (reads COMFYUI_PATH; pass CLIP directly or set in YAML)
python main.py quantize configs/all-int8-convrot-ldlq.yaml model.safetensors out.safetensors \
    --clip qwen_3_06b_base.safetensors --clip-type qwen_image

# 3. Validate a config without loading a checkpoint
python main.py quantize configs/anima-int8.yaml --validate-only

# 4. Evaluate quantized checkpoints against the BF16 reference (reads COMFYUI_PATH)
python main.py compare model.safetensors rtn.safetensors ldlq.safetensors \
    --input samples/dit-natural-64.json \
    --clip qwen_3_06b_base.safetensors --clip-type qwen_image --vae qwen_image_vae.safetensors \
    --max-samples 16 --pixels final --cache-dir output/compare_cache --images cache

# 5. Launch the local WebUI (default http://127.0.0.1:8239; reads COMFYUI_PATH)
python main.py webui
```

Run `python main.py --help` to list all subcommands, and `pytest -q -m "not gpu"` for CPU unit tests (or `pytest -q` to include CUDA/`comfy_kitchen` tests; no model weights needed).

## Documentation

| Guide | Description |
|---|---|
| [docs/presets.md](docs/presets.md) | Included configs, calibration prompts, and evaluation sample presets |
| [docs/formats.md](docs/formats.md) | Supported formats, scale/algorithm compatibility, ComfyUI loading |
| [docs/config.md](docs/config.md) | YAML/JSON schema, matching rules, per-format options, examples |
| [docs/calibration.md](docs/calibration.md) | `global` vs `sequential` modes, `calibration:` schema, bundle cache |
| [docs/evaluation.md](docs/evaluation.md) | Quality metrics, compare cache, visual triage, common pitfalls |
| [docs/webui.md](docs/webui.md) | Local WebUI launch options, workflow, A/B viewer, shortcuts |
| [docs/cli.md](docs/cli.md) | All `main.py` subcommands, flags, environment variables, exit codes |
| [spec_docs/README.md](spec_docs/README.md) | Design decisions, architecture internals, benchmarks, studies |

## License

Licensed under the **Apache License 2.0** — see [LICENSE](LICENSE).

## Acknowledgments

- **Runtime & tensor layouts**: [ComfyUI](https://github.com/Comfy-Org/ComfyUI) and [comfy-kitchen](https://github.com/Comfy-Org/comfy-kitchen).
- **PTQ & scaling methods**: GPTQ (arXiv:2210.17323), QuIP / LDLQ (arXiv:2307.13304, `quip-sharp`), GPTAQ (arXiv:2504.02692), AWQ-Lite (`pre_quant_scale` channel smoothing), Four-Over-Six NVFP4 scaling, and ConvRot.
