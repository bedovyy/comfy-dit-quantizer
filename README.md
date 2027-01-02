# comfy-dit-quantizer

Quantize ComfyUI diffusion transformer checkpoints into `.safetensors` files that stock ComfyUI loads directly without custom nodes — with calibration, evaluation, and a local WebUI.

## Features

- **10 ComfyUI-native formats**: `int8_tensorwise` (rowwise + ConvRot), `mxfp8`, `float8_e4m3fn`, `float8_e5m2`, `nvfp4` (Four-Over-Six + FP8 scale sweep), `convrot_w4a4`, and `w3a8_int8` / `asym_w4a8_int8` / `w5a8_int8` / `w6a8_int8`.
- **PTQ & calibration**: `rtn` (data-free), `gptq`, `ldlq`, and `gptaq` (sequential asymmetric), with `global` / `sequential` modes, multi-resolution & aspect-ratio buckets (16/32/64px alignment), video & audio-video calibration (`frames`), optional NVFP4 AWQ-Lite (`pre_quant_scale`), and static `input_scale`.
- **Multi-GPU**: `--gpus` parallelizes global Hessian calibration (with 1-shot shared CLIP pre-encoding) and model/sample-sharded `compare` across CUDA or ROCm GPUs.
- **Memory-efficient I/O & accumulation**: streaming safetensors read/write, packed lower-triangle (`fp32` / `corr16`) Hessian storage, shared-input deduplication, multi-pass calibration, and ComfyUI DynamicVRAM support.
- **FP32-safe solver**: `compute_dtype: auto` keeps FP32 checkpoints/layers in FP32/FP64 and runs BF16/FP16 layers with FP32 Cholesky plus automatic FP64 fallback.
- **WebUI**: browser UI with GUI/raw config & sample editors, Safetensors Layer Tree, memory/runtime estimates, **Auto-Plan** (`main.py plan`), **Model Compare**, **Model Patch**, and synchronized A/B image/video/audio comparison with composite PNG / WebP / H.264 export.
- **Evaluation & model tools**: cached evaluation (`compare`) with SNR, PSNR, MS-SSIM, LPIPS, patch LPIPS, DISTS, video temporal (`t_psnr`/`t_err`), and audio (`aud_snr`/`aud_stft`) metrics; checkpoint diff/weight analysis (`inspect-models`, `compare-weights`); and non-destructive editing (`patch`).

## Requirements & Installation

- Python **3.12+**
- A ComfyUI checkout and its Python environment (provides PyTorch, `torchvision`, and `comfy_kitchen`; `w*a8_int8` requires ComfyUI **v0.32+**; see [docs/README.md](docs/README.md) for tested environments)
- CUDA or AMD ROCm GPU (Triton kernels fall back to PyTorch automatically if Triton or FP8 is unavailable; data-free RTN also runs on CPU)
- Recommended packages: **`triton`** (halves Hessian VRAM and accelerates PTQ kernels) and **`torchmetrics`** (full perceptual pixel metrics in `compare --pixels final`)

Run directly from a repository checkout (`python main.py ...`) or install in editable mode (`-e .`) so `configs/`, `prompts/`, `samples/`, `tools/`, and `webui/` stay resolved from the checkout:

```bash
git clone https://github.com/bedovyy/comfy-dit-quantizer.git
cd comfy-dit-quantizer

export COMFYUI_PATH=/path/to/ComfyUI                                      # not needed for data-free RTN
/path/to/ComfyUI/venv/bin/pip install triton torchmetrics                 # recommended (faster PTQ + pixel metrics)
/path/to/ComfyUI/venv/bin/pip install --no-build-isolation --no-deps -e . # optional `ditquant` command
/path/to/ComfyUI/venv/bin/python main.py webui                            # launch local WebUI
```

### Windows

Save a local `webui.bat` in the repository root (Git-ignored; adjust paths for your ComfyUI Portable install) and double-click to launch:

```bat
@echo off
set COMFYUI_PATH=C:\path\to\ComfyUI_windows_portable\ComfyUI
"C:\path\to\ComfyUI_windows_portable\python_embeded\python.exe" -s "%~dp0main.py" webui --auto-launch %*
pause
```

- When installing `triton-windows` into **ComfyUI Portable (`python_embeded`)**, add the missing Python headers and libraries (`include/` and `libs/`) following the [triton-windows ComfyUI embedded Python guide](https://github.com/woct0rdho/triton-windows#8-special-notes-for-comfyui-with-embeded-python) so Triton kernels can compile.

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
    --input samples/default-64.json \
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
