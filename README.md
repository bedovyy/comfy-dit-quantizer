# comfy-dit-quantizer

Quantize ComfyUI diffusion transformer checkpoints into single `.safetensors` files that stock ComfyUI loads directly — with calibration, evaluation, and a local WebUI.

## Features

- **10 ComfyUI-native formats**: `int8_tensorwise` (rowwise + ConvRot), `mxfp8`, `float8_e4m3fn`, `float8_e5m2`, `nvfp4` (Four-Over-Six + 126-candidate FP8 scale sweep), `convrot_w4a4`, and `w3a8_int8` / `asym_w4a8_int8` / `w5a8_int8` / `w6a8_int8`.
- **PTQ algorithms**: `rtn` (data-free), `gptq`, `ldlq`, and `gptaq` (sequential asymmetric calibration), plus optional per-rule `awq` (`pre_quant_scale`) and static `input_scale`.
- **Consumer-hardware friendly**: targets 16 GB VRAM / 32 GB host RAM via streaming cold I/O, packed lower-triangle Triton SYRK, shared-input deduplication, fused Triton block kernels, and DynamicVRAM support.
- **FP32 safe by default**: `compute_dtype: auto` keeps FP32 checkpoints/layers in FP32/FP64 while running BF16/FP16 layers with fast FP32 Cholesky and automatic FP64 fallback.
- **Studio WebUI & evaluation suite**: GUI/Raw config and sample editors, live Safetensors Layer Tree, **Model Compare** (header inspector + deep weight analysis), **Model Patch** (zero-requant `input_scale` / `comfy_quant` / layer swap & drop), auto-calibrated runtime estimates, shared compare cache, perceptual/tail metrics (LPIPS, patch LPIPS, DISTS, MS-SSIM, SNR), and synchronized A/B visual comparison.

## Requirements & Installation

- Python **3.12+**
- A ComfyUI checkout (**v0.48+** recommended; `w*a8_int8` requires `v0.32+`) and its Python environment (provides PyTorch and `comfy_kitchen`, verified with `>= 0.2.43`)
- Optional: CUDA GPU (Blackwell for native `nvfp4`/`mxfp8` kernels; RTX 30xx/40xx+ for `int8_tensorwise` and `w*a8_int8`; Triton kernels fall back to PyTorch automatically if Triton is unavailable, e.g. on Windows)

Run directly from a repository checkout (`python main.py ...`) or install in editable mode (`-e .`) so `configs/`, `prompts/`, `samples/`, `tools/`, and `webui/` stay resolved from the checkout:

```bash
git clone https://github.com/bedovyy/comfy-dit-quantizer.git
cd comfy-dit-quantizer

# Linux / macOS: point to your ComfyUI checkout (optional for RTN-only quantization)
export COMFYUI_PATH=/path/to/ComfyUI
# Optional editable install for the `ditquant` command (checkout-only, not wheel)
/path/to/ComfyUI/venv/bin/pip install --no-build-isolation --no-deps -e .
```

```powershell
# Windows (PowerShell / ComfyUI Portable)
$env:COMFYUI_PATH = "C:\path\to\ComfyUI"
C:\path\to\ComfyUI_windows_portable\python_embeded\python.exe main.py webui --port 8239
```

## Quick Start

```bash
# 1. Data-free RTN quantization (no ComfyUI required)
python main.py quantize configs/all-int8-convrot.yaml model.safetensors out.safetensors

# 2. Calibrated LDLQ quantization (pass CLIP directly or set in YAML)
python main.py quantize configs/all-int8-convrot-ldlq.yaml model.safetensors out.safetensors \
    --clip qwen_3_06b_base.safetensors --clip-type qwen_image

# 3. Validate a config without loading a checkpoint
python main.py quantize configs/anima-int8.yaml --validate-only

# 4. Launch the local Studio WebUI
python main.py webui --port 8239 --comfyui "$COMFYUI_PATH"

# 5. Evaluate quantized checkpoints against the BF16 reference
python main.py compare model.safetensors rtn.safetensors ldlq.safetensors \
    --comfyui "$COMFYUI_PATH" \
    --input samples/dit-natural-64.json \
    --clip qwen_3_06b_base.safetensors --clip-type qwen_image --vae qwen_image_vae.safetensors \
    --max-samples 16 --pixels final --cache-dir output/compare_cache --images cache
```

Run `python main.py --help` to list all subcommands, and `pytest -q` to run the unit test suite (requires PyTorch, no model weights needed).

## Documentation

| Guide | Description |
|---|---|
| [docs/cli.md](docs/cli.md) | All `main.py` subcommands, flags, environment variables, exit codes |
| [docs/config.md](docs/config.md) | YAML/JSON schema, matching rules, per-format options, examples |
| [docs/calibration.md](docs/calibration.md) | `global` vs `sequential` modes, `calibration:` schema, bundle cache |
| [docs/formats.md](docs/formats.md) | Supported formats, scale/algorithm compatibility, ComfyUI loading |
| [docs/presets.md](docs/presets.md) | Included model and generic presets in `configs/` |
| [docs/evaluation.md](docs/evaluation.md) | Quality metrics, compare cache, visual triage, common pitfalls |
| [docs/webui.md](docs/webui.md) | Studio WebUI launch options, workflow, A/B viewer, shortcuts |
| [spec_docs/README.md](spec_docs/README.md) | Design decisions, architecture internals, benchmarks, studies |

## License

Licensed under the **Apache License 2.0** — see [LICENSE](LICENSE).

## Credits

The rotation in `int8_tensorwise` uses `comfy_kitchen`'s `rotate_int8_convrot_weight`. ConvRot (2025) Theorem 3.3 reference: https://github.com/newgrit1004/ComfyUI-ZImage-Triton (MIT).
