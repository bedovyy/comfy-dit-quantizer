# 05 — Verification procedure

## Local (no torch)

```bash
python3 -m compileall -q ditquant quantize.py webui/server.py tools
```

## Unit tests (no model needed)

```bash
python -m unittest discover -s tests -t .
```

`tests/` does not read model files. `tools/` requires a model or GPU.

## Remote (ComfyUI venv)

Test artifacts are written to the volume with the largest free space (`/ai/ditquant`). `out/` inside the repo is not used.

```bash
P=~/Servers/ComfyUI/venv/bin/python
M=/ai/data/sd/models/diffusion_models/anima-turbo-v1.2b.safetensors
O=/ai/ditquant

# 1. format smoke (synthetic tensors, no GPU needed)
$P quantize.py configs/<any>.yaml --test

# 2. config validation
$P quantize.py configs/<any>.yaml --validate-only

# 3. full-model quantization
$P quantize.py --policy nvfp4 $M $O/a-nvfp4.safetensors

# 4. real ComfyUI load (key contract validation)
$P tools/check_comfy_load.py ~/Servers/ComfyUI $O/a-nvfp4.safetensors

# 5. calibration → GPTQ
$P quantize.py cfg.yaml $M $O/x.safetensors --calibrate-only
$P quantize.py cfg.yaml $M $O/x.safetensors --hessian-load $O/hessians/<name>

# 6. requantization
$P quantize.py --policy nvfp4 $O/a-fp8.safetensors $O/a-nvfp4.safetensors --requantize

# 7. T1 comparison (weight space)
$P tools/compare_weights.py $M $O/hessians/<name> $O/a-rtn.safetensors $O/a-gptq.safetensors
```

## 2026-12-12 measured results

| item | result |
|---|---|
| 12 formats, synthetic tensors | all pass. w6(33.7) > w5(27.9) > w4(22.8) > w3(16.5) dB |
| convrot effect | rel_max 0.0220 → 0.0082 (vs rowwise) |
| full-model nvfp4 | 2.4s, 1.17GB, 516 layers |
| ComfyUI load | fp8 / int8_rowwise / int8_convrot / nvfp4 / mxfp8 / w4a8 **6/6 OK** |
| metadata container | OK (32 modules recognized) |
| requantize fp8→nvfp4 | OK, SQNR 21.30 (direct 21.38) |
| GPTQ | NMSE −11%, load OK |

## What to check on a regression

1. Does `--test`'s SQNR follow the format order (w6 > w5 > w4 > w3, fp8 e4m3 > e5m2)
2. Does `check_comfy_load.py` report `quantized modules > 0` for every output
3. Are embedding layers saved with their original shape and no `comfy_quant`
4. Does `--validate-only` exit 2 on dead rules/unknown policies/impossible combinations
5. GPTQ output NMSE < RTN output NMSE (same H)

## Known pitfalls

- `-a rtn` changes only the **global default**. If a rule has `algorithm: gptq`, it stays GPTQ.
- `latent_image` in `comfy.sample.sample` is a tensor (in this version). Passing a dict gives an `is_nested` error.
- The dtype for `load_diffusion_model` is passed via `model_options={"dtype": ...}`.
- Hook layer names differ from checkpoint keys (the `model.diffusion_model.` prefix). Use suffix matching.
- `ck.quantize_int8_rowwise` returns scales as [N,1] and does not accept external scales.
