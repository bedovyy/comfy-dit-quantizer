# Presets

`configs/` holds one file per model family, each kept minimal and ready to copy
and edit.

```bash
python main.py quantize configs/anima-turbo.yaml model.safetensors out.safetensors
```

Command-line flags win over the file and replace only the key they name, so a
preset can be re-run with a different scale, algorithm, or calibration budget
without editing it.

## Diffusion models

| preset | what it does |
|---|---|
| `anima-base.yaml` | Anima base: `int8_tensorwise` + sequential GPTQ (`per_block: 1`, `actorder: true`), first/last block, `adaln_modulation`, and early MLPs kept in BF16. |
| `anima-turbo.yaml` | Anima Turbo: `int8_tensorwise` + global LDLQ (4 steps, `cfg: 1.0`, first 32 prompts), `adaln_modulation` kept in BF16. |
| `flux2-klein-base.yaml` | Flux 2 Klein 4B: `int8_tensorwise` + sequential GPTQ (`per_block: 1`, 4 steps, `cfg: 1.0`). |
| `flux-2-klein-9b-nvfp4.yaml` | Flux 2 Klein 9B: NVFP4 with the first block's attention kept, FP8 elsewhere. |
| `sdxl.yaml` | SDXL: FP8 on the transformer blocks, NVFP4 on attention. |
| `z-image-fp8.yaml` | Z-Image: the first and last layers kept, FP8 in between, NVFP4 default. |
| `z-image-turbo-nvfp4.yaml` | Z-Image Turbo: NVFP4 with the ends kept. |
| `ltx2_3-mxfp8.yaml` | LTX-2.3 video: MXFP8, first two and last two blocks kept. |
| `ernie-image-fp8.yaml` | Ernie Image: FP8, `adaLN` and the attention norms kept. |
| `ernie-image-int8.yaml` | Ernie Image: rowwise INT8 with `options: {convrot: false}`, same exemptions. |
| `ernie-image-nvfp4.yaml` | Ernie Image: NVFP4 on the MLP and attention, FP8 elsewhere. |
| `qwen-image-edit-2511-nvfp4mixed.yaml` | Qwen Image Edit: NVFP4 on attention and MLP, FP8 on the modulation layers. |
| `qwen2.5-vl-7b-mixed.yaml` | Qwen2.5-VL 7B: NVFP4 on attention, FP8 on the MLP, the merger kept. |

## Text encoders

These quantize a Hugging Face style text encoder into the layout ComfyUI loads.
`te_gemma-4-*` additionally use `replace_names` to rename the multimodal towers,
and `te_gemma-4-nvfp4` writes `container: metadata`, the older layout.

| preset | what it does |
|---|---|
| `te_gemma-4-fp8.yaml` | Gemma 4 text encoder: FP8, with the multimodal towers renamed. |
| `te_gemma-4-nvfp4.yaml` | Gemma 4: NVFP4, metadata container. |
| `te_mistral3-fp8.yaml` | Mistral 3: FP8 on the MLP and attention. |
| `te_qwen3.5-fp8.yaml` | Qwen 3.5: FP8 on every projection. |
| `te_qwen3.5-nvfp4mixed.yaml` | Qwen 3.5: NVFP4 on the attention and MLP, FP8 on the fused projections. |

## Generic

| preset | what it does |
|---|---|
| `all-int8-convrot.yaml` | Everything `int8_tensorwise` (rowwise + 256-wide ConvRot), RTN. No ComfyUI, no prompts, no Hessian (~6 s on 1.2B). |
| `all-int8-convrot-ldlq.yaml` | Same selection quantized with global LDLQ (~45 s for 16p×4s on 1.2B). |
| `all-fp8.yaml` | Everything FP8. Safe starting point for an unfamiliar model. |
| `all-mxfp8.yaml` | Everything MXFP8 (RTN). |
| `all-mxfp8-ldlq.yaml` | Everything MXFP8 quantized with global LDLQ + `actorder: true` (best MXFP8 quality on both Anima and Flux 2 Klein 4B). |
| `all-nvfp4.yaml` | Everything NVFP4 (default 4/6 + 126-candidate FP8 sweep). |

Calibrated presets set `calibration.mode` explicitly (`global` for fast bundle-reusable
LDLQ runs, `sequential` with `sequential.per_block: 1` where sequential calibration
was measured best). Full benchmark tables and historical comparisons live in
[spec_docs/benchmarks.md](../spec_docs/benchmarks.md) and
[spec_docs/04-ptq.md](../spec_docs/04-ptq.md).

## Writing your own

Start from the closest preset and run `--validate-only` until it is clean, then
`--dump-resolved-config` after the first real build to see what each layer
actually got. The schema and matching order are in [config.md](config.md).

Two rules that keep a config honest:

- Put `keep` rules first. Rules are first match wins, so a broad rule above a
  narrow one silently shadows it.
- Keep modulation layers (`adaln_modulation`, `adaLN`) out of quantization unless
  you intentionally test them — they are protected by the default denylist on
  catch-all rules, and naming them explicitly can cost several dB
  (`spec_docs/14-keep-list.md`).

`spec_docs/benchmarks/configs/` keeps the configs that produced the numbers in
`spec_docs/`. They are records, not recommendations.
