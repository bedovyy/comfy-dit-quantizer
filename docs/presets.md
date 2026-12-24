# Presets

`configs/` holds one file per model family, each kept minimal and ready to copy
and edit.

```bash
python main.py quantize configs/anima-int8.yaml model.safetensors out.safetensors
```

Command-line flags win over the file and replace only the key they name, so a
preset can be re-run with a different scale, algorithm, or calibration budget
without editing it.

## Diffusion models

| preset | what it does |
|---|---|
| `anima-int8.yaml` | Anima Turbo: `int8_tensorwise` + global LDLQ (4 steps, `cfg: 1.0`, first 32 prompts), `adaln_modulation` kept in BF16. |
| `flux2-klein-int8.yaml` | Flux 2 Klein: `int8_tensorwise` + sequential GPTQ (`per_block: 1`, `actorder: true`, 4 steps, `cfg: 1.0`). |
| `moss-image-int8.yaml` | Moss Image: `int8_tensorwise` + global LDLQ (`moss_image` CLIP + `flux2-vae`). |

## Text encoders

These quantize a Hugging Face style text encoder into the layout ComfyUI loads.
`te_gemma-4-*` additionally use `replace_names` to rename the multimodal towers,
and `te_gemma-4-nvfp4` writes `container: metadata`, the older layout.

| preset | what it does |
|---|---|
| `te_gemma-4-fp8.yaml` | Gemma 4 text encoder: FP8, with the multimodal towers renamed. |
| `te_gemma-4-nvfp4.yaml` | Gemma 4: NVFP4, metadata container. |
| `te_mistral3-fp8.yaml` | Mistral 3: FP8 on the MLP and attention. |
| `te_qwen2.5-vl-7b-mixed.yaml` | Qwen2.5-VL 7B: NVFP4 on attention, FP8 on the MLP, the merger kept. |
| `te_qwen3.5-fp8.yaml` | Qwen 3.5: FP8 on every projection. |
| `te_qwen3.5-nvfp4mixed.yaml` | Qwen 3.5: NVFP4 on the attention and MLP, FP8 on the fused projections. |

## Generic

| preset | what it does |
|---|---|
| `all-int8-convrot.yaml` | Everything `int8_tensorwise` (rowwise + 256-wide ConvRot), RTN. No ComfyUI, no prompts, no Hessian (~6 s on 1.2B). |
| `all-int8-convrot-ldlq.yaml` | Same selection with global LDLQ. Omits `clip`/`vae` — pass `--clip`/`--clip-type` on CLI or select them in the WebUI. |
| `all-fp8.yaml` | Everything FP8 (`float8_e4m3fn`), RTN. Safe starting point for an unfamiliar model. |
| `all-mxfp8.yaml` | Everything MXFP8, RTN. |
| `all-mxfp8-ldlq.yaml` | Everything MXFP8 with global LDLQ + `actorder: true` (best MXFP8 quality). Omits `clip`/`vae` — pass `--clip`/`--clip-type` on CLI or select them in the WebUI. |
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
