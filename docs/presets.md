# Presets

`configs/` holds one file per model family, each with the settings that were
measured on it. Copy one and edit rather than starting from an empty file.

```bash
python quantize.py configs/anima-turbo.yaml model.safetensors out.safetensors
```

Command-line flags win over the file and replace only the key they name, so a
preset can be re-run with a different scale or algorithm without editing it.

## Diffusion models

| preset | what it does |
|---|---|
| `anima-base.yaml` | Anima base: int8 with the measured calibration settings, GPTQ block by block. |
| `anima-turbo.yaml` | Anima Turbo: `int8_tensorwise` + LDLQ, `adaln_modulation` kept in bf16. Global calibration, 4 steps, first 32 prompts (16.44 dB / LPIPS 0.0816 on the 32-sample eval); 1.62x over bf16, cfg 1.0. |
| `flux2-klein-base.yaml` | Flux 2 Klein 4B: int8. |
| `flux-2-klein-9b-nvfp4.yaml` | Flux 2 Klein 9B: NVFP4 with the first block's attention kept, FP8 elsewhere. |
| `sdxl.yaml` | SDXL: FP8 on the transformer blocks, NVFP4 on attention. |
| `z-image-fp8.yaml` | Z-Image: the first and last layers kept, FP8 in between, NVFP4 default. |
| `z-image-turbo-nvfp4.yaml` | Z-Image Turbo: NVFP4 with the ends kept. |
| `ltx2_3-mxfp8.yaml` | LTX-2.3 video: MXFP8, first two and last two blocks kept. |
| `ernie-image-fp8.yaml` | Ernie Image: FP8, `adaLN` and the attention norms kept. |
| `ernie-image-int8.yaml` | Ernie Image: int8 with rowwise scales and no rotation, same exemptions. |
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
| `all-int8-convrot.yaml` | Everything int8 with the rotation, RTN. No ComfyUI, no prompts, no Hessian: the fast one, and the one the README starts from. |
| `all-int8-convrot-ldlq.yaml` | The same selection, quantized with LDLQ after one global calibration pass (~45 s for 16p×4s on a 1.2B model; ~2 min at 64p). |
| `all-fp8.yaml` | Everything FP8. The one to reach for when a model is unknown. |
| `all-mxfp8.yaml` | Everything MXFP8. |
| `all-nvfp4.yaml` | Everything NVFP4. |
| `all-merge.yaml` | Nothing quantized: copies and merges the sources. Use it to join shards or to rewrite a checkpoint in another container. |

Presets that calibrate name their `mode` explicitly, because the right one
depends on the algorithm rather than on taste. The current 280-layer numbers
([spec_docs/04-ptq.md](../spec_docs/04-ptq.md)) put global ahead for both
calibrated presets: gptq 16.17 dB global against 15.46 sequential, ldlq 15.89
against 14.88 — with the caveat that global calibrates on 64 prompts and the
sequential arm on 1 per block (`per_block: 1`), so the mode effect is not
isolated. The older numbers that pinned `sequential` (15.33 against 12.79) came
from a 254-layer, 16-prompt run and no longer apply; `anima-turbo.yaml` now uses
`mode: global` (4 steps, 32 prompts), while `anima-base.yaml` still pins
`sequential` and is due a re-check. [calibration.md](calibration.md) has
the table and its caveats.

The sequential presets also pin `per_block: 1` explicitly: `per_block` omitted
now means every prompt in the file, and 1 preserves the previous implicit
default the presets were using. That is not a claim that 1 is best, and
it is not always the measured setting — anima-turbo's 16.72 dB headline was
measured with `--per-block 2`
([spec_docs/14-keep-list.md](../spec_docs/14-keep-list.md)), so reproducing
that exact number needs `per_block: 2`; switching the preset to 2 is a separate
decision. `per_block: 1` is a practical trade-off — the results disagree by
model and bit width
([spec_docs/04-ptq.md](../spec_docs/04-ptq.md#prompts-per-block-more-is-worse),
[spec_docs/10-calibration-sensitivity.md](../spec_docs/10-calibration-sensitivity.md),
[spec_docs/benchmarks.md](../spec_docs/benchmarks.md)).

## Writing your own

Start from the closest preset and run `--validate-only` until it is clean, then
`--dump-resolved-config` after the first real build to see what each layer
actually got. The schema and the matching order are in [config.md](config.md).

Two rules that keep a config honest:

- Put `keep` rules first. Rules are first match wins, so a broad rule above a
  narrow one silently shadows it.
- Name the modulation layers. In Anima they are worth 4.4 dB and are the first
  thing a per-layer error ranking will throw away
  (`spec_docs/14-keep-list.md`).

`spec_docs/benchmarks/configs/` keeps the configs that produced the numbers in
`spec_docs/`. They are records, not recommendations.
