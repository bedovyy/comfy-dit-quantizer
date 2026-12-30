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
| `anima-int8.yaml` | Anima Turbo: `int8_tensorwise` (`scale: mse`) + global LDLQ (`actorder: true`, `cfg: 1.0`, `[1024, 1536]` × `["1:1", "2:3", "3:2"]`, all `default-64` prompts), with `adaln_modulation` and `cross_attn.{k,v}_proj` kept in BF16. |
| `flux2-klein-int8.yaml` | Flux 2 Klein: `int8_tensorwise` + sequential GPTQ (`per_block: 1`, `actorder: true`, 4 steps, `cfg: 1.0`). |
| `moss-int8.yaml` | MOSS-Image / MOSS-TARD: `int8_tensorwise` (`scale: mse`) + global LDLQ (`actorder: true`, `steps: 16`, `[1024, 1536]`, `layers.0` and non-block layers kept in BF16). |
| `moss-nvfp4.yaml` | MOSS-Image / MOSS-TARD mixed NVFP4 + INT8 (HQ): middle `ffn_up_gate` (`3..36`) in NVFP4 (`input_scale: true`, `actorder: group`), rest in INT8 `mse` (remove the `proj.qkv` rule to switch middle `3..36` QKV layers to NVFP4 for faster speed). |

*(CLI RTN quantization of Hugging Face text encoders via `replace_names` and multi-shard merging remains supported; see [spec_docs/03-config.md](../spec_docs/03-config.md#text-encoder-cli-notes) for a reference recipe.)*

## Generic

| preset | what it does |
|---|---|
| `all-int8-convrot.yaml` | Everything `int8_tensorwise` (rowwise + 256-wide ConvRot), RTN. No ComfyUI, no prompts, no Hessian (~6 s on 1.2B). |
| `all-int8-convrot-ldlq.yaml` | Same selection with global LDLQ (`32` prompts, `actorder: true`). Omits `clip`/`vae` — pass `--clip`/`--clip-type` on CLI or select them in the WebUI. |
| `all-fp8.yaml` | Everything FP8 (`float8_e4m3fn`), RTN. Safe starting point for an unfamiliar model. |
| `all-mxfp8.yaml` | Everything MXFP8, RTN. |
| `all-mxfp8-ldlq.yaml` | Everything MXFP8 with global LDLQ (`32` prompts, `actorder: true`; best MXFP8 quality). Omits `clip`/`vae` — pass `--clip`/`--clip-type` on CLI or select them in the WebUI. |
| `all-nvfp4.yaml` | Everything NVFP4 (default 4/6 + 126-candidate FP8 sweep), RTN. |
| `all-nvfp4-ldlq.yaml` | Everything NVFP4 with global LDLQ (`32` prompts, `actorder: group`, `options.input_scale: true`; optional `awq: true` commented). Omits `clip`/`vae` — pass `--clip`/`--clip-type` on CLI or select them in the WebUI. |

Calibrated presets set `calibration.mode` explicitly (`global` with `max_prompts: 32` for fast bundle-reusable
LDLQ runs, `sequential` where sequential calibration is desired). Full 64-sample trade-off tables live in
[spec_docs/model-benchmarks.md](../spec_docs/model-benchmarks.md) (historical studies in
[spec_docs/benchmarks.md](../spec_docs/benchmarks.md) and [spec_docs/04-ptq.md](../spec_docs/04-ptq.md)).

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
  ([spec_docs/mixed-precision-benchmarks.md](../spec_docs/mixed-precision-benchmarks.md), [spec_docs/history/14-keep-list.md](../spec_docs/history/14-keep-list.md)).

`spec_docs/benchmarks/configs/` keeps the configs that produced the numbers in
`spec_docs/`. They are records, not recommendations.

## Calibration prompts (`prompts/`)

All built-in prompt files contain 64 prompts interleaved round-robin across 8 categories so any prefix (`max_prompts: 8, 16, 24, 32, 48, 64`) or sequential `per_block` slice stays balanced. Pass a bare filename (e.g. `prompts: danbooru-64.txt`) in YAML or `--prompts`; `user/prompts/` is checked before `prompts/`.

| preset | style & best fit |
|---|---|
| `default-64.txt` | Rich multi-clause natural language for modern DiTs (Flux, Z-Image, Qwen-Image, Lumina2, Krea2, SD3.5). Used when `calibration.prompts` is omitted. |
| `danbooru-64.txt` | Authentic Danbooru general tags for anime models (Anima, Illustrious, NoobAI, Pony). Zero overlap with `samples/anime-danbooru-64.json`. |
| `illustration-64.txt` | Artistic & illustration prompts across distinct media (ink, watercolour, oil, ukiyo-e, pixel art, vector). |
| `photo-64.txt` | Photographic & realistic scenes (monochrome, film grain, macro, long exposure, portraits). |
| `sdxl-short-64.txt` | Concise SDXL-style natural language for shorter-caption checkpoints. |

## Evaluation samples (`samples/`)

Built-in `compare` specs omit `clip` and `vae` so the same 64-prompt evaluation set works across any model family (pass `--clip`/`--clip-type`/`--vae` on CLI or select them in the WebUI Runtime panel; use `--max-samples` to slice).

| preset | style & defaults |
|---|---|
| `dit-natural-64.json` | 64 rich natural-language prompts (`steps: 8`, `cfg: 1`, `1024×1024`, `euler`). General DiT default. |
| `anime-danbooru-64.json` | 64 Danbooru-tag prompts with anime negative prompt (`steps: 8`, `cfg: 1.0`, `1024×1024`, `euler`). Disjoint from `prompts/danbooru-64.txt`. |
| `sdxl-mixed-64.json` | 64 mixed concise natural-language prompts (`steps: 8`, `cfg: 1.0`, `1024×1024`, `euler`). |
