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
| `minimax-h3-int8.yaml` | MiniMax H3 (T2VA / FL2VA) **Tier 1 HQ** (`19.53 GiB`): `int8_tensorwise` (`convrot: 256`, `scale: mse`) + global LDLQ `B=256` OAS (`corr16`, `actorder: true`, `640px` `2:3/16:9` × `32px`, `39f`, `16p×8s`, `cfg: 1.0`, `minimax-h3-default-32.txt`). |
| `minimax-h3-w6a8.yaml` | MiniMax H3 **Tier 2 Compact HQ** (`15.45 GiB`, fits 16 GB VRAM): all 200 `blocks.` in `w6a8_int8` (`group_size: 16`, `convrot: 256`, `actorder: group`) + `token_refiner.` in INT8 `mse` RTN. Reuses the exact same `39f×8s` `B=256` Hessian bundle; runs at INT8 speed across Blackwell, Ampere, and RDNA4. |
| `minimax-h3-nvfp4.yaml` | MiniMax H3 **Tier 3 Fast Low-VRAM** (`11.67 GiB`, `2.05×` BF16 on Blackwell SM 12.0+): all 200 `blocks.` in `nvfp4` with dynamic activation scaling (no static `input_scale`, no AWQ) + `actorder: group`. Reuses the same `39f×8s` `B=256` Hessian bundle (prefer `minimax-h3-w6a8.yaml` in the 15–16 GiB bracket). |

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

## Calibration prompts (`prompts/`) & evaluation samples (`samples/`)

All built-in prompt (`prompts/*.txt`) and evaluation (`samples/*.json`) presets share **1:1 symmetric names** and contain 64 entries interleaved round-robin across 8 categories so any prefix (`max_prompts` / `--max-samples` = `2, 4, 8, 16, 24, 32, 48, 64`) or sequential `per_block` slice stays balanced. Rounds 1–2 (the first 8–16 entries) front-load high-key/low-key dynamic range, smooth gradients vs. fine micro-texture, diverse human framings (portrait, full-body + scenery/architecture, person + animal), and natural typography (signage, posters, clothing) so fast calibration (`8p`/`16p`) and Auto-Plan see representative activations immediately.

Every `prompts/*.txt` and `samples/*.json` pair is strictly disjoint (zero scene or quote overlap). Pass a bare filename (e.g. `prompts: anime-danbooru-64.txt` or `--input illustration-64.json`); `user/{prompts,samples}/` is checked before built-ins. Built-in `samples/*.json` omit `clip` and `vae` so the same spec works across any model family (pass `--clip`/`--clip-type`/`--vae`, or combine multiple `--input` specs for balanced multi-domain comparison).

| preset pair | `prompts/*.txt` (calibration) · `samples/*.json` (evaluation) |
|---|---|
| **`default-64`** | All-around multi-sentence natural language (photo, architecture, signage/clothing typography, macro, cel-shaded/painterly/3D art, diverse human framings) tuned for modern DiTs (Flux, Krea2, Qwen-Image, Z-Image, Lumina2, MOSS, SD3.5). Default for both calibration and Compare. |
| **`illustration-64`** | Broad illustration, art, graphic design, and 3D: modern digital concept art, anime/cel-shading/manga ink, impasto oil/watercolor/gouache, woodblock/sumi-e, posters/packaging/UI typography, flat vector/pixel art, PBR 3D product/architecture/claymation renders. |
| **`photo-64`** | Pure photography across diverse lenses & framings (85mm studio/candid portraits, 28mm/35mm street & natural signage typography, wildlife+person, architecture+person, food/macro still life, sports/apparel typography, aerial/long exposure, monochrome 35mm film). |
| **`anime-natural-64`** | Clean natural-language anime captions (diverse camera framings, cel-shaded/painterly/graphic-poster styles, character+scenery & character+animal, natural signage/clothing typography) for modern natural-caption anime DiTs (Krea2, MossYume, Z-Image, Qwen-Image, Anima). |
| **`anime-danbooru-64`** | Curated, clean Danbooru general tags in canonical Anima order (`[quality/meta/year/safety], [1girl/1boy/no humans], [general tags]`, lowercase + spaces, explicit `safe`, free of `score_*` / meta / white-background spam) for tag-based anime models (Anima, Illustrious, NoobAI, Pony, MossYume). |
| **`sdxl-short-64`** | Concise CLIP-77-safe prompts (<55 words / ≤50 tokens) for SDXL and shorter-caption checkpoints (`samples/sdxl-short-64.json` covers mixed photo + anime). |
| **`video-default-32`** | 32 diverse 5-second general-purpose T2V prompts/samples (8 categories round-robin: anime, portrait, action/sports, wildlife, food/macro, architecture, sci-fi/VFX, street/signage typography) without model-specific shot tags, suitable for Wan 2.1/2.2, LTX, and general video DiTs. |
| **`minimax-h3-default-32`** | 32 MiniMax H3 audio-video prompts/samples following the official H3 prompt guide (`[Shot N]` structure, rich BGM/violin/foley cues, multilingual `<d>[EN/JA/KO]` dialogue, on-screen subtitles & signage typography; `anime-00` Hatsune Miku dancing/V-sign preserved first in `samples/`). |

*(Legacy preset names `danbooru-64.txt`, `dit-natural-64.json`, and `sdxl-mixed-64.json` remain transparently resolved as aliases so existing configs and scripts keep working.)*
