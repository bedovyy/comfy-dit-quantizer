# 03 — config: design rationale

The schema reference is in `docs/config.md`. Only **why it looks this way** is kept here.

## Everything is validated at load time

`parse()` finishes before opening a single tensor. Unknown keys, unknown policies,
broken regexes, and impossible combinations (an algorithm a format does not accept) are all caught here.
Reason: a build takes tens of minutes with model load + calibration. If one typo
explodes 30 minutes later, those 30 minutes are thrown away entirely. For the same reason `--validate-only`
runs without a checkpoint.

## Invariants of rule interpretation

Application order: `scope` → rules (first match from the top) → `default`, filtered by `selection.py` structural defaults (`small-N`, `not-in-indexed-block`, `denylist`).

- **A dead rule is an error.** `match: []` can never catch any layer, so it is rejected.
  Conversely `match: [""]` is a full match and is allowed (the empty string is contained in every name).
- **Structural defaults protect broad patterns.** Physical kernel constraints (2-D shape, block alignment) always keep incompatible layers. Soft defaults (`small-N`, `not-in-indexed-block`, `denylist` in `selection.py`) keep embeddings, norms, heads, and `adaln`/`modulation` branches under catch-all patterns (`match: [""]` or `default`), while still letting a rule override them when it explicitly names the layer (and for `denylist`, contains the denied token).
- **The first match wins.** So a broad rule placed above a narrow one silently shadows
  the narrow rule below it. The convention of putting `keep` at the top came from this.

## Paths: a file name alone is fine

The config file **contains no absolute paths.** If a value is an actual file, it is used
as-is; otherwise it is located the way ComfyUI locates it.

1. `ditquant/paths.py:resolve_model()` resolves names without importing ComfyUI
   or torch: it searches `models/<folder>` under the ComfyUI root (`--comfyui`
   or `COMFYUI_PATH`: diffusion → `diffusion_models/`, `unet/`; clip →
   `text_encoders/`, `clip/`; vae → `vae/`) plus every extra folder parsed
   directly from `extra_model_paths.yaml`.
2. Inside `ComfyEnv` (when loading CLIP/VAE or running `--dump-paths`), ComfyUI's
   own `folder_paths` is consulted alongside the same resolved folders.
3. If that still fails, the error states exactly **where it searched**.

If `calibration.prompts` is a relative path, the directory containing the config file is checked first.
This makes it possible to ship a config and its prompt set together.

## The VAE is recorded only

Calibration runs in latent space, so no decoding is needed. The reason it still accepts
`calibration.vae` is that **the evaluation spec inherits the VAE from the checkpoint header**
(`compare_latents.py --images`). The quantization itself never touches the VAE. What the build
actually needs is only a ComfyUI root (`--comfyui` or `COMFYUI_PATH`) and `clip`.

## Two containers

| value | output |
|---|---|
| `comfy_quant` (default) | `<layer>.comfy_quant` uint8 JSON per layer |
| `metadata` | header `_quantization_metadata = {"format_version":"1.0","layers":{...}}` |

Both were confirmed to load in ComfyUI v0.48. `metadata` is a legacy layout read by
`convert_old_quants()` in ComfyUI and converted to `comfy_quant`, so use it only when
rewriting a model already distributed in that form.

## CLI contract

- `--validate-only` writes `{"ok":true,"config":{...}}` or `{"ok":false,"errors":[...]}` to
  stdout and exits with 0/2. WebUIs and scripts only look at this JSON.
- Writes `PROGRESS {"i":n,"n":total,"layer":"..."}` one line at a time to stdout when stdout is not a terminal (parsed by the WebUI; sequential mode reports each block as `i/n`). On a terminal the same progress is one tqdm line: the layer being quantized and the weights done.
- Exit codes: 0 success, 2 config/unsupported error, 3 `--fail-under` not met, 130 interrupted.
- `--help` and `--version` run without torch (`ditquant/catalog.py`).

## What was removed

- `skip:` — top-level skip list was replaced by `selection.py` defaults + explicit `policy: keep` rules (decision 12).
- `version:` — was never read once. If a schema version becomes needed, it will be introduced then, with meaning.
- `auto:` — was a reserved key for automatic mixed-precision. Layer-local `auto:` selection does not hold
  (decision 41, `history/14-keep-list.md`); hardware-aware mixed-precision planning now lives outside configs as
  standalone `main.py plan` (`tools/plan_mixed.py`, decision 52), which emits explicit YAML configs rather
  than reintroducing an implicit `auto:` key.

## Text encoder CLI notes

`configs/` ships diffusion presets only (matching the tool's DiT focus and the WebUI's `diffusion_models` picker). CLI RTN quantization of sharded Hugging Face text encoders still works via multi-file `SRC...`, `scope`, and `replace_names` (and `container: metadata` when targeting legacy loaders). Reference recipe (formerly `configs/te_gemma-4-fp8.yaml`):

```yaml
scope: ["language_model"]
replace_names:
  "model.audio_tower": "audio_model"
  "model.embed_audio": "audio_projector"
  "model.language_model": "model"
  "model.embed_vision": "multi_modal_projector"
  "model.vision_tower": "vision_model"
rules:
  - {match: ["k_proj", "o_proj", "q_proj", "v_proj", "per_layer_input_gate", "per_layer_projection"], policy: "keep"}
  - {match: ["embed_tokens", "embed_tokens_per_layer", "per_layer_model_projection", "down_proj", "gate_proj", "up_proj"], policy: "float8_e4m3fn"}
```

```bash
python main.py quantize my-te.yaml shard-00001-of-00003.safetensors shard-00002-of-00003.safetensors shard-00003-of-00003.safetensors te-fp8.safetensors
```

