# 01 — Decision log

Settled for the v2 design. This document takes precedence over the code; when changing anything, fix this file first.

## Scope

| # | Decision |
|---|---|
| 1 | input = original ComfyUI checkpoint, output = a single safetensors loaded as-is by ComfyUI |
| 2 | No output sharding (ComfyUI `load_torch_file` loads the entire single file) |
| 3 | MoE/3D tensors excluded — quantize only 2D weights, keep the rest as originals |
| 4 | Streaming: read the input one tensor at a time, accumulate the output in a dict, save once at the end |
| 5 | VRAM: split Phase 0 (calibration) and Phase 1 (quantization) with an unload between them; Phase 1 keeps only one layer on the GPU |
| 6 | `dequantize()` uses the original dtype. fp32 only inside metric-computation chunks |

## Formats

| # | Decision |
|---|---|
| 7 | Format = one file, `ditquant/quant_type/<name>.py`; auto-discovery via `pkgutil` + `@register` |
| 8 | nvfp4 4/6 scale search dropped (unsupported by ck; rtn uses `ck.quantize_nvfp4` as-is) |
| 9 | `w3a8_int8/asym_w4a8_int8/w5a8_int8/w6a8_int8` included (one ck call each; loader supported by ComfyUI v0.32.0+) |
| 10 | `awq_w4a16`, `svdquant_w4a4`, `mxfp4` are registered but raise an explicit error at config validation |
| 11 | int8 is one policy, `int8_tensorwise` (the comfy_kitchen format string): rowwise scale + 256-wide ConvRot by default. `per_channel`, `convrot`, `convrot_groupsize` are experimental rule options, not separate policies |
| 12 | Embedding tables are excluded by default (`skip` default) — ComfyUI does not treat them as Linear, and packed formats change the shape |

## Scale / algorithm

| # | Decision |
|---|---|
| 13 | `scale` and `algorithm` are orthogonal axes, both under a rule |
| 14 | `scale` default = `amax` |
| 15 | `algorithm` default = `rtn`. Every implemented format accepts the algorithm family (rtn / gptq / ldlq / gptaq; see `08`) |
| 16 | ~~GPTQ for nvfp4/mxfp8/convrot_w4a4/asym_w4a8_int8 deferred~~ done: each format freezes its grid in `freeze()` and joins the family through `quantize_block` + `quantize(..., prepared=True)` |
| 17 | Impossible combinations are a **config validation stage error**. No runtime fallback |

## config

| # | Decision |
|---|---|
| 18 | YAML by default. Existing JSON is also readable |
| 19 | `container: comfy_quant \| metadata`; `comfy_quant` when unspecified |
| 20 | `protected` dropped → `policy: keep` |
| 21 | `match: []` is a validation error (dead rule), `match: [""]` matches everything |
| 22 | Unknown policy/key/regex errors are validation errors (no silent pass-through of typos) |
| 23 | Rules take the first match from the top. YAML sequence order is preserved |
| 24 | Per-rule regex matching via `regex: true` |
| 25 | `downcast_fp32` is top-level; `output`/`report` sections removed → CLI options |
| 26 | `replace_names` retained (TE prefix rewriting) |

## PTQ

| # | Decision |
|---|---|
| 27 | Calibration accepts bf16/fp16 originals only; anything else errors, bypassable with `--requantize` |
| 28 | Calibration uses `sys.path` insertion + `comfy.sample.sample()` without modifying ComfyUI code |
| 29 | CLIP path/type are specified in the config; a `--detect-clip` that only suggests was planned and never built |
| 30 | Hessian bundles are format-independent → content-addressed cache, skip Phase 0 on a key hit (`--hessian-dir`) |
| 31 | Hessian memory cap defaults to 8GB; abort when exceeded |
| 32 | ~~Sequential propagation (block mode) excluded from v1~~ done: `calibration.mode: sequential` (default stays `global`) |
| 33 | `input_scale` dropped — ComfyUI handles it with online activation amax, and per-step differences are too large for a fixed gain |
| 34 | Default prompts come from `ditquant/data/prompts.txt`; `load_prompts()` reads the file (no built-in constants) |
| 35 | `tests/` holds unit tests that run without a model; `tools/` holds tools that need a model/GPU |
| 36 | Hessian bundles are lower-triangular + fp16 by default (switch with `--hessian-dtype fp32`); bf16 excluded for poor tail quality |
| 37 | pinv fallback is forbidden on Cholesky failure — retry with damping raised 10x at a time, and error if it still fails |
| 38 | Calibration group splitting is automatic (`ΣK²` vs available RAM), forced with `-g N`. Results are bit-identical |
| 39 | T2 results are viewed in the WebUI; no separate HTML report, the tools emit only JSON + PNG |
| 40 | T2 sample inputs are `webui/samples/*.json` (clip/vae/samples); metrics cover the latent space only |
| 41 | **mixed precision automation dropped.** Sensitivity depends on the model structure, so a universal automatic choice is not viable. Layer error rankings are unrelated to end-to-end results (`13`, `14`), and per-class sensitivity tables must be re-measured for every structure. Provided only via per-model presets (`configs/*.yaml`) |

## v2 TODO

1. ~~nvfp4 / mxfp8 / convrot_w4a4 / asym_w4a8_int8 GPTQ~~ — done (every format freezes its grid; `08`)
2. ~~`auto` section: auto-promote sensitive layers~~ — discarded (decision 41). `spec_docs/13`, `14`
3. ~~Sequential propagation (block mode) calibration~~ — done (`calibration.mode: sequential`, decision 32)
4. ~~T2 latent evaluation harness (`tools/compare_latents.py`)~~ — done
5. int8 K-blockwise scales — requires adding ComfyUI/ck formats first
6. Re-measure after the review fixes: LDLQ `actorder` (permutation direction corrected) and the nvfp4 algorithm rows of `08`

Done: 6 lower-triangular + fp16 (decision 36) · 7 group splitting (decision 38) · 8 lazy load (no measured gain, reverted)

## Policy naming and options (2026-12-17)

| # | Decision |
|---|---|
| 42 | Policy names equal the `comfy_quant` format strings (`w3a8_int8`, `asym_w4a8_int8`, `w5a8_int8`, `w6a8_int8`, `convrot_w4a4`, `int8_tensorwise`). Sizes that used to be module constants (`group_size`, `convrot_groupsize`) and the int8 `per_channel`/`convrot` switches are experimental rule options; the defaults are the measured configuration and only `spec_docs` mentions them |
