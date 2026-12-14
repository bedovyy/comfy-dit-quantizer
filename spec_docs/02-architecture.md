# 02 — Structure

## Modules

```
quantize.py            entry point (repo root, backward compatible)
ditquant/
  cli.py               argparse → config → pipeline (--help works without torch)
  catalog.py           policy/algorithm/scale/dtype names only (torch-free)
  config.py            YAML/JSON loading, schema validation, Config/Rule
  policy.py            layer name → (QuantType, QuantContext). first match
  pipeline.py          orchestration, metric collection, --dump-resolved-config
  paths.py             model name → actual file (ComfyUI folder_paths preferred)
  provenance.py        build record in the checkpoint header
  source.py            safetensors streaming reader + dequantization (--requantize)
  checkpoint.py        writer (comfy_quant | metadata), replace_names
  metrics.py           sqnr/cos/rel_err, w_err (activation-weighted), fp32 per chunk
  sample_input.py      load_prompts(); reference images for editing models go here too
  data/prompts.txt     64 default calibration prompts
  scale/__init__.py    amax | percentile | mse (scalar/rowwise)
  quant_type/
    base.py            QuantType contract + registry
    fp8.py int8.py nvfp4.py mxfp8.py convrot_w4a4.py w4a8.py
    offline.py         unimplemented format names (for validation errors)
  ptq/
    __init__.py        calibrate(): load ComfyUI → hooks → save bundle
    comfy_env.py       sys.path insertion, args_parsing=False, load/unload
    inputs.py          empty_latent / sample / encode (via comfy.sample)
    hooks.py           forward_pre_hook → H accumulation (GPU chunks → CPU)
    hessian.py         bundle save/load, cache key
    algo/              gptq.py ldlq.py gptaq.py + rtn (algorithm axis)
webui/server.py        stdlib HTTP + SSE, invokes only the CLI
webui/index.html       single-file UI
tools/compare_weights.py   T1: weight-space comparison (model required)
tools/compare_latents.py   T2: latent agreement
tools/time_inference.py    median-of-N inference time
tools/check_comfy_load.py  verify actual ComfyUI load
tests/                 pytest (no model needed, torch required)
```

## Pipeline

```
run(cfg, srcs, dst)
  ├─ needs_hessian? → load bundle or calibrate()
  ├─ for src: Source(src)                # safe_open, one tensor at a time
  │    for key in weights:
  │      layer = key - ".weight"
  │      qtype, ctx = plan.resolve(layer)     # skip/scope/rule
  │      w = dequantize(layer) if already quantized
  │      qtype=None → add_plain(downcast(w))
  │      not 2D → add_plain + warning once
  │      w.to(device) → [gptq] → qtype.quantize → add_quantized
  │      metrics: compare(w, qt.dequantize())
  └─ writer.save(dst)
```

## QuantType contract

```python
class QuantType:
    name: str                      # the policy value in the config
    comfy_format: str              # comfy_quant "format"
    scales: frozenset[str]         # {"amax","mse","percentile"} / {"amax","none"}
    algorithms: frozenset[str]     # informational only: the real gate is family-based (see below)
    algo_block: int | None         # algorithm column-block cap (block-scale formats)
    offline: bool                  # offline calibration required → error

    def check(ctx)                          # config validation (with error messages)
    def make_scale(w, ctx) -> Tensor        # scalar or [N,1]
    def freeze(w, ctx) -> grid              # freeze the grid before the loop (default: make_scale)
    def quantize_block(w, grid, col=None) -> Tensor  # one column, fixed grid
    def quantize(w, ctx, *, scale=None, prepared=False) -> QuantizedTensor
    def grid_step(grid) -> float | None     # actual step size used by the trust region
    def refit_channel(w, wq, H) -> (Tensor, Tensor) | None  # absorb the fp32 channel scale
    def rotation(k, ctx) -> Tensor | None   # convrot family only
    def comfy_conf(qt) -> dict
    def state_dict(qt, prefix) -> dict      # key convention owned by ck
    @classmethod load(prefix, get, conf) -> Tensor   # --requantize
```

A format joins the algorithm axis under three conditions: `freeze` hands back a grid,
`quantize_block` receives **one column**, and `quantize(..., prepared=True)` stores the codes
chosen by the loop. `algorithms` is now informational, and the gate is decided by
`algorithm_family()` (e.g., ldlq/gptaq → gptq family).
`tests/check_matrix.py` runs every format × algorithm × scale combination through the real path.

## Format matrix

| policy | comfy format | scale | algorithm | notes |
|---|---|---|---|---|
| `float8_e4m3fn` / `float8_e5m2` | same | amax/mse/percentile | rtn/gptq family | scale injection possible |
| `int8_tensorwise` | int8_tensorwise | ditto | rtn/gptq family | |
| `int8_rowwise` | int8_tensorwise | ditto | rtn/gptq family | amax delegated to ck, otherwise three local lines |
| `int8_convrot` | int8_tensorwise + convrot | ditto | rtn/gptq family | per_channel(rowwise) + rotation |
| `nvfp4` | nvfp4 | ditto (tensor scale) | rtn/gptq family | block scale handled by the kernel, `algo_block=16` |
| `mxfp8` | mxfp8 | amax/none | rtn/gptq family | E8M0, `algo_block=32` |
| `convrot_w4a4` | convrot_w4a4 | amax/none | rtn/gptq family | |
| `w3a8` / `w4a8` | w3a8_int8 / asym_w4a8_int8 | amax/none | rtn/gptq family | symmetric forced, `algo_block=16` |
| `w5a8` / `w6a8` | w5a8_int8 / w6a8_int8 | amax/none | rtn only | uniform storage: no level table |
| `awq_w4a16` / `svdquant_w4a4` / `mxfp4` | — | — | — | **Not implemented**. Only the name is registered, so the config fails with a reason (`quant_type/offline.py`) |

## Error policy

| situation | handling |
|---|---|
| `mxfp8` + `scale: mse` | validation error ("block scale is decided by the kernel") |
| `w5a8`/`w6a8` + `algorithm: gptq` family | validation error (uniform storage: no grid to freeze) |
| offline format | validation error (with reason) |
| `w4a8` + `options.symmetric: false` | validation error (ComfyUI does not use correction) |
| K not divisible by the rotation group (256) | runtime error (includes layer name) |
| 3D tensor / non-quantizable dtype | keep original + one warning |
| already-quantized input (no `--requantize`) | error |

## Adding a format

1. Write `ditquant/quant_type/mxfp4.py`: `@register class MXFP4(QuantType)` + `name`, `comfy_format`, `scales`, `algorithms`, `quantize`, `comfy_conf`, `load`
2. Add a rule in `configs/`. Done. (registry auto-discovery, no other files modified)
3. Verify with synthetic tensors via `python quantize.py <cfg> --test` → verify loading via `tools/check_comfy_load.py`
