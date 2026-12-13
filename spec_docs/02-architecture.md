# 02 — Structure

## Modules

```
quantize.py            entry point (repo root, backward compatible)
ditquant/
  cli.py               argparse → config → pipeline
  config.py            YAML/JSON loading, schema validation, Config/Rule
  policy.py            layer name → (QuantType, QuantContext). first match
  pipeline.py          orchestration, metric collection, --dump
  source.py            safetensors streaming reader + dequantization (--requantize)
  checkpoint.py        writer (comfy_quant | metadata), replace_names
  metrics.py           sqnr/cos/rel_err, fp32 per chunk
  sample_input.py      load_prompts(); reference images for editing models go here too
  data/prompts.txt     20 default calibration prompts
  scale/__init__.py    amax | percentile | mse (scalar/rowwise)
  quant_type/
    base.py            QuantType contract + registry
    fp8.py int8.py nvfp4.py mxfp8.py convrot_w4a4.py w4a8.py offline.py
  ptq/
    __init__.py        calibrate(): load ComfyUI → hooks → save bundle
    comfy_env.py       sys.path insertion, args_parsing=False, load/unload
    inputs.py          empty_latent / sample / encode (via comfy.sample)
    hooks.py           forward_pre_hook → H accumulation (GPU chunks → CPU)
    hessian.py         bundle save/load, fingerprint
    gptq.py            GPTQ column loop
webui/server.py        stdlib HTTP + SSE, invokes only the CLI
webui/index.html       single-file UI
tools/compare_weights.py   T1: weight-space comparison (model required)
tools/check_comfy_load.py  verify actual ComfyUI load
tests/                 unittests that run without a model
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
    algorithms: frozenset[str]     # {"rtn"} / {"rtn","gptq"}
    offline: bool                  # offline calibration required → error

    def check(ctx)                          # config validation (with error messages)
    def make_scale(w, ctx) -> Tensor        # scalar or [N,1]
    def quantize(w, ctx, *, scale=None, prepared=False) -> QuantizedTensor
    def quantize_block(w[N], scale) -> Tensor   # GPTQ inner loop (fixed scale)
    def rotation(k, ctx) -> Tensor | None       # convrot family only
    def comfy_conf(qt) -> dict
    def state_dict(qt, prefix) -> dict          # key convention owned by ck
    @classmethod load(prefix, get, conf) -> Tensor   # --requantize
```

## Format matrix (v1)

| policy | comfy format | scale | algorithm | notes |
|---|---|---|---|---|
| `float8_e4m3fn` / `float8_e5m2` | same | amax/mse/percentile | rtn/gptq | scale injection possible |
| `int8_tensorwise` | int8_tensorwise | ditto | rtn/gptq | |
| `int8_rowwise` | int8_tensorwise | ditto | rtn/gptq | amax delegated to ck, otherwise three local lines |
| `int8_convrot` | int8_tensorwise + convrot | ditto | rtn/gptq | rotation via ck `rotate_int8_convrot_weight` |
| `nvfp4` | nvfp4 | ditto (tensor scale) | rtn | block scale handled by the kernel |
| `mxfp8` | mxfp8 | amax/none | rtn | E8M0, decided by the kernel |
| `convrot_w4a4` | convrot_w4a4 | amax/none | rtn | |
| `w3a8`/`w4a8`/`w5a8`/`w6a8` | w3a8_int8/asym_w4a8_int8/… | amax/none | rtn | symmetric forced |
| `awq_w4a16`/`svdquant_w4a4`/`mxfp4` | — | — | — | validation error |

## Error policy

| situation | handling |
|---|---|
| `mxfp8` + `scale: mse` | validation error ("block scale is decided by the kernel") |
| `mxfp8`/`convrot_w4a4`/`w4a8` + `algorithm: gptq` | validation error (v2) |
| offline format | validation error (with reason) |
| `w4a8` + `options.symmetric: false` | validation error (ComfyUI does not use correction) |
| K not divisible by the rotation group (256) | runtime error (includes layer name) |
| 3D tensor / non-quantizable dtype | keep original + one warning |
| already-quantized input (no `--requantize`) | error |

## Adding a format

1. Write `ditquant/quant_type/mxfp4.py`: `@register class MXFP4(QuantType)` + `name`, `comfy_format`, `scales`, `algorithms`, `quantize`, `comfy_conf`, `load`
2. Add a rule in `configs/`. Done. (registry auto-discovery, no other files modified)
3. Verify with synthetic tensors via `python quantize.py <cfg> --test` → verify loading via `tests/check_comfy_load.py`
