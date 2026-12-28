# Stage inference for gptaq

gptaq corrects a layer with the pair `(input to correct from, input the layer
will really see)`. Inside a block, the second only differs from the first after
the block's earlier layers are quantized, so a block is quantized stage by
stage: stage 0 sees the block input unchanged (delta is zero), stage 1 sees the
input after stage 0 was quantized, and so on. A block that is quantized in one
shot always has `dXXT = 0` and gptaq returns plain GPTQ.

## How stages are decided

`ditquant/ptq/stages.py`, in priority order (GPTAQ sequential runs only — RTN,
GPTQ, and LDLQ do not use stages):

1. **`user/architectures/<model_arch>.yaml`** (or `$DITQUANT_USER_DIR/architectures/`) —
   an optional manual override, matched strictly by ComfyUI's detected
   `model_config` class name converted to **lowercase + `_`** (`[a-z0-9_]+`).
   Checkpoint filenames are never used for matching, so renaming a `.safetensors`
   file does not change stage resolution.
   - Examples: `Anima` → `anima.yaml`, `Flux2` → `flux2.yaml`, `Krea2` →
     `krea2.yaml`, `ZImage` → `z_image.yaml`, `MOSSImage` → `moss_image.yaml`,
     `QwenImage21` → `qwen_image21.yaml`, `WAN21_T2V` → `wan21_t2v.yaml`.
   - Each stage is a list of regular expressions matched against the full layer
     name. A file that leaves any layer in a block unplaced is ignored for that
     block and falls back to `StageProbe`.
2. **Runtime execution-order probe (`StageProbe`, default for all models)** —
   attached during GPTAQ's block-entry pass at zero extra full-model forward
   cost. It records the order in which the block's linear layers run and an
   input-tensor fingerprint `(id(x), data_ptr, shape, stride, value summary)`
   (input tensors are kept alive until the pass ends so ids/pointers cannot be
   reused). Parallel projections receiving the exact same untouched tensor
   (e.g. `q_proj`/`k_proj`/`v_proj`, `w1`/`w3`) join one stage; any later
   tensor — including one mutated in place (`x += attn_out`) — produces a
   different fingerprint and opens a new stage even under `torch.inference_mode()`.
3. **Fallback** — one stage per layer in listed order, when neither a file nor
   a probe is available.

### Startup console notice

Every GPTAQ run announces the resolved model architecture and stage source right
after ComfyUI loads the model:

- Auto (default): `gptaq stages: Anima (anima) -> auto (StageProbe; override: user/architectures/anima.yaml)`
- Manual override: `gptaq stages: Anima (anima) -> user/architectures/anima.yaml (manual override)`

`split_stages()` returns `(stages, source)` where `source` is `yaml`, `order`,
or `list`; the per-block log line reports it too.

## Why `StageProbe` is the default (zero built-in arch YAMLs)

- Call order is always a valid topological order: a layer cannot consume a
  tensor produced by a layer that runs later.
- Combining `id(x)` + `data_ptr` + shape/stride + a lightweight value summary
  eliminates the earlier in-place residual-add hazard (`x += ...`) without
  relying on PyTorch's autograd `_version` counter (which is disabled in
  `torch.inference_mode()`).
- On Anima (`blocks.N`), `StageProbe` produces the exact same 6 stages as the
  former shipped `anima.yaml` (`self_attn.{q,k,v}` → `self_attn.output_proj` →
  `cross_attn.{q,k,v}` → `cross_attn.output_proj` → `mlp.layer1` → `mlp.layer2`).
- Keeping `ditquant/` free of model-specific YAML files matches `user/loaders/`:
  core stays architecture-agnostic and `user/architectures/` serves as an opt-in
  escape hatch that never conflicts with `git pull`.

## Cost & reference block layouts

Each stage runs one block-replay pass over the block's captured inputs (or one
full-model pass in the fallback path), because the delta is measured after the
previous stages are quantized.

| ComfyUI `model_config` | Override filename (`lowercase + _`) | Block | Quantizable linears in execution order |
|---|---|---|---|
| `Anima` | `anima.yaml` | `blocks.N` | `self_attn.{q,k,v}_proj`, `self_attn.output_proj`, `cross_attn.{q,k,v}_proj`, `cross_attn.output_proj`, `mlp.layer1`, `mlp.layer2` |
| `ZImage` | `z_image.yaml` | `layers.N` | `adaLN_modulation.0`, `attention.qkv`, `attention.out`, `feed_forward.{w1,w3}`, `feed_forward.w2` |
| `Flux2` | `flux2.yaml` | `double_blocks.N` / `single_blocks.N` | `img_attn.qkv`, `txt_attn.qkv`, `img_attn.proj`, `img_mlp.0`, `img_mlp.2`, `txt_attn.proj`, `txt_mlp.0`, `txt_mlp.2` / `linear1`, `linear2` |
| `MOSSImage` | `moss_image.yaml` | `blocks.N` | detected automatically by `StageProbe` |
| `Krea2` | `krea2.yaml` | `blocks.N` | detected automatically by `StageProbe` |

Layers that receive a conditioning vector rather than the token stream (e.g.
`adaLN_modulation`) get their own stage in call order; their input does not
change when other layers are quantized, so their delta is zero and the stage is
harmless.

## Guardrails

- A block that resolves to one stage logs `WARNING: ... gptaq equals gptq here`
  instead of silently producing a plain GPTQ result.
- A block whose delta stays zero across every stage logs `WARNING: ... the
  correction does nothing for this block`.
- Layers never called during the probe pass are placed in the last stage; their
  delta is zero and gptaq falls back to GPTQ for them.

## Writing a manual override (`user/architectures/<model_arch>.yaml`)

Run GPTAQ once with default `StageProbe` and read the startup line
(`gptaq stages: <Class> (<model_arch>) -> auto ...`) and per-block stage count.
If you need to force a custom grouping, create
`user/architectures/<model_arch>.yaml` where **`<model_arch>` must use
lowercase letters, digits, and underscores (`_`) only** (matching the exact
name shown in the startup log).

Example (`user/architectures/anima.yaml`):

```yaml
# Optional manual GPTAQ stage order for ComfyUI model_config `Anima`.
# File name MUST be ComfyUI's model name in lowercase + `_` (e.g. anima.yaml,
# z_image.yaml, moss_image.yaml). Only needed if StageProbe auto-detection
# misgroups a custom architecture.
stages:
  - ['\.self_attn\.(q_proj|k_proj|v_proj)$']
  - ['\.self_attn\.output_proj$']
  - ['\.cross_attn\.(q_proj|k_proj|v_proj)$']
  - ['\.cross_attn\.output_proj$']
  - ['\.mlp\.layer1$']
  - ['\.mlp\.layer2$']
```

Example (`user/architectures/z_image.yaml`):

```yaml
stages:
  - ['\.attention\.qkv$']
  - ['\.attention\.out$']
  - ['\.feed_forward\.w1$', '\.feed_forward\.w3$']
  - ['\.feed_forward\.w2$']
```

No code change is needed.

## Tests

`tests/test_stages.py`: shared-input grouping, in-place mutation separation
under `torch.inference_mode()`, `normalize_arch_name` / `detect_model_arch`
ComfyUI class matching, `user/architectures/` YAML override and fallback,
uncalled layers, and per-stage GPTAQ Hessian + delta alignment. All run without
a GPU.
