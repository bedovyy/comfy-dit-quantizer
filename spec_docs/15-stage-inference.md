# Stage inference for gptaq

gptaq corrects a layer with the pair `(input to correct from, input the layer
will really see)`. Inside a block, the second only differs from the first after
the block's earlier layers are quantized, so a block is quantized stage by
stage: stage 0 sees the block input unchanged (delta is zero), stage 1 sees the
input after stage 0 was quantized, and so on. A block that is quantized in one
shot always has `dXXT = 0` and gptaq returns plain GPTQ.

## The old mapping

`pipeline.py` used to carry `_stage_index()`, a table of Anima suffixes
(`.self_attn.`, `.cross_attn.`, `.mlp.layer1`, `.mlp.layer2`) with `0` as the
default. Any model whose layer names did not contain those substrings put every
layer of a block in stage 0, so the delta pass ran before anything was
quantized and the correction did nothing. That is why the first z_image and
flux2 runs could not have shown an alpha effect.

## How stages are decided now

`ditquant/ptq/stages.py`, in priority order:

1. **`ditquant/architectures/<family>.yaml`** — an explicit stage list, if one
   exists for the source. The family is the longest prefix of the source stem
   (split on `-`, `_`, `.`) that names a file: `anima-turbo` -> `anima.yaml`,
   `z_image_turbo_bf16` -> `z_image.yaml`, `flux2-klein-4b` -> `flux2.yaml`.
   Each stage is a list of regular expressions matched against the full layer
   name. A file that leaves a layer unplaced is ignored for that block.
2. **The execution-order probe** (`StageProbe`) — used only by the GPTAQ path,
   where it is attached next to `NativeCapture` during the block-entry
   native/probe pass, so it costs no extra forward. GPTQ and LDLQ run a single
   `HessianCollector` pass and never build stages. It records the order in
   which the block's linear layers run and the
   `id()` of the input tensor each one received (the tensors are kept alive
   until the pass ends so the id cannot be reused). A layer whose input is the
   same tensor as an earlier layer's input does not depend on it and joins its
   stage; any other layer opens a new stage.
3. **Fallback** — one stage per layer in listed order, when neither a file nor
   a probe is available.

`split_stages()` returns `(stages, source)` where source is `yaml`, `order` or
`list`; the per-block log line reports it.

### Why the probe is usually safe

Call order is always a valid topological order: a layer cannot consume a tensor
produced by a layer that runs later. Merging by shared input tensor is usually
safe for the same reason — two layers that receive the identical tensor object
cannot depend on each other. Two caveats keep this from being a theorem:

- A layer that mutates its input in place (an in-place residual add) and a
  later layer that receives the same tensor object get merged into one stage
  even though they are dependent. z_image and flux2 have a norm/activation
  before every linear, so this pattern is unlikely there, but it is not ruled
  out for a new architecture.
- The probe sees only the tensors it is given: a layer whose input was
  produced outside the captured block (or never called) is placed by fallback
  rules (last stage), not by observation.

So the probe can under-separate in those cases. Pin new architectures with a
yaml file (`ditquant/architectures/<family>.yaml`) rather than trusting the
probe.

Anima check: `q_proj`, `k_proj`, `v_proj` share the block input and land in
one stage, `output_proj` in the next, and so on — the same six stages the old
hand-written table produced. `anima.yaml` pins that result explicitly; the
probe alone gives the same grouping.

## Cost

Each stage costs one forward pass over the calibration prompts for that block,
because the delta is measured on the model after the previous stages were
quantized. Anima: 6 stages (unchanged).

The layer names below were read off the real `state_dict` of the ComfyUI
modules (random-init instantiation with the detector-derived configs, since no
checkpoint was loaded for this):

| model | block | quantizable linears in execution order |
|---|---|---|
| z_image (`NextDiT`, `JointTransformerBlock`) | `layers.N` | `adaLN_modulation.0` (conditioning vector, 256-d), `attention.qkv`, `attention.out`, `feed_forward.w1`, `feed_forward.w3` (same input), `feed_forward.w2` |
| z_image refiner blocks | `noise_refiner.N`, `context_refiner.N` | same minus `adaLN_modulation` (`context_refiner` has no modulation) |
| flux2 double | `double_blocks.N` | `img_attn.qkv`, `txt_attn.qkv`, `img_attn.proj`, `img_mlp.0`, `img_mlp.2`, `txt_attn.proj`, `txt_mlp.0`, `txt_mlp.2` |
| flux2 single | `single_blocks.N` | `linear1`, `linear2` |

Two things worth knowing for flux2: its per-block modulation linears do not
exist — `double_stream_modulation_img.lin`, `double_stream_modulation_txt.lin`
and `single_stream_modulation.lin` sit at the model root (flux1's
`double_blocks.N.img_mod.lin` layout does not apply), so they are outside any
block group. And the MLP is `Linear, SiLU, Linear` so the paths are `.0` and
`.2`, with `.0` twice as wide because the SiLU gate splits it.

The per-block log line reports the stage count and its source, so a mismatch is
visible on the first run. The probe should give z_image 4–5 stages (adaLN's
conditioning input is its own tensor, so it lands in its own stage), flux2
double 8 and single 2.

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

## Adding an architecture

Try the probe first: run a gptaq build and read the per-block line
(`... N layers in K stage(s) via order`). If the stage count or grouping is
wrong, add `ditquant/architectures/<family>.yaml`:

```yaml
stages:
  - ['\.attention\.qkv$']
  - ['\.attention\.out$']
  - ['\.feed_forward\.w1$', '\.feed_forward\.w3$']
  - ['\.feed_forward\.w2$']
```

No code change is needed in either case.

## Tests

`tests/test_stages.py`: shared-input grouping, sequential blocks, yaml priority
and fallback, uncalled layers, prefix matching, and the shipped `anima.yaml`
against the real Anima layer names. All run without a GPU.
