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
2. **The execution-order probe** (`StageProbe`) — attached next to the Hessian
   and native-input hooks during the block-entry pass, so it costs no extra
   forward. It records the order in which the block's linear layers run and the
   `id()` of the input tensor each one received (the tensors are kept alive
   until the pass ends so the id cannot be reused). A layer whose input is the
   same tensor as an earlier layer's input does not depend on it and joins its
   stage; any other layer opens a new stage.
3. **Fallback** — one stage per layer in listed order, when neither a file nor
   a probe is available.

`split_stages()` returns `(stages, source)` where source is `yaml`, `order` or
`list`; the per-block log line reports it.

### Why the probe is safe

Call order is always a valid topological order: a layer cannot consume a tensor
produced by a layer that runs later. Merging by shared input tensor is safe for
the same reason — two layers that receive the identical tensor object cannot
depend on each other. So the probe never under-separates (never puts a
dependent layer in an earlier stage); it can only over-separate, which costs
one extra forward per stage but gives a smaller delta, not a wrong one.

Anima check: `q_proj`, `k_proj`, `v_proj` share the block input and land in
one stage, `output_proj` in the next, and so on — the same six stages the old
hand-written table produced. `anima.yaml` pins that result explicitly; the
probe alone gives the same grouping.

## Cost

Each stage costs one forward pass over the calibration prompts for that block,
because the delta is measured on the model after the previous stages were
quantized. Anima: 6 stages (unchanged). For z_image and flux2 the probe will
decide at run time; the expected grouping from the config files is z_image 4
stages (`attention.qkv`, `attention.out`, `feed_forward.w1`+`w3`,
`feed_forward.w2`), flux2 double 8 stages (`img_attn.qkv`, `txt_attn.qkv`,
`img_attn.proj`, `txt_attn.proj`, `img_mlp.0`, `txt_mlp.0`, `img_mlp.2`,
`txt_mlp.2` — independent branches land in separate stages by call order) and
flux2 single 2 stages (`linear1`, `linear2`). The per-block log line reports the
stage count and its source, so a mismatch is visible on the first run.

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
