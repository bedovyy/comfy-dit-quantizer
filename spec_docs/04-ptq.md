# 04 — PTQ (Hessian calibration + GPTQ)

## Flow

```
Phase 0  calibrate()
  ComfyEnv: sys.path insertion, comfy.options.args_parsing=False
  load_diffusion_model(src, model_options={"dtype": bf16})
  load_clip(path, CLIPType.<type>)
  HessianCollector.attach(model)          # forward_pre_hook
  for prompt in prompts:
      latent = empty_latent(model, resolution)
      sample(model, positive, negative, latent, steps, seed)   # comfy.sample.sample
  H = collector.finish()                  # CPU fp32
  unload_all_models() + soft_empty_cache()

Phase 1  quantize()
  H is read layer by layer from the disk bundle onto the GPU
```

ComfyUI code is not modified. `comfy.sample.sample(..., cfg=1.0)` runs in a single pass,
calling `apply_model`, and its input is captured by the hook.

## Bundles

```
hessians/<name>/manifest.json   fingerprint, source, layers, prompts hash, steps, resolution, damp, layout, dtype
hessians/<name>/h.safetensors   "<layer>.H" — lower triangle (K(K+1)/2), fp16 + "<layer>.H_scale"
```

- H is symmetric, so only the lower triangle is stored. The file becomes exactly half, and is mirrored on load.
- The BLAS covariance is asymmetric by as much as floating-point noise, so the upper triangle is made by copying the lower
  triangle. Measured: quantizing from the full bundle (13.17GB) and the lower-triangle bundle (6.66GB) gives results
  **identical bit for bit** (int8 code diff 0, float diff 0.0). Peak RSS 20.3GB → 14.0GB.
- The default storage dtype is fp16 (unlocked with `--hessian-dtype fp32`). Per-layer scales are stored along with it,
  normalizing so that the maximum element is 1.0.

| bundle | size | NMSE mean | NMSE max | int8 code diff |
|---|---|---|---|---|
| fp32 lower-triangular | 6.66GB | 2.618e-05 | 1.220e-04 | — |
| **fp16 lower-triangular (default)** | **3.33GB** | 2.622e-05 | 1.151e-04 | 1.27% |
| bf16 lower-triangular | 3.33GB | 2.723e-05 | 5.598e-04 | 2.63% |

fp16 is effectively on par with fp32 (mean +0.15%, max is lower), so it is the default.
bf16 is not used: its 8-bit mantissa makes it 2.2x worse on K=4096 layers.

Older bundles without a `layout` key are read as full-matrix fp32.

### Group splitting

The accumulation matrix stays resident in RAM as dense fp32, so a large bundle is the only point that requires RAM.
At calibration start, `ΣK²` (fp16 lower-triangular ≈ K² bytes) is compared against
`MemAvailable − model size − 2GiB` to decide the pass count, split evenly by K². The console prints the pass count and the rationale.

The results are **bit-for-bit identical** even when split. Measured (blocks.0-1, 32 layers): `-g 1` 22.6s,
`-g 2` 21.2s, `h.safetensors` sha256 identical. Each pass only runs the sampling once more; only the hook set differs.

- The default is automatic. You can set it directly with `-g N` (when you want to leave headroom).
- Measured auto decisions (anima, 2.97GiB needed): 64GiB→1 pass, 8GiB→2 passes, 5GiB→6 passes.

### Cholesky damping (important)

H's condition number is enormous (max element 3.5e7), so **even fp16/bf16 rounding alone makes a damped matrix
lose positive definiteness.** The old code fell back to `pinv` in this case, but pinv's off-diagonal entries
exploded, the GPTQ column updates diverged, and the output was completely broken (measured sqnr 40.1dB → 15.7dB,
elapsed 9s → 187s). Now the damping is raised 10x at a time and retried, and if it still fails an error is raised.
This bug could also silently apply to ill-conditioned layers even in fp32.

- `fingerprint` = sha256(key list + 3 sample tensors). Reused only from the same original.
- Format-independent: H collected with int8 is also used for nvfp4/convrot. Rotation families convert via `H' = Aᵀ H A`.
- With `--hessian-load DIR`, Phase 0 is skipped. `--calibrate-only` produces just the bundle.

## GPTQ

```python
H += damp * mean(diag(H)) * I
Hinv = cholesky_inverse(cholesky(H))
for block of 128 columns:
    for j in block:
        q  = qtype.quantize_block(col, scale)      # fixed scale
        err = (col - q) / Hinv[j, j]
        W1[:, j+1:] -= err ⊗ Hinv[j, j+1:]
        W1[:, j] = q
```

- The scale is fixed **before** the loop (`make_scale`). GPTQ only changes the codes.
- Re-quantize via `quantize(..., scale=scale, prepared=True)` → idempotent.
- convrot: `W ← W A`, `H ← Aᵀ H A`, then the same loop. `A = rotate_int8_convrot_weight(I)` (a ck public op; the rotation matrix is extracted by applying it to the identity — no Hadamard reimplementation).
- ck 0.2.43 has `quantize_int8_convrot_weight` via the `TensorWiseINT8Layout(convrot=True)` path. There is no top-level export.

## Measured (Anima Turbo 1.2B, all 515 layers, 20 prompts × 4 steps, 384px)

Calibration 8.4 min / bundle 13.2GB. Full-model GPTQ 82 s.

| variant | NMSE (mean) | median | vs RTN |
|---|---|---|---|
| int8_rowwise RTN | 3.430e-05 | 3.037e-05 | — |
| int8_rowwise GPTQ | 2.618e-05 | 2.400e-05 | **−24%** |
| int8_convrot RTN | 2.990e-05 | 2.356e-05 | — |
| int8_convrot GPTQ | **2.536e-05** | 1.829e-05 | **−15%** |

Average NMSE per K:

| K | rowwise RTN | rowwise GPTQ | convrot RTN | convrot GPTQ |
|---|---|---|---|---|
| 1024 (adaln) | 5.31e-05 | 4.01e-05 | 5.36e-05 | 4.02e-05 |
| 2048 | 3.39e-05 | 2.56e-05 | 2.81e-05 | 2.68e-05 |
| 4096 | 7.87e-05 | 6.81e-05 | 7.89e-05 | 6.53e-05 |
| 8192 | 4.80e-05 | 4.42e-05 | **2.51e-05** | **2.02e-05** |

- The rotation gain grows with K (−54% at K=8192). GPTQ already absorbs much of the error that rotation used to fix,
  so overlapping the two shrinks the gain, but the final NMSE is still lowest for convrot+GPTQ.
- K=1024 is the adaln module, so H is rank-1 (a single token). It must not be compared with other layers using the same statistics.
- Weight SQNR is not a decision criterion (rowwise GPTQ 42.02dB > convrot GPTQ 41.66dB, but NMSE is the opposite).

The GPTQ objective is not weight MSE but `Tr(ΔW H ΔWᵀ)/Tr(W H Wᵀ)`, so the NMSE above is the decision criterion.
Reproduce it with `tests/compare_outputs.py ORIG HESS_DIR CKPT...`.

## CLIP types

TE architectures are auto-detected with `comfy.sd.detect_te_model(sd)`, but `CLIPType` (tokenizer/conditioning semantics) is
not in the diffusion model config. `ModelConfig` currently has `clip_target`, but that only gives the TE **class**.
Therefore `clip.type` is specified explicitly in the config.

| model | type |
|---|---|
| Anima (Qwen3-0.6B) | `qwen_image` |
| Flux / SD3 | `flux` / `sd3` |
| Wan / HiDream | `wan` / `hidream` |

Verification procedure: `load_clip` → `encode_from_tokens_scheduled` → confirm the cond dict keys are normal.

## VRAM

| stage | peak |
|---|---|
| Phase 0 | Managed by ComfyUI (bf16 model + H accumulation). Unloaded when done |
| Phase 1 | 1 layer (fp32-equivalent) + H (K²) + kernel workspace |
| H cap | `calibration.max_gb` (default 8GB), abort if exceeded |

## v2

- nvfp4/mxfp8/convrot_w4a4/w4a8 GPTQ: needs a format-specific fixed-scale quantizer (ck takes no scale injection)
- `auto`: auto-promote sensitive layers by Hessian NMSE
- Sequential propagation (block mode)
