#!/usr/bin/env bash
# GPTAQ alpha sweep for z_image_turbo and flux-2-klein-4b.
# 3 calibration sets x 4 alphas (0 = plain GPTQ baseline) x 2 models.
# Set-major order so the default set finishes for both models first.
set -u
cd ~/Projects/cdq-htest || exit 1
P=~/Servers/ComfyUI/venv/bin/python
C=~/Servers/ComfyUI
B=/ai/ditquant/bench
mkdir -p $B/out $B/json $B/logs $B/prompts
for f in default-64 calib-photo-64 calib-illustration-64; do
  cp spec_docs/benchmarks/data/$f.txt $B/prompts/
done

for set in default-64 calib-photo-64 calib-illustration-64; do
  for model in z-image flux2-klein; do
    if [ "$model" = "z-image" ]; then
      M=/ai/data/sd/models/diffusion_models/z_image_turbo_bf16.safetensors
      cfgp=z-image-gptaq
    else
      M=/ai/data/sd/models/diffusion_models/flux-2-klein-4b.safetensors
      cfgp=flux2-klein-gptaq
    fi
    for a in a0 a025 a050 a1; do
      tag="${model}-${set}-${a}"
      out=$B/out/${tag}.safetensors
      if [ -f "$out" ]; then echo "SKIP $tag"; continue; fi
      echo "START $tag $(date +%T)"
      env -u COMFYUI_PATH $P quantize.py --comfyui $C \
        spec_docs/benchmarks/configs/${cfgp}-${a}.yaml $M $out \
        --prompts $B/prompts/${set}.txt \
        --metrics-json $B/json/${tag}.json \
        --dump-resolved-config $B/json/${tag}-resolved.json \
        > $B/logs/${tag}.log 2>&1
      echo "END $tag exit=$? $(date +%T)"
    done
  done
done
echo ALL_DONE
