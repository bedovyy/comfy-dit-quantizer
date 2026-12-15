#!/usr/bin/env bash
# flux2-klein GPTAQ alpha sweep at the native 1024 px (after empty_latent fix).
set -u
cd ~/Projects/cdq-htest || exit 1
P=~/Servers/ComfyUI/venv/bin/python
C=~/Servers/ComfyUI
B=/ai/ditquant/bench
mkdir -p $B/out1024 $B/json1024 $B/logs1024
for set in default-64 calib-photo-64 calib-illustration-64; do
  for a in a0 a025 a050 a1; do
    tag="flux2-klein-${set}-${a}"
    out=$B/out1024/${tag}.safetensors
    if [ -f "$out" ]; then echo "SKIP $tag"; continue; fi
    echo "START $tag $(date +%T)"
    env -u COMFYUI_PATH $P quantize.py --comfyui $C \
      spec_docs/benchmarks/configs/flux2-klein-gptaq-${a}.yaml \
      /ai/data/sd/models/diffusion_models/flux-2-klein-4b.safetensors $out \
      --prompts $B/prompts/${set}.txt \
      --metrics-json $B/json1024/${tag}.json \
      > $B/logs1024/${tag}.log 2>&1
    echo "END $tag exit=$? $(date +%T)"
  done
done
echo FLUX2_1024_DONE
