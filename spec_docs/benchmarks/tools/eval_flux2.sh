#!/usr/bin/env bash
# flux2 latent-only evaluation (VAE decode at 1024 px OOMs on a 32 GB card).
set -u
cd ~/Projects/cdq-htest || exit 1
P=~/Servers/ComfyUI/venv/bin/python
C=~/Servers/ComfyUI
B=/ai/ditquant/bench
for set in default-64 calib-photo-64 calib-illustration-64; do
  for a in a0 a025 a050 a1; do
    tag="flux2-klein-${set}-${a}"
    res=$B/eval/${tag}.json
    if [ -f "$res" ]; then echo "SKIP $tag"; continue; fi
    echo "EVAL $tag $(date +%T)"
    env -u COMFYUI_PATH $P tools/compare_latents.py \
      /ai/data/sd/models/diffusion_models/flux-2-klein-4b.safetensors \
      $B/out/${tag}.safetensors \
      --input /ai/ditquant/prompts/flux2-eval16.json --comfyui $C \
      --latents $B/eval/flux2-klein-latents.pt \
      --json "$res" --force > $B/eval/${tag}.log 2>&1
    echo "EVAL_END $tag exit=$? $(date +%T)"
  done
done
echo FLUX2_EVAL_DONE
