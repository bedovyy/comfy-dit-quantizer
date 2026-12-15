#!/usr/bin/env bash
# Evaluate every sweep arm against the FP model on the 16-sample eval subset.
set -u
cd ~/Projects/cdq-htest || exit 1
P=~/Servers/ComfyUI/venv/bin/python
C=~/Servers/ComfyUI
B=/ai/ditquant/bench
mkdir -p $B/eval

eval_model() {
  model=$1; M=$2; spec=$3
  for set in default-64 calib-photo-64 calib-illustration-64; do
    for a in a0 a025 a050 a1; do
      tag="${model}-${set}-${a}"
      res=$B/eval/${tag}.json
      if [ -f "$res" ]; then echo "SKIP $tag"; continue; fi
      echo "EVAL $tag $(date +%T)"
      env -u COMFYUI_PATH $P tools/compare_latents.py \
        "$M" "$B/out/${tag}.safetensors" \
        --input "$spec" --comfyui "$C" \
        --latents "$B/eval/${model}-latents.pt" \
        --pixels final \
        --json "$res" --force \
        > "$B/eval/${tag}.log" 2>&1
      echo "EVAL_END $tag exit=$? $(date +%T)"
    done
  done
}

eval_model z-image /ai/data/sd/models/diffusion_models/z_image_turbo_bf16.safetensors /ai/ditquant/prompts/z-image-eval16.json
eval_model flux2-klein /ai/data/sd/models/diffusion_models/flux-2-klein-4b.safetensors /ai/ditquant/prompts/flux2-eval16.json
echo EVAL_ALL_DONE
