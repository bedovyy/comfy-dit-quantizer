#!/usr/bin/env bash
# global-vs-sequential: GPTQ global arms on the prompts the sequential arms drew.
set -u
cd ~/Projects/cdq-htest || exit 1
P=~/Servers/ComfyUI/venv/bin/python
C=~/Servers/ComfyUI
B=/ai/ditquant/bench
M=/ai/data/sd/models/diffusion_models
mkdir -p $B/out-global $B/json-global $B/logs-global $B/eval-global

run_one() {
  tag=$1; model=$2; prompts=$3; evalspec=$4; latents=$5
  echo "START $tag $(date +%T)"
  env -u COMFYUI_PATH $P quantize.py --comfyui $C \
    spec_docs/benchmarks/configs/${tag}.yaml $M/${model} $B/out-global/${tag}.safetensors \
    --prompts $B/prompts/${prompts} \
    --metrics-json $B/json-global/${tag}.json \
    > $B/logs-global/${tag}.log 2>&1
  rc=$?
  echo "END $tag exit=$rc $(date +%T)"
  if [ $rc -ne 0 ]; then return; fi
  env -u COMFYUI_PATH $P tools/compare_latents.py $M/${model} $B/out-global/${tag}.safetensors \
    --input /ai/ditquant/prompts/${evalspec} --comfyui $C \
    --latents $B/eval/${latents} --pixels final \
    --json $B/eval-global/${tag}.json --force > $B/eval-global/${tag}.log 2>&1
  echo "EVAL_END $tag exit=$? $(date +%T)"
}

run_one z-image-gptq-global z_image_turbo_bf16.safetensors calib-default-30.txt z-image-eval16.json z-image-latents.pt
run_one flux2-klein-gptq-global flux-2-klein-4b.safetensors calib-default-25.txt flux2-eval16.json flux2-1024-latents.pt
echo GLOBAL_DONE
