# Benchmark runner scripts (archive)

These are the scripts that produced the numbers in
[`../../benchmarks.md`](../../benchmarks.md) on the test machine
(`bedovyy@172.17.2.11`, ComfyUI under `~/Servers/ComfyUI`).

They are kept as documentation evidence, not as user-facing tools: paths are
absolute to that machine, they assume the repo checkout at `~/Projects/cdq-htest`
and the benchmark directory at `/ai/ditquant/bench`.

- `build_sweep.sh` — z_image + flux2 GPTAQ α sweep builds (configs in `spec_docs/benchmarks/configs/`)
- `eval_zimage.sh` — z_image latent + pixel eval over the 12 arms
- `eval_flux2.sh` — flux2 latent-only eval (first run, 2048 px, superseded)
- `flux2_sweep1024.sh`, `eval_flux2_1024.sh` — the flux2 re-run at 1024 px
- `collect_eval.py`, `collect_eval1024.py` — summary tables from the eval JSONs
- `flux2_pixels.py` — pixel metrics from cached latents with tiled VAE decode
- `global_sweep.sh` — global GPTQ arms on the prompts the sequential arms drew (calib-default-30/25)
