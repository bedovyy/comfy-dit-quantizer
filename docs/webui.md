# Studio WebUI

The WebUI is a dependency-free local HTTP/SSE frontend over `main.py` (`quantize`, `plan`, `compare`, `compare-weights`, and `patch`). It invokes the same CLI entry points and validation rules as running commands in a terminal. When 2 or more GPUs are visible, the WebUI automatically passes `--gpus <ids>` to `mode: global` Hessian calibration (`quantize`) and `compare` — restrict visible GPUs at launch via `CUDA_VISIBLE_DEVICES` / `HIP_VISIBLE_DEVICES` (or `ROCR_VISIBLE_DEVICES`) if you want a subset or a single GPU.

## Launching

```bash
python main.py webui --port 8239 --comfyui /path/to/ComfyUI
# Alias: `python main.py server ...`
```

Open `http://127.0.0.1:8239` in your browser (or pass `--auto-launch` to open it automatically on desktop sessions). If `--comfyui` is omitted, `COMFYUI_PATH` is used automatically. Without a ComfyUI path, the UI runs in **RTN-only mode** (calibration and Compare are disabled).

On **Windows (`ComfyUI_windows_portable`)**, point `COMFYUI_PATH` to the inner `ComfyUI` folder and launch with `python_embeded\python.exe -s`:

```bat
@echo off
set COMFYUI_PATH=C:\path\to\ComfyUI_windows_portable\ComfyUI
"C:\path\to\ComfyUI_windows_portable\python_embeded\python.exe" -s "%~dp0main.py" webui --auto-launch %*
pause
```

(`webui.bat` and `webui.sh` are listed in `.gitignore` so a local launcher never conflicts with `git pull`.)

| Option | Default | Description |
|---|---|---|
| `--host` | `127.0.0.1` | Bind address |
| `--port` | `8239` | HTTP port |
| `--auto-launch` | off | Open the WebUI in the default browser on startup (skipped in headless/SSH sessions; maps `0.0.0.0` → `127.0.0.1` and `::` → `[::1]`) |
| `--comfyui DIR` | `$COMFYUI_PATH` | ComfyUI checkout root (overrides `COMFYUI_PATH` if both are set) |
| `--models-dir DIR` | auto from ComfyUI | Root folder for diffusion checkpoints (falls back to `./models`) |
| `--user-dir DIR` | `$DITQUANT_USER_DIR` or `<repo>/user` | User-owned `configs/`, `prompts/`, and `samples/` (Git-ignored; WebUI saves here) |
| `--work-dir DIR` | `$DITQUANT_WORK_DIR` or `<repo>/output` | Base directory for `results/`, `hessians/`, and `compare_cache/` |
| `--results-dir DIR` | `<work-dir>/results` | Where comparison JSON results are stored |
| `--hessians-dir DIR` | `<work-dir>/hessians` | Where Hessian calibration bundles are cached and reused |
| `--compare-cache-dir DIR` | `$DITQUANT_COMPARE_CACHE_DIR` or `<work-dir>/compare_cache` | Where shared comparison latents, images, and `_sha_index.json` are stored |

Run `python main.py webui --help` for additional folder-name overrides (`--model-dirs`, `--clip-dirs`).

## Interface Overview

- **Top bar**: Displays detected GPU (with a compact `GPU (N×)` badge when multi-GPU auto-sharding is active), ComfyUI status (`ok` / `unset`), default output directory, and clickable buttons to inspect or prune **Hessians** and **Compare Cache**.
- **Collapsible sidebar**: Switch between **Quantize**, **Compare**, **Results & Visual**, **Model Compare**, and **Model Patch**. Click `«` / `»` at the top of the sidebar to collapse it into a compact icon rail (persisted in browser storage) for maximum image comparison space.
- **Theme & layout**: Switch between **Dark**, **Light**, and **System** at the bottom of the sidebar. Drag vertical splitters between left/right panes to resize (double-click to reset).

## Quantize Workflow

1. **Config (`User` / `Presets`) & Auto-Plan**: Built-in presets in `configs/` are read-only so `git pull` never conflicts. Editing a preset and clicking **Save to user/** (or **Save As**) copies it under `user/configs/`; user files can be renamed or deleted directly from the toolbar. Switch between **GUI** and **Raw** modes via the segmented toggle. Click **✦ Auto-Plan…** to run `main.py plan` in a modal (selecting target workload, `--profile`, and `--max-slowdown`) and load the generated **Quality** or **Speed** YAML directly into the editor.
2. **Layer Tree**: Toggle **Layers** in the Config Editor toolbar to inspect the selected checkpoint's safetensors structure with live policy colors and mixed gradients. Click `+` on any node to insert a matching rule; inline `/regex/` patterns (e.g. `/.*mlp.*[0-9]/`) are supported alongside substrings.
3. **Checkpoint & Output**: Pick one source checkpoint. Leaving the output path blank uses an auto-generated filename under the save directory; existing files trigger an overwrite confirmation modal.
4. **Calibration Set (`User` / `Presets`)**: Select a prompt preset, click **Edit Prompts →** to modify prompts (Copy-on-Write into `user/prompts/`, with Rename/Delete for user files), and check the live **Hessian cache hit/miss** status (exact, cumulative, merged multi-bundle, overlay, or partial overlap).
5. **Run & Telemetry**: Pre-flight checks highlight missing fields or incompatible options before launching, and show a live **Estimated Time** box (auto-calibrated from local run history in `<work-dir>/timing_history.json`, updating with Hessian cache hits/misses and shown alongside VRAM/RAM on **Validate**). Under **Advanced CLI Options**, **save metadata** is enabled by default to embed `ditquant` provenance and the full resolved config YAML (uncheck to pass `--no-metadata`). **Run Quantize** streams live progress, elapsed time, and ETA, and offers a one-click handoff to **Compare** when finished.

## Compare Workflow

1. **Models**: Select one **Reference** model (typically BF16) and click candidate models to add/remove them. `.gguf` checkpoints found in ComfyUI's diffusion folders appear here alongside `.safetensors` (hidden in Quantize).
2. **Sample Spec (`User` / `Presets`)**: Choose a model-agnostic sample preset and edit prompts/defaults in GUI or Raw JSON mode (Copy-on-Write into `user/samples/`, with Rename/Delete for user files). Control sample count via **Max samples** (`8`, `16`, `32`, `64`, or custom integer) and **Order** (`sequential`, `random`, or per-sample checkboxes in **custom** mode). Active samples are highlighted in green.
3. **Runtime (CLIP / VAE & Sampling)**: Set CLIP, CLIP type, VAE, optional sampling overrides (`Steps`, `CFG`, fixed `W×H` or multi-bucket `Buckets` with `Resolution` + `Aspect ratios` chips showing per-sample bucket badges, `Sampler`, `Scheduler` — leave blank to use Spec defaults), and **Attention backend** (`Default (PyTorch SDPA)`, `CK INT8`, `Flash Attention`, `Sage Attention`; persisted in browser storage and isolated automatically in the shared cache). When a candidate checkpoint embeds calibration metadata, CLIP/VAE auto-fill blank slots and sampling hints (including multi-resolution/aspect-ratio buckets) appear with a one-click **Apply** button. Click `?` for common CLIP/VAE recipes.
4. **Model Loader (`Auto` / `Native only` / `Custom`)**: Defaults to **Auto**, which probes selected checkpoint headers (zero-torch, < 2 ms) to detect GGUF, FITQ, or `user/loaders/*.py` plugins and displays the resolved loader inline (emitting no `--loader` flag at all when all picked models are native). Switch to **Custom** (with one-click **Use detected**) to pass per-loader option overrides like `:dequant_dtype=float16`, or **Native only** to disable third-party loaders.
5. **Shared Cache & Time Estimate**: Enabled by default (`output/compare_cache`), skipping diffusion sampling and VAE decoding whenever identical checkpoints, prompts, and VAEs are already cached. The Pre-flight panel shows a live cache-aware **Estimated Time** using past `s/img` measurements.

## Model Compare (Checkpoint Layer Inspector)

The **Model Compare** view works without `--comfyui` and without a GPU: Phase 1 reads only safetensors or GGUF v2/v3 headers, so inspecting and diffing checkpoints is instant.

1. **Models to Inspect**: Pick an optional **Reference** model (BF16 / FP16 / FP32) and click candidate checkpoints to add/remove them (1..N). Results refresh automatically as the selection changes; `--all-tensors` also lists non-weight tensors.
2. **Summary strip**: One card per model with file size, a stacked format-distribution bar (colored like the Layer Tree policies), per-format layer counts, kept / quantized counts, static vs. dynamic activation badges, anomaly count, and a collapsible **Metadata** drawer showing embedded `ditquant_config` YAML (with **Copy YAML** and **Load in Quantize →**) and `ditquant` provenance JSON when present.
3. **Layer comparison tree**: Prefix-grouped collapsible tree with one aligned column per model showing a color-coded format pill (`nvfp4 · blk16 · dyn`, `fp8_e4m3 · tensor · static`, `keep · bf16`, …), granularity/activation shorthand, and anomaly dots. Toolbar: **+ / −** expand & collapse all, filter (layer name or format), **2D linear only**, **diff only**, **anomalies only**, and a sort dropdown (tree order; worst-SQNR / Rel L2 / H-NMSE unlock after Phase 2).
4. **Layer detail drawer**: Click any leaf row to see, per model: format + source, dtype/shape, granularity/group, activation scaling, flags, anomalies, every sidecar scale tensor with its stats, the full `comfy_quant` JSON, and Phase 2 metrics when available.
5. **Deep Weight Analysis (Phase 2)**: Requires a reference + at least one candidate. Optionally pick a Hessian bundle from the calibration cache, then **Run Weight Analysis** (`compare-weights`). Live progress and a collapsible log drawer stream over SSE; on completion the per-layer SQNR / Rel L2 / Max Abs / Cosine (+ Hessian NMSE) metrics are merged into the same tree as inline badges (green ≥ 35 dB, amber ≥ 25 dB, red below), the summary cards gain mean/min SQNR and mean Rel L2 / H-NMSE, and the error-based sorts unlock. The sidebar `RUN` badge tracks the job and survives a page reload. Results are cached as JSON under `<work-dir>/inspect_cache/`.
6. **Handoff to Model Patch**: Click **Model Patch →** on any `.safetensors` summary card to open that checkpoint directly in the **Model Patch** tab (with the Reference model pre-filled as the optional donor).

## Model Patch (Zero Re-Quantization)

The **Model Patch** tab works without `--comfyui` and without a GPU, wrapping `main.py patch` to modify existing safetensors checkpoints in place or into a new file without re-quantizing weights:

1. **Source, Donor & Calibration Cache**: Pick a source `.safetensors` checkpoint, an optional **Donor** checkpoint (for restoring BF16 layers or mixing formats across builds), and an optional **Calibration Cache** (`[AWQ]` vs. `[Hessian]` badges clearly distinguish which caches can inject `input_scale` onto AWQ-Lite layers).
2. **Modifiability Inspection**: Automatically classifies every layer's editable parameters (`input_scale` multiply/set/drop/inject, `comfy_quant.full_precision_matrix_mult`, `comfy_quant.linear_dtype` on `convrot_w4a4`, donor replace, drop, FP32 downcast, prefix rename) and flags weight-locked parameters (`pre_quant_scale` AWQ-Lite, `weight_scale*`, `format`, `convrot*`, `group_size`) with exact reasons. Click any layer row to open the full capability & lock breakdown.
3. **Ordered Operations & Live Dry-Run**: Add operations via the quick bar or `+ Add Operation`, click `+` on any layer row to append its name to the active match pattern (substrings or `/regex/`), and review real-time per-layer diffs and blocked warnings before writing anything to disk.
4. **Apply & Handoff**: Shows live **Estimated Time** in the dry-run strip and Pre-flight, surfaces time/slow-operation notices in the **Overwrite / Rename & Run** modal and in a **Save Confirmation** modal for large or conversion-heavy patches (large checkpoints, FP32 downcast, or AWQ `input_scale` injection), streams disk-to-disk progress over SSE, and offers one-click handoff to **Inspect Diff** (Model Compare) or **Compare**.

## Results & Visual A/B Viewer

The **Results & Visual** tab has two stages:

1. **Overview**: Lists saved runs on the left (filterable, sortable by **Newest** / **Oldest** / **Name A–Z** / **Name Z–A** with **Newest** default, single or batch delete with **Keep Cache** / **Delete Unused** option) and displays summary tables, paired win-rates, steady-state speed (`s/img`, `it/s`), a **Copy Markdown** export button, and a **Sample Previews** grid.
2. **Visual A/B**: Click any preview card or table row to compare models pixel-by-pixel:
   - **Split A/B**: Drag the vertical divider (or use the slider) to wipe between A and B.
   - **Side-by-Side**: Two independent clipped panes sharing identical zoom and pan — at 200% centered, both panes show the exact same region, and dragging or `Ctrl+Wheel` zooming on either pane moves both in lockstep.
   - **5× Diff**: Amplified `5× |A − B|` residual heatmap.
   - **Zoom**: Sticky **Fit** mode, plus discrete `25%–200%` stops (`−` / `+` / click badge for `100%` 1:1 natural pixels).
   - **Export PNG**: Click **⬇ Export** to download a horizontal white-header composite PNG of the current sample, or click **▾** to toggle **A/B only** vs. **All models**, **Include 5× diff vs ref** (bottom row with reference legend), and **Show metrics** (enabled by default).
   - **Fullscreen**: Click **⛶ Fullscreen** (or press `F`) to hide sidebars and metric cards while keeping sample selection, model A/B switching & swap, view mode, zoom controls, overlay toggle, export, and the full-screen viewport.

### Keyboard Shortcuts (Visual A/B)

| Key / Input | Action |
|---|---|
| `Ctrl` / `Cmd` + `Wheel` | Zoom around cursor (synchronized in Side-by-Side) |
| `Space` + `Drag` (or drag in Side-by-Side / 5× Diff) | Pan image |
| `Double-click` or `0` | Reset to Fit |
| `←` / `→` | Previous / next sample |
| `F` | Toggle Fullscreen |
| `Esc` | Exit Fullscreen, or return to Overview |
