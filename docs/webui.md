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

1. **Config (`User` / `Presets`), `New Empty` & Auto-Plan**: Built-in presets in `configs/` are read-only so `git pull` never conflicts. Click **New Empty** to start from a minimal `int8_tensorwise` (`rtn`, `scale: mse`) skeleton, or edit any preset and click **Save to user/** (**Save As**) to copy it under `user/configs/` (user files can be renamed or deleted inline). Switch between **GUI** and **Raw** modes via the segmented toggle. Click **✦ Auto-Plan…** to run `main.py plan` in a modal (picking workload, **Model type `[Image | Video]`** next to Source model — default `Image`, `Video` reveals `Frames` defaulting to `120` and `Probe frames` with automatic video prompt switching and `≤39f` calibration frame capping — `--profile`, `--max-slowdown` with a latency-only fast path at `0`, and **Auto** target algorithm to pick Pareto-optimal PTQ settings automatically) and load the generated **Quality** or **Speed** YAML directly into the editor.
2. **Scope & Layer Tree**: **Scope Prefixes** match top-level module prefixes (or inline `/regex/` patterns without a separate regex toggle). Toggle **Layers** in the Config Editor toolbar to inspect the selected checkpoint's safetensors structure with live policy colors and mixed gradients; click `+` on any node to insert a matching rule (substrings or `/regex/`).
3. **Checkpoint, Model Type, CLIP/VAE Memory & Output**: Pick one source checkpoint, then set **Model type `[Image | Video]`** right below it (default `Image`; switching to `Video` reveals the calibration `Frames` field defaulting to `39` and persists `calibration.frames` in YAML, while `Image` hides and omits `frames` completely). Previously used CLIP / CLIP type / VAE pairings are remembered per model across Quantize, Auto-Plan, and Compare so you do not have to re-select them on repeated runs. Leaving the output path blank generates a semantic filename under the save directory; existing files trigger an overwrite confirmation modal.
4. **Calibration Presets, Hessian Controls & Prompts**: Pick a one-click calibration chip next to the **CALIBRATION** header (**Ultra-Fast `diag`**, **Fast `B=256`**, **Release `Full`**, or **✦ Cached** when a bundle already exists for the model; in Video mode, Ultra-Fast and Fast default to `39f` while Release preserves your `Frames` value). Fine-tune **Hessian Block** (`full` / `256` / `diag`) and **Shrinkage** (`0.0` / `auto` / custom value; disabled automatically under `diag`). The **Sampling & Prompts** drawer is open by default (collapsed state persisted in `localStorage`) with ComfyUI KSampler autocomplete on **Sampler** / **Scheduler**, a bucket alignment multiple toggle (`16` / `32` / `64`) next to **Resolution**, and the Video-only **Frames** field. Click **Edit Prompts →** for Copy-on-Write editing into `user/prompts/`, and use the live **Hessian cache hit/miss** status (with one-click **Apply Cached** on misses) to reuse exact, cumulative, merged, overlay, or projected superior bundles (`Full → B=256 / diag`).
5. **Run & Telemetry**: Pre-flight checks highlight missing fields or incompatible options before launching, and show a live **Estimated Time** box (auto-calibrated from local run history in `<work-dir>/timing_history.json`, updating with Hessian cache hits/misses and shown alongside VRAM/RAM on **Validate**). Under **Advanced CLI Options**, **save metadata** is enabled by default to embed `ditquant` provenance and the active resolved config YAML (inactive mode/format blocks are pruned automatically; uncheck to pass `--no-metadata`). **Run Quantize** streams live progress, elapsed time, and ETA, and offers a one-click handoff to **Compare** when finished.

## Compare Workflow

1. **Models & Model Type**: Select one **Reference** model (typically BF16), choose **Model type `[Image | Video]`** right below it (default `Image`; `Video` reveals `Frames` — blank uses the spec's default, e.g. `96f` in `minimax-h3-default-32.json` or `81f` for Wan, falling back to `120f` when unset — and `Audio VAE`, while `Image` hides and omits both), and click candidate models to add/remove them. `.gguf` checkpoints found in ComfyUI's diffusion folders appear here alongside `.safetensors` (hidden in Quantize). Models with identical filenames in different subdirectories are automatically disambiguated as `<parent>/<filename>`.
2. **Sample Specs (`User` / `Presets`, Multi-Input & Editor Filter)**: Select one or more model-agnostic sample specs (multiple specs are evenly balanced across **Max samples** in round-robin order and report per-domain subtotals in Results). Edit prompts/defaults in GUI or Raw JSON mode (Copy-on-Write into `user/samples/`, with Rename/Delete and a live search filter matching sample name or prompt text). Control sample count via **Max samples** (`8`, `16`, `32`, `64`, or custom integer) and **Order** (`sequential`, `random`, or per-sample checkboxes in **custom** mode). Active samples are highlighted in green.
3. **Runtime (CLIP / VAE & Sampling)**: Set CLIP, CLIP type, VAE (plus Video-only **Audio VAE** for joint AV models like MiniMax H3), optional sampling overrides (`Steps`, `CFG`, Video-only `Frames` defaulting to the spec's `frames` or `120`, multi-bucket **Resolution `[Buckets | W×H]`** with inline **`Align [16 | 32 | 64]`** next to it in Buckets mode, `Resolution` + `Aspect ratios` chips showing per-sample bucket badges, or fixed `W×H`, `Sampler`/`Scheduler` with ComfyUI autocomplete — leave blank to use Spec defaults), and **Attention backend** (`Default (PyTorch SDPA)`, `CK INT8`, `Flash Attention`, `Sage Attention`; persisted in browser storage and isolated automatically in the shared cache). When a candidate checkpoint embeds calibration metadata, CLIP/VAE auto-fill blank slots and sampling hints (including multi-resolution/aspect-ratio buckets, alignment multiple, and Image/Video mode) appear with a one-click **Apply** button (without overwriting eval `Frames` with short calibration lengths like `39f`). Click `?` for common CLIP/VAE recipes.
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

1. **Overview**: Lists saved runs on the left (filterable, sortable by **Newest** / **Oldest** / **Name A–Z** / **Name Z–A** with **Newest** default, single or batch delete with **Keep Cache** / **Delete Unused** option) and displays summary tables, per-domain subtotals (for multi-spec/multi-domain runs), paired win-rates with `±SE` / `|t|≥2` significance markers, steady-state speed (`s/img`, `it/s`), a **⇄ Load in Compare** button (reloads the run's models, sample specs, and sampling/CLIP/VAE settings directly into **Compare**), a **Copy Markdown** export button, and a **Sample Previews** grid.
2. **Visual A/B**: Click any preview card or table row to compare models pixel-by-pixel:
   - **Split A/B**: Drag the vertical divider (or use the slider) to wipe between A and B.
   - **Side-by-Side**: Two independent clipped panes sharing identical zoom and pan — at 200% centered, both panes show the exact same region, and dragging or `Ctrl+Wheel` zooming on either pane moves both in lockstep.
   - **5× Diff**: Amplified `5× |A − B|` residual heatmap.
   - **Zoom**: Sticky **Fit** mode, plus discrete `25%–200%` stops (`−` / `+` / click badge for `100%` 1:1 natural pixels).
   - **Video & Audio Inspection**: Video runs expose a **Frames / Video** mode toggle, **Play / Pause** button, **playback speed** dropdown (`0.25×`–`2×`, synced for both MP4 video playback and lossless frame-sequence stepping), a synchronized **frame/time scrub bar** (with thumbnail preview bubbles that automatically flip below the bar in Fullscreen when headroom is tight), and (when audio is present) a **Left / Right audio source** toggle that highlights only the active audio pane's outer frame border without occluding video pixels. Hovering overview preview cards scrubs through the extracted lossless PNG frames.
   - **Export (PNG / WebP / H.264)**: Click **⬇ Export** to download a composite comparison of the current sample, or click **▾** to configure:
     - **Scope & overlays**: **A/B only** vs. **All models** (when **5× diff** is off and ≥3 models are exported, automatically wraps into a multi-row grid sized to maximize tile legibility on a **16:9** viewport based on tile aspect ratio and model count; with **5× diff** on, keeps a single model row paired vertically with the diff row), **Include 5× diff vs ref** (bottom row with reference legend), and **Show metrics** (enabled by default).
     - **Video format** *(video runs)*: **Frame (PNG)** (nearest lossless extracted PNG frame), **WebP (lossy)** (animated WebP at `12 fps` or original FPS via `ffmpeg`), or **H.264 (MP4)** (with the currently active A/B audio track muxed in). Enable **Decode from latent (GPU)** to re-decode straight from cached FP32 latents instead of re-encoding cached preview MP4s (avoids double compression; blocked with `409 Conflict` while another GPU job is active).
   - **Fullscreen**: Click **⛶ Fullscreen** (or press `F`) to hide sidebars and metric cards while keeping sample selection, model A/B switching & swap, view mode, zoom controls, overlay toggle, export, and the full-screen viewport.

### Keyboard Shortcuts (Visual A/B)

| Key / Input | Action |
|---|---|
| `Ctrl` / `Cmd` + `Wheel` | Zoom around cursor (synchronized in Side-by-Side) |
| `Space` + `Drag` (or drag in Side-by-Side / 5× Diff) | Pan image |
| `Double-click` or `0` | Reset to Fit |
| `←` / `→` | Previous / next sample |
| `Space` | Play / pause (video or extracted frames; `Space` + `Drag` still pans without toggling) |
| `[` / `]` | Step to previous / next frame |
| `A` / `M` | Switch A/B audio source / mute audio (video with audio) |
| `F` | Toggle Fullscreen |
| `Esc` | Exit Fullscreen, or return to Overview |
