# Studio WebUI

The WebUI is a dependency-free local HTTP/SSE frontend over `main.py` (`quantize` and `compare`). It shares the exact same CLI arguments and validation rules as running commands in a terminal.

## Launching

```bash
python main.py webui --port 8765 --comfyui /path/to/ComfyUI
# Alias: `python main.py server ...`
```

Open `http://127.0.0.1:8765` in your browser. If `--comfyui` is omitted, `COMFYUI_PATH` is used automatically. Without a ComfyUI path, the UI runs in **RTN-only mode** (calibration and Compare are disabled).

| Option | Default | Description |
|---|---|---|
| `--host` | `127.0.0.1` | Bind address |
| `--port` | `8765` | HTTP port |
| `--comfyui DIR` | `$COMFYUI_PATH` | ComfyUI checkout root (overrides `COMFYUI_PATH` if both are set) |
| `--models-dir DIR` | auto from ComfyUI | Root folder for diffusion checkpoints (falls back to `./models`) |
| `--work-dir DIR` | `<repo>/output` | Base directory for `results/`, `hessians/`, and `compare_cache/` |
| `--results-dir DIR` | `<work-dir>/results` | Where comparison JSON results are stored |
| `--hessians-dir DIR` | `<work-dir>/hessians` | Where Hessian calibration bundles are cached and reused |
| `--compare-cache-dir DIR` | `<work-dir>/compare_cache` | Where shared comparison latents and PNGs are stored |

## Interface Overview

- **Top bar**: Displays detected GPU, ComfyUI status (`ok` / `unset`), default output directory, and clickable buttons to inspect or prune **Hessians** and **Compare Cache**.
- **Collapsible sidebar**: Switch between **Quantize**, **Compare**, and **Results & Visual**. Click `«` / `»` at the top of the sidebar to collapse it into a compact icon rail (persisted in browser storage) for maximum image comparison space.
- **Theme & layout**: Switch between **Dark**, **Light**, and **System** at the bottom of the sidebar. Drag vertical splitters between left/right panes to resize (double-click to reset).

## Quantize Workflow

1. **Config (`configs/`)**: Choose a preset and edit it in the **Config Editor** tab (GUI mode or Raw YAML/JSON). Changes can be saved, saved under a new name, or validated before running.
2. **Layer Tree**: Toggle **Layers** in the Config Editor toolbar to inspect the selected checkpoint's safetensors structure with live policy colors and mixed gradients. Click `+` on any node to insert a matching rule; inline `/regex/` patterns (e.g. `/.*mlp.*[0-9]/`) are supported alongside substrings.
3. **Checkpoint & Output**: Pick one source checkpoint. Leaving the output path blank uses an auto-generated filename under the save directory; existing files trigger an overwrite confirmation modal.
4. **Calibration Set (`prompts/`)**: Select a prompt preset, click **Edit Prompts →** to modify prompts in place, and check the live **Hessian cache hit/miss** status (exact, cumulative, or partial overlap).
5. **Run & Telemetry**: Pre-flight checks highlight missing fields or incompatible options before launching. **Run Quantize** streams live progress, elapsed time, and ETA, and offers a one-click handoff to **Compare** when finished.

## Compare Workflow

1. **Models**: Select one **Reference** model (typically BF16) and click candidate models to add/remove them.
2. **Sample Spec (`samples/`)**: Choose a model-agnostic sample preset and edit prompts/defaults in GUI or Raw JSON mode. Control sample count via **Max samples** (`8`, `16`, `32`, `64`, or custom integer) and **Order** (`sequential`, `random`, or per-sample checkboxes in **custom** mode). Active samples are highlighted in green.
3. **CLIP / VAE**: Set CLIP, CLIP type, and VAE overrides (or leave blank to inherit from quantized checkpoint metadata). Click `?` for common recipes.
4. **Shared Cache**: Enabled by default (`output/compare_cache`), skipping diffusion sampling and VAE decoding whenever identical checkpoints, prompts, and VAEs are already cached.

## Results & Visual A/B Viewer

The **Results & Visual** tab has two stages:

1. **Overview**: Lists saved runs on the left (filterable, single or batch delete with **Keep Cache** / **Delete Unused** option) and displays summary tables, paired win-rates, steady-state speed (`s/img`, `it/s`), a **Copy Markdown** export button, and a **Sample Previews** grid.
2. **Visual A/B**: Click any preview card or table row to compare models pixel-by-pixel:
   - **Split A/B**: Drag the vertical divider (or use the slider) to wipe between A and B.
   - **Side-by-Side**: Two independent clipped panes sharing identical zoom and pan — at 200% centered, both panes show the exact same region, and dragging or `Ctrl+Wheel` zooming on either pane moves both in lockstep.
   - **5× Diff**: Amplified `5× |A − B|` residual heatmap.
   - **Zoom**: Sticky **Fit** mode, plus discrete `25%–200%` stops (`−` / `+` / click badge for `100%` 1:1 natural pixels).
   - **Fullscreen**: Click **⛶ Fullscreen** (or press `F`) to hide sidebars and metric cards while keeping sample selection, model A/B switching & swap, view mode, zoom controls, overlay toggle, and the full-screen viewport.

### Keyboard Shortcuts (Visual A/B)

| Key / Input | Action |
|---|---|
| `Ctrl` / `Cmd` + `Wheel` | Zoom around cursor (synchronized in Side-by-Side) |
| `Space` + `Drag` (or drag in Side-by-Side / 5× Diff) | Pan image |
| `Double-click` or `0` | Reset to Fit |
| `←` / `→` | Previous / next sample |
| `F` | Toggle Fullscreen |
| `Esc` | Exit Fullscreen, or return to Overview |
