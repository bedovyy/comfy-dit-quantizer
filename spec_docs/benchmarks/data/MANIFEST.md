# Benchmark calibration & eval data manifest

Directory: `spec_docs/benchmarks/data/`
Created: 2026-12-15. All hashes are sha256 of the file bytes as committed here.

| File | Prompts (non-comment, non-empty lines) | sha256 | Purpose |
|---|---|---|---|
| `default-64.txt` | 64 | `72bb2f7601ec0eef5bedbb1c71ff991d2a51ae69bcf91acbda607ed9e53199a0` | The 64 prompt lines of `ditquant/data/prompts.txt` as shipped for these runs — prompt text identical; the shipped file's header comment was later expanded (comments are not prompts). The shipped default calibration set (64 prompts, 8 categories x 8); baseline for all runs. |
| `anima-eval32.json` | n/a (JSON eval set: 32 samples, keys `clip`, `vae`, `samples`) | `48c45821855b09c4a082e87b102d4b1a4a8898d3c868d8527cd88d68bd46f174` | The Anima eval set copied from `bedovyy@172.17.2.11:/ai/ditquant/prompts/anima-eval32.json` (via scp); used for scoring, not calibration. |
| `calib-photo-64.txt` | 64 | `93a4ebe9263c6b4842138fb2c4f5c9bafeac9250dd21cc25eb759dfbdd394d70` | New calibration set, same 8-category structure as the default, oriented to photographic/realistic scenes (people, hands/faces, crowds, animals/landscapes/objects, signage, materials, reflections/shadows, photographic idioms such as b&w, film grain, macro, long exposure); for photo-heavy benchmark runs. |
| `calib-illustration-64.txt` | 64 | `16a776ab6816d776405ee1767d1bbc3ad3445e848fe0de94abf3d5529b31127b` | New calibration set, same 8-category structure as the default, oriented to illustration/art/design subjects (stylized and anime-style characters, crowds, fantasy creatures/landscapes, poster typography and legible lettering, pattern/media texture, compositional spatial design, ink/watercolour/oil/ukiyo-e/pixel-art/vector style range); for artistic-distribution benchmark runs. |
| `z-image-eval16.json` | n/a (JSON eval set: 16 samples, keys `clip`, `vae`, `samples`) | `59234025abbc9bc6f93b0c88c64cc27efc474bf4b03d1beba8b1ea1a4531b9ad` | Eval subset for z_image: 8 tag + 8 natural-language samples from the 32×2 native spec, steps 8, cfg 1.0, 1024 px, clip qwen_3_4b (lumina2), vae `ae.safetensors`. |
| `flux2-eval16.json` | n/a (JSON eval set: 16 samples) | `0f27e4b69c16a9e21ee1d284ea216bd3478f9f62314e15ebe607a8fa3fd62ea2` | Eval subset for flux2-klein: 8 tag + 8 natural-language samples, steps 4, cfg 1.0, 1024 px, clip qwen_3_4b (flux2), vae `flux2-vae.safetensors`. |
| `calib-default-30.txt` | 30 | `01e7c3ee18326a72a7e1fe112429fcf5312637865c8239ebaa4d112d690f62c7` | First 30 prompts of `default-64.txt` — the prompts the z_image sequential blocks 0–29 drew with per_block 1. Used only for the global GPTQ comparison. |
| `calib-default-25.txt` | 25 | `f4db515991af71e1ec866781176c254e441bad7522ff59278a144531789a3fa2` | First 25 prompts of `default-64.txt` — the prompts the flux2 sequential groups 0–24 drew with per_block 1. Used only for the global GPTQ comparison. |

## Verification

- Each `.txt` file was checked to contain exactly 64 lines that are neither comments (`#`) nor blank, with zero duplicate lines within the file.
- Zero prompt lines overlap between `calib-photo-64.txt`, `calib-illustration-64.txt`, and `default-64.txt` (both new sets are fully original).
- `anima-eval32.json` parses as JSON and contains keys `clip` (2), `vae` (1), `samples` (32).

## Intended use

`default-64.txt`, `calib-photo-64.txt` and `calib-illustration-64.txt` are alternative calibration prompt files (swap in with `--prompts FILE`) for PTQ benchmark runs on `z_image_turbo` and `flux2-klein 4B`, letting us measure how calibration-set distribution (default vs. photo vs. illustration) affects quantization quality; `anima-eval32.json` is the fixed eval prompt set for scoring those runs.
