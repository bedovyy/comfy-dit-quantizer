# spec_docs Index

Internal design decisions, low-level architecture specs, benchmark archives, and historical studies. For user-facing guides, see [../docs/README.md](../docs/README.md).

## 1. Architecture & Decisions (active)

| File | Description |
|---|---|
| `01-decisions.md` | Settled design decisions (takes precedence over code) |
| `02-architecture.md` | Module map, `QuantType` contract, format matrix, error policy |
| `03-config.md` | Design rationale behind the config schema |
| `09-todo.md` | Completed, dropped, and open engineering items |

## 2. PTQ, Formats & Testing Specs (active)

| File | Description |
|---|---|
| `04-ptq.md` | Hessian calibration flow and algorithm details (pre-2026-12-22 measurement tables are historical) |
| `05-paper-deltas.md` | Where implementations differ from the source papers, and why |
| `05-testing.md` | Verification procedure and known pitfalls |
| `08-format-algorithm-matrix.md` | Format × algorithm coverage, options, and matrix verification |
| `15-stage-inference.md` | `gptaq` dependency-stage inference rules |
| `16-global-hessian-opt.md` | Global Hessian calibration (Phase 0) & PTQ solver / AWQ (Phase 1) optimization ablations and verified results |
| `17-next-gen-ptq-opt.md` | Next-gen PTQ efficiency (`corr16`, `refit_channel` cache, multi-GPU CLIP pre-encoding) & format quality ablations (NVFP4 W4A4, MXFP8 W8A8, CDQuant) |

## 3. Benchmarks

| Path | Description |
|---|---|
| `model-benchmarks.md` | Current commit-tagged 64-sample RTN vs Global / Sequential / GPTAQ trade-off tables per model |
| `benchmarks.md` | Engineering ablations & historical optimization proof (tagged by commit) |
| `benchmarks/configs/` | Archived configs used to produce the benchmark tables |
| `benchmarks/data/` | Archived calibration/eval data manifest |
| `benchmarks/results/` | Raw JSON evaluation outputs |
| `benchmarks/tools/` | Archived benchmark runner scripts |

## 4. Historical Studies (archived provenance)

Measured prior to the optimization passes (`499d7fd` → `c2942f2` → `40eef68`, plus `malloc_graph`/VBAR fixes); retained for design provenance and not retroactively rewritten.

| File | Description |
|---|---|
| `06-mixed-plan.md` | Early mixed-precision analysis (superseded by `13-mixed-speed-gate.md`) |
| `07-w4a8-why-ptq-loses.md` | Root-cause analysis of early 4-bit GPTQ regression |
| `10-calibration-sensitivity.md` | Prompt set, step count, and CFG sensitivity sweep |
| `11-gptq-hessian-factor.md` | Hessian factor derivation and carry measurement |
| `12-third-party-comparison.md` | Early comparison against third-party INT8 checkpoints |
| `13-mixed-speed-gate.md` | 4-bit activation speed gate (why layer-local `auto:` was dropped; reopened via 1-Backward Fisher in Decision 52 as `main.py plan`) |
| `14-keep-list.md` | Automated keep-list vs hand-curated `adaln_modulation` exemption |

*Note: `05-paper-deltas.md` and `05-testing.md` intentionally share prefix `05` to preserve existing links.*
