# spec_docs Index

Internal design decisions, architecture specs, categorized benchmark references, and archived task/experiment provenance. For user-facing guides, see [../docs/README.md](../docs/README.md).

## 1. Architecture & Decisions (active)

| File | Description |
|---|---|
| [01-decisions.md](01-decisions.md) | Settled design decisions (takes precedence over code) |
| [02-architecture.md](02-architecture.md) | Module map, `QuantType` contract, format matrix, error policy |
| [03-config.md](03-config.md) | Design rationale behind the config schema |
| [09-todo.md](09-todo.md) | Completed, dropped, and open engineering items |

## 2. PTQ, Formats & Testing Specs (active)

| File | Description |
|---|---|
| [04-ptq.md](04-ptq.md) | Hessian calibration flow and algorithm details (pre-2026-12-22 measurement tables are historical) |
| [05-paper-deltas.md](05-paper-deltas.md) | Where implementations differ from the source papers, and why |
| [05-testing.md](05-testing.md) | Verification procedure and known pitfalls |
| [08-format-algorithm-matrix.md](08-format-algorithm-matrix.md) | Format × algorithm coverage, options, and matrix verification |
| [15-stage-inference.md](15-stage-inference.md) | `gptaq` dependency-stage inference rules |

## 3. Categorized Benchmarks & Measurements (canonical data)

Actual measurement tables are organized by category here so new GPUs, models, and ablations can be checked or appended in one place without digging through chronological logs.

| Path | Category | Contents |
|---|---|---|
| [gpu-benchmarks.md](gpu-benchmarks.md) | **GPU Hardware Speed** | End-to-end denoising speed, 17-shape × 13-format pipelined latency per GPU (RTX 5090, RTX 3090, AMD R9700, Intel Arc B580), 3-layer W4A4/W4A8 parity, multi-GPU scaling & cross-vendor Hessian portability |
| [model-benchmarks.md](model-benchmarks.md) | **Model Quality** | Commit-tagged 64-sample RTN vs. Global / Sequential / GPTAQ trade-off tables per model (`anima`, `flux2`, `moss`, etc.) and third-party baseline summary |
| [mixed-precision-benchmarks.md](mixed-precision-benchmarks.md) | **Mixed-Precision & Auto-Plan** | Keep-list (`adaln_modulation`) data, early speed gate, Phase-1 local H-MSE vs. LOO & upcast E2E, Phase-2 `main.py plan` (1-Backward Fisher) validation across GPUs, and 6-architecture stability / AWQ-Lite split (`edd4d46`) |
| [ptq-optimization-benchmarks.md](ptq-optimization-benchmarks.md) | **PTQ Pipeline & Solver Opts** | Global Hessian (Phase 0) & solver (Phase 1) speedups, `corr16` / Cholesky cache / host RAM reductions (`a8b5673`), AWQ `7.9×` cache & cold streaming (`db61b1b`), format quality ablations (NVFP4/MXFP8/CDQuant), and calibration diagnostics |
| [ptq-efficiency-guide.md](ptq-efficiency-guide.md) | **GPU PTQ Efficiency & Pareto** | 3-GPU speed-vs-quality Pareto sweeps (`RTX 5090`, `RTX 3090`, `R9700`), Capture % per format, 2B–12B × 8–32 GB VRAM pass matrix, GPU quick-pick recipes, and 7-architecture generalization (`input_scale` headroom, 6-bucket convergence, compact `asym_w4a8`/`w5a8`/`w6a8` ladder) |
| [video-benchmarks.md](video-benchmarks.md) | **Video & AV PTQ Benchmarks** | MiniMax H3 (20B T2VA/FL2VA, 120f 480p-ish ×32) cross-vendor calibration efficiency sweep (`frames 5–73 × steps 4–20 × B=256 vs 1D diag` on 4× R9700 & RTX 5090), `SwiGLU(fc1)` NVFP4 isolation study, `w6a8_int8` & donor-patch ablations, RDNA4 vs Blackwell 8-model comparison, and final 16-sample 3-tier (`INT8` / `W6A8` / `NVFP4`) release benchmarks |
| `benchmarks/` | **Raw Artifacts** | Archived configs (`configs/`), data manifests (`data/`), raw JSON outputs (`results/`), SVG charts, and benchmark runner scripts (`tools/`) |

## 4. History & Archived Task Studies (provenance)

Chronological experiment logs and per-task studies kept for design provenance (not retroactively rewritten). Headline measurements from these studies are consolidated into Section 3 above.

### Chronological Engineering Log
| File | Scope |
|---|---|
| [benchmarks.md](benchmarks.md) | Commit-tagged chronological optimization proofs (2026-12-15 ~ 2026-12-24: `499d7fd`–`40eef68`, FITQ, ModelOpt stages, MXFP8, auto-chain) + dated pointers to Section 3 (2026-12-29+) |

### Mixed-Precision & Layer Selection Studies
| File | Scope | Consolidated Data |
|---|---|---|
| [history/06-mixed-plan.md](history/06-mixed-plan.md) | Early mixed-precision analysis (superseded by `history/13-mixed-speed-gate.md`) | [mixed-precision-benchmarks.md](mixed-precision-benchmarks.md) |
| [history/13-mixed-speed-gate.md](history/13-mixed-speed-gate.md) | Blackwell 4-bit activation speed gate (reopened via 1-Backward Fisher in Decision 52 as `main.py plan`) | [mixed-precision-benchmarks.md §2](mixed-precision-benchmarks.md#2-early-mixed-precision-speed-gate-on-blackwell-convrot_w4a4-vs-int8) |
| [history/14-keep-list.md](history/14-keep-list.md) | Automated keep-list vs. `adaln_modulation` exemption | [mixed-precision-benchmarks.md §1](mixed-precision-benchmarks.md#1-keep-list--adaln_modulation-exemption) |

### PTQ Solvers, Calibration & Optimization Studies
| File | Scope | Consolidated Data |
|---|---|---|
| [history/07-w4a8-why-ptq-loses.md](history/07-w4a8-why-ptq-loses.md) | Root-cause analysis of early 4-bit W4A8 GPTQ regression | [ptq-optimization-benchmarks.md §4](ptq-optimization-benchmarks.md#4-calibration-sensitivity--early-algorithm-diagnostics) |
| [history/10-calibration-sensitivity.md](history/10-calibration-sensitivity.md) | Prompt set, step count, and `per_block` sensitivity sweep | [ptq-optimization-benchmarks.md §4](ptq-optimization-benchmarks.md#4-calibration-sensitivity--early-algorithm-diagnostics) |
| [history/11-gptq-hessian-factor.md](history/11-gptq-hessian-factor.md) | Upper-triangular Hessian factor derivation and `carry` fix | [ptq-optimization-benchmarks.md §4](ptq-optimization-benchmarks.md#4-calibration-sensitivity--early-algorithm-diagnostics) |
| [history/16-global-hessian-opt.md](history/16-global-hessian-opt.md) | `feat/global-hessian-opt` Phase 0 & Phase 1 ablation log (`A-1`..`A-5`, `B-1`, `B-2`, `C`) | [ptq-optimization-benchmarks.md §1](ptq-optimization-benchmarks.md#1-global-hessian-calibration-phase-0--ptq-solver-phase-1-optimizations) |
| [history/17-next-gen-ptq-opt.md](history/17-next-gen-ptq-opt.md) | Next-gen PTQ efficiency (`corr16`, `refit_channel`, shared CLIP) & format ablations (`Q1`–`Q3`) | [ptq-optimization-benchmarks.md §2–§3](ptq-optimization-benchmarks.md#2-storage-caching--host-ram-optimizations) |
| [history/18-swiglu-channel-balance.md](history/18-swiglu-channel-balance.md) | Experimental study (parked branch): offline SwiGLU Static-Dynamic Channel Balancing & `fc2 = mxfp8` hybrid on MiniMax H3 | [video-benchmarks.md](video-benchmarks.md) |

### External Baseline Comparisons
| File | Scope | Consolidated Data |
|---|---|---|
| [history/12-third-party-comparison.md](history/12-third-party-comparison.md) | Early comparison against third-party INT8 checkpoints (Anima Aesthetic 1.1 & Base 1.0) | [model-benchmarks.md §4](model-benchmarks.md#4-external-baseline-comparison-third-party-int8-checkpoints-historical) |

*Note: `05-paper-deltas.md` and `05-testing.md` intentionally share prefix `05` to preserve existing links.*
