# spec_docs index

Design notes and measurements. The status column says what to trust as current.

| file | status | what it is |
|---|---|---|
| `01-decisions.md` | active | settled decisions; takes precedence over the code |
| `02-architecture.md` | active | module map, QuantType contract, format matrix |
| `03-config.md` | active | why the config looks the way it does |
| `04-ptq.md` | active + studies | Hessian calibration and the algorithm measurements |
| `05-paper-deltas.md` | active | where we differ from the papers, and why |
| `05-testing.md` | active | verification procedure and pitfalls |
| `06-mixed-plan.md` | study | mixed-precision analysis and plan |
| `07-w4a8-why-ptq-loses.md` | study | why GPTQ lost at 4-bit; the Hessian-factor bug |
| `08-format-algorithm-matrix.md` | active | format x algorithm coverage, options, matrix results |
| `09-todo.md` | active | done / dropped / open |
| `10-calibration-sensitivity.md` | study | prompts, steps, cfg |
| `11-gptq-hessian-factor.md` | study | the factor bug and the carry measurement |
| `12-third-party-comparison.md` | study | three third-party int8 checkpoints |
| `13-mixed-speed-gate.md` | study | 4-bit activations speed gate |
| `14-keep-list.md` | study | automated keep list |
| `15-stage-inference.md` | active | gptaq dependency-stage inference |
| `benchmarks.md`, `benchmarks/configs/` | active + studies | configs and results behind the quoted numbers (incl. 2026-12-22 Phase 1–3 A/B) |

"study" files (`06`, `07`, `10`–`14`, plus pre-2026-12-22 sections of `04-ptq.md` and `benchmarks.md`) are historical records measured on pre-optimization commits (`≤ 13063fc`) before Phases 1–3 (`499d7fd` → `c2942f2` → `40eef68` + `malloc_graph`/VBAR fixes); their build timings, memory footprints and single-metric SNR tables are kept intact as provenance and are not retroactively rewritten. "active" files describe the current tree and are kept in sync with it. `05-paper-deltas.md` and `05-testing.md` both use the number 05; the numbers stay as they are so existing links keep working.
