# Mixed precision: analysis and plan

> **Historical study (pre-optimization `≤ 13063fc`, 2026-12-13).** Superseded as a plan by `13-mixed-speed-gate.md` (mixed precision dropped); timings/tooling predate optimization passes `499d7fd`–`40eef68` (`benchmarks.md`, 2026-12-22).

## 1. `convrot_w4a4` already has the algorithm axis

Measured, not inferred: GPTQ and LDLQ run on `convrot_w4a4` today with no code
change. H-weighted relative error on four real layers:

| layer | gptq | ldlq |
|---|---|---|
| blocks.1 self_attn.q_proj | 4.60% | 0.74% |
| blocks.9 self_attn.q_proj | 8.21% | 3.55% |
| blocks.17 cross_attn.v_proj | 11.70% | 4.34% |
| blocks.21 mlp.layer1 | 9.42% | 4.08% |

LDLQ is 5-6x better here, against 1.6-2.4x on int8: the lower the bit width, the
more the column order and the error feedback matter.

Nothing structural was needed. The three requirements were already met — `freeze`
returns a per-row scale tensor, `quantize_block` takes one column plus the grid,
and `rotation` exists. `grid_step` is inherited and handles a tensor. What is
worth cleaning up:

- `algorithms = frozenset({"rtn", "gptq"})` reads as a restriction that no longer
  exists; the gate is family-based. Rename it or document it.
- No test covers w4a4 with an algorithm. One belongs in `tests/test_algo.py`.

## 2. What the formats cost and buy

Measured bits per weight from the written bundles: `int8_tensorwise` 8.02, `asym_w4a8_int8`
6.02, `w4a4` 4.52.

The premise in the request holds and it decides the objective: int8 and asym_w4a8_int8 both
run 8-bit activations, so they take the same tensor-core path and differ only in
bytes. w4a4 and nvfp4 run 4-bit activations, which is the only way to get compute
back. So the allocation problem is not "which format is best" but "which layers
can afford 4-bit activations".

## 3. The algorithm ranking flips at 4 bits

32-prompt final-step SNR against bf16:

| format, mode | rtn | gptq | ldlq | gptaq |
|---|---|---|---|---|
| int8_tensorwise, global | -- | **16.17** | 15.89 | not implemented (the plan validator refuses it) |
| int8_tensorwise, sequential | 14.96 | 15.46 | 14.88 | 15.23 at α=1.0, **15.44** at α=0.5 |
| asym_w4a8_int8, sequential | 7.72 | **8.77** | 8.70 | 7.96 |
| w4a4, sequential | 5.76 | 6.33 | **6.49** | 5.82 |

Every row is the same measurement: 32-prompt final-step SNR against bf16,
`anima-eval32.json`, 8 steps, 1024 px, `amax` scale, damp 0.01, block 128,
carry/trust on, eval seeds fixed. The int8 rows use the 280-layer catch-all
selection; global calibrates `H` on 64 prompts, sequential on 1 per block. The
weight column of the 4-bit rows (`mean_sqnr` from the build) is a different
quantity from the output SNR and is not comparable across formats.

The rankings below are what this table is for, and they survive the
re-measurement: at 4 bits plain rounding is the worst arm, at 8 bits it is only
beaten at the tail.

Two things to carry into the plan:

- **At 4 bits the algorithm still matters, and the winner changes with the
  format.** asym_w4a8_int8: gptq 8.77, ldlq 8.70, gptaq 7.96, rtn 7.72. w4a4: ldlq 6.49,
  gptq 6.33, gptaq 5.82, rtn 5.76. "Use the strongest algorithm" is wrong; the
  algorithm is part of the search space and has to be chosen per format. The
  earlier claim that GPTQ and GPTAQ lose to plain rounding at 4 bits was from
  the old run and no longer holds.
- **asym_w4a8_int8 is not a useful format for this model** at 1024px/8 steps: 8.77 dB
  against int8's 15.46. If a mixed configuration is going to work, the low-bit
  candidate has to be 4-bit activations to earn its keep, which makes w4a4 and
  nvfp4 the interesting ones and asym_w4a8_int8 a dead end.

## 4. How to decide automatically

Three levels, cheapest first:

**(a) Layer proxy.** H-weighted relative error per layer per candidate format,
then a knapsack over a byte budget. Minutes. Our own data says this proxy is
weak: GPTQ cut the layer objective 10-90x over RTN for about +1 dB end to end,
and LDLQ improved it another 1.6-2.4x for +1.2 dB.

**(b) Per-block sensitivity.** For each of the 26 blocks, build a checkpoint with
only that block at the low format and measure on a small prompt set. Cost: 26
builds (~85-160 s each, only the one block differs) plus 26 x 8 prompts x 8 steps,
so roughly 60-90 min. This gives a real ranking of which blocks tolerate 4-bit
activations.

**(c) Validate the allocation.** 3-4 candidate budgets on 32 prompts.

Recommended order: (b) as the signal, (a) as a cross-check and to report when the
two disagree, (c) to confirm. Do not ship an allocation that only (a) likes.

## 5. Deliverables

- `tools/plan_mixed.py --sensitivity` writes the per-block table as JSON.
- `tools/plan_mixed.py --emit bytes=<n>` writes a YAML config with per-layer
  rules. The config format already supports `match` + `policy`, so this is a
  generator, not new machinery.
- One validation run per candidate: same seeds, reporting mean/median/p10 and
  per-prompt wins against both pure int8 and pure w4a4.

## 6. Risks

- **The speed claim is untested.** 4-bit activations only pay off if the runtime
  dispatches to a 4-bit kernel. That needs a timed run of the same prompt on both
  formats; nothing in this repo measures it yet, and a byte-count argument is not
  a speed argument.
- (b) assumes block independence. Interactions are possible.
- w4a4 may be unusable here regardless: at the model level it measured 21.19 dB
  against int8's 35.78, and LDLQ's 5-6x layer gain would have to close a much
  larger gap than it did at int8.
- nvfp4 is in the same 4-bit-activation class and belongs in the candidate set,
  not just w4a4.
