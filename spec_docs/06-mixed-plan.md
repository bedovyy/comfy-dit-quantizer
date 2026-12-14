# Mixed precision: analysis and plan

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

Measured bits per weight from the written bundles: `int8_convrot` 8.02, `w4a8`
6.02, `w4a4` 4.52.

The premise in the request holds and it decides the objective: int8 and w4a8 both
run 8-bit activations, so they take the same tensor-core path and differ only in
bytes. w4a4 and nvfp4 run 4-bit activations, which is the only way to get compute
back. So the allocation problem is not "which format is best" but "which layers
can afford 4-bit activations".

## 3. The algorithm ranking flips at 4 bits

32-prompt final-step SNR against bf16:

| format | rtn | gptq | ldlq | gptaq |
|---|---|---|---|---|
| int8_convrot | 14.55 | 15.33 | **16.57** | 14.66 |
| w4a8 | 7.65 | 7.18 | **8.77** | 6.87 |

Both rows predate the gptaq block-tail fix and the 280-layer selection, and the
`ldlq` column is a global-mode run. The current int8 comparison, all four arms
sequential on the 280-layer selection, is in
[04-ptq.md](04-ptq.md#gptaq-correct-and-still-behind-gptq): gptq 15.46, gptaq
15.23, ldlq 14.88, rtn 14.67. The rankings below are what this table is for and
they survive that re-measurement.

Two things to carry into the plan:

- **At 4 bits GPTQ and GPTAQ lose to plain rounding.** LDLQ still wins (+1.1 dB
  over RTN). So "use the strongest algorithm" is wrong; the algorithm is part of
  the search space and has to be chosen per format.
- **w4a8 is not a useful format for this model** at 1024px/8 steps: 8.77 dB
  against int8's 16.57. If a mixed configuration is going to work, the low-bit
  candidate has to be 4-bit activations to earn its keep, which makes w4a4 and
  nvfp4 the interesting ones and w4a8 a dead end.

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
