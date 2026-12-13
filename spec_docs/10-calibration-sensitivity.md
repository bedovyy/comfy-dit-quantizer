# Calibration sensitivity: which prompt set, and how many

Two questions, one experiment: does it matter *which* prompts calibrate, and does
more data help? Both are answered on w4a4 at 32 prompts, because that is where the
algorithm ranking is closest and therefore where a calibration artefact would do
the most damage.

## Setup

`per_block` is how many prompts each block gets; with 26 blocks and `per_block=1`
the build uses 26 of the 64 prompts in the file, one per block, cycling.

| arm | calibration | what it tests |
|---|---|---|
| A | `anima-calib.txt`, 64 prompts, `per_block=1` | the setting every earlier result used |
| B | the 32 evaluation prompts themselves, `per_block=1` | contamination |
| C | `anima-calib.txt`, `per_block=4` | four times the data per block |

A and B have no prompt in common (checked, exact match), though both come from the
same source and share the tag-style form, so B is "same distribution, different
draw" rather than a truly out-of-distribution control.

## Result

Paired over the same 32 prompts and seeds, so only the calibration differs.
Sign test on the per-prompt wins; the interval is a 4000-sample bootstrap.

| comparison | delta | wins | sign p | 95% CI |
|---|---|---|---|---|
| ldlq: pb4 vs pb1 | **+0.61 dB** | 19/32 | 0.377 | [+0.01, +1.23] |
| ldlq: evalcal vs calib | **−0.02 dB** | 17/32 | 0.860 | [−0.45, +0.41] |
| gptq: pb4 vs pb1 | **−0.64 dB** | 8/32 | 0.007 | [−0.92, −0.37] |
| gptq: evalcal vs calib | **−0.39 dB** | 9/32 | 0.020 | [−0.65, −0.11] |
| ldlq pb1 vs rtn | +0.87 dB | 23/32 | 0.020 | [+0.37, +1.36] |
| gptq pb1 vs rtn | −0.67 dB | 9/32 | 0.020 | [−1.02, −0.34] |

## What it says

**LDLQ does not care which prompts calibrate.** −0.02 dB with 17/32 wins is as
close to "no effect" as 32 samples can resolve. Whatever it gains over RTN
(+0.87 dB) is not an artefact of the prompt file.

**GPTQ cares, and the test prompts make it worse.** Calibrating on the exact
prompts it is then measured on costs 0.39 dB at p=0.02. The intuition that
calibrating on the evaluation set flatters a method is wrong here; the current
64-prompt draw simply happens to be a better one for GPTQ than these alternatives.

**More data is not more better.** Four prompts per block is significantly worse for
GPTQ (−0.64 dB, p=0.007) and indistinguishable for LDLQ. With `per_block=1` each
block sees one prompt through eight sampling steps — a coherent trajectory of one
sample. Averaging four samples dilutes whichever direction that layer actually
sees, which is the same reading as the earlier `pb1 > pb4 > pb8` sweep on int8.

## The uncomfortable part

GPTQ's deficit against RTN is −0.67 dB. Its *calibration draw* spread is −0.39 to
−0.64 dB. Those are the same size.

So "GPTQ loses to RTN at 4 bits" is not yet a robust statement about the algorithm.
It is consistent with GPTQ being worse, and equally consistent with the current
calibration draw being unusually good for GPTQ and the ranking collapsing under a
different draw. LDLQ is the one claim that survives: it wins by +0.87 dB, it wins
23 of 32 prompts, and it is measurably insensitive to the draw.

Deciding this needs **repeated independent draws** — several disjoint 64-prompt
files, each run through the same algorithm — not more prompts inside one file.
Until then the 4-bit ranking should be quoted with that caveat attached.
