# Phase 374 — a quarter of the repository's leak flags were false positives. The cryptic headline recovers to 0.622.

Pre-registered in `prereg374.md` before the kernel ran. Both gates passed. This phase corrects Phases
370, 371, 372 and 373 — all four of them mine, all four in the same direction, and the correction goes
against the direction I had been pushing.

## 1. The bug, now measured rather than inferred

| step | chains |
|---|---|
| Phase 96 round-3 blob | 7,513 |
| Phase 251 removes everything ≥30% identical to COACH420 | **7,178** |
| Phase 266a removes everything ≥30% identical to CryptoBench val/test | **7,004** |
| what Phases 277c and 372 screened against (blob − 266a drops) | **7,339** |

The kernel printed this off the stored artifacts themselves: `POOL7004 7004 + EXTRA335 335 = 7339`, and
`phase266a_pool_exclusions.json` carries `n_pool: 7178`, confirming Phase 266a ran on the Phase 251 list.
Both homology screens reached past that list to the raw blob and counted **335 chains that Phase 251 had
already thrown out and no checkpoint ever saw.**

**Gate 2 passed exactly.** Reading the same clustering with all 7,339 counted as training side reproduces
Phase 372 chain for chain: 49 of 182 CryptoBench test, 82 of 98 benchmark, **zero mismatches.** So the two
readings differ only in the pool definition.

## 2. 23 of 49 and 9 of 82 flags were false positives

| | Phase 372 | **corrected** | flipped to clean |
|---|---|---|---|
| CryptoBench test | 49 / 182 leaked | **26 / 182** | 23 |
| benchmark cryptic | 82 / 98 leaked | **73 / 98** | 9 |
| the strict cryptic 16 | 6 leaked | **4 leaked** | 2 |

**The strict 16 came out exactly as Phase 372 predicted it would.** The 4 leaked are `1bzj_A`, `2rfj_B`,
`6n5j_B`, `7f2m_B` — precisely the 4 with CryptoBench-**train** witnesses. `2w8n_A` and `5tvi_V`, the two
that rested on a POOL witness alone, both flipped clean. Phase 372 §3 called that split "a firm count of 4
and a flagged count of 6"; the firm count was the right one.

**CryptoBench's published train/test split still fails this project's standard.** That finding is
untouched, because the fine-tuning set was never in question: `1bzj_A` clusters with `CBTRAIN__6bn5_B`,
`7f2m_B` with `CBTRAIN__1t9r_A`, and so on.

New splits: **strict 114 = 37 clean + 77 leaked** (was 26 + 88); **test other 166 = 144 clean + 22
leaked** (was 123 + 43).

## 3. Phase 371/372 recomputed — the headline recovers, and my strongest claim does not survive

| | published 114 | clean 26 (Phase 372) | **clean 37 (corrected)** | leaked 77 | verdict now |
|---|---|---|---|---|---|
| **top-3 success** | 0.693 | 0.500 | **0.622** [0.459, 0.784] | 0.727 | **not established** |
| top-1 success | 0.500 | 0.423 | 0.459 [0.297, 0.622] | 0.520 | not established |
| residue AUC | 0.828 | 0.700 | **0.753** [0.679, 0.822] | 0.864 | leakage-driven |
| AUC − apo P2Rank | +0.089 | +0.002 | **+0.060** [−0.006, +0.128] | +0.102 | survives |
| hit@20 | 0.860 | 0.692 | 0.757 | 0.909 | leakage-driven |
| p20 | 0.396 | 0.260 | 0.292 | 0.446 | leakage-driven |
| share far | 0.140 | 0.344 | 0.270 | 0.078 | leakage-driven |
| pool ceiling | 0.860 | 0.654 | 0.730 | 0.922 | leakage-driven |

> **Correction (Phase 379).** The "pool ceiling" row is a **re-centring** ceiling, not a pool ceiling:
> Phase 335's classes are defined on the top 3 pockets, so hit-or-near is the share a centre-moving rule
> could reach. Phase 379 measures the pool's own ceiling on the same clean 37 and gets **0.622**, equal to
> success@3 — the ranking already extracts everything the candidate set holds. The row's values and
> verdict stand under the corrected name.


> **Correction (Phase 383).** Where this file calls the Phase 350 elastic-network correlation a "premise" that holds, that is wrong. The quantity is Phase 350's **gate 0a**, the check that the Hessian is built correctly, which `prereg350.md` states is "a check on the code and not on the hypothesis". Phase 350 tested the hypothesis, all three stage-0 gates passed, and the kill criterion fired: every openability arm lost to the shipped rule (`omax` 0.549, `hinge` 0.563, `pxo` 0.667 against `base` 0.687) and the combinations were anti-additive. The correlation surviving the homology screen means the instrument still works, not that the route is open. See `phase383/scope383.md` section 0.

Raw: 23 of 37 clean chains succeed at top-3. Classes 23 hit / 4 near / 10 far. The guard and the ENM
openness premise hold in every group, as before.

**Two retractions I have to make plainly.**

1. **"The project's primary cryptic number is 0.531, not 0.693" (Phase 371 §9) and "0.500" (Phase 372 §5)
   were both wrong, and wrong in the direction that flattered my own finding.** It is **0.622 [0.459,
   0.784]** on 37 chains, and the published 0.693 sits *inside* that interval.
2. **Top-3 success is no longer shown to be leakage-driven at all.** Clean minus leaked is −0.106 [−0.292,
   +0.080] and straddles zero. Phase 371's headline table reported −0.225 [−0.423, −0.027] and Phase 372
   −0.250 [−0.465, −0.039]; roughly half of that was 335 chains the model never trained on.

What **does** survive is the residue-level story: AUC −0.111 [−0.192, −0.031], p20 −0.154, hit@20 −0.152,
share far +0.192, all clear of zero. Homology demonstrably helps the model rank residues on cryptic
chains. It is no longer demonstrable that it helps it find the pocket.

The margin over apo P2Rank is now **+0.060 [−0.006, +0.128]** — still not clear of zero, but only just,
and the honest statement is weaker than Phase 371's: the model is *not established* to beat the geometry
baseline on homolog-free cryptic chains, rather than shown to sit at +0.002.

## 4. Phase 373 recomputed — the instrument survives again, and the gap shrinks

The test-other instrument is robust a second time. On the clean **144**: top-3 **0.785** against a
published 0.777, top-1 0.576 against 0.572, residue AUC 0.891 against 0.894, hit@20 0.875, p20 0.431,
share far 0.118, guard and ENM premise intact. Every conclusion survives or is not established. The
margin over P2Rank is **+0.090 [+0.066, +0.113]**, still clearly positive and still the contrast that
matters against the cryptic side's +0.060.

**But Phase 373's T10 headline was overstated.** With both sides on corrected flags:

| gap, test-other minus strict | published 166 vs 114 | Phase 373, clean 123 vs 26 | **corrected, clean 144 vs 37** |
|---|---|---|---|
| top-3 success | +0.084 [−0.023, +0.190] | +0.281 [+0.080, +0.483] | **+0.163 [+0.0002, +0.333]** |
| residue AUC | +0.066 [+0.022, +0.111] | +0.184 [+0.090, +0.282] | **+0.138 [+0.063, +0.217]** |
| margin over P2Rank | — | +0.083 [+0.002, +0.162] | **+0.030 [−0.043, +0.102]**, not established |
| p20 | — | +0.164 [+0.051, +0.270] | +0.139 [+0.048, +0.227] |
| share far | — | −0.224 [−0.419, −0.038] | −0.152 [−0.308, −0.004] |

The cryptic penalty is still **larger than the repo reports** and the AUC gap is solid. But the top-3 gap
now clears zero by 0.0002, which is no margin at all, and the P2Rank-margin gap has stopped clearing it.
Phase 373's "+0.281, the cryptic penalty is bigger than the repo says" should be read as +0.163 and
knife-edge.

## 5. Phase 370 recomputed — homology explains 28% of the cohort gap, not 52%

Phase 370 is titled "the cryptic cohort gap is training homology, not crypticity". That is the claim this
phase damages most.

| | Phase 370 as published | with the CryptoBench side measured (Phase 372 flags) | **corrected flags** |
|---|---|---|---|
| csb98 homology-clean AUC | 0.738 (n=16) | 0.738 (n=16) | **0.790 (n=25)** |
| csb98 with a homolog | 0.870 (n=82) | 0.870 (n=82) | 0.869 (n=73) |
| within-csb98 homology effect | −0.133 [−0.226, −0.041] | −0.133 | **−0.079 [−0.156, −0.003]** |
| CryptoBench cryptic AUC | 0.636 (all 16) | 0.587 (clean 10) | **0.637 (clean 12)** |
| raw cohort gap | +0.213 | +0.262 | +0.212 |
| residual, clean vs clean | +0.102 [−0.069, +0.275] | +0.151 | **+0.153 [−0.026, +0.338]** |
| homology's share of the gap | **52%** | 42% | **28%** |

Two things stand out. The within-cohort homology effect on the benchmark set **halves** but stays clear of
zero, so the mechanism is real and smaller than claimed. And inside the CryptoBench 16 it **vanishes**:
clean 12 at 0.637 against leaked 4 at 0.632, difference +0.006 [−0.358, +0.375], p=0.95. The whole
measured homology effect in the project lives in the benchmark cohort.

Phase 370's conclusion — the two cryptic cohorts are not distinguishable once homology is matched, p=0.18
— still holds, but it now rests more on low power than on homology having explained the gap.

**The number I would carry forward: pooled homolog-free cryptic residue AUC 0.740 across 37 chains.** Up
from the 0.680 on 26 that the Phase 372 flags gave.

## 6. What this does to the arc of Phases 367–373

Six phases, each correcting the last, and this one moving back toward the start:

| | cryptic top-3 | cryptic residue AUC |
|---|---|---|
| Phase 367 | — | ~0.65 intrinsic, from 16 chains |
| Phase 369 | — | 0.85, "refuted" |
| Phase 370 | — | 0.738 csb-clean / 0.636 CryptoBench |
| Phase 371 | 0.531 | 0.709 |
| Phase 372 | 0.500 | 0.700 |
| **Phase 374** | **0.622** | **0.753** |

Phase 373 argued that Phase 367 was closer to right than the phases correcting it. That still holds for
the *existence* of a cryptic penalty, but the level has come back up: 0.753 AUC is much nearer Phase 369's
reading than Phase 367's. I over-corrected in Phases 371 and 372, and the cause was a pool definition I
inherited from Phase 277c without checking it against the training log.

## 7. A process failure worth recording

The first push of this kernel **failed on my own bug**: I embedded Phase 372's flags with `json.dumps`,
which writes `true`/`false`, and the cell raised `NameError: name 'true' is not defined`. Phase 372's
equivalent cell embedded only lists of strings, so the same code path had never been exercised. Before the
second push I compiled every cell and executed the constants cell locally. Gate 1 had already printed
before the crash, so the first run was not wasted.

The deeper failure is older: Phase 277c introduced `pool = blob − 266a_drops` and Phase 372 copied that
line verbatim, including a docstring that said "7,004" while the code printed 7,339. I read that printed
number in Phase 372, flagged the mismatch as a caveat, and still built Phase 373 on the flags rather than
settling it first. The caveat was correct and I under-weighted it.

## 8. Limits

- **37 chains** is still the binding constraint, now with a ±0.16 interval on the cryptic headline. The
  clean cryptic set grew by 11 chains; it did not become adequate.
- These flags are now screened against the pool the training log records. They assume the 700
  CryptoBench train chains are the fine-tuning set, which is unchanged and untested here.
- The 760 CV chains are CryptoBench train and leaked by definition; a pool-only screen of them is a
  separate question this phase does not touch.
- Phase 342's retrieval-alone AUC remains aggregate-only and unsplittable locally.
- Everything downstream of `csb_leak` or `cbtest_leak` elsewhere in the repository should be re-read
  against `phase374/out/phase374_homology.json`, which is now the authoritative flag set.

## Files

`prereg374.md`, `build_nb374.py`, `push374.py`, `374/` (notebook and metadata),
`out/phase374_homology.json` (corrected flags, both readings, witnesses, gates), `out/log.txt`,
`recheck374.py` and `homol374.py` (the two recompute scripts, both committed before the kernel returned),
`p374_recheck_corrected.json`, `p374_homol_corrected.json`, and the two validation runs on the old flags
that reproduce Phases 370/371/373 exactly: `p374_selfcheck_on372flags.json`,
`p374_homol_selfcheck_phase370.json`, `p374_homol_on372flags.json`.
