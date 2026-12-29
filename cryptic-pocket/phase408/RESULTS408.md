# Phase 408 — the coverage ceiling is a budget, not the probabilities

All three gates passed. `prereg408.md` was committed before anything was computed (`959d019`) and
`diag408.py` before any result existed (`18ded65`).

```
GATE A PASSED -- strict114 0.6929824561404 (published 0.6929824561404) | cv 0.6947368421053 (published 0.6947368421053)
GATE B PASSED -- ladder K=30 hit@3 0.6929824561404 vs adopted 0.6929824561404
GATE C PASSED -- unreachable clean37 14 (phase 406: 14) | strict114 34 (phase 406: 34)
```

## V0 — REFUTED, in the optimistic direction

I predicted the unreachable chains would be **probability-limited**, with their best-ranked site
residue beyond rank 100 and fewer than a third reachable by K <= 100. Both halves are wrong.

| population | median rank of the best site residue | | | median chain |
|---|---|---|---|---|
| | all chains | reachable | **unreachable** | length |
| cv 760 | 1 | 1 | **31** | 280 |
| strict 114 | 1 | 1 | **18** | 194 |
| clean 37 | 1 | 1 | **32** | 191 |
| test-other 166 | 1 | 1 | **32** | 289 |

On a chain the model *hits*, its single most probable residue is a site residue — median rank **1**.
On a chain it **misses**, a site residue still sits at median rank 32 of 191, the **top 17%** of the
protein. The probabilities are not the problem.

Unreachable chains whose best site residue falls inside the top K:

| population | K=20 | K=30 | K=40 | K=60 | K=80 | K=120 | K=240 | K=480 |
|---|---|---|---|---|---|---|---|---|
| clean 37 (of 14) | 5 | **6** | 9 | 10 | 10 | 11 | 13 | 13 |
| strict 114 (of 34) | 19 | **21** | 24 | 26 | 27 | 30 | 33 | 33 |

This splits the 14 unreachable clean chains three ways, and only the last is a model failure:

- **6 are already candidates at the adopted K=30** and still scored misses — a grouping or centroid
  failure, not a budget one. This is the same population Phase 406 saw: criterion B (the pocket
  *contains* a site residue) scores 0.7297 against A's 0.6216 on these chains, +4 chains.
- **7 more become candidates by K <= 480** — budget-limited, and free to recover.
- **1 chain of 37** has no site residue in the top 480 — the only genuinely probability-limited case.

## V1 — coverage does rise, and grouping is what makes it usable

`grow`, d = 12 A, min_size 3, the adopted geometry with only K varied.

| K | pockets | hit@3 | hit@5 | hit@10 | hit@20 | hit any | residues in top 3 | blob@K | random@K |
|---|---|---|---|---|---|---|---|---|---|
| **clean 37** | | | | | | | | | |
| 20 | 2.2 | 0.6216 | 0.6216 | 0.6216 | 0.6216 | 0.6216 | 17.8 | 0.5135 | 0.2973 |
| **30 (adopted)** | 2.9 | **0.6216** | 0.6216 | 0.6216 | 0.6216 | 0.6216 | 25.8 | 0.4865 | 0.2973 |
| 40 | 4.1 | 0.6486 | 0.7027 | 0.7027 | 0.7027 | 0.7027 | 32.8 | 0.5135 | 0.3514 |
| 80 | 7.2 | 0.5946 | 0.7027 | 0.7297 | 0.7297 | 0.7297 | 51.8 | 0.5405 | 0.3514 |
| 120 | 9.8 | 0.6486 | 0.7297 | **0.7838** | 0.7838 | 0.7838 | 62.8 | 0.5405 | 0.3243 |
| 240 | 14.4 | 0.6486 | 0.7568 | 0.7838 | **0.8108** | 0.8108 | 73.2 | 0.5135 | 0.3243 |
| 480 | 17.4 | 0.6486 | 0.7568 | 0.7838 | 0.8108 | **0.8378** | 75.6 | 0.5135 | 0.3243 |
| **strict 114** | | | | | | | | | |
| **30 (adopted)** | 3.0 | **0.6930** | 0.7018 | 0.7018 | 0.7018 | 0.7018 | 26.6 | 0.6140 | 0.3070 |
| 40 | 3.8 | 0.7018 | 0.7368 | 0.7368 | 0.7368 | 0.7368 | 33.8 | 0.6228 | 0.2719 |
| 120 | 9.8 | 0.7018 | 0.7544 | **0.8333** | 0.8421 | 0.8421 | 63.9 | 0.6053 | 0.2544 |
| 240 | 14.5 | 0.7018 | 0.7632 | 0.8421 | 0.8684 | 0.8684 | 74.2 | 0.5789 | 0.2719 |
| 480 | 17.0 | 0.7018 | 0.7632 | 0.8421 | **0.8772** | 0.8860 | 76.4 | 0.5789 | 0.2632 |

**The magnitude prediction held** (0.75-0.85 at large K; 0.8378 on clean 37, 0.8860 on strict 114).
**The null prediction was refuted.** I expected the probability-only blob to beat grouping at equal
residue cost, on the strength of Phase 395's NSE comparison. It does not, and it *cannot*: the blob is
one pocket with one centroid, so adding residues only drags that centroid toward the protein's middle.
It is flat at 0.49-0.54 across the whole ladder while grouping climbs to 0.84. Phase 395 compared
search effort at a fixed K = 20, not coverage at matched budget; I carried that result into a question
it does not answer. Grouping is doing real work.

### The bottleneck moves, and that rescopes two earlier refutations

**hit@3 is flat across the entire ladder** — 0.6216 to 0.6486 on the clean 37, 0.6930 to 0.7018 on
strict 114 — while hit@10 and hit@20 climb by 16 to 18 points. At K = 30 there are three pockets, so
success@3 *is* coverage and there is nothing to rank. At K = 120 there are ten pockets and 78-84%
coverage, and summed probability cannot lift the right one into the top three.

So the bottleneck is coverage at K = 30 and **ranking at K >= 80**. Phases 381 and 382 swept the
ranking rule and trained a pocket-level reranker **at K = 30**, where no ranking problem existed.
Those refutations are sound at the adopted configuration and say nothing about K = 120. Recorded in
`NULLS.md` as a scope limit, not a reversal.

## V2 — CONFIRMED: the precision limb is what forbids every expansion

| population | guard threshold (0.8 x p20) | size limb fails at | precision limb fails at |
|---|---|---|---|
| clean 37 | 0.2335 | K = 480 | **K = 40** |
| strict 114 | 0.3165 | K = 320 | **K = 40** |

Mean top-3 pocket size stays comfortably under 25 until K = 320; pooled top-3 precision fails from
K = 40 on both populations, and on the clean 37 it fails at K = 40 by **0.0105** (0.2230 against
0.2335) while hit@5 there is already 0.7027. One limb of the guard is doing all the binding, and it is
not the one that caps pocket size.

Worth stating because it bears on whether that limb is defensible: at K = 40 the mean top-3 pocket
holds 11.6 residues. These are not the bloated pockets the guard was written to prevent — size is
separately capped at 25 and passes. Pooled top-3 precision falls simply because more candidates mean
more residues inside the top three, which is arithmetic rather than gaming. Whether the precision limb
protects anything the size limb does not is now an open and testable question.

## V3 — HELD: another generator reaches what ours cannot

| population | ours | P2Rank | **union** | of the unreachable, P2Rank reaches | chains with P2Rank pockets |
|---|---|---|---|---|---|
| cv 760 | 0.7118 | 0.6289 | **0.8013** | 68 of 219 | 745/760 (mean 5.8) |
| strict 114 | 0.7018 | 0.5526 | **0.8333** | **15 of 34** | 108/114 (mean 4.2) |
| clean 37 | 0.6216 | 0.5405 | **0.7568** | **5 of 14** | 36/37 (mean 4.4) |
| test-other 166 | 0.7831 | 0.6446 | **0.8373** | 9 of 36 | 162/166 (mean 5.6) |

Predicted 3-7 of 14; the answer is 5. P2Rank is the weaker generator everywhere and still reaches a
third of what ours misses, so the two are complementary rather than nested. Union coverage on
strict 114 is **0.8333**, above this project's 0.80 target — as a *coverage* figure, with no ranking
and therefore not yet a result.

## What this phase does and does not establish

It establishes that the cryptic deficit at the adopted configuration is a **candidate budget** of
thirty residues, not a failure of the learned probabilities, and that coverage of 0.78-0.89 is
available from the probabilities already computed, at a cost of 10-20 candidate pockets.

It does not establish that any of that coverage is convertible into success@3. On this evidence it is
not: hit@3 does not move. Converting coverage into rank is a ranking problem on a candidate set about
four times larger than the one Phases 381-382 examined, and nothing here shows it is solvable.

Nothing is adopted. Phase 397's reseed spread of 0.0263 on this instrument bounds how finely any row
above can be read, and a single chain is 0.027 on the clean 37.
