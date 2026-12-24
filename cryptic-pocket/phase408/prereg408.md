# Phase 408 pre-registration — is the coverage ceiling in the probabilities or in the budget?

Written before anything was computed. Every number in §4 is a prediction.

## 0. What Phase 406/407's side-measurement established

At the adopted configuration the generator emits **about three pockets per chain**, so `success@3` is
not a ranking statistic — it is the whole candidate list:

| population | n | mean pockets | hit at ANY depth | top-3 | ranking headroom |
|---|---|---|---|---|---|
| clean 37 | 37 | 2.9 | 23 (0.6216) | 23 (0.6216) | **0.0000** |
| strict 114 | 114 | 3.0 | 80 (0.7018) | 79 (0.6930) | 0.0088 |
| cv 760 | 760 | 3.0 | 541 (0.7118) | 528 (0.6947) | 0.0171 |

On the homology-clean cryptic chains every chain with a findable candidate is already found. Perfect
ranking adds exactly zero. The whole deficit is candidates never proposed, which is why Phases
379-382 found nothing: they were sweeping a stage that does not exist.

Reading `pockets()` says why the budget is three. The candidate set is `argsort(-p)[:K]` — the **K most
probable residues**, K in {20, 30, 40} on the original grid, 30 adopted. Thirty residues clustered at
12 A give about three groups. The budget is a property of K, not of the protein.

## 1. The decomposition this phase makes

A chain is unreachable for one of two reasons, and they call for opposite work:

- **budget-limited** — the site's residues are ranked well by the model but fall outside the top K;
- **probability-limited** — the site's residues are ranked badly, so no K short of the whole protein
  reaches them.

**D0 settles it directly.** For every chain, the rank of its best-ranked true site residue in the
probability ordering, absolute and as a fraction of chain length. If the unreachable chains have their
best site residue at rank ~40, the fix is free. If it sits in the hundreds, raising K cannot help and
the input or the encoder has to change.

**D1 — coverage against cost, not against pocket count.** Coverage rises trivially as K grows: at
K = n the pockets are the protein. So coverage is only meaningful beside the inspection it costs. For
K on a ladder up to several hundred, record hit@k for k in {1,3,5,10,20}, the mean residue count of
those k pockets, and **both guard limbs** (mean top-3 pocket size, pooled top-3 precision against the
0.8 x p20 threshold). The question is whether coverage rises *faster* than residue cost. Two nulls
make that falsifiable: the probability-only blob (the same residues with no grouping) and a random
residue set of equal size.

**D2 — can another generator reach what ours cannot?** P2Rank's own apo pockets are already in the
records. Of the chains ours never reaches, how many does P2Rank reach, and what is the union coverage?
Any overlap means coverage is recoverable with no new model.

## 2. Gates

- **GATE A** — the adopted configuration reproduces the published figures at full precision
  (`strict114` 0.6929824561404, `cv` 0.6947368421053) through this phase's own code path.
- **GATE B** — at K = 30, d = 12, `grow`, D1's k = 3 row equals GATE A's success@3 exactly. The ladder
  must contain the published point, or the curve is measuring something else.
- **GATE C** — the count of unreachable chains at the adopted configuration matches Phase 406's
  (clean 37: 14, strict 114: 34). D0 and D2 partition exactly that set.

## 3. Primary instrument

The **clean 114** (Phase 394's retrain, half-width +-0.088), not the clean 37 (+-0.16), wherever a
figure is to be judged; the clean 37 is reported beside it for continuity with Phases 377-406. Phase
408 itself is diagnostic and adopts nothing, so no guard decision rests on it.

## 4. Verdicts, with predictions

- **V0 — where are the site residues ranked?** Expectation: the unreachable chains are mostly
  **probability-limited**, with the best site residue beyond rank 100; I expect fewer than a third of
  them to be reachable by K <= 100. Stated plainly because it is the prediction most likely to be
  wrong, and the one that decides whether the next step is free or costs GPU hours.
- **V1 — does coverage beat its cost?** Expectation: coverage on the clean 37 reaches 0.75-0.85 at
  large K, but **not faster than the residue cost** — i.e. grouping adds little over the plain
  probability blob at equal inspection. Phase 395 already found the blob at NSE 0.3367 against the
  adopted 0.3522, so the blob is *better* per residue; I expect that to hold here.
- **V2 — which guard limb binds?** Expectation: precision, not size, as in Phase 380's best cell
  (0.2137 against 0.3119).
- **V3 — P2Rank union.** Expectation: P2Rank reaches 3-7 of the 14 unreachable clean chains, and union
  coverage exceeds either generator alone.

## 5. Decision rule

If V0 says budget-limited, the next phase is a guard audit and a larger K, costing nothing. If V0 says
probability-limited, raising K is refuted as a route and the next phase is conformer generation
(Phase 383) or encoder fine-tuning — and this write-up will say so even though that is the expensive
answer. If V1 shows grouping losing to the blob at equal cost, that is a finding against the pocket
stage as a whole, not a tuning result, and belongs in `NULLS.md`.

Nothing here adopts a configuration. A diagnostic that changed the shipped geometry on its own
evidence would be the selection-on-noise failure this project has recorded twice.

## 6. Limits

- One model (the published 8-seed stack3) and one set of probabilities; Phase 397's reseed spread of
  0.0263 on this instrument bounds how finely any curve here can be read.
- Coverage at large K is not a deliverable: a 40%-of-protein candidate set is not a prediction.
- P2Rank's pockets come from the records as stored; this phase does not re-run P2Rank.
