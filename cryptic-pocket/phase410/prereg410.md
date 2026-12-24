# Phase 410 pre-registration — a pocket ranker that sees structure

Written before any model was built or run. Every number in §5 is a prediction.

## 0. What Phase 409 left as the one untested object

Phase 408: at the adopted K = 30 the generator emits 2.9 pockets, so `success@3` *is* pool reach;
raising K to 120 lifts reach to 0.8355 (CV) / 0.7838 (clean 37) with ~10 pockets. Phase 409: at
K = 120 the oracle headroom at depth 3 is **+0.1434** on CV, and of that the best of 16 label-free
rules takes **+0.0026** while Phase 382's 27-feature learned scorer takes **less than nothing**
(−0.0026 logreg, −0.0053 HGB), positive only at rank 1.

Phase 409's pre-registered decision rule named what that points at: the failure is in the **pocket
representation**, since what failed is 27 hand-built scalars and a monotone function of residue
probability. The untested object is a ranker that sees a pocket's residues as a geometric set rather
than as summary statistics. This phase builds it.

## 1. What the records actually hold, so the representation is honest about its inputs

`p327_records.pkl` has, per residue: `ca` (3), `cen` (3), `p` (the 8-seed mean probability), `p2r`
(P2Rank's residue score), `p2k` (its pocket id) and **`per`, the residue's heavy-atom coordinates** as
a variable-length array. There is no amino-acid identity and no pLM embedding in the pickle, so a
side-chain proxy has to be built from atom counts and atomic spread rather than read off.

Per-residue node features (12): `p`, `p2r`, atom count, atomic radius of gyration, neighbour counts in
the whole chain at 6/8/10/12 A, distance to the pocket centre, distance to the chain centroid,
probability rank / chain length, and `p` minus the pocket's mean `p`.
Geometry: `cen` as coordinates; edges between pocket residues within 10 A, with distance as the edge
feature.
Global, concatenated after pooling (4): pocket size, chain length, pocket count on the chain, the
pocket's rank by summed probability.

## 2. Architecture and objective

Three E(3)-invariant message-passing layers over the pocket's residues (messages are a function of the
two endpoints' features and their distance only, so the score is invariant to rotation and
translation), mean- and max-pooled, concatenated with the four globals, through an MLP to one scalar.
About 40k parameters, trained on CPU.

**The objective changes too, and that is a second variable this phase must not confound.** Phase 382
fit a per-pocket binary classifier and ranked by its probability. Success@k is a *listwise* quantity,
so this phase trains with a listwise softmax cross-entropy over the pockets of one chain, the target
being uniform over whichever pockets hit. Chains with no hitting pocket carry no signal and are
dropped from the loss; they stay in every evaluation.

Because representation and objective both change, **three arms are required**, and the decomposition
is the point:

| arm | representation | objective |
|---|---|---|
| **A** | Phase 382's 27 scalars | per-pocket classification (Phase 382, verbatim) |
| **B** | Phase 382's 27 scalars | listwise |
| **C** | the structural set above | listwise |

`B − A` isolates the objective; `C − B` isolates the representation. A gain reported without that
split would not identify what produced it.

## 3. Protocol

Out-of-fold on the CV 760 with `GroupKFold(n_splits=5)` grouped by chain, as Phase 382 did, so the two
are comparable; other populations use a model refit on all 760, again as Phase 382 did, and those rows
are therefore not held out with respect to the ranker. Geometries `grow`, d = 12, min_size 3 at
**K = 30, 120, 240**; K = 120 is primary. Seeds 0-2, reported as the mean with the spread, because
Phase 397 measured a reseed spread of 0.0263 on this instrument and a single seed cannot be read
against it.

## 4. Gates

- **G1** — the `sum` rule's depth-3 success equals Phase 408/409 at every K, to 1e-12.
- **G2** — out-of-fold integrity: no chain appears in both the training and the test side of any fold,
  checked by chain key, not by index.
- **G3** — a shuffled-label arm (labels permuted within each chain, same architecture, same schedule)
  gains at most 0.02 at depth 3 on CV. This is the control that says the pipeline is not leaking.
- **G4** — the oracle's success@1 equals pool reach at every geometry.
- **G5** — arm A reproduces Phase 409's logreg and HGB depth-3 figures at K = 120 exactly, so the
  comparison is between arms and not between code paths.

## 5. Verdicts, with predictions

- **V1 — does the structural ranker beat Phase 382?** `C − A` at depth 3 on CV out-of-fold, K = 120.
  Expectation: **+0.00 to +0.03, not clearing the +0.02 bar.** Phase 409 showed decoy pockets
  outranking true ones with 27 features over 7,511 training pockets; atom-level geometry and burial
  are genuinely new information, so this is not hopeless, but the base rate of this project's sweeps
  is what it is.
- **V2 — which change does the work?** Expectation: **the objective contributes more than the
  representation** (`B − A` > `C − B`), because Phase 409's signature was an objective mismatch — the
  learned scorer helped at rank 1 and hurt at rank 3, which is what a pointwise classifier does to a
  listwise metric.
- **V3 — the control.** Expectation: the shuffled arm lands within ±0.01 of zero at depth 3.
- **V4 — how much of the headroom is collected?** Expectation: the best arm leaves **more than 70%**
  of the +0.1434 uncollected.

## 6. What this phase cannot do, stated before it runs

Every K >= 40 cell fails the guard's precision limb on CV (Phases 408, 409), so **no result here is
adoptable**, however good. At K = 30, where the guard passes, the total headroom is +0.0088 on CV and
+0.0000 on the clean 37 — there is nothing there to win. This is therefore a measurement of whether
the high-K coverage is *convertible in principle*, and a good number licenses auditing the precision
limb, not shipping a configuration.

## 7. Decision rule

If C fails to clear +0.02 on CV at depth 3, the pocket stage is closed on its last untested object and
`NULLS.md` records it as such — the remaining routes all change the **input** (conformer generation,
Phase 383) or the **encoder** (fine-tuning), not the output. If C clears it, the precision limb becomes
the only thing between this project and roughly 0.80, and auditing it becomes the highest-value work
available.

Either way the adopted configuration is unchanged by this phase.

## 8. Limits

- Atom coordinates without atom names or residue identity: the side-chain proxy is a count and a
  spread, not chemistry.
- The published 8-seed probabilities, so the pocket inputs carry whatever those probabilities carry.
- Three seeds bound seed noise loosely; one chain is 0.027 on the clean 37.
- A negative result here is evidence against *this* structural encoder trained *this* way on 760
  chains, not against structural pocket ranking in general.
