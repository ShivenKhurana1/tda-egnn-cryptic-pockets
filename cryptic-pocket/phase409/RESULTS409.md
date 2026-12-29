# Phase 409 — the high-K coverage does not convert, and the reason is the pocket representation

All four gates passed. `prereg409.md` was committed before anything was computed (`a1f4ecc`), the
override before any result existed (`fcbfbfa`, corrected `5f40b28`).

```
GATE R1 PASSED -- sweep381.py with P409_GEOMS unset reproduces phase381_sweep.json BYTE-IDENTICAL
                  (sha256 ef65f187c108a39ccfab213fabcbcf2a, 809,548 bytes)
GATE R2 PASSED -- scorer382.py likewise reproduces phase382_scorer.json BYTE-IDENTICAL
                  (sha256 23bcc893f7de80c6f7d8dc478a0f465e, 140,003 bytes)
GATE K  PASSED -- the sum rule's depth-3 equals Phase 408's hit@3 at every K, all 4 populations, to 1e-12
GATE O  PASSED -- oracle@1 == pool reach at every geometry (sweep381's own G5)
```

`sweep381.py`'s own G1-G6 and `scorer382.py`'s G1-G2 also passed **with the new geometries in the
grid**, so the published gates stayed live throughout rather than being stepped around.

## V3 first, because it is the bar the rest are judged against — HELD

Oracle depth-3 success minus the `sum` rule's, the ceiling any ranker could reach:

| population | K=30 | K=40 | K=80 | K=120 | K=240 |
|---|---|---|---|---|---|
| cv 760 | +0.0171 | +0.0382 | +0.1053 | **+0.1434** | +0.1908 |
| strict 114 | +0.0088 | +0.0351 | +0.1140 | **+0.1404** | +0.1667 |
| clean 37 | +0.0000 | +0.0541 | +0.1351 | **+0.1351** | +0.1622 |
| test-other 166 | +0.0060 | +0.0301 | +0.1145 | **+0.1205** | +0.1325 |

Predicted +0.13 to +0.14 at K = 120 on both cryptic populations; the answer is +0.1404 and +0.1351.
The headroom is real, it is about **sixteen times** what exists at the adopted K = 30 on the cryptic
set, and it is worth more than everything Phases 379-382 chased put together.

## V1 — REFUTED on magnitude: 16 label-free rules collect almost none of it

Best candidate rule at depth 3, gain over `sum` at the same geometry:

| population | K=30 | K=40 | K=80 | K=120 | K=240 |
|---|---|---|---|---|---|
| **cv 760** (the selection instrument) | +0.0039 | +0.0039 | +0.0013 | **+0.0026** | +0.0013 |
| strict 114 | +0.0000 | +0.0088 | +0.0439 | +0.0088 | +0.0088 |
| clean 37 | +0.0000 | +0.0270 | +0.0541 | +0.0270 | +0.0270 |
| test-other 166 | +0.0060 | +0.0060 | +0.0120 | +0.0120 | +0.0181 |

I predicted +0.01 to +0.04 at depth 3. On CV the best of sixteen rules gains **+0.0026 at K = 120**,
four to ten times smaller than predicted — **1.8% of the +0.1434 available**. The half of the
prediction that held is the one that matters for adoption: nothing clears the +0.02 bar on CV at any K.

Two cautions against over-reading the cryptic columns. The +0.0439 and +0.0541 at K = 80 are
**recovering a dip, not adding skill**: K = 80 is where `sum` itself falls (strict 114 0.6842, clean 37
0.5946) and by K = 120 `sum` is back to 0.7018 / 0.6486 with only +0.0088 / +0.0270 left to take. And
one chain is 0.027 on the clean 37, so that entire column is one or two chains wide against Phase
397's reseed spread of 0.0263.

My prediction of *which* rule would win was also wrong. I expected a concentration rule (`sumsq`,
`max`, `top3mean`). The winners are `sum_burial` on cv and test-other, with `count_top20`, `max`,
`median`, `burial`, `top3sum` and `top5sum` each taking a cell elsewhere — **the winner changes with
population and with K**, which is what selection at noise level looks like.

## V2 — REFUTED, and with the wrong sign: the learned scorer is negative at depth 3

Phase 382's 27 features, logreg and HGB, out-of-fold on CV, gain over `sum` at the **same** geometry:

| K | logreg @3 | hgb @3 | logreg @1 | hgb @1 |
|---|---|---|---|---|
| 30 | −0.0039 | −0.0026 | −0.0026 | −0.0145 |
| 40 | −0.0053 | −0.0039 | −0.0066 | −0.0158 |
| 120 | **−0.0026** | **−0.0053** | **+0.0171** | +0.0105 |
| 240 | −0.0013 | −0.0039 | **+0.0237** | +0.0171 |

I predicted +0.02 to +0.06 at depth 3, on the reasoning that Phase 382's HGB expressed a concentration
preference no monotone rule could. **It is negative at depth 3 at every geometry, on both model
families.** Where it does gain is rank 1 (+0.0171 and +0.0237 at K = 120 and 240), reproducing Phase
382's own dissociation at a budget four times larger — the features help pick *which* pocket is first
and actively hurt the set of three.

Feature counts rule out "not enough data" as the explanation: the K = 120 fit saw **7,511** CV pockets
and K = 240 saw **12,891**, against 2,301 at the adopted cell.

## V4 — HELD: no high-K cell is adoptable, as pre-registered

Every K >= 40 cell fails the guard on CV, the only population selection runs on, always on the
precision limb — Phase 408's finding confirmed through a second code path. One cell passes on the
clean 37 alone (K = 40, `burial`, 0.6757), and the clean 37 is not a selection population.

## The thing nobody asked for, which is the clearest result here

**Beyond K = 40, coverage and the shipped metric move in opposite directions.**

| CV 760 | K=30 | K=40 | K=80 | K=120 | K=240 |
|---|---|---|---|---|---|
| pool reach | 0.7118 | 0.7487 | 0.8105 | 0.8355 | **0.8776** |
| success@3 (`sum`) | 0.6947 | **0.7105** | 0.7053 | 0.6921 | **0.6868** |

Reach climbs 16.6 points while success@3 *falls* 2.4. The extra candidates are overwhelmingly decoys
that outrank the true pocket, and no rule or model tried here can tell them apart.

## What is now established

Phase 408 showed the candidates exist. Phase 409 shows they cannot be ordered: **sixteen closed-form
rules collect under 2% of a +0.14 headroom on the selection instrument, and two learned model families
over 27 features collect less than nothing.** Phases 381 and 382 were right, and are now right for a
reason their own scope could not establish — not "there was nothing to rank", but "these features
cannot distinguish a cryptic site from a decoy pocket."

Per the pre-registered decision rule, that points at the **pocket representation**, not at a better
scalar rule: 27 hand-built scalars and a monotone function of residue probability are what failed. A
ranker that sees the pocket's structure — its shape, its environment, its residues as a set rather
than as summary statistics — is the untested object. That is a model, not a sweep, and nothing here
shows it would work.

Nothing is adopted; §3 of the pre-registration forbade it before any number existed. The adopted
configuration remains `grow`, K = 30, d = 12, min_size 3, ranked by summed residue probability.
