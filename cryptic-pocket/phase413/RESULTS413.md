# Phase 413 results — the K=120 coverage is not convertible by re-ordering

Pre-registered in `prereg413.md` (`1f82ea6`); sweep committed at `59a9e1c` and post-hoc diagnostic at
`7492faa`, both before any number existed. Artifacts: `out/phase413_convert.json`,
`out/phase413_overlap.json`.

**Nothing was trained and no model ran.** The Phase 412a dump supplies the probabilities, the Phase
327 code builds the pockets, and this phase only re-orders them.

## Gates

```
GATE D PASSED -- lifted 16 published candidates + 2 references from sweep381.py, added 3 cross-arm rules
GATE A PASSED -- the sum rule against phase412a_scored.json, 108 cells
GATE B PASSED -- pool invariance across 21 rules, 3 K, 3 populations, 4 arms
GATE C PASSED -- oracle@1 equals pool reach everywhere
GATES ALL PASSED
```

GATE A is the load-bearing one: the `sum` rule is `pockets()`'s own order, so all 108 reach/s1/s3
cells had to reproduce `phase412a_scored.json` to within 1e-12, and did. The rule family was lifted
out of `phase381/sweep381.py` **by text** and `exec`'d, as Phase 410 lifted Phase 382's featurizer,
so it cannot have drifted from the published family.

## The sweep — CV 733, K = 120, depth 3

| rule | F_s0 | F_s1 | T_s0 | T_s1 |
|---|---|---|---|---|
| **sum** (shipped) | 0.5566 | 0.5512 | 0.6098 | 0.6248 |
| mean | 0.5416 | 0.5334 | 0.6112 | 0.6112 |
| max | 0.5566 | 0.5580 | 0.6057 | 0.6207 |
| sum_n050 | 0.5593 | 0.5566 | 0.6153 | 0.6221 |
| top5sum | 0.5593 | **0.5593** | 0.6098 | 0.6262 |
| sumsq | 0.5593 | 0.5580 | 0.6098 | 0.6262 |
| count_top20 | 0.5593 | 0.5593 | 0.6044 | 0.6262 |
| sum_burial | 0.5498 | 0.5484 | 0.6139 | 0.6303 |
| rg | 0.0805 | 0.0805 | 0.0832 | 0.0778 |
| burial | 0.3765 | 0.3711 | 0.4666 | 0.4638 |
| **cross_sum** (added) | 0.5675 | 0.5512 | **0.6303** | **0.6357** |
| cross_mean (added) | 0.5321 | 0.5362 | 0.5689 | 0.5798 |
| geo_sum (added) | 0.5634 | 0.5621 | 0.6126 | 0.6330 |
| *p2r_sum* (reference) | 0.5580 | 0.5525 | 0.6057 | 0.6003 |
| *oracle_dcc* (reference) | 0.7231 | 0.7176 | 0.7872 | 0.7763 |
| **POOL REACH** | 0.7231 | 0.7176 | 0.7872 | 0.7763 |

## Verdicts against section 4

**V1 HELD — no published rule converts.** The best gain over `sum` across all four arms is
**+0.0082** (`top5sum`, F_s1); per arm +0.0068, +0.0082, +0.0068, +0.0055. My prediction was +0.000
to +0.015. **Zero of the 16 published rules clears +0.02 on any arm.**

**V2 HELD — the oracle gap stays open.** The best label-free rule closes **6.6% to 11.5%** of
(reach − sum success@3), against a predicted ceiling of 25%. On T_s0 the gap is 0.1774 and the best
rule recovers 0.0205 of it.

**V3 REFUTED, in the favourable direction, on one seed of two.** `cross_sum` — arm T's pockets
ordered by arm F's probabilities — gains **+0.0205 on T_s0** and **+0.0109 on T_s1** over arm T's
own `sum`. I predicted the sign would be positive and the magnitude below +0.02; the sign held on
both seeds and the magnitude broke my bound on one. Mean +0.0157. It is the best label-free rule in
the phase on three of four arms, and it beats *both* arms' own `sum` rule, which is the dissociation
Phase 412a's ROC-vs-reach split predicted: **the frozen encoder is the better ranker and the tuned
one the better generator.**

**V4 REFUTED — the extra coverage is not more low-ranked than what was already there.** I predicted
the ranking gap at K = 120 would be larger for arm T. It is not: the gap is 122, 122, 130 and 111
chains of 733 — mean 0.1644 for T against 0.1664 for F, a difference of 0.002 against a resolvable
floor of 0.005. **The ranking loses a near-constant ~17% of the population's reach whatever the
probabilities are.** Unfreezing changes how much coverage exists and not how rankable it is.

## Section 5 decision rule: CLOSED

```
best sum-rule CV cell 0.6248 | 0 of 76 label-free cells clear +0.02 -> CLOSED
    T_s1|K120|cross_sum        s3 0.6357  gain +0.0109
    T_s1|K120|geo_sum          s3 0.6330  gain +0.0082
    T_s0|K120|cross_sum        s3 0.6303  gain +0.0055
```

The rule as pre-registered measures against the **best** `sum` cell among these arms (0.6248, T_s1),
not against each arm's own. Read that way nothing clears the bar. Read within-arm, `cross_sum` on
T_s0 does clear it (+0.0205) and on T_s1 does not (+0.0109); the mean, +0.0157, does not. Both
readings are reported because the two differ and the pre-registered one is the harder.

## The clean 37, and a correction to how Phase 412a's result should be read

At K = 120, success@3 under the shipped rule is **18 of 37 for all four arms** while reach ranges
22, 23, 31, 29. Phase 412a reported that coincidence as "0.4865 for all four arms, identical to four
decimals." The post-hoc diagnostic shows **it is not the same 18 chains**: intersection 15, union 21,
and no two arms agree exactly. The count is identical; the sets are not. Anything that reads the
Phase 412a line as "the same chains are found regardless of encoder" is reading more than the
number supports — including the way I first framed it.

Four chains — `1LKF_A`, `1VJG_A`, `5e0v_A`, `5yj2_C` — are reachable by **every** arm and found by
**none**. The best label-free rule reaches 20 of 37 on T_s0 and 21 on T_s1 against a pool of 31 and
29; so on the arm with the best coverage, **eleven chains hold a candidate within 8 Å that no
ordering of 21 rules brings into the top three.**

## Two things the sweep rules out that were worth ruling out

**P2Rank's own residue scores are not a better ranker** at this K — `p2r_sum` lands at 0.5580,
0.5525, 0.6057, 0.6003, below the shipped rule on three of four arms. An external signal reordering
the same pockets does not help, which is a different question from Phase 408's union-of-detectors
coverage result and answers it in the negative.

**Pure geometry is near-useless.** `rg` collapses to 0.08 and `burial` to 0.38–0.47. Whatever orders
these pockets has to be a function of the probabilities; shape alone carries almost nothing.

## Churn behind every net figure

| CV, cross_sum vs sum | sum finds | cross finds | gains | loses | net |
|---|---|---|---|---|---|
| F_s0 | 408 | 416 | 28 | 20 | +8 |
| F_s1 | 404 | 404 | 24 | 24 | **0** |
| T_s0 | 447 | 462 | 33 | 18 | +15 |
| T_s1 | 458 | 466 | 25 | 17 | +8 |

The same pattern as Phase 412a's encoder contrast: 40–50 chains change state to buy a net 8–15, and
on F_s1 a 24/24 exchange buys nothing at all.

## Limits

- **No cell in this phase is adoptable, and none passes the guard.** 0 of 76 label-free cells pass
  the Phase 327 guard's precision limb at *any* K — including K = 30 — on any population. These are
  single-encoder linear probes whose top-3 precision is below the published threshold everywhere, so
  the guard column here is uninformative rather than evidence against the rules. Section 2 of the
  pre-registration forbids comparing any figure above to 0.6947, 0.7118, 0.6216 or any other
  published number, and that holds.
- Two seeds per arm; a rule-vs-rule difference below 0.005 on CV is not resolvable, and on the clean
  37 one chain is 0.027.
- This closes re-ordering **of this pocket family** — connected components of the top-K residues,
  min_size 3, d = 12 Å. It does not close pocket generation schemes this project has not built.

## What it means

Three independent attacks on the same 0.14–0.18 now agree. Phase 409 swept the rule family at high K
on the stack's probabilities and found nothing. Phase 410 replaced the pocket representation with a
structural set encoder and found nothing. Phase 413 sweeps the rule family on a second,
independently trained featurizer whose coverage is 20 points better, and finds +0.008 from the
published rules and +0.016 from the best addition.

The bottleneck is therefore not the ranking rule, not the pocket representation, and not the
encoder. It is **what a pocket candidate is here**: a connected component of high-probability
residues, scored by a function of those same probabilities. Such an object cannot distinguish a
cryptic site from any other compact high-probability blob, and the one signal that did help —
`cross_sum` — helped precisely because it scored the pocket with information the pocket was not
built from.
