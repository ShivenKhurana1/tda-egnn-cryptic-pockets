# Phase 396 — the clean-114 retrain, scored

Answers `phase394/prereg394.md` §5–6. All three gates passed. One pre-registered verdict came back
with a result that bears on a fifth of this project's negative findings.

## 0. Gates

```
retrain records: strict 114, test other 166  (cv group present but STALE -- not read)
vs the published records: 0 chains identical, 280 differ, max |dp| 0.5695
GATE A PASSED -- these are genuinely different predictions
GATE B PASSED -- labels and chains identical to the published records
reconstructed 8-seed mean vs the pickle's p: 280 chains, max |dp| 0
GATE C PASSED -- the per-seed reconstruction matches records327 exactly
```

GATE A matters because the cheap failure here is scoring the *published* dump by mistake and calling
it a retrain; every one of the 280 chains differs, by up to 0.57 in residue probability, while GATE B
confirms the labels and chain set are untouched. GATE C is bit-exact.

## 1. V1 — the retrained model

Phase 327 geometry, depth 3, 5,000-draw chain bootstrap. **All 114 cryptic chains are homology-clean
with respect to this model's training data.**

| population | n | success@3 | success@1 | residue AUC |
|---|---|---|---|---|
| **cryptic (all clean)** | **114** | **0.6491 [0.5614, 0.7368]** | 0.5351 [0.4386, 0.6316] | 0.8223 [0.7839, 0.8576] |
| test-other | 166 | 0.8012 [0.7410, 0.8614] | 0.6145 [0.5422, 0.6867] | 0.8980 [0.8726, 0.9208] |

**The headline figure for a homology-clean cryptic set is 0.6491 ± 0.0877**, on 114 chains rather
than 37.

## 2. V2 — the published clean-37 figure sits inside, and the 37 were a hard subset

```
published clean-37 top-3 0.6216 | new 114 interval [0.5614,0.7368] -> INSIDE
the SAME 37 chains on the retrained model: n=37  0.5946 [0.4324,0.7568]
the other 77 (leaked for the published model, clean for this one): n=77  0.6753
-> the 37 were a HARD subset of the 114
```

So the two readings are consistent, and the 37 chains the published model happened to leave clean
score **0.5946 against the full set's 0.6491** on the retrained model — a subset harder than the
population it was standing in for, by 0.055. That is the distinguishable alternative §5 named, and it
is the one that holds: the 37 were unrepresentative, not wrong.

## 3. V3 — the half-width, as predicted

**±0.0877 against a pre-registered ±0.09.** The published clean-37 interval was ±0.1617, so the eval
set rebuild **narrowed the primary metric's interval by 46%** — which was the entire point of the
retrain and the one thing it unambiguously delivered.

## 4. V4 — training-run variance on the cryptic instrument, measured for the first time

Disjoint 4+4 seed halves of this single run. Same data, same protocol, same chains; seeds differ.

| population | seeds 0–3 | seeds 4–7 | difference | 95% CI | |
|---|---|---|---|---|---|
| **cryptic 114** | **0.6930** | **0.6140** | **+0.0789** | **[+0.0261, +0.1404]** | **clears zero** |
| test-other 166 | 0.7892 | 0.7771 | +0.0120 | [−0.0301, +0.0542] | — |

**This is the most consequential number in the phase.** Two halves of one training run differ by 7.9
points of top-3 on the cryptic set, and the difference clears zero. The cryptic line's **adopt bar is
+0.02**. Even read as the upper bound it is — a 4-seed half is noisier than the 8-seed ensembles the
refuted arms used, so the true 8-vs-8 figure is smaller — it is **roughly 4× the bar**, and halving it
still leaves 2×.

The ~20 arms refuted across Phases 331–358, and Phase 380's and 381's near-misses at +0.017 and
+0.004, were all judged against +0.02 on this instrument with **no run-variance term at all**. On this
evidence the bar sits inside the noise, and those refutations are underpowered in a second,
previously unmeasured way — on top of the ±0.19 MDE already recorded in `NULLS.md`.

The effect is specific to the cryptic set: test-other, at n=166 with a higher base rate, is stable.

## 5. Paired: published model vs retrain, same 114 chains

| group | n | published | retrained | difference | 95% CI |
|---|---|---|---|---|---|
| all 114 | 114 | 0.6930 | 0.6491 | −0.0439 | [−0.1053, +0.0088] |
| the 37 (clean for both) | 37 | 0.6216 | 0.5946 | −0.0270 | [−0.1081, +0.0541] |
| the 77 (leaked → clean) | 77 | 0.7273 | 0.6753 | −0.0519 | [−0.1299, +0.0130] |

The retrain costs 0.044 overall. The drop is larger on the 77 chains that lost a homology advantage
(−0.052) than on the 37 that never had one (−0.027), which is the direction leakage predicts — but
**neither clears zero and the 0.025 gap between them is far inside noise**, so this does not isolate
the leakage effect. It is directionally consistent and statistically inconclusive, and given §4's
run variance of ±0.079 on this very instrument, a 0.044 paired difference between two single training
runs is not separable from seed noise either.

## 6. The expectation I was held to

`prereg394.md` §6: "the 114 figure within ±0.05 of 0.622", "half-width near ±0.09", and "I do **not**
expect the retrain to improve the score".

- 0.6491 is **+0.027** from 0.622 — inside.
- half-width **0.0877** against ±0.09 — nearly exact.
- the retrain **did not improve** the score: −0.0439 paired on the same chains.

All three held. The one thing §6 got wrong by omission is that it treated the 37-vs-114 question as
being about the model; V2 shows it was about the *subset*.

## 7. Limits

- The CV group in this pickle comes from `phase322b_cv_preds.pt`, i.e. the **published** pretrain,
  because 394b ran no cross-validation. It is stale and the script never reads it; the console says so
  on every run.
- V4 is an **upper bound** on the refuted arms' run variance, not a like-for-like estimate, exactly as
  pre-registered. A like-for-like 8-vs-8 measurement needs a second full retrain.
- V1's intervals are chain bootstraps and **do not** include the run variance §4 measures. Combining
  them would widen every figure here; this is the same omission `NULLS.md` §7 records project-wide,
  now with a measured magnitude for the cryptic instrument rather than an inherited guess.
- "Homology-clean" still means clean against *this project's* supervised training data only. ESM2-3B,
  ProtT5 and SaProt were pretrained by others on databases that contain homologs of all 114.
- Phase 395's finding applies here too: the clean cryptic chains are 65 residues shorter than the
  test-other comparator, so protein size flatters the cryptic set and the 0.6491-vs-0.8012 gap is if
  anything understated.
