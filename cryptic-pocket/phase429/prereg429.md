# Phase 429 pre-registration — the holo oracle on success@3, the metric the closure actually needs

Written before any success@3 figure is computed. No GPU: `phase312_holo_preds.pt` was still on Kaggle
and is now on disk (15,305,205 bytes).

## 0. Why this phase exists, and what it can overturn

`BOLTZ.md` section 3 closes the whole conformer-generation route on this measurement: handing the model
the **true holo structure** — a perfect conformer, which no generator can beat — lifts homology-clean
cryptic residue AUC by **+0.0366 [−0.0188, +0.0959]**, against the **+0.08** that Phase 384's own
pre-registered V4 fixed in advance as the threshold for overturning Phase 383's conclusion.

That closure document states its own limit, in its own words: *"+0.0366 bounds residue AUC, and this
project's headline metric is top-3 pocket success. The corresponding success@3 oracle was never
computed on the homology-clean cryptic chains. The bound is therefore strong but not complete, and this
sentence is here so that no future reader mistakes it for complete."*

This phase computes it. **If the oracle converts to success@3 materially better than it converts to AUC,
the closure I wrote is wrong and the input side reopens.** That is the point: this is an audit of my own
conclusion, not a confirmation of it.

## 1. What the dump contains, verified before pre-registering

8 seeds; per chain, a residue-probability vector for each of `apo` (the test run), `apo_re` (the apo
re-run inside the holo block, which is Phase 312's and Phase 384's own baseline), `holo_struct`,
`holo_3di` and `holo_all`. **180 of 180 chains join `p327_records.pkl` by `pdb_chain`, with 0
residue-count mismatches**, so the apo coordinates, site labels and the pocket stage all apply directly.

The dump's own `test` probabilities differ from the records' shipped `p` by up to 0.63, because the
records carry Phase 322b/e's shipped ensemble and this dump carries Phase 312's single stack3 run.
**Every figure here is therefore read as a difference between arms inside the dump**, never against the
shipped pipeline's published success@3 — stated now so the absolute numbers are not misread later.

## 2. Method

For each arm and each chain: the seed-mean probability (Phase 384's own estimator, `ens`), the record's
apo residue centroids, the adopted configuration `("grow", K=30, d=12.0, min_size=3)`, depth 3, and
`judge`'s DCC <= 8 A rule. Cohorts are lifted **by text** from `recheck384a.py` so they cannot drift:
`cryptic16` is Phase 276's cryptic label, `rest` is the remainder, and `clean` / `leaked` split on
`phase374`'s `cbtest_leak`.

Site labels for success@3 come from the **records' own `y`**, the label every published success@3 in
this project uses. Phase 384's AUC analysis instead used `y_main` for the cryptic cohort, so a `y_main`
variant is computed as a sensitivity and reported beside it.

## 3. The bars, fixed now

- **O1, the reopening bar** — `holo_struct − apo_re` success@3 on the homology-clean cryptic cohort
  **>= +0.08**, the same threshold Phase 384 fixed for AUC. If met, `BOLTZ.md` section 3's argument
  fails and the conformer route is **not** closed; the closure must be amended in place.
- **O2, sufficiency** — **>= +0.178**, the gap from the clean 37's 0.6216 to the 0.80 target. If met, a
  perfect conformer alone would close that gap.
- **O3, confirmation** — the 95% paired-chain bootstrap interval contains zero, which confirms the
  closure on the metric it needed.

O1 and O3 can both hold; the honest reading is then "the point estimate clears the bar but the interval
does not exclude zero", and the closure is amended to say so rather than left as written.

## 4. Gates

- **GATE H** — this script reproduces Phase 384's published AUC figures from the same dump: clean
  cryptic `holo_struct − apo_re` = **+0.0366** and `rest` = **+0.0067**, to 1e-4. Without this the
  cohort or the estimator is not the published one and no success@3 figure here means anything.
- **GATE J** — every joined chain's probability vector length equals its record's residue count, and the
  join covers every chain Phase 384 used.
- **GATE K** — `apo_re`'s own success@3 is reported beside the shipped pipeline's published figure with
  the difference stated, and is **not** asserted equal to it.
- **GATE L** — per-seed figures are computed as well as the seed-mean, so a difference that only one
  seed carries cannot be reported as the result.

## 5. Predictions, before anything runs

- **Y1** — the point estimate is positive.
- **Y2** — it is **below +0.08**, so the closure stands. This is my expectation, and Y2 being refuted is
  the outcome that matters more.
- **Y3** — the 95% interval contains zero at n = 12.
- **Y4** — the `rest` cohort's gain is smaller than the cryptic cohort's, as it is for AUC (+0.0067
  against +0.0366).
- **Y5** — `holo_all` is within 0.03 of `holo_struct`, as it is for AUC.
- **Y6** — success@3's gain will be **larger in relative terms** than AUC's, because success@3 is a
  thresholded metric and a small probability change can flip a discrete hit. Stated so that a larger
  relative gain is not later presented as a surprise.
