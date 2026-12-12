# Phase 379 pre-registration: the candidate-count headroom sweep

Written and committed before the records pickle was rebuilt and before any sweep number was computed.

## 0. A correction this phase starts from

Phase 371 §5, and my summary of it, called Phase 335's `hit + near` figure a **pool ceiling** and read the
`far` class as "the site is not in the candidate pool at all". That is wrong. `precheck335.py` defines all
three classes **relative to the top 3 pockets**:

- `hit`  a top-3 pocket centre is within 8 A of the site centre
- `near` a top-3 pocket contains a labelled site residue, but no top-3 centre is within 8 A
- `far`  no top-3 pocket contains any labelled site residue

So `far` means "not reached by the top 3", not "absent from the pool". The published 0.730 on the clean 37
is a **re-centring ceiling** — what Phase 335's tier-1 re-centring rules could reach without changing the
candidates — and nothing in the repo has ever measured the ceiling of the candidate pool itself. That is
what this phase measures.

## 1. What is swept

The adopted Phase 327 configuration is `("grow", K=30, d=12)`, where **K is the candidate count**: the K
most probable residues are the candidates, grouped into pockets, pockets under 3 residues dropped, ranked
by summed probability. Method and `d` are held at the adopted values; the sweep moves

- **candidate count** `K` in {20, 30, 40, 60, 80, 120} — 30 is published, 60 is 2x, 120 is 4x
- **report depth** `k` in {1, 3, 6, 12, all} — 3 is published

No model is run and nothing is retrained. The probabilities are the deployed 8-seed means already used by
Phases 327-358.

## 2. Populations

| population | n | role |
|---|---|---|
| cv | 760 | the project's selection instrument, reported for a later adopt decision |
| strict cryptic | 114 | the published instrument |
| **strict cryptic, homology-clean** | **37** | **the primary readout** |
| test other | 166 | comparator |
| test other, homology-clean | 144 | comparator |

Clean membership comes from `phase374/out/phase374_homology.json` and `phase376/out/phase376_homology.json`
through `phase377/homflags.py`, never from the `clean` field baked into the records pickle.

## 3. Metrics, per (K, k) and per population

- `success@k` at 8 A (the primary metric) and at 6 A
- `overlap@k`: some shown pocket contains a site residue
- the Phase 335 classes recomputed at depth k: `hit` / `near` / `far`
- **pool reach, the number this phase exists for**: over *all* pockets at that K regardless of rank,
  the fraction of chains with a pocket centre within 8 A (`reach_dcc`) and with a pocket containing a
  site residue (`reach_overlap`). `reach_dcc` at depth `all` is the ceiling of the candidate pool.
- `n_pockets`: mean pockets available, and mean shown
- guard terms: mean shown pocket size, pooled site precision over shown residues, residues shown

## 4. The Phase 327 guard, evaluated unchanged

A configuration passes if **mean shown pocket size <= 25** and **pooled site precision over the shown
pocket residues >= 0.8 x pooled top-20 residue precision** on the same population. Both terms are
reported at every (K, k); on the clean 37 the published values are size 10.73 and precision 0.2644
against a threshold of 0.8 x 0.2919 = 0.2335.

## 5. Reproduction gates, fixed here

`p327_records.pkl` was deleted in the storage cleanup and is rebuilt from the Phase 322b and 322e
prediction dumps by `phase327/records327.py`. A rebuilt instrument proves nothing until it reproduces the
published one, so **no sweep number is reported unless all three pass**:

- **G1** chain counts: cv 760, test other 166, strict 114.
- **G2** at `("grow", 30, 12)`, `summarise` reproduces Phase 327a to 1e-3 —
  strict s@1 0.500, @3 0.693, @3(6A) 0.526, overlap@3 0.851, precision 0.342, size 10.3, shown 26.6;
  test other 0.572, 0.777, 0.554, 0.867, 0.377, 10.0, 26.6.
- **G3** `precheck335.py`'s classes reproduce exactly: cv 528/108/124, strict 79/19/16, test other 129/15/22.

If any gate fails I report the failure and the disagreement, and no sweep figure.

## 6. Verdicts, fixed before the numbers exist

Differences carry a chain bootstrap, 10,000 draws, seed 0, **paired within chain** because every K scores
the same chains.

- **"the pool ceiling is well above 0.730"** if, at some K whose guard holds, `reach_dcc` on the clean 37
  exceeds 0.730 by at least 0.05.
- **"candidate count is a live lever"** if some guard-passing K raises clean-37 `success@3` over K=30's
  0.622 by at least 0.05 with a paired interval excluding zero.
- **"the guard binds first"** if every K above 30 that raises `reach_dcc` fails the guard.
- **"depth is a live lever"** if `success@6` or `success@12` at the adopted K=30 exceeds `success@3` by at
  least 0.05. This one costs nothing to implement but changes what the tool shows the user, so it is
  recorded as a finding, not an adoption.

## 7. What this phase is not

A diagnostic, not a selection. 6 candidate counts x 5 depths on a 37-chain readout is exploratory, and at
n=37 the minimum detectable top-3 difference is about +-0.19, so a single arm clearing a bar here is not
evidence it would survive. Any change to the adopted configuration must be chosen on the CV 760 under the
guard and then reported once, exactly as Phase 327 did; that is why CV is swept here too. Nothing is
adopted in this phase.
