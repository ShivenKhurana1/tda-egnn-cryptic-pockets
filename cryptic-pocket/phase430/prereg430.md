# Phase 430 pre-registration — does a better residue map convert, when the pocket stage is guard-legal?

Written before any figure is computed. No GPU: `phase412a_preds_v3.pt` (5,943,279 bytes) is on disk.

## 0. The question, and why it is the right one now

Every measurement this project has made points at the residue probability map rather than the pocket
stage:

- On the clean 37 the adopted pipeline's **success@3 equals its pool reach** (0.6216 = 0.6216), so every
  miss is a reach failure: no candidate pocket is within 8 A of the site at all.
- **Phase 428** gave fpocket's independently-generated pool the ranking rule that works. It nearly
  doubled fpocket's conversion at identical membership, and converted **none** of fpocket's extra reach
  (0.8711 reach, 0.6816 success@3 on CV). The conversion ceiling is a property of the probability map,
  not of either generator.
- **Phase 429** showed a perfect conformer is worth at most ~+0.17 of success@3, on a baseline of 0.33,
  resting on 2 chains of 12.

**Phase 412a produced a better map and never crossed it with the pocket stage.** Fine-tuning the top 6
of ESM2-650M's 33 blocks lifted clean-cryptic reach at K=120 from 23/37 to **31/37** — above the 30/37
that the 0.80 target needs — while success@3 stayed 0.4865 for all four arms. Phase 411 separately swept
the pocket stage (280 cells, K x truncation x mode) but **only on the shipped map**. Nobody has run a
guard-legal pocket configuration on the fine-tuned map.

## 1. Populations and the baseline

The dump carries `oof` (733 CV chains, out-of-fold over 4 folds) and `ext` (281 chains: 182 CryptoBench
test, 99 benchmark set). **The baseline is the frozen arm `F` on the same chains**, not the published
528/760 — this is a different CV population (733, not 760) and a different model, so the shipped
pipeline's figures are not the comparator and will not be presented as one. Arms are the seed-mean of
`s0` and `s1`, matching Phase 384's and Phase 429's estimator; per-seed figures are computed as well.

Cryptic instruments are built from the same homology flags as every other phase: `strict` = cryptic16 +
benchmark set, `clean` by `phase374`'s `cbtest_leak` and `csb_leak`.

## 2. Cells, fixed now, with the multiplicity stated

**Primary**, 1 test: `T` against `F` at the **adopted configuration** `("grow", K=30, d=12.0,
min_size=3)`, untruncated, paired McNemar on the 733 CV chains.

**Second pre-specified cell**, 1 test: `T` against `F` at **Phase 411's best guard-passing cell by CV
success@3**, which is `K=40, m=15` — chosen by Phase 411's own CV figure (0.7118, the highest of its 18
guard-passing cells), **not** by any cryptic-set figure. Phase 411's `before` and `after` modes are
identical at this cell on all four populations, and the script asserts that rather than assuming it.

**Secondary grid**, reported with Bonferroni over its own size: K in {30, 40, 60} x m in {none, 8, 10,
12, 15}, 15 cells per arm. Any claim drawn from the grid rather than from the two pre-specified cells
must survive p < 0.05/15 = 0.00333 and will be labelled as grid-derived.

## 3. The bar

An arm-and-cell is adoptable only if it clears **both** of Phase 327's guard limbs — **mean top-3 pocket
size (`size3`) <= 25**, which is `res[c]["size"] <= 25` in `pockets327.py`, **not** `shown3`, the defect
Phase 428 found and corrected — **and** pooled top-3 site precision >= Phase 408's stored
`guard_prec_threshold` — **and** beats its own frozen baseline by **+0.02** on the 733-chain CV **and** is
not worse on any cryptic instrument by exact McNemar from integer counts.

Because the comparator is the frozen arm rather than the shipped pipeline, clearing this bar makes an
arm a candidate for a **retrain**, not a drop-in replacement for the shipped configuration. Stated now so
that a positive result is not overclaimed later.

## 4. Gates

- **GATE A** — the dump's four arms, 733 `oof` chains, 281 `ext` chains and the pinned revision
  `08e4846e537177426273712802403f7ba8261b6c` all match what `prereg412.md` recorded.
- **GATE B** — every chain joins `p327_records.pkl` with an exactly equal residue count, so the apo
  coordinates and site labels apply unchanged.
- **GATE C** — `F` at K=120 reproduces Phase 412a's published clean-cryptic reach of 23/37 and `T`
  reproduces 31/37. Without this the arms are not the published ones.
- **GATE D** — the size limb is asserted against two literal strings in `phase327/pockets327.py`, as
  Phase 428's GATE G does.
- **GATE E** — paired tests call `mcnemar` with the **baseline first**, asserted by recomputing each
  test's implied success@3 and requiring it to match the table to 1e-9, as Phase 428's GATE F does.
- **GATE F** — per-seed figures alongside the seed-mean, as Phase 429's GATE L.

## 5. Predictions, before anything runs

- **Z1** — `T` beats `F` on **reach** at every cell. This is Phase 412a's own result restated and should
  not fail.
- **Z2** — `T` does **not** beat `F` by +0.02 on CV success@3 at the adopted configuration. Phase 412a
  found all four arms identical at 0.4865, and I expect that to hold.
- **Z3** — **no cell converts T's extra reach**: at every cell, T's `reach − success@3` gap is larger
  than F's. This is the central prediction, and refuting it is the result that matters.
- **Z4** — nothing is adoptable.
- **Z5** — if any cell does convert, it will be a **truncated** one, because truncation is the only
  operation that has ever passed the guard while adding reach (Phase 421's `L_trunc9`, Phase 428's F4).
