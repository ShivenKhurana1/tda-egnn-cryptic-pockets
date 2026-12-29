# Phase 433 pre-registration — is the clean-37 deficit a DATA problem?

Written before any number in this phase was computed. No GPU; three local measurements
on artifacts already on this machine.

## 0. Why this phase exists

The user asked whether the deficit is a lack of data. Phases 409, 413, 414, 415, 417,
419, 420, 421, 428, 429, 430 and 431 have progressively excluded the pocket stage,
the ranking rule, the generator, the hit criterion and the conformer: Phase 431 showed
all 14 clean-37 misses are REACH failures with zero ranking failures, and Phase 432a
showed no input-side structural descriptor separates hit from miss across fourteen
measurements. What remains is the learned residue map `p`.

"A data problem" is not one claim but three, and they have different remedies:

- **D-VOL  (volume)**  — 673 training chains is too few; the same distribution, more of it, would fix it.
- **D-COMP (composition)** — the training pool contains too few CLOSED cryptic sites;
                             more of the same distribution would NOT fix it.
- **D-MISSPEC (not data)** — the deficit is systematic in a way more data cannot reach.

These make different predictions about seed-to-seed agreement, which is measurable here.

## 1. Measurements

**E1 — seed consistency.** `phase312_holo_preds.pt` holds EIGHT independently seeded runs
of the same architecture on the same data, each with per-residue `p` over 182 test chains.
For the cryptic chains among them, compute per-seed success@3 through the adopted pocket
stage and ask how concentrated the misses are.

Statistic: for each chain, `k` = the number of the 8 seeds that miss it. Under pure
estimation variance (D-VOL) with a per-chain miss probability equal to the observed
pooled rate, `k` is Binomial(8, q) and the distribution of `k` is unimodal and interior.
Under a systematic deficit (D-COMP or D-MISSPEC) `k` piles up at 0 and 8.

Pre-registered test: the variance of `k/8` across chains against the binomial variance
`q(1-q)/8`, as a ratio `VR = var_obs / var_binom`, plus the count of chains at k=0 or k=8.
A chi-square dispersion test on the counts, two-sided, alpha 0.05.

**E2 — training-pool composition.** Using `phase300/crypticity_counts.json` at Phase 300's
own threshold TC = 414, count how many of the chains the published model TRAINS on have a
closed apo site, and compare that proportion with the clean 37's. Report the raw apo voxel
distribution in both, not just the threshold count.

**E3 — dose-response on the CV pool.** Bin the 760 CV chains by apo voxel count and compute
success@3 through the adopted pocket stage in each bin. A monotone decline with closure,
with the most-closed bin both the worst and well populated, supports D-COMP; a flat profile
refutes it.

## 2. Predictions, recorded before computing

- **E1-a**: VR > 2, i.e. the misses are over-dispersed relative to seed noise.
- **E1-b**: at least half the cryptic chains sit at k=0 or k=8.
- **E2**:  the training pool is MORE closed-site-rich than I have been assuming, i.e.
           above 40% below TC, so D-COMP is refuted as a simple scarcity claim.
- **E3**:  monotone decline across bins, with the most-closed bin at least 0.15 below the
           most-open bin.

## 3. Gates

- **GATE A** — the clean-37 count built from Phase 377's corrected flags must be exactly 37,
  and the legacy `r["clean"]` count must NOT be 37 (defect 167 cannot return silently).
- **GATE B** — the adopted pocket stage must be the literal depth-3 slice from `pockets327.py`.
- **GATE C** — seed 0's cryptic-chain figures must come from the dump's own `test` field, and
  the number of seeds must be exactly 8.
- **GATE D** — the records and the dump must join with zero residue-count mismatches on every
  chain used, as Phase 429 established for this same dump.

## 4. What this phase CANNOT decide

A learning curve needs retraining at several training-set sizes, which needs a GPU. E1-E3
bound which of the three claims is live; they do not measure the slope of the curve. Any
statement about how much data would be needed is out of scope here and is labelled as such.
