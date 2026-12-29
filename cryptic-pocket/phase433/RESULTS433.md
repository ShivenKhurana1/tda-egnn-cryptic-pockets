# Phase 433 results — is the clean-37 deficit a data problem?

Pre-registered in `prereg433.md`. No GPU. All gates passed; **all four pre-registered
predictions held**. E4 is labelled POST-HOC and was added after E1–E3 were read.

```
GATE A PASSED -- corrected clean-37 = 37, legacy flag = 25 (defect 167 locked out)
GATE B PASSED -- depth-3 slice and the size limb are Phase 327's own literals
GATE C PASSED -- 8 independently seeded runs in the dump
GATE D PASSED -- dump joins records with 0 residue-count mismatches
GATE E PASSED -- the adopted configuration reproduces 528/760 and 23/37 from integer counts
GATE M PASSED -- the Phase 423 coordinate join, max matched |diff| 0.1994 A
```

## 1. E1 — the misses are systematic, not seed noise

Eight independently seeded runs of the same architecture on the same data, from the
Phase 312 dump, each put through the adopted pocket stage:

| population | n | pooled miss | per-seed s@3 | VR | k=0 or k=8 | chi² p |
|---|---|---|---|---|---|---|
| clean-37 ∩ dump | 12 | 0.5625 | 0.4375 ± 0.0589 | **7.43** | **10 / 12** | 6.68e-13 |
| strict-114 ∩ dump | 16 | 0.5469 | 0.4531 ± 0.0442 | **7.59** | **14 / 16** | 2.90e-17 |

`VR` is the observed variance of the per-chain miss fraction divided by the binomial
variance expected if each seed missed each chain independently at the pooled rate. Under
pure estimation variance VR ≈ 1. It is **7.4**, and five sixths of the chains are missed
by either all eight seeds or none of them.

**E1-a and E1-b held.** The deficit is not run-to-run noise. Retraining the same model on
the same distribution, however many times, lands on the same chains.

## 2. E2 — the training pool is not short of closed sites

At Phase 300's own threshold TC = 414 apo voxels:

| population | n | counted | closed | share of counted | apo voxels q10 / median / q90 | zeros |
|---|---|---|---|---|---|---|
| **CV 760 (the training pool)** | 760 | 747 | **379** | **0.507** | 0 / 407 / 983 | 137 |
| clean 37 | 37 | 12 | 11 | 0.917 | 0 / 68 / 295 | 5 |
| strict 114 | 114 | 16 | 14 | 0.875 | 0 / 74 / 394 | 6 |
| test other 166 | 166 | 163 | 79 | 0.485 | 0 / 428 / 1062 | 28 |

**E2 held.** The pool the model trains on is **half closed-site**, and 137 of its chains
have *zero* apo cavity at the site. Scarcity of closed examples is refuted as the
explanation. The cryptic test instruments are the opposite: ~90% closed.

The crypticity count covers only 12 of the clean 37, so the clean-37 row is a property of
a third of that instrument, not of all of it.

## 3. E3 — performance is a monotone function of apo openness

Adopted configuration, CV pool, quintiles of apo voxel count at the site:

```
(       0,       11]  n 150  success@3 0.3533
(      11,      275]  n 150  success@3 0.5600
(     275,      535]  n 149  success@3 0.7919
(     535,      791]  n 148  success@3 0.8784
(     791,     2252]  n 150  success@3 0.9133
Spearman rho +0.4513, p 9.16e-39  |  span +0.5600  |  monotone: yes
```

**E3 held, and by a far larger margin than the +0.15 predicted.** The pipeline scores
**0.913 where the site is already open and 0.353 where it is shut** — a 0.56 span on 747
chains, strictly monotone across all five bins.

This sets the clean 37 in context. At ~90% closed-site composition, 0.6216 is close to what
this openness profile predicts for such a population. The cryptic instrument is not a
different task; it is **the closed tail of the same task**.

It also reconciles Phase 432a. That phase found no descriptor separating hit from miss on
the clean 37 — but its crypticity coverage there is 12 chains, nearly all closed, so the
variable had almost no range to separate on. On 747 chains with full range, it separates
decisively. **Phase 432a's negative is a property of its population, not of the variable.**

## 4. E4 — POST-HOC: better detection on closed sites converts into nothing

Real fpocket (Phase 423) out-detects us. Does its extra reach land where we fail?

```
bin (apo voxels)          n | adopted s3/reach | F0 s3/reach     | F1 s3/reach     | F4 s3/reach(R4)
(       0,       11]  150 | 0.3533 / 0.3733 | 0.2267 / 0.6267 | 0.2600 / 0.6533 | 0.3267 / 0.7667 (0.2933)
(      11,      275]  150 | 0.5600 / 0.5600 | 0.2333 / 0.7667 | 0.5067 / 0.8533 | 0.5133 / 0.8933 (0.3467)
(     275,      535]  149 | 0.7919 / 0.8188 | 0.4362 / 0.8926 | 0.7852 / 0.9060 | 0.7919 / 0.9396 (0.4094)
(     535,      791]  148 | 0.8784 / 0.8919 | 0.4392 / 0.9595 | 0.8986 / 0.9730 | 0.8716 / 0.9932 (0.4054)
(     791,     2252]  150 | 0.9133 / 0.9400 | 0.4467 / 0.9467 | 0.9667 / 0.9933 | 0.9400 / 0.9933 (0.3333)
```

In the most-closed bin the union arm **more than doubles reach, 0.3733 → 0.7667 (+0.3933),
and success@3 falls, 0.3533 → 0.3267**. Its matched random control scores 0.2933 in that bin,
so F4's closed-bin ordering is barely distinguishable from shuffling the same pool.

In the most-open bin the same ranking rule *gains*: F1 0.9667 against 0.9133 (+0.0533).

**The ranking rule works exactly where the probability map has signal, and the detection we
are missing is exactly where it does not.** Phase 431 measured that map directly: on missed
chains `p` at the site averages 0.166 against 0.661 on hits.

## 5. What this does and does not establish

Established:

- **Not estimation variance.** VR 7.4, 10 of 12 chains unanimous across 8 seeds (E1).
- **Not closed-example scarcity.** 379 closed-site chains in the training pool, and the
  model still scores 0.353 on that stratum (E2, E3).
- **Not detection.** Reach of 0.77 is available on closed sites and converts to 0.33 (E4).
- The deficit is **the probability map on closed sites specifically**, and it is systematic.

Not established, and deliberately out of scope:

- **The slope.** Whether 10× the closed-site data would move 0.353 needs a learning curve,
  which needs retraining at several training-set sizes on a GPU. Nothing here measures it.
- **Learnability.** Whether a closed cryptic site has any apo-side signature at all is
  untested; Phase 432a found none among fourteen structural descriptors, but that was on
  12 chains of narrow range.

## 6. Limits

- E1 reads the Phase 312 dump, whose test `p` differs from the shipped stack's by up to 0.63
  (Phase 429). Seed-to-seed agreement *within* the dump is the comparison; no absolute level
  in E1 is comparable to a published figure.
- E2 reports the CV pool, not the 673 chains 394b trains on after the Phase 386 exclusion.
- The binning variable is apo cavity volume **at the known site**, so it is not available at
  prediction time. E4 locates the deficit; it is not a usable rule.
- E4 uses one random seed per bin for R4, not the five Phase 428 used.
- E4 issues no guard verdict per bin; `size3` and `prec3` are recorded so the limbs can be read.
