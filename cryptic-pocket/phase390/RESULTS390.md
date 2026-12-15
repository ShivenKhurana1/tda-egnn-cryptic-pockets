# Phase 390 — COACH420 localization rescored on the homology-clean subset

All four gates passed. Cells 1–5 were spliced verbatim from Phase 254's notebook, so the scoring
path was not reimplemented.

## 1. Gates

```
scored 420 structures x 4 arms x 8 seeds in 1.2 min
per-seed and ensemble reproduction, 36 checks: all match      GATE 1 PASSED
cached 420 | with ligand 413 | n_train 7178                   GATE 3 PASSED
cache keys 420 | flag keys 420 | unresolved 0 | uncovered 0    GATE 2 PASSED
partition exhaustive on all four flag columns                 GATE 4 PASSED
```

G1 is the strong one: all 32 published per-seed pooled DCC values and all 4 ensemble rates
reproduce at **1e-9**, against the full stored precision read from `phase254_summary.json` rather
than a rounded console display. It covers the deterministic scoring, not Phase 254's stochastic
two-way bootstrap, which this phase does not re-run.

Subset sizes on the 413 ligand-bearing structures: **361 clean / 52 leaked** against the 7,178
list (one of the 53 leaked entries has no ligand). Also 48 clean against the raw blob and 44 clean
on every training side.

## 2. V1 — the arms barely move

8-seed ensemble pooled DCC:

| subset | n | no-topo | full | geom | geom+topo |
|---|---|---|---|---|---|
| **published (all 420)** | 413 | 0.5012 | 0.5860 | 0.6199 | 0.5884 |
| **clean, 7,178 pool** | **361** | **0.4792** | **0.5679** | **0.6122** | **0.5900** |
| leaked, 7,178 pool | 52 | 0.6538 | 0.7115 | 0.6731 | 0.5769 |
| clean vs blob *(underpowered)* | 48 | 0.5417 | 0.6458 | 0.6875 | 0.6875 |
| clean on every side *(underpowered)* | 44 | 0.5227 | 0.6364 | 0.6591 | 0.6591 |

Shifts from published: −0.0220, −0.0181, −0.0077, +0.0016. The pre-registered arithmetic bound is
|shift| ≤ 52/361 = 0.1440; every shift is well inside it, so the join and masking are consistent
with the published aggregate. **The headline localization figures survive the homology screen
essentially intact** — which is what 12.6% removal makes possible, and is the opposite of the
cryptic instrument, where 114 → 37 moved top-3 by 0.071.

## 3. V2 — the headline contrast survives, slightly stronger

| `full − no-topo` | n | per-seed delta | wins | ensemble delta [95%] |
|---|---|---|---|---|
| published / all 420 | 413 | +0.0941 | 8/8 | +0.0847 [+0.0436, +0.1259] |
| **clean** | **361** | **+0.0963** | **8/8** | **+0.0886 [+0.0443, +0.1330]** |

Topology's localization gain over sequence alone is unaffected by the leak.

## 4. V3 — geometry's advantage over topology becomes established

This is the one conclusion that changes.

| contrast | subset | n | wins | ensemble delta [95%] | clears zero |
|---|---|---|---|---|---|
| `geom − full` | all 420 | 413 | 6/8 | +0.0339 [−0.0024, +0.0726] | **no** |
| `geom − full` | **clean** | **361** | **8/8** | **+0.0443 [+0.0055, +0.0831]** | **yes** |
| `geom+topo − geom` | all 420 | 413 | 1/8 | −0.0315 [−0.0654, **+0.0000**] | boundary |
| `geom+topo − geom` | clean | 361 | 2/8 | −0.0222 [−0.0582, +0.0139] | no |
| `geom − no-topo` | clean | 361 | 8/8 | +0.1330 [+0.0886, +0.1801] | yes |

Phases 236–247 concluded that geometry matches or beats topology and that the residual beyond
geometry is not established. On the homology-clean subset the first half **strengthens**: geometry
beats topology by +0.0443 with an interval that excludes zero and 8 of 8 seeds, where on the full
benchmark it was +0.0339 with an interval that does not. The second half is unchanged in
direction. `geom+topo − geom` moves the other way, from an interval whose upper bound sits exactly
at +0.0000 to one that includes zero — so "adding topology on top of geometry hurts" is *less*
supported on clean structures, not more.

## 5. V4 — leaked structures score higher, and only for the arms that need sequence

8-seed ensemble, clean 361 versus leaked 52:

| arm | clean | leaked | difference [95%] | P(diff>0) |
|---|---|---|---|---|
| no-topo | 0.4792 | 0.6538 | **−0.1746 [−0.3068, −0.0291]** | 0.009 |
| full | 0.5679 | 0.7115 | **−0.1437 [−0.2727, −0.0063]** | 0.020 |
| geom | 0.6122 | 0.6731 | −0.0609 [−0.1931, +0.0767] | 0.185 |
| geom+topo | 0.5900 | 0.5769 | +0.0131 [−0.1272, +0.1591] | 0.568 |

Having a ≥30%-identity training homolog is worth about **0.15–0.17 DCC to the sequence-only and
sequence+topology arms, and nothing measurable to the two geometry arms**. Read with V3, the two
point the same way: geometry is the signal that does not depend on having seen a relative.

**The dissociation is suggestive, not established.** The geometry arms' intervals comfortably
contain the sequence arms' point estimates, and the arm-by-subset interaction was not
pre-registered and is not tested here — per-structure hits would be needed to bootstrap it, and
52 leaked structures would underpower it anyway.

## 6. Where I was wrong

**My pre-registered V4 expectation was wrong.** §6 says: "For V4 I expect no established
difference: ~50 leaked structures give a half-width near ±0.14, so even a real effect the size of
the cryptic one (−0.11 residue AUC) would not clear zero here." Two of four arms clear zero,
because the effect is larger than I guessed (−0.17 and −0.14, not −0.11). The half-width estimate
was about right; the effect size was not.

**My §6 statement that "all three contrasts keep their sign and significance" was also imprecise.**
Signs all held, but `geom − full` *gained* significance and `geom+topo − geom` *lost* it. Only V2
was unchanged in both.

## 7. Multiplicity, stated rather than ignored

Section 4's table is drawn from **25 contrasts** — 5 comparisons × 5 subsets — with no correction.
At α = 0.05 that expects about 1.25 spurious intervals excluding zero. The two contrasts that
clear only on `leaked_7178` (`geom+topo − geom` at −0.0962 and `geom+topo − full` at −0.1346, both
on 52 structures) are the most likely candidates and should not be read as findings. The
pre-registered ones are V2 and V3 on the clean subset; those are the two to rely on.

## 8. Limits

- Corrects the **7,178-pool** line (Phases 86/253/254) only. The COACH420 figures in Phases
  236/246/247 rest on a 2,055-chain pool and were **already benchmark-side screened by Phase 15**
  (174 of 420 survived) — see `prereg390.md` §8. They do not need this correction.
- The flags are membership, not causation: a flagged entry has a ≥30%-identity training homolog,
  which is not proof the model memorised it.
- DCC here is Phase 53's definition — predicted centre within 4 Å of a ligand centre of mass — not
  the 8 Å top-3 criterion of the cryptic instrument. The two numbers are not comparable.
- The leak is concentrated by family: of 52 leaked structures, 16 trace to one witness (`2B9L_A`,
  thrombin/trypsin-family serine proteases) and 6 to another (`6HDP_A`, kinases). So the clean/
  leaked split is partly a split by target family, and V4 cannot separate "has a homolog" from
  "is a protease or kinase".
