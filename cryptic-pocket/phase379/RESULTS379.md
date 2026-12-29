# Phase 379: the candidate-count headroom sweep

> **Correction (Phase 380).** This phase's central conclusion — that pool reach equals success@3, so
> there is **no ranking headroom** — holds only at the adopted geometry (`grow`, d=12, `min_size`=3),
> which generates 2.89 pockets per chain, so "top 3" is nearly "all of them". Phase 380 swept the
> geometry and found guard-passing cells with far richer pools: on CV, `grow_K60_d6_m2` reaches 0.875
> against success@3 0.609 (**+0.266** of ranking headroom, guard-passing at depth 3), and on the clean 37
> the best guard-passing reach is 0.811 against success@3 0.568 (+0.243). Re-ranking is a live lever, not
> a dead one. Everything measured here about the **candidate count** stands; so does the conclusion that
> the guard binds before the candidate count pays. See `phase380/RESULTS380.md` section 6.

Pre-registered in `prereg379.md` (`f64d6b3`) before the records pickle was rebuilt. Sweep script committed
(`8f4715e`) before any sweep number existed. `phase379/out/phase379_sweep.json`, log in `out/sweep.log`.

> **Correction (Phase 380).** "Reproduces the published one" is right for strict and test-other and
> wrong for CV: G2 here covered only the two test groups. The rebuilt CV gives success@3 0.6947 where
> `p327a.log` prints 0.699 — but `p335_precheck.log` prints `cv: n 760 | hit 528` = 0.6947 for the same
> configuration, so the two published artifacts disagree with each other and the rebuild agrees with the
> later one. `phase380/cvdiag380.py` locates the difference in the CV **probabilities** alone: the
> structures, labels and P2Rank output are bit-identical, and so are the strict and test-other
> probabilities. The CV selection decision is unaffected (Phase 380 gate G4).

## 1. The instrument was rebuilt, and it reproduces the published one

`p327_records.pkl` was deleted in the storage cleanup. It was rebuilt by `phase327/records327.py` from the
Phase 322b and 322e prediction dumps, fetched from Kaggle by `fetch322.py` (49 MB and 18 MB), against the
staged apo structures and P2Rank output the cleanup kept.

```
G1 chain counts {'cv': 760, 'testother166': 166, 'strict114': 114}                              PASSED
G2 strict114     s1 0.5000/0.5  s3 0.6930/0.693  s3_6 0.5263/0.526  o3 0.8509/0.851
                 prec 0.3417/0.342  size 10.3158/10.3  shown 26.6491/26.6                       PASSED
G2 testother166  s1 0.5723/0.572  s3 0.7771/0.777  s3_6 0.5542/0.554  o3 0.8675/0.867
                 prec 0.3767/0.377  size 10.0341/10.0  shown 26.5783/26.6                       PASSED
G3 cv (528,108,124)  strict114 (79,19,16)  testother166 (129,15,22), all exact                  PASSED
```

The first run of `sweep379.py` reported G2 as failed. That was my error, not the instrument's: `fmt()` in
`pockets327.py` prints `size` and `shown` to one decimal, so the published 10.3 and 26.6 are rounded
displays of 10.3158 and 26.6491, and I transcribed them and gated them at 1e-3. The tolerance is now the
half-ulp of the precision each field was actually printed at. Every rate matched at 5.1e-4 on the first run.

`records327.py` also stopped reading `phase277c_homology.json`, which it had been baking into every
benchmark chain's `clean` field; through `homflags.py` it now reports 25 of 98 clean, agreeing with
Phase 374.

## 2. Three different ceilings, which the repo has been conflating

`precheck335.py` defines `hit` / `near` / `far` **on the top 3 pockets**, so `far` means "not reached by
the top 3", not "absent from the pool". Phase 371 and Phase 374 call `hit + near` the **pool ceiling**;
it is not one. Three distinct quantities, on the homology-clean 37 at the adopted `("grow", 30, 12)`:

| ceiling | what operation would reach it | clean 37 |
|---|---|---|
| re-ranking: a pocket centre within 8 A exists **anywhere** in the pool | reorder the pockets | **0.622** |
| re-centring: a top-3 pocket **touches** the site | move the reported centre | 0.730 |
| as published | — | success@3 **0.622** |

## 3. The finding: there is no ranking headroom at all

**Pool reach equals success@3 exactly, 0.622 = 0.622.** Every chain in the clean 37 whose site is
reachable by any pocket centre at K=30 is *already* in the top 3. The same holds at every K once depth
runs out: K=40 reach 0.703 = success@6, K=120 reach 0.784 = success@12. It holds on CV (0.712 = success@6)
and on the clean test-other 144 (0.792 vs success@6 0.792).

The reason is visible in the sweep: at K=30 the generator produces a mean of **2.89 pockets per chain**, so
"top 3" is very nearly "all of them". Reporting more pockets is not a lever because there are no more
pockets to report; `success@6` and `success@12` equal `success@3` on the clean 37 to three decimals.

So the pocket **ranker** is not where the loss is, anywhere in the project. Whatever the candidate set
contains, the ranking already extracts.

## 4. Candidate count does raise the pool ceiling, and the guard kills it immediately

Clean 37, pool reach over all pockets regardless of rank:

| K | 20 | **30** | 40 | 60 | 80 | 120 |
|---|---|---|---|---|---|---|
| reach, centre within 8 A | 0.622 | **0.622** | 0.703 | 0.703 | 0.730 | 0.784 [0.649, 0.919] |
| reach, touches the site | 0.730 | 0.730 | 0.811 | 0.865 | 0.865 | 0.919 |
| pockets generated | 2.16 | 2.89 | 4.08 | 5.73 | 7.22 | 9.84 |
| pooled site precision | 0.311 | **0.264** | 0.223 | 0.187 | 0.168 | 0.152 |
| guard at k=3 | ok | **ok** | OUT | OUT | OUT | OUT |

4x the candidates buys +0.162 of pool reach, and at K=120 with depth 12 the clean-37 success is
**0.784, paired +0.162 [+0.027, +0.297]** against the published arm — an interval excluding zero. It is
also unusable: precision 0.105 against the guard's 0.2335, a factor of 2.2 out, showing 9.7 pockets and
111 residues per chain against the published arm's 2.6 pockets and 26 residues. The guard fails at the **first** step up, K=40 at depth 3 (0.223 < 0.2335).

**No guard-passing cell anywhere in the sweep beats 0.622 on the clean 37.** The guard-passing cells are
K=20 (0.622), K=30 (0.622 at k>=3, 0.459 at k=1), K=40 k=1 (0.459) and K=60 k=1 (0.432). The same holds on
CV, the selection instrument: K=40 at depth 3 already fails there (0.287 < 0.3037), which is why Phase 327
selected K=30 — this sweep confirms the adopted configuration sits on the guard's edge.

The binding guard term is **precision, not size**, as expected: at K=120 depth 12 the mean pocket size is
11.8, well inside the <= 25 cap. The guard caps per-pocket size and pooled precision but not the number of
pockets shown; precision is what stops "show everything".

## 5. Pre-registered verdicts

| verdict | result |
|---|---|
| the pool ceiling is well above 0.730 | **no** — best guard-passing K is 40, reach 0.703 |
| candidate count is a live lever | **no** — no guard-passing K beats 0.622; best is +0.000 [-0.081, +0.081] |
| **the guard binds first** | **YES** |
| depth is a live lever | **no** — k=6 and k=12 give +0.000 at K=30 |

## 6. What this leaves, with the re-centring lever already spent

Phase 335 did not stop at the oracle. Its tier 1 tried seven label-free re-centring rules against the
+0.123 oracle gain and **every one lost on CV** (best `top8` at -0.009 against a +0.02 adopt bar; strict
0.693 -> 0.667, paired -0.026). So the +0.108 of re-centring headroom on the clean 37 is oracle-only and
has already been attacked and missed.

Combining that with this sweep: at the adopted configuration, re-ranking headroom is **0.000**, re-centring
headroom is **+0.108 oracle but demonstrated unreachable**, and candidate-count headroom is **+0.162 but
guard-infeasible**. The pocket stage is, on this evidence, finished. Every remaining path to 0.80 runs
through the **residue probabilities** that feed it — making the top-30 residues better, not taking more of
them — or through a different grouping geometry than `grow`, which this sweep held fixed.

Two details that point the same way. `success@1` gets *worse* as K grows (0.459 at K=20/30/40, 0.432 at
K=60/80/120): the pockets added by a larger candidate budget are decoys that sometimes outrank the true
one. And the candidates added at larger K are by construction lower-probability residues, so a bigger
budget dilutes precision for exactly the reason it adds reach.

One free, guard-passing, *almost* adoptable change: reporting 6 pockets instead of 3 at K=30 gains
**+0.017 on CV** (0.695 -> 0.712), passes the guard (precision 0.326 >= 0.3037), and exhausts the pool.
It misses the project's own +0.02 adopt bar, and it gains +0.000 on the clean 37 and +0.007 on the clean
test-other 144. Recorded, not adopted.

## 7. Limits

At n=37 the minimum detectable top-3 difference is about +-0.19, so "no" above means **underpowered**, not
refuted; only the K=120 depth-12 arm separates from the published one, and that arm fails the guard. Six
candidate counts x four depths on a 37-chain readout is exploratory. The sweep holds the grouping method
and `d` at their adopted values and moves only K and depth, so it bounds the candidate-count lever and says
nothing about the grouping geometry. Nothing is adopted here; any configuration change must be chosen on
the CV 760 under the guard and reported once, as Phase 327 did.
