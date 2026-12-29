# Phase 431 results — the clean-37 deficit, decomposed

Pre-registered in `prereg431.md`. Computed by `deficit431.py` (the ten pre-registered tests)
and `anatomy431.py` (a labelled post-hoc addendum). No GPU, no network, nothing trained.
All four gates passed.

## 1. The finding: there is nothing for a ranker to rank

The post-hoc addendum classifies each of the 14 missed chains by the stage that actually
failed — reach (no pocket in the whole pool covers the site at any rank), ranking (a pocket
within 8 A exists but sits below rank 3), or criterion (a pocket covers >= 25% of the site
but none is within 8 A of its centroid):

```
of 14 misses: reach 14 | ranking 0 | criterion 0
mean pockets per chain over all 37: 2.89 (the budget is 3)
```

**Not one of the 14 is a ranking failure**, and the mean number of pockets generated per chain
is **2.89, below the budget of 3**. On most clean-37 chains the pipeline shows everything it
generated; the top-3 cut is not binding. The pool-best DCC on the misses runs from 8.92 A to
38.84 A, and the best site coverage any pocket achieves is **0.222** — one chain, 4 of 18
residues — with 9 of the 14 at exactly 0.000.

This is the mechanical reason the last nine phases returned nulls. Phases 381, 382, 409, 410,
413, 419, 420, 428 and 430 all optimised the ordering of pockets or the pool they are drawn
from. On this instrument the ordering has **zero headroom**: the ceiling if ranking were
perfect is 23/37, exactly what we already get. Those phases were not underpowered or
badly designed; they were measuring a quantity whose headroom is zero.

It also sharpens the "success@3 equals pool reach" equality I have quoted for several phases.
It is not a coincidence of two aggregate numbers: with 2.89 pockets per chain, top-3 success
and any-rank reach are *the same measurement* on this population.

## 2. The ten pre-registered tests

Mann-Whitney U, hit vs miss, Bonferroni 0.05/10 = 0.005, rank-biserial beside each p.

| variable | block | clean 37 p | r_rb | median hit | median miss | separating |
|---|---|---|---|---|---|---|
| n_res | input | 1.10e-01 | −0.320 | 177 | 219 | no |
| n_site | input | 2.33e-01 | 0.239 | 13 | 10.5 | no |
| site_frac | input | 1.00e-01 | 0.329 | 0.069 | 0.051 | no |
| site_burial | input | 1.68e-01 | 0.276 | 18.00 | 16.68 | no |
| site_rg | input | 7.19e-01 | 0.075 | 8.06 | 7.70 | no |
| site_segs | input | 1.42e-01 | 0.292 | 8 | 7.5 | no |
| **crypt_apo** | **input** | **3.66e-03** | **1.000** | **186.5** | **0.0** | **YES** |
| p_site_mean | model | 2.84e-06 | 0.932 | 0.661 | 0.166 | YES |
| p_site_max | model | 8.10e-06 | 0.888 | 0.920 | 0.399 | YES |
| rank_best | model | 1.50e-06 | −0.879 | 1 | 32.5 | YES |

**A1 HELD, A2 HELD, A3 REFUTED, A4 HELD, A5 REFUTED.** A3 and A5 both fall to the same
variable: the apo pocket volume already present at the site separates hit from miss on the
clean 37 **perfectly** — every chain we hit has 117 to 480 voxels, every chain we miss has 0
to 18.

### Two limits that bound that result, stated plainly

**It is measured on 6 chains against 6.** `crypticity_counts.json` covers only 12 of the 37;
the other 25 are excluded from this variable's test. Perfect separation on 6-vs-6 is p =
0.0022 exact, so the result clears the 0.005 threshold essentially by having no overlap at
all — the smallest evidence that can clear it.

**It is a diagnosis, not a feature.** `crypt_apo` counts voxels *near the site*, so computing
it requires already knowing where the site is. It cannot be given to the model at inference.
A3's refutation therefore does not hand us a usable input; it names a mechanism.

The mechanism does replicate where n is large. On the CV 760 every input variable separates
(n = 760 has the power to resolve all of them), so the informative quantity there is the
effect size, and `crypt_apo` is the **largest of the seven**: r_rb 0.566, ahead of n_site
0.537, site_segs 0.510, site_rg 0.502, site_frac 0.476, site_burial 0.451 and n_res 0.051.
The chains this pipeline misses are the chains whose sites are most completely closed in apo,
on both instruments.

## 3. A correction inside this phase

The first version of the addendum classified a "criterion failure" from `judge()`'s bare
`overlap` flag and reported **4 of 14** — 1R6K_A, 6E5D_A, 1PP0_A, 1BSR_A — as chains where a
rank-1 or rank-2 pocket overlaps the site but misses the 8 A line. I checked what that overlap
consisted of before writing it up, and it does not support the reading:

```
key        site   rank n_site_in frac_site        dcc
1R6K_A       18      1        2     0.111       8.95
6E5D_A       23      1        4     0.174      10.77
1PP0_A       23      1        1     0.043      16.55
1BSR_A       20      2        3     0.150      29.58
```

One to four residues of eighteen to twenty-three: incidental edge contact with a large site,
not detection of it. The DCC values v1 printed beside those chains were the *pool-best* DCC,
from a different pocket than the overlapping one. `COVER_FRAC = 0.25` now gates the category,
and all four reclassify as reach failures. The script carries the correction in its docstring.

## 4. What this closes and what it leaves

**Closed:** pocket ordering, on this instrument, with a measured ceiling of 23/37 rather than
an absence of evidence. Also closed by the same figures: the hope that the 8 A criterion is
hiding near-misses — the best site coverage on any missed chain is 22%, and Phase 406's
nearest-lobe audit already measured +0.000 here.

**Also checked and null:** whether truncation at K=30 shifts a pocket centre enough to recover
any missed chain. Phase 411's fourteen K=30 cells on the clean 37 run 0.5676 to 0.6216 and
**none exceeds the untruncated 0.6216**.

**Left open:** the pool. All 14 remaining chains fail because no candidate covers the site,
and the sites that fail are the ones with no apo pocket volume at all. Two levers act on that
and neither has been tried: the **training signal on cryptic chains** (the existing 942 pairs,
reweighted toward the closed-site end rather than new data), and **new cryptic training data**
(Phase 427's machinery). The first is one hyperparameter and one GPU run; the second is weeks.

Nothing is adopted. The shipped pipeline is unchanged: `("grow", K=30, d=12.0, min_size=3)`,
depth 3, summed residue probability, untruncated.

## 5. A probe that turns the mechanism into an experiment (labelled: not pre-registered)

Section 2 ends on an awkward note — `crypt_apo` explains the misses but cannot be fed to the
model. This probe asks whether the model is already seeing apo closure through the features it
does get. Spearman rank correlation between the apo pocket volume at the site and (a) the
shipped pipeline's own mean probability over site residues, (b) the mean P2Rank residue score
over the same residues:

| population | n | rho(p at site, apo volume) | rho(P2Rank at site, apo volume) |
|---|---|---|---|
| CV 760 | 747 | **+0.586** (p 4.6e-70) | **+0.726** (p 2.0e-123) |
| strict 114 | 16 | +0.781 (p 3.5e-04) | +0.508 (p 4.5e-02) |
| test other | 163 | +0.440 (p 4.2e-09) | +0.679 (p 2.4e-23) |

The answer is yes, strongly, for both.

> **[Corrected by Phase 432, before the kernel was built]** The second column was the wrong
> evidence for the conclusion I drew from it. `p2r`/`p2k` are **P2Rank's own output**, attached
> to each record for comparison; they are **not inputs to our model**, whose node features are
> ESM-3B embeddings + TDA + `phase227_geometry_features.pt`. So that column says only that a
> cavity detector tracks cavity volume, which is a tautology, not that our input encodes
> openness. The conclusion survives on different evidence: Phase 227's own docstring states
> that the 17 geometry features are *"neighbour counts at 6 radii, relative SASA, half-sphere
> exposure, local shape eigen-ratios, ray buriedness, convex-hull depth, residue depth"* — an
> entirely burial-and-openness family. Phase 432a measures the input-side correlation with a
> local proxy from that family rather than inferring it from P2Rank.

The apo-openness signal is in the input: on a site with no apo cavity, the burial features say
nothing is there and `p` follows them down.

That makes `crypt_apo`'s unusability as a feature beside the point, because it names two
experiments that need no new data:

- **Reweight.** The site is known at *training* time, so `crypt_apo` is a legitimate per-example
  training weight even though it is not a legitimate input. Of the 760 CV chains, 379 sit below
  Phase 300's TC = 414 and the most closed get the same gradient weight as a wide-open site.
  Concentrating the loss on the closed end is one hyperparameter and one GPU run.
- **Ablate.** A feature correlated rho = +0.73 with apo openness is informative on average and
  *adversarial exactly where we fail*. Whether a map that leans less on it generalises better to
  closed sites is a second arm of the same run.

Neither has been tried. Both act on `p`, which Phase 431 section 1 shows is the only stage with
headroom left.
