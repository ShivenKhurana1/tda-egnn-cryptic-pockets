# Phase 432a results — where the predictions land, and why they land there

Pre-registered in `prereg432a.md`. Computed by `locate432.py`. No GPU, no network. All four
gates passed. **B1 and B2 refuted; B3 and B4 held; B5 refuted.**

## 1. The hypothesis this phase was built to test is wrong

Phase 431 section 5 proposed that the model follows apo openness: a cryptic site is collapsed,
so the prediction lands on whatever *is* open. Both halves fail.

| test | median PRED | median SITE | paired diff | up/down | p | threshold 0.0125 |
|---|---|---|---|---|---|---|
| T1 cavity, misses | 6.547 | 7.021 | **+1.014** | +8/−6 | 6.70e-01 | no |
| T2 packing, misses | 253.4 | 235.5 | **+32.52** | +10/−4 | 7.85e-02 | no |
| T3 cavity, hits (control) | 6.733 | 6.200 | +0.438 | +15/−8 | 2.00e-01 | no |
| T4 packing, hits (control) | 252.2 | 236.8 | −6.903 | +7/−16 | 1.79e-01 | no |

The sites we miss carry **slightly more** local alpha-sphere volume than the places the model
points at instead, by median — the opposite of B1's direction, and nowhere near significance.
Packing runs the opposite way to B2 as well: the predicted location is *more* packed, not less,
and even that does not clear.

**B5 is refuted too**: the sites we miss are not more packed than the sites we hit (235.5
against 236.8, p = 0.183). So apo collapse at the site does not pick out our failures at all.

**B4 held but is uninformative as stated.** The rank-1 pocket is the largest cavity among the
generated pockets on 8 of 14 misses — and on **21 of 23 hits**. Picking the biggest cavity is
simply what this configuration does everywhere, and it does it *less* consistently where it
fails, which is the reverse of the direction I had in mind when I wrote the prediction.

## 2. The per-chain picture

```
key         site  pred    dcc1  sph PRED  sph SITE  pack PRED  pack SITE largest?
7x0f_A        13    11   22.27      8.82      4.08      269.8      238.7 no
5yj2_C         7     9   38.24      8.00      4.29      238.9      271.9 no
1VJG_A        15    23   22.69      6.26      3.87      281.2      252.6 yes
3HIB_A         8     6   25.12      6.83      4.62      150.7      295.1 no
7o1i_A         3    14   34.45     10.79      8.67      263.2      162.3 yes
1R6K_A        18    10    8.95      8.80      7.44      219.5      239.7 yes
6E5D_A        23    12   10.77      6.00      4.74      306.6      266.3 yes
1BSR_A        20     9   12.38      7.67      6.90      172.7      195.5 yes
3ly8_A         5    15   42.67      7.53      9.00      226.5      118.0 yes
1PP0_A        23    11   16.55      2.73      6.04      237.4      235.8 no
2J80_A         7    25   17.59      5.84      9.29      243.6      151.9 yes
3pbf_A         7    10   12.08      2.20      7.14      272.6      224.4 no
1WUV_A        15    26   29.86      5.04     12.47      269.1      235.2 yes
6tx0_B         4    15   44.13      5.73     14.00      325.5      159.5 no
```

Read down the two `sph` columns: on 6 of the 14 the **site** has more cavity than the
prediction, including the three largest site values in the table (14.00, 12.47, 9.29). On
`3pbf_A` and `1PP0_A` the model points at a location with almost no cavity at all (2.20, 2.73)
while the site has 7.14 and 6.04. Whatever is putting the rank-1 pocket where it goes, it is
not following local cavity volume.

The `dcc1` column is worth its own line: the rank-1 pocket is **8.95 to 44.13 A** from the site
centroid. These are not near misses. On more than half the chains the prediction is in a
different region of the protein entirely.

## 3. What this does to Phase 431's headline

Phase 431 reported that `crypt_apo` — Phase 300's apo voxel count at the site — separates hit
from miss on the clean 37 perfectly. That result must now be held much more loosely, and I
would rather say so here than let it stand as written:

| chain | Phase 300 voxel count | 432a alpha-sphere score at the site |
|---|---|---|
| 6tx0_B | 0 | **14.00** — the highest in the miss table |
| 1WUV_A | (no count) | 12.47 |
| 3ly8_A | 0 | 9.00 |
| 7o1i_A | 0 | 8.67 |
| 3pbf_A | 0 | 7.14 |

The two cavity instruments disagree on the same chains, and the voxel count's perfect
separation rests on **6 chains against 6** after 25 exclusions. Phase 423 already found that
`cavity416.py` is not a faithful fpocket reimplementation (rank-1 Jaccard 0.1934), so the two
measures are genuinely different instruments and this phase cannot say which is right. What it
can say is that a finding one of them contradicts on half its rows is a hypothesis, not a
result. `prereg432b.md` section 0 records it as such and tests it rather than assuming it.

## 4. What survives, and it is narrow

Across Phase 431's ten variables and Phase 432a's four tests, **no input-side structural
descriptor distinguishes the chains we miss from the chains we hit**: not chain length, site
size, site fraction, burial, radius of gyration, segment count, local packing or local cavity
volume. The only reliable separator remains the model's own output — `p_site_mean` 0.166
against 0.661, `rank_best` 32.5 against 1.

That is a genuinely informative negative. It means the deficit is **not** an unexploited input
feature and **not** a geometric property of cryptic sites that a better detector would catch.
It is in the learned map, which leaves the training signal and the training data, and
`prereg432b.md` tests the two cheap ways of changing the first.

## 5. A gate of mine that was arithmetically impossible

GATE D v1 required the rank-1 pocket to be within 8 A on "at least 20 of 23" hit chains. The
stored success@1 on the clean 37 is 0.4595 = **17/37**, so at most 17 hits can be carried by
rank 1 and the guess could never pass. The computation was right; my expectation was not —
the same failure mode as Phase 430's GATE C, where I wrote an expectation instead of reading
the artifact. The gate now asserts `near1 == round(s1 * 37)` and that every rank-1-correct
chain is a hit, both read from Phase 419's stored reference. It passes at 17, and the fact it
surfaced is worth keeping: **6 of the 23 hits are carried by rank 2 or 3, not rank 1.**
