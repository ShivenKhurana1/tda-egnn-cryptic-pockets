# Phase 423a results — real fpocket as an external baseline

Pre-registered in `prereg423.md`. Kernel `blackpearls1/phase423a-fpocket-baseline`, 159.6 min on CPU,
**1040 chains, 0 failures**, both arms. Scored locally by `score423.py`; artifact
`out/phase423_scored.json`.

```
GATE I  PASSED -- micromamba 2.9.0, fpocket conda package sha256 matches the pin
GATE M  PASSED -- coordinate join: max matched |diff| 0.1994 A, 0 missing, 0 non-unique
GATE A2 PASSED -- the adopted configuration against the four published figures, from integer counts
```

## 1. What ran, and one thing I cannot settle

The package downloaded was verified by **sha256 `9b1d57152aa7...be5340`** against the pin for
conda-forge `fpocket 4.2.4` build `h6598606_0`, checked **before** installation. That hash is
authoritative for *which file ran*.

The binary's own startup banner prints **`:||: fpocket 4.0 :||:`**. I could not locate the banner
literal in `src/fpocket.c` on the upstream default branch, and the GitHub API returned nothing for the
tag list, so I cannot say whether 4.0 is a stale upstream string carried through the 4.x line or a
genuine mismatch between the package label and the built binary. **Stated, not resolved.** The
artifact's `fpocket_version` field is the conda label, not a measurement; `banner_note` records the
discrepancy beside it.

## 2. The headline: fpocket out-detects everything and converts almost none of it

CV 760, the selection instrument:

| generator | s1 | s3 | **pool reach** | **reach − s3** | pockets/chain | prec3 | shown3 |
|---|---|---|---|---|---|---|---|
| adopted stack | 0.5224 | **0.6947** | 0.7118 | **+0.017** | 3.03 | 0.3299 | 26.70 |
| P2Rank rescored | 0.4658 | 0.6053 | 0.6408 | +0.036 | 5.84 | 0.2160 | 35.08 |
| P2Rank raw | 0.3158 | 0.5197 | 0.6289 | +0.109 | 5.84 | 0.1944 | 34.83 |
| `cavity416.py` by nsph | 0.3224 | 0.5092 | 0.9250 | +0.416 | 36.72 | 0.1618 | 30.00 |
| **fpocket, chain** | 0.2039 | **0.3566** | **0.8342** | **+0.478** | 19.86 | 0.1323 | 38.35 |
| fpocket, whole entry | 0.1382 | 0.2776 | 0.8461 | +0.568 | 23.96 | 0.1139 | 34.29 |

**fpocket's pool reaches the site on 83.4% of CV chains — more than the shipped pipeline's 71.2% — and
its own ranking converts 35.7%.** A gap of 0.478 against the adopted configuration's 0.017. The site is
found and then buried under nineteen other pockets.

Against the adopted configuration the deficit is decisive on every instrument, paired:

> **[Noted by Phase 428]** The table below is correct as written. The *stored* `gained`/`lost`
> fields in `out/phase423_scored.json` are reversed with respect to their names, because
> `score423.py` passes the candidate to `mcnemar` first while `paired417.py` defines `gained`
> as "a missed, b found": stored `gained: 301` is the adopted configuration's wins. The p-value
> is symmetric and no conclusion here changes.

| population | fpocket | adopted | gained / lost | p |
|---|---|---|---|---|
| CV 760 | 0.3566 | 0.6947 | +44 / −301 | 3.2e-48 |
| strict 114 | 0.4474 | 0.6930 | +8 / −36 | 2.5e-05 |
| clean 37 | 0.4054 | 0.6216 | +2 / −10 | 0.0386 |
| test-other 166 | 0.3735 | 0.7771 | +8 / −75 | 9.1e-15 |

> **[Corrected by Phase 428]** The sentence below tests the wrong field. Phase 327's size limb is
> `res[c]["size"] <= 25`, the **mean top-3 pocket size** (`size3`), not `shown3`, the sum over the
> top three. On the correct field fpocket **passes** the size limb everywhere (CV `size3` 12.81,
> clean 37 10.85) and fails only on **precision**. `score423.py` and `phase423_scored.json`'s
> `guard.*.size_ok` carry the same defect. No Phase 423 verdict depends on the guard, so U1-U5 are
> unchanged; the claim below is not.

fpocket also fails **both** guard limbs on all four populations (CV: `shown3` 38.35 against 25,
`prec3` 0.1323 against the 0.3037 threshold).

## 3. Verdicts

- **U1 REFUTED.** I predicted fpocket's clean-37 s3 would land between P2Rank raw (0.4324) and the
  stack (0.6216), nearer P2Rank. It lands **below** P2Rank raw, at 0.4054.
- **U2 REFUTED, and in the opposite direction.** I predicted the whole deposited entry would beat the
  isolated chain, because neighbouring chains complete a pocket that looks shallow alone. Entry is
  **worse** on every population (CV 0.2776 vs 0.3566). Its reach is slightly *higher* (0.8461 vs
  0.8342), so the extra context does help detection — and then interface pockets crowd the ranking and
  push the chain's own cryptic site further down. Same mechanism as the headline, one level deeper.
- **U3 REFUTED, and this is the finding with the widest reach.** Mean rank-1 Jaccard between fpocket
  and `cavity416.py` is **0.1934 on CV** (median 0.0417; **48.7% of chains share no rank-1 residue at
  all**), 0.2801 on strict 114, 0.3349 on the clean 37. I predicted 0.3-0.7, "the same family but not
  the same implementation". It is further apart than that. See section 4.
- **U4 REFUTED.** I predicted `cavity416.py` ranked by its own sphere count would land within 0.08 of
  fpocket. The gap is **0.153** (0.5092 vs 0.3566) — and in my reimplementation's favour.
- **U5 HELD**, trivially: the reach-minus-s3 gap of 0.478 exceeds 0.0171 by a factor of 28.

## 4. What U3 and U4 together mean, stated against my own earlier phases

Phases 416-421 describe their generator as "fpocket-style alpha spheres". That description now needs
qualifying in two ways, and both qualifications are mine to make:

1. **`cavity416.py` is not a faithful reimplementation of fpocket.** At rank 1 the two agree on 19% of
   residues on CV and disagree completely on nearly half the chains. Phases 416-421 remain valid as
   what they measured -- a Delaunay alpha-sphere cavity family with a LIGSITE buriedness filter -- but
   none of their nulls can be read as "fpocket was tried and failed".
2. **Ranked by raw sphere count, that family beats real fpocket's own empirical Score by 0.153 on CV.**
   Not because the reimplementation is better engineered: fpocket's Score is a trained druggability
   score, built to rank *apparent, open* pockets, which is the one thing a cryptic site is not. Sphere
   count is a blunter statistic and, on this task, a better one. That is a specific, testable claim
   about fpocket's scoring function rather than about its detection, and fpocket's 0.8342 reach is the
   evidence that its detection is not the problem.

## 5. Two defects of mine that GATE M caught

**v1 of the scorer assumed the residue join was positional** -- that the kernel's written residues were
the records' residues in order. GATE M failed: **63 chains differ in residue count, and 131 more agree
in count but differ by 0.02-0.15 A**. The cause is the kernel driver's residue/atom rule, not fpocket:

- `chain_parse` keeps residues whose **name** is in the active residue map (standard residues, plus
  modified residues whose parent the file itself declares) and that have a CA; it does **not** require
  N or C. The driver required N, CA and C but accepted **any** residue name. So it keeps unmapped
  modified residues (59 chains, +1 or more) and drops residues missing a backbone N or C (4 chains).
- `chain_parse` reads `r["CA"]`, biopython's **selected** altloc; the driver read the first CA in
  `get_unpacked_list()`, which can be a different altloc. Hence the sub-0.15 A differences.

The fix is the join `prereg423.md` section 3 actually specified: the nearest record CA within
**0.2 A**, required unique. CA-CA spacing is ~3.8 A, so there is no ambiguity at that tolerance. This
is the same defect class as the `get_unpacked_list()` confound caught before the kernel ran -- the
earlier fix aligned the *atom* rule and I did not then check the *residue* rule.

Because the 63 count-divergent chains gave fpocket a slightly different protein than `cavity416.py`
saw, the artifact also carries a **tier-1 sensitivity** -- the 696 CV chains where the residue sets
match exactly:

| population | tier 1 | n | all tiers | n |
|---|---|---|---|---|
| CV | 0.3592 | 696 | 0.3566 | 760 |
| strict 114 | 0.4667 | 105 | 0.4474 | 114 |
| clean 37 | 0.4286 | 35 | 0.4054 | 37 |
| test-other 166 | 0.3766 | 154 | 0.3735 | 166 |

Every figure moves by less than 0.02 and no conclusion changes, so the divergence is recorded rather
than load-bearing.

## 6. Post-hoc arms, labelled as such

Neither was pre-registered.

- **`min_res = 3`** (requiring three mapped residues, matching the adopted `min_size`) changes CV s3 by
  0.0000 and the other populations by at most 0.027. The choice was immaterial.
- **A probability-weighted pocket centre**, as `p2rank_pockets` uses when rescoring, lifts CV from
  0.3566 to 0.4000 and test-other from 0.3735 to 0.4157 -- and moves **strict 114 and the clean 37 by
  exactly 0.0000**. The familiar shape: gains on the selection instrument, nothing on the cryptic
  chains. It is a hybrid, not fpocket, and is reported only to show that fpocket's deficit is not an
  artefact of how I placed its centres.

## 7. Limits

fpocket at its defaults throughout, as pinned; no parameter was tuned, and `prereg423.md` section 5
fixed that in advance so this is a baseline rather than a candidate. The DCC-to-site-mean-centroid
criterion is Phase 327's, with Phase 406's multi-lobe understatement applying here as everywhere (+0.061
on all 114, **+0.000 on the clean 37**). Nothing here is adoptable and nothing was adopted: fpocket is
a comparator, and the adopted configuration is unchanged.
