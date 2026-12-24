# Phase 406 pre-registration — auditing the hit criterion every figure in this project rests on

Committed before anything is computed.

## 0. The defect

`phase327/pockets327.py` scores a predicted pocket by its distance to **one point**:

```python
def judge(r, pk):
    sc = r["cen"][r["y"]].mean(0)
    return [dict(dcc=float(np.linalg.norm(q["centre"] - sc)), overlap=bool(r["y"][q["idx"]].any()), ...) for q in pk]
```

`sc` is the arithmetic mean of the heavy-atom centroids of **all** labelled site residues, and `success@k` asks
whether any of the top k pockets has `dcc <= 8.0`. For a site with two separated lobes the mean lies between them,
potentially in solvent or in the protein core, touching neither lobe. A model that predicts a real sub-site
correctly is then scored a miss at any threshold, and no amount of improvement downstream can fix it.

In the limit this produces a chain that **cannot be hit by any pocket at all**: if `sc` is farther than 8 A from
every residue of its own site, then a pocket would have to sit off the site to score a hit.

This matters now because Phase 398 closed the pocket stage on the finding that the candidate pool contains no hit
at all for 35-37 of the 114 cryptic chains. If some share of those are multi-lobe sites judged against a centroid in
empty space, they are scoring failures rather than model failures, and Phase 398's conclusion — that any cryptic
improvement must come from the probabilities — needs qualifying.

## 1. What is measured

Per chain, from `p327_records.pkl` (groups `strict` 114, `test other` 166, `cv` 760), using `r["cen"]` and `r["y"]`:

- **Lobe decomposition.** Single-linkage clustering of the labelled site residues' centroids. Primary threshold
  **8.0 A**, with **6.0 A** and **10.0 A** reported as a sensitivity sweep. A conclusion that does not hold at all
  three is reported as threshold-dependent, not as a result.
- **Centroid displacement.** `min_i ||cen[i] - sc||` over site residues i — how far the scoring point sits from the
  nearest residue it is supposed to represent.
- **Unhittable chains.** Those whose displacement exceeds 8.0 A: hitting them requires a pocket centred off-site.

Four hit criteria, applied to the same pocket lists so they cannot diverge through the pockets:

| | criterion | definition |
|---|---|---|
| **A** | published | `dcc <= 8` to the single mean centroid |
| **B** | overlap | the pocket contains at least one site residue (already emitted as `overlap`) |
| **C** | overlap-3 | the pocket contains at least 3 site residues (already emitted as `n_site`) |
| **D** | nearest-lobe DCC | `dcc <= 8` to the **nearest lobe centroid**, lobes as decomposed above |

D is the principled repair: it is the published rule with the single-centroid assumption removed. B and C are
membership rules, immune to centroid geometry but blind to pocket size, so they are companions, not replacements.

## 2. The reproduction gate, and a gate on my own clustering

- **GATE R.** Criterion A, computed through this phase's code on the adopted configuration `("grow", 30, 12.0)` at
  depth 3, must reproduce the published figures at full stored precision: cryptic 114 success@3
  **0.6929824561403509** and success@1 **0.5**, CV 760 success@3 **0.6947368421052632** and success@1
  **0.5223684210526316**. Any mismatch means the comparison is between code versions, not criteria, and the phase
  stops.
- **GATE L.** On every chain whose site decomposes to **exactly one lobe**, criterion D must equal criterion A
  chain for chain, at every k. This is true by construction — one lobe means the lobe centroid *is* `sc` — so any
  difference is a bug in my clustering and not a finding. The phase stops if it fires.

## 3. Verdicts, with predictions stated before the numbers

- **V1 — does the defect exist, and how often?** Count multi-lobe sites and unhittable chains per population.
  *Prediction: the defect is real but uncommon — I expect unhittable chains at **2-8%** of each population, and I
  expect the cryptic 114 to be no worse than the others.*
- **V2 — how much does the criterion move the headline?** Report A, B, C, D on all four populations with paired
  protein bootstraps of D minus A. *Prediction: D > A, by **+0.01 to +0.05** on the cryptic 114 — larger than zero
  but small, since most sites should be single-lobed; and B > A by more than D does, because overlap also rewards
  large pockets.*
- **V3 — does the criterion change what was selected?** Re-run the CV grid and the Phase 327 guard under D and
  re-select. *Prediction: the selected configuration is unchanged* — Phase 398 found the grid flat and guard-bound.
- **V4 — does it change Phase 398's pool-exhaustion finding?** Recount, under D, the chains for which no pocket in
  the candidate pool is a hit at any depth. *Prediction: the count falls but stays large* — I expect roughly 35 to
  fall into the high 20s, leaving the conclusion standing in weakened form.
- **V5 — does any conclusion in `NULLS.md` reverse?** *Prediction: none.* If one does, the first hypothesis is a bug
  in this phase, not a discovery.

## 4. The decision rule, fixed before the numbers

The published primary metric is **not** replaced by this phase. Criterion D is adopted as a **reported companion**
to success@3, and only if GATE R and GATE L both pass and V1 finds a non-zero number of unhittable chains. If V1
finds none, the defect is theoretical here and the phase is written up as a negative result with no change to any
figure. If V2 shows D minus A clearing +0.02 with an interval excluding zero on the cryptic 114, then the published
0.693 and clean 0.622 are **understated by a measurement artefact** and must be annotated in place — but the
annotation reports both criteria side by side and never silently restates the headline under the new rule, because
no published work reports criterion D and it would not be comparable to anything.

Any difference between A and D that does not clear zero is reported as inconclusive, not as a correction.

## 5. Limits, stated up front

- This audits the **scoring rule**, not the labels. A site annotated as one site in CryptoBench stays one site here;
  lobe decomposition is a geometric statement about the labelled residues, not a claim that they are two sites.
- The lobe threshold is a free parameter. The sweep at 6/8/10 A is the whole defence against tuning it.
- No kernel is re-run and no model is retrained. Probabilities, pockets and labels are untouched; only the function
  that turns pockets into a hit changes.
- The cryptic instrument's own run variance is **0.0263** at rank 1 on the strict 114 (Phase 397), and the clean 37
  carries a 95% half-width of about 0.16. A criterion difference below those is not separable from noise, and will
  be reported as such rather than adopted.
- COACH420 and HOLO4K are out of scope: their published DCC is a different rule (4 A to a ligand centre of mass)
  and they are not in the records pickle.
