# Phase 425b results — the Boltz-2 MSA arms

Pre-registered in `prereg425.md`, amended in its **section 8** before this stage ran. Kernel
`blackpearls1/phase425b-boltz-msa`, **complete, 43.4 min**, boltz 2.2.1, Tesla T4, `--no_kernels`,
5 diffusion samples per arm, `--use_msa_server`. Scored by `score425b.py` and `vs383b.py`.

**This phase is not a null.** It is the first stage in this project to produce a large, directional,
control-beating movement toward the holo conformation. It is also the stage where the contamination
confound stops being a footnote and becomes the thing that decides what the numbers mean. Both
statements are in this document because both are true.

## 1. Gates

```
GATE I PASSED -- boltz 2.2.1                                    (kernel)
GATE A/B/L PASSED                                               (prep425.py, both input sets)
GATE S PASSED -- every sample carries one chain of exactly the record's residue count
GATE Q PASSED -- the apo baseline reproduces prep425's stored rmsd_all and rmsd_site
GATE G PASSED -- 383a and 425b agree on every chain's apo->holo site gap
pLDDT scale observed: ['0-100']
```

`kabsch` and `fit_site` are **lifted by text** from `score425.py` and `exec`'d, so the superposition
cannot drift between the two stages. GATE G is what makes 425b's `frac` and Phase 383a's `frac`
commensurable per chain rather than only in definition.

## 2. The measurement

| chain | arm | ligand | gap Å | best frac | median | worst | rand mean | spread | pLDDT site | pLDDT all | rmsd_all | dev from apo |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| 5tvi_V | B1 | — | 2.617 | +0.0359 | +0.0180 | −0.0504 | −0.0323 | 0.0420 | 91.3 | 93.2 | 1.53 | 0.412 |
| 5tvi_V | **B2** | DAO | 2.617 | **+0.7226** | +0.7068 | +0.6759 | −0.1896 | 0.1362 | 93.1 | 95.6 | 0.58 | 1.372 |
| 5b0e_B | **B1** | — | 2.705 | **+0.8969** | +0.8628 | +0.8529 | −0.3203 | 0.4536 | 97.8 | 94.5 | 0.56 | 2.326 |
| 5b0e_B | B2 | 4MX | 2.705 | +0.8537 | +0.8483 | +0.8262 | −0.3310 | 0.4613 | 98.8 | 97.2 | 0.54 | 2.376 |
| 3pbf_A | B1 | — | 1.880 | −0.4338 | −0.6081 | −0.6657 | −1.4126 | 1.1398 | 94.6 | 91.3 | 4.38 | 4.297 |
| 3pbf_A | B2 | MAN | 1.880 | −0.4691 | −0.5414 | −0.6017 | −1.3780 | 1.1244 | 96.5 | 96.1 | 4.30 | 4.223 |
| 3nx1_B | B1 | — | 2.248 | +0.5883 | +0.3543 | +0.1519 | −0.0204 | 0.1700 | 90.7 | 95.3 | 0.80 | 0.619 |
| 3nx1_B | **B2** | FER | 2.248 | **+0.8039** | +0.6642 | +0.6382 | −0.0380 | 0.2106 | 95.9 | 97.1 | 0.63 | 0.784 |
| *7o1i_A* | *B1* | *—* | *1.448* | *+0.5464* | *+0.3500* | *+0.1772* | *−0.5127* | *0.5035* | *93.5* | *94.5* | *1.68* | *1.855* |
| *7o1i_A* | *B2* | *VXZ* | *1.448* | *+0.4550* | *+0.1559* | *+0.1191* | *−0.4982* | *0.4995* | *95.2* | *94.6* | *1.64* | *1.822* |

Italic rows are the exploratory chain, excluded from every verdict (section 8).

## 3. Verdicts

| | statement | outcome |
|---|---|---|
| V1 | *withdrawn in section 8* | — |
| **V1b** | among chains where both arms clear the floor, B2's best frac exceeds B1's on at least half, by more than that chain's matched random control spread | **HELD, marginally** |
| **V2** | B2's frac exceeds 0.25 on at least two chains | **HELD** on best *and* median (3 of 4) |
| **V3** | B1's frac within [−0.10, +0.10] | **REFUTED** |
| **V4** | at least one chain fails the pLDDT floor | **REFUTED** |
| V5 | nothing adoptable, by construction | HELD |

**V1b held on exactly its threshold and one chain carries it.** All four chains qualified, and the
wins are `5tvi_V` (margin **+0.6867** against spread 0.1362) and `3nx1_B` (margin **+0.2155** against
spread **0.2106** — it clears by 0.0049). The other two are negative: `5b0e_B` −0.0432 and `3pbf_A`
−0.0352. Two of four is "at least half" as written, so V1b held; but a predicate that passes 2-of-4
with one win by five thousandths is reported here as **weak evidence of ligand conditioning, not a
demonstration of it**. 425a's V1 held on the letter and meant nothing; the lesson is not to grade this
one generously either.

**V4 is the stage's cleanest result.** Not one of the ten runs fell below the pLDDT floor — the site
range is **90.7 to 98.8**, against 43.9–88.6 at `msa: empty`, where five of eight were below 50.
425a's "not answerable offline" was the correct reading, and the MSA egress was the right call.

**V3 is refuted in a way that matters more than V1b.** B1 — sequence and MSA, **no ligand at all** —
closes **0.8969** of the site gap on `5b0e_B` and **0.5883** on `3nx1_B`. The prediction that the
no-ligand arm would sit near zero is wrong by a wide margin, and it reframes the whole stage: the
large effect here is not ligand conditioning. It is a co-folding model reaching a near-holo
conformation from sequence alone.

## 4. Against the ENM, on the same chains

Every chain run here is a row of Phase 383a, and `frac` is defined identically in both, so this is a
per-chain comparison rather than one against clean-12 medians.

| chain | gap Å | n_site | ENM best (of 80) | ENM ceiling | ENM random | B1 best (of 5) | B2 best (of 5) |
|---|---|---|---|---|---|---|---|
| 5tvi_V | 2.617 | 16 | 0.0481 | 0.0548 | 0.0547 | 0.0359 | **0.7226** |
| 5b0e_B | 2.705 | 12 | 0.0236 | 0.0350 | 0.0368 | **0.8969** | 0.8537 |
| 3pbf_A | 1.880 | 6 | 0.0257 | 0.0379 | 0.0719 | −0.4338 | −0.4691 |
| 3nx1_B | 2.248 | 10 | 0.0923 | 0.0256 | 0.0349 | 0.5883 | **0.8039** |
| *7o1i_A* | *1.448* | *3* | *0.2140* | *−0.0599* | *0.1858* | *0.5464* | *0.4550* |

B1 beats the ENM's best-of-80 on 2 of 4; B2 on 3 of 4, and where it wins it wins by **9× to 36×**.
Phase 383a closed the ENM route because its best-of-80 margin over random was +0.0141 with
p = 0.1549. On these four chains a best-of-5 co-folding prediction is in a different regime entirely.

**Every random control is negative** (−0.02 to −1.41). Unlike 425a, where six of eight rows sat within
0.6 of a matched random displacement and three were worse than it, these displacements are
*directional*: the model moves the site toward holo, not merely away from apo.

## 5. What this does not establish, stated before any reading of it as progress

**The contamination confound is now load-bearing.** In 425a it was inert, because the predictions were
too poor for recall to explain them. Here they are competent, and `scope424.md` established that
**all four pre-registered holo structures were released before Boltz-2's 2023-06-01 training cutoff**.
A model that has seen `5b09_A` predicting a conformation 0.897 of the way from `5b0e_B` to `5b09_A`,
with no ligand supplied, is exactly what recall looks like. Nothing in this stage separates recall
from generalisation, and no gate added here could have.

**The one chain outside the cutoff does not settle it either.** `7o1i_A` gives B1 +0.5464 and B2
+0.4550 — but its own control spread is 0.5035, so B1 exceeds it by 0.043 and B2 falls below it; its
site is **3 residues**, so the RMSD over it is noisy; and its gap is 1.448 Å, the second smallest in
the population. It is one chain, chosen for a property the others lack. It is consistent with the
contaminated chains' behaviour and it is not evidence for it.

> **[Corrected by Phase 426]** `7o1i_A` is **not outside the cutoff** in the sense that matters, and
> calling it "the one chain where a result is not confounded by recall" was wrong. Its entry postdates
> the cutoff; its *protein* does not. UniProt **O53872** has 8 pre-cutoff entries carrying a non-trivial
> ligand (`4B3I`, `4B3J`, `7O1L`, `7O4R`, `7O4S`, `7O4T`, `7O4U`, `7O4V`), one of them released the same
> day as the apo structure. **This stage therefore contains no uncontaminated chain at all.** Its figures
> stand; the claim made about them does not. See `phase426/scope426.md` section 0.

**High confidence does not mean a right answer.** `3pbf_A` is wrong in both arms — frac −0.43 and
−0.47, `rmsd_all` 4.3 Å, a 4.2 Å displacement from the apo crystal in the wrong direction — at site
pLDDT **94.6 and 96.5**. pLDDT does not flag it. Any pipeline built on this would need a filter that
pLDDT cannot provide.

**And `frac` is not the project's metric.** It measures how much of the apo→holo *site RMSD* gap a
conformer closes. It says nothing about whether the pocket stage would then detect and rank that
pocket. The two have never been measured end to end.

## 6. Measurements, now that they exist

**W5 is refuted.** `scope424.md` section 7 predicted 726 residues would not fit a T4. It fits:
**14,649 MiB peak of 15,360 available (95.4%)**, 900.4 s for B1 and 835.7 s for B2, five samples each.
That is a measured answer where the scope had none, and it means the full Phase 383a population is
reachable on this hardware without sharding.

Per-arm cost on the four probe chains is **78–110 s** at 90–165 residues (`5tvi_V|B1`'s 198.6 s
includes the first MSA-server round trip and the model download). Peak memory 3.1–7.2 GiB. Both
425a defects are fixed: peak memory is sampled from `nvidia-smi` during each prediction, and the
artifact is written after every completed run.

## 7. One quantity the amendment left open

Section 8 required B2's margin to exceed "that chain's matched random control spread" without
defining the spread numerically. `score425b.py` fixes it as **max − min over the five control seeds at
that chain's B2 displacement magnitude**, recorded per chain as `spread` and stated in the artifact's
`spread_definition`. It was fixed in code before any number was read, and it is the stricter of the
plausible readings — a standard deviation would have been roughly half as large and would have let
`5b0e_B` and `3pbf_A` fail by less.

## 8. Where this leaves the route

The question the probe was authorised to answer — *can a co-folding model place the open state when
handed the ligand* — has a partial answer: **it reaches a near-holo conformation on 3 of 4 chains, but
mostly without needing the ligand.** The ligand's own contribution is weak (V1b, 2 of 4, one win by
0.005) and on the single uncontaminated chain it is negative.

So the live hypothesis is no longer B2. It is **B1**: sequence and MSA alone. And B1's value cannot be
read off contaminated chains, which makes `scope424.md` section 10 item 1 — a cryptic population whose
holo entries were released after mid-2023 — not a thing worth scoping but **the blocking prerequisite
for reading any of this**. That build serves every sequence-trained model this project might test, not
only Boltz-2.

Nothing is adopted. The shipped pipeline is unchanged.
