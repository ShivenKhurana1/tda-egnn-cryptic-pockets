# Phase 423 pre-registration — real fpocket as an external baseline, and as a check on `cavity416.py`

Written before any fpocket pocket is computed.

## 0. Why this, and what prompted it

Asked to use the available research skills, I checked what each could actually do here. The one that
matches this problem is `full_protein_analysis`, whose fifth step is **`run_fpocket`**. It cannot run:
it needs an SCP Hub API key this machine does not have, and it would send structures to a third-party
endpoint. But it named the right gap, so the gap is what this phase closes, using the project's own
pinning practice instead of someone else's endpoint.

Two things are missing from this project and both are fpocket-shaped.

**1. The comparator set has one external baseline.** Every figure outside this repo is P2Rank (2.5.1,
Phases 226/313/325/347) and the Phase 395 benchmark carries P2Rank raw and P2Rank rescored and nothing
else. fpocket is the standard geometric baseline in the pocket-prediction literature and the direct
ancestor of the alpha-sphere family. Reporting a cryptic-pocket result without it is a real hole.

**2. Five phases rest on a reimplementation that was never checked against the original.**
`phase416/cavity416.py` is **my** from-scratch alpha-sphere detector: Delaunay on heavy atoms,
circumradius window `[3.4, 6.2]`, a LIGSITE-style buriedness filter at `nb >= 55` within 8 Å,
single-linkage clustering, then the *m* nearest residue centroids. Phases 416, 417, 419, 420 and 421 all
take it as given. Phase 420 found its best `R_MIN` sits exactly on fpocket's published 3.4 Å, which is
suggestive, but **no output of `cavity416.py` has ever been compared with an output of fpocket**. If the
two diverge materially, those five phases describe my approximation rather than the geometric family
they claim to describe.

## 1. The instrument, pinned

fpocket **4.2.4**, conda-forge, linux-64, build `h6598606_0`, sha256
`9b1d57152aa7caa33e2140d32850dd67494759bd2ebe24fa02f1a95652be5340`, installed with the micromamba
**2.9.0** already pinned by Phase 403 (sha256 `8761c382127e6363bd9e0a2451aa3ef90d071a79133f736e2f759a3bf13040dd`).
Default parameters throughout: no tuning, since the point is the reference implementation's own behaviour.
Structures come from RCSB as `https://files.rcsb.org/download/<id>.cif.gz`, the same source Phase 325 used.

## 2. Arms

All 1040 chains (CV 760, strict 114, test-other 166; the clean 37 is a subset of the strict 114), each
identified by a 4-character PDB id and a chain, verified unique.

- **FP-chain** — fpocket on the isolated apo chain. This is the input `cavity416.py` sees, so it is the
  arm that bears on the reimplementation question.
- **FP-entry** — fpocket on the whole deposited entry, then pockets restricted to the chain. This is how
  P2Rank was run in Phase 325, so it is the arm comparable with the existing external baseline.

Running both is the point: the two external baselines currently differ in this respect, and leaving the
difference uncontrolled would confound any comparison between them.

## 3. How a pocket becomes a residue set, and the gate that makes it sound

The records carry per-residue heavy-atom coordinates (`r["per"]`) but **no residue numbering**, so
fpocket's residue labels cannot be joined on. Each pocket is instead mapped by **coordinate match**: every
atom of `pocket<i>_atm.pdb` is matched to its nearest heavy atom in the record, and the owning residue is
taken from that.

- **GATE M** — every matched fpocket atom must lie within **0.01 A** of a record atom. Both come from the
  same deposited file, so a larger distance means the chain, the entry or the atom selection is not the one
  the record was built from, and the join is wrong. A chain failing GATE M is reported, not silently dropped.

Pockets keep fpocket's own rank order (its score, descending, as `*_info.txt` gives it). Nothing is
re-ranked: a baseline re-ranked by our model would not be a baseline.

## 4. Gates

- **GATE M** as above.
- **GATE A2** — the adopted configuration reproduces the four published figures (528/760, 79/114, 23/37,
  129/166) from integer counts, scored by the same `judge`/`summarise` path, so fpocket is read on the
  same instrument.
- **GATE P2** — the stored P2Rank figures in `phase395_nse.json` reproduce from the records' `p2r`/`p2k`
  fields, so the existing external baseline and the new one are read the same way.
- **GATE I** — the installed binary reports version 4.2.4 and the downloaded package's sha256 matches the
  pin above, asserted in the kernel before any structure is processed.

## 5. Decision rule

fpocket is a **baseline**, not a candidate: nothing here is adoptable and no arm can change the shipped
configuration. What this phase can change is the reported comparator table, and whether five phases'
geometric conclusions stand.

For the reimplementation question, fixed before looking:

- **concordance** — mean Jaccard between the residue sets of fpocket's rank-1 pocket and `cavity416.py`'s
  rank-1 cavity at the Phase 416 configuration (`b55_l3_m9_s4`), per chain, on the clean 37 and the CV 760.
- **agreement on the metric** — |success@3(FP-chain) - success@3(cavity416 ranked by nsph)| on the CV.
  Both order pockets by their own geometric score, so this compares like with like.

## 6. Verdicts, predicted before running

- **U1** — fpocket's success@3 on the clean 37 lands **between P2Rank's 0.4865 and the stack's 0.6216**,
  nearer P2Rank. A geometric detector on a closed apo pocket should struggle for the reason Phase 383a
  measured directly: the pocket is not open in the input.
- **U2** — **FP-entry beats FP-chain** on all four populations, because neighbouring chains bury surface
  that would otherwise read as shallow, and buriedness is what both detectors threshold on.
- **U3** — rank-1 Jaccard against `cavity416.py` is **above 0.3 and below 0.7**: the same family, not the
  same implementation. Below 0.3 would mean Phases 416-421 do not describe fpocket's family at all.
- **U4** — `cavity416.py` ranked by `nsph` (CV success@3 0.5224, Phase 419's G1) comes out **within 0.08**
  of FP-chain. G1 is the arm that uses only geometry to rank, as fpocket does.
- **U5** — fpocket's own pool reach at depth 3 exceeds its success@3 by more than the adopted
  configuration's 0.0171 on CV, because fpocket emits many more pockets than three.

## 7. Limits

fpocket is run at its defaults on deposited apo structures; a tuned fpocket is not tested and a tuned
baseline is not what a baseline is for. `cavity416.py` ignores element-specific van der Waals radii while
fpocket does not, so a divergence has at least that known cause among others, and this phase does not
separate them. And the DCC <= 8 A criterion is this project's, not fpocket's paper's, so the figures here
are comparable within this repo and to nothing outside it.
