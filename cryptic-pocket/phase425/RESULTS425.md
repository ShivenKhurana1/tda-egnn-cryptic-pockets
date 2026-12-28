# Phase 425a results — the Boltz-2 ligand-conditioning mechanism probe

Pre-registered in `prereg425.md`. Kernel `blackpearls1/phase425a-boltz-probe`, **12.6 min on one T4**,
8 runs (4 chains x 2 arms) x 5 diffusion samples, boltz **2.2.1**, `--no_kernels`, `msa: empty`.
Artifacts `out/phase425a_boltz.json`, `out/phase425_scored.json`.

```
GATE A PASSED -- the apo parse reproduces the Phase 327 records          (prep425.py)
GATE B PASSED -- n, n_map, rmsd_all, rmsd_site against Phase 384's rows   (prep425.py)
GATE L PASSED -- a non-aid ligand within 5 A of a site residue, 4 chains  (prep425.py)
GATE I PASSED -- boltz 2.2.1                                             (kernel)
GATE S PASSED -- every sample carries one chain of exactly the record's residue count
GATE Q PASSED -- the apo baseline reproduces prep425's stored rmsd_all and rmsd_site
```

## 1. The answer: not answerable offline

`frac` = fraction of the apo-to-holo **site** gap closed, same superposition as Phase 383a (ENM 0.064,
random 0.036). `rand` is a post-hoc random displacement of the **same magnitude** as the prediction's
own deviation from apo, best of five seeds.

| chain | arm | ligand | gap Å | best | median | **rand** | pLDDT site | rmsd_all Å |
|---|---|---|---|---|---|---|---|---|
| 5tvi_V | P0 | — | 2.617 | **+0.0513** | +0.0333 | −0.0282 | **88.6** | **1.55** |
| 5tvi_V | PL | DAO | 2.617 | −2.6833 | −2.7295 | −2.7948 | 65.1 | 10.95 |
| 5b0e_B | P0 | — | 2.705 | −0.3854 | −0.5022 | −0.5623 | 46.6 | 4.14 |
| 5b0e_B | PL | 4MX | 2.705 | +0.3678 | −0.5328 | −0.5093 | 67.2 | 3.80 |
| 3pbf_A | P0 | — | 1.880 | −4.4073 | −4.7762 | −4.7783 | 45.2 | 15.43 |
| 3pbf_A | PL | MAN | 1.880 | −3.8944 | −4.6692 | −4.1135 | 46.3 | 13.61 |
| 3nx1_B | P0 | — | 2.248 | −4.6827 | −5.1211 | −5.6271 | 43.9 | 15.27 |
| 3nx1_B | PL | FER | 2.248 | −4.1137 | −5.1047 | −5.0568 | 45.8 | 14.03 |

**Five of the eight runs fail the pre-registered pLDDT floor of 50**, and the two largest chains are
globally wrong — `rmsd_all` 13.6-15.4 Å, i.e. not the right fold at all. For those rows `frac` of −4
measures distance from holo, not direction, and says nothing about ligand conditioning.

`prereg425.md` section 6 fixed what to do in this case before the numbers existed: **both arms below the
floor → not answerable offline, and the MSA-server egress decision goes to the user.** That is the
outcome on 3pbf_A and 3nx1_B, and the result for the phase.

## 2. The one chain where the pair is valid, and it goes the wrong way

**5tvi_V is the only chain with both arms above the floor.** Its P0 prediction is good — `rmsd_all`
1.55 Å, pLDDT 91.8 — and it closes **+0.0513** of the site gap, modestly better than a random
displacement of the same size (−0.0282) and of the same order as the ENM's 0.064.

Handed the ligand, the same chain collapses: `rmsd_all` **10.95 Å**, pLDDT 70.4, `frac` **−2.6833**.
Adding a 14-atom fatty acid (DAO) to a single-sequence input did not open the cryptic site; it destroyed
the fold. On the one chain where the protein was predicted competently, **ligand conditioning made it
dramatically worse.**

## 3. V1 held on the letter and is meaningless — stated rather than banked

**V1 "PL beats P0 on at least 3 of 4 chains" HELD**, and I am reporting it as an artifact, not a result:

| chain | P0 | PL | diff |
|---|---|---|---|
| 5tvi_V | +0.0513 | −2.6833 | **−2.7346** |
| 5b0e_B | −0.3854 | +0.3678 | +0.7532 |
| 3pbf_A | −4.4073 | −3.8944 | +0.5130 |
| 3nx1_B | −4.6827 | −4.1137 | +0.5690 |

The three "wins" are all on chains where **both** predictions are wrong, and amount to being less wrong
— −4.41 to −3.89 is not a pocket opening. The one chain where the structure is right is the one PL
loses, by 2.73. A predicate counted over chains cannot tell those apart, which is the defect in how I
wrote V1, not a finding about Boltz-2. Same class as the G3 "cryptic gain" retracted in Phase 419.

**V2 REFUTED.** No valid chain reaches +0.25. The only row above it is `5b0e_B|PL` at +0.368 — **best of
five samples with a median of −0.5328**, and its P0 partner is below the floor, so the pair is not
readable. One lucky draw out of five, on an arm whose own median is indistinguishable from random
(−0.533 against −0.509).

**V3 REFUTED**, though not in the way the prediction imagined: P0's `frac` is inside [−0.10, +0.10] only
for 5tvi_V. The others are −0.39 to −4.68 — again because the fold is wrong, not because the model moved
the site in the wrong direction.

**V4 HELD**, emphatically: 5 of 8 runs below the floor.

**V5 HELD** by construction. Nothing here is adoptable and the shipped configuration is untouched.

## 4. The random control, and why it is the load-bearing column

Not pre-registered; added post-hoc on Phase 415's lesson that a displacement closing part of a gap must
be judged against a random displacement of the **same magnitude**, or the number measures motion rather
than direction. Six of eight rows sit within 0.6 of their matched random control, and three are *worse*
than it. The two exceptions are `5tvi_V|P0` (+0.051 vs −0.028) and `5b0e_B|PL`'s single best sample.
**Boltz-2 at `msa: empty` is not directionally better than random motion of the same size on seven of
these eight runs.**

## 5. What this does and does not establish

It does **not** test ligand conditioning under competent prediction. Boltz's documentation calls
`msa: empty` "not recommended, as it reduces accuracy", `prereg425.md` section 2 said so before the run,
and the pLDDT column is that warning being right. With MSAs these four folds would very likely be
predicted well — all four holo structures are inside Boltz-2's 2023-06-01 training cutoff — and only
then would the PL−P0 contrast mean anything.

The contamination from `scope424.md` still attaches to every number above: **all four holo structures
are in Boltz-2's training set**, so any success here would have been consistent with recall. That did
not become the limiting problem, because the model did not get far enough for recall to be the
explanation.

Two useful by-products, both measurements rather than estimates:

- **Runtime on a T4 with `--no_kernels`:** 70-137 s per arm for 90-165 residues, 5 diffusion samples.
  12.6 min for the whole probe. A four-chain MSA run is therefore cheap; the cost would be the MSA
  server, not the GPU.
- **Peak GPU memory was NOT measured.** `torch.cuda.max_memory_allocated()` reported nothing because
  `boltz` ran in a subprocess with its own CUDA context, so my parent-process probe saw zero and the
  table prints −1.00 GiB. W5 — whether 726 residues fits a T4 — remains untested; that chain was never
  run.

## 6. Limits

Four chains, one MSA setting, one model, five samples, one seed per sample set. `--no_kernels` was
passed because the T4 is pre-Ampere; Boltz's troubleshooting names that fallback for old GPUs and
describes the cost only as "slightly lower performance", so every null here carries that unquantified
caveat. Nothing here touches whether a reached conformation converts into success@3, which Phase 383a
measured at +0.000.
