# Phase 385 — Phase 350's openability arms on cryptic chains, and on the homology-clean 37

Pre-registered in `prereg385.md` before any cryptic arm figure existed. All six hard gates passed.
**V1 no, V2 no, V3 not established, V4 no.** Phase 350's kill criterion survives on the population its
hypothesis was actually about.

## 1. Gates

```
GATE 1  elastic network vs phase350_gate0a.json, 1033 chains compared, mismatching 0
        max |d rho| 0.00e+00   max |d lam1| 0.00e+00   |d median rho| 0.00e+00            PASSED
GATE 2  fast cavity path vs Phase 283's reference path: 36/36 pockets identical            PASSED
GATE 3a pool/judge cross-path assertions held for all 114 strict chains                    PASSED
GATE 3b Phase 327 reference on strict 0.692982 vs published 0.6930                         PASSED
GATE 3c strict-only degenerate set ['2rfj_B'] as pre-specified, errors 0                   PASSED
GATE 4  strict share >= 3 distinct open_max 1.000 | median |rho(open_max,psum)| 0.455       ok
GATE 5  merge/pool/chain/arm_scores/guard character-identical to rank350.py                PASSED
```

G1 is bit-exact on every chain, so `hessian`, `modes`, `msf` and `burial` are Phase 350's own to the last
digit. G5 means the scoring is Phase 350's code, not a reimplementation of it. The rebuild took **2,216 s
for 114 chains and 1,427 pockets**, against the 30,173 s the full 874-chain build cost.

Not gated, and stated in `prereg385.md` §2 before the run: **the six published CV arm figures are not
reproduced**, because that needs the 8.4 h rebuild of the CV 760 and the clean/leaked question does not.

## 2. The strict readout, computed for the first time

Phase 350 never produced one: its protocol reports strict only for a selected arm, and no arm was selected.
Each arm against its own population's Phase 327 reference, paired within chain, 10,000 resamples, seed 0.

| arm | CV (published) | **strict 114** | **clean 37** | leaked 77 |
|---|---|---|---|---|
| reference | 0.695 | 0.693 | **0.622** | 0.727 |
| base (union pool, psum) | −0.008 | −0.018 [−0.079, +0.044] | −0.054 [−0.135, +0.000] | +0.000 |
| omax | −0.146 | −0.140 [−0.228, −0.053] | −0.108 [−0.270, +0.027] | −0.156 |
| oslope | −0.248 | −0.211 [−0.325, −0.096] | −0.108 [−0.297, +0.081] | −0.260 |
| hinge | −0.132 | −0.202 [−0.307, −0.096] | **−0.270 [−0.486, −0.054]** | −0.169 |
| pxo | −0.028 | −0.035 [−0.096, +0.018] | −0.054 [−0.135, +0.000] | −0.026 |
| pxoh | −0.023 | −0.009 [−0.079, +0.061] | **+0.000 [−0.108, +0.108]** | −0.013 |
| hinge_desc (diagnostic) | 0.122 abs | 0.263 abs | 0.270 abs | 0.260 abs |

**The cryptic population does not behave differently from the non-cryptic CV pool.** The arm ordering is the
same, the magnitudes are the same, and the best arm on the homology-clean 37 is `pxoh` at **exactly +0.000**
— a tie with the shipped configuration, not a gain. `hinge`, the arm with the best pocket-level AUC in
Phase 350, is the worst here: it loses 0.270 on the clean 37 with an interval that excludes zero.

## 3. The guard was void for the whole family, and not because of openability

Every arm fails the Phase 327 guard on every population — **including `base`, which uses no openability at
all.** The cause is the pool, not the hypothesis:

| | top-3 pocket size | top-3 precision | needs |
|---|---|---|---|
| Phase 327 reference, clean 37 | 10.7 | 0.264 | ≥ 0.234 → ok |
| every arm, clean 37 | 15.2 – 20.3 | 0.123 – 0.176 | ≥ 0.234 → **out** |

The Phase 337/338 union pool shows about twice as many residues per top-3 pocket as the shipped grouping and
its precision falls below 0.8 × p20 on that account. So V1 and V2 are doubly determined: the arms miss the
bar *and* sit outside the guard, and the guard half of that was already true of the pool before any arm
reordered it. Phase 350's own CV table shows the same thing — `base` is marked `guard out` there too.

## 4. V3: the one positive, and why it does not survive

`hinge` was the only arm whose raw clean-minus-leaked success@3 cleared zero, at −0.207 [−0.393, −0.018].
Two checks, both pre-registered as the way to read a positive at this size:

- **It largely restates a gap that is there without any arm.** The Phase 327 reference itself runs 0.622
  clean against 0.727 leaked. The arm-specific difference in differences is **−0.101 [−0.345, +0.153]**,
  not established.
- **Seven tests, one positive at 95%, is about what the null produces.** Holm over the seven
  clean-minus-leaked contrasts: `hinge` raw p 0.0364, **Holm 0.2548, does not survive**; nothing else is
  close.

So V3 is "not established", exactly as `prereg385.md` §4 said it would be at 37 against 77.

## 5. What this settles, and what it does not

**Settles.** Phase 350 killed a cryptic-site hypothesis on 760 non-cryptic pool chains. That kill now holds
on the 114 cryptic chains, and on the 37 homology-clean cryptic chains, with the same arm ordering and the
same magnitudes. Together with Phase 384 this closes all three physical descriptions **on homology-clean
cryptic chains specifically**: chemistry −0.028 [−0.083, +0.000], endpoint conformation +0.0366 [−0.0188,
+0.0959], elastic cost of opening +0.000 at best.

One detail that strengthens the clean-group reading: `2rfj_B`, the only chain whose spectrum is degenerate
and which therefore falls back to the reference ordering, is one of the four **leaked** strict chains. The
homology-clean 37 contain no such chain, so every one of them was genuinely reordered by every arm.

**Does not settle.** Nothing can be adopted on this evidence (`prereg385.md` §1): reading all six arms on
strict after they failed on CV is post-hoc, and a positive would have owed a fresh CV selection. The
published CV figures are unreproduced. And this cannot separate "openability does not help" from "this ENM
cannot represent the opening" — rigid-residue propagation at 1.5 Å RMSD with no sidechain rearrangement,
which `prereg350.md` already names as the main reason to expect a null.

## 6. A bug of mine, caught before the write-up

`arms385.py` first stored the Phase 327 reference under `res["base|{pop}"]`, which the arm *named* `base`
— the union pool ranked by summed probability, a different thing — then overwrote. The console output was
correct, because the reference printed before the overwrite, but the JSON artifact held the arm where it
claimed to hold the reference. Found when `did385.py` read back `base|strict` and printed the reference's
pocket size as 20.4 instead of 10.3. The reference is now keyed `ref|{pop}`, with a comment saying why, and
both scripts were re-run from scratch; every figure above comes from the corrected run.
