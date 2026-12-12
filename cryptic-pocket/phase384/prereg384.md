# Phase 384 pre-registration — re-read the two oracles on homology-clean chains

Committed before the Phase 312 dump was downloaded and before any oracle figure was recomputed.

## 0. Why these two and not something else

Phase 350's conclusion names the bars the project's physical-route nulls are judged against: *"chemistry by
Phase 341's ligand oracle at +0.000, endpoint conformation by Phase 312's holo oracle at +0.04 on
detection, and the elastic cost of opening by this phase."* Phase 383's recommendation against a conformer
run rests entirely on Phase 312's **+0.0424 [−0.0048, +0.0994]**.

Both oracles were computed before Phase 374 corrected the homology flags, and **neither has ever been read
on homology-clean chains**. Phase 374 showed that 4 of the 16 CryptoBench strictly-cryptic chains Phase 312
measures its ceiling on are leaked (`1bzj_A`, `2rfj_B`, `6n5j_B`, `7f2m_B`), and that 73 of 98 benchmark
cryptic chains are. Phases 377 and 378 showed what re-reading published figures on corrected flags can do:
the PocketMiner `[clean]` ROC fell 7 points and the benchmark cryptic `[clean]` figures rose 2.5 to 4.5.

If the ceiling is substantially higher on clean chains, Phase 383's recommendation is wrong and a conformer
run deserves GPU time. If it is lower or unchanged, four nulls keep their bar and the write-up can state it.

## 1. Arms

**Arm A — Phase 312, the conformation-sampling ceiling.** Refetch `phase312_holo_preds.pt` from
`blackpearls1/phase312-holo-oracle` (the only route; the summary JSON holds aggregates only). Recompute
per-chain protein AUC for all five states (`apo`, `apo_re`, `holo_struct`, `holo_3di`, `holo_all`) with the
same estimator Phase 312 used, then split `cryptic16` into **clean 12 / leaked 4** and `rest` (164) by
`cbtest_leak` from `phase374/out/phase374_homology.json`.

**Arm B — Phase 341, the ligand-complementarity oracle.** `p338_feats.pkl` was removed in the storage
cleanup, so rebuild it with `phase338/features338.py` from the Phase 379 records pickle, then re-run
`phase341/oracle341.py`'s primary with the strict population split clean / leaked. No GPU, no retraining.

## 2. Gates

- **G1 (A, hard)** the dump reproduces Phase 312's published aggregates to 1e-3: `cryptic16` apo 0.6496,
  `holo_struct` 0.6920, `holo_all` 0.7007, difference +0.0424; `rest` (n=164) apo 0.8931, `holo_struct`
  0.8995, difference +0.0064.
- **G2 (A, hard)** `apo_re` equals `apo` to the precision Phase 312 published (it reported them identical to
  13 decimals, with `apo_re_vs_apo_max_dp = 8.6e-07`). This is Phase 312's own recompute-path check and it
  confirms the dump is the one that produced the published numbers.
- **G3 (B, hard)** `features338.py` reproduces Phase 338's pool exactly: 1040 chains, **14,300** pockets,
  13.8 pockets per chain, pool existence strict 0.930 and cv 0.879.
- **G4 (B, hard)** `oracle341.py` reproduces Phase 341's published figures: CV baseline 0.695, primary
  (`A+LX`, gbm) 0.693, strict 0.699 against 0.699, and the harness check `A+LIG` minus `A` at about zero
  (+0.0013 logistic, +0.0026 gbm).
- **G5** clean membership comes from `phase374/out/phase374_homology.json` and
  `phase376/out/phase376_homology.json` through `phase377/homflags.py`, never a stored `clean` field.

A hard-gate failure is reported as a failure and no oracle figure is reported with it.

## 3. Statistics

Paired chain bootstrap, 10,000 draws, seed 0, one shared resample index per population, as in Phases
379-382. Phase 312's own intervals were over proteins, so this matches. Seed-level figures (8 seeds) are
reported beside the ensemble figures because Phase 312 reported both and `holo_struct_minus_apo_re` had
8 of 8 seeds winning.

**Power, stated before the numbers.** The clean cryptic group is **12 chains** and the leaked group is
**4**. A clean-versus-leaked contrast at 4 chains cannot establish anything, and I expect V3 to come back
"not established" whatever the data. The useful output of Arm A is the **clean level** and its interval, not
the contrast. Saying so in advance keeps a wide interval from being read as a finding later.

## 4. Verdicts, fixed before anything is computed

- **V1** *the conformation-sampling ceiling survives on clean chains* — yes iff `holo_struct` minus `apo` on
  the clean 12 is at least the published +0.0424 − 0.010.
- **V2** *the ligand oracle stays null on clean chains* — yes iff strict-clean `A+LX` minus baseline is
  below the +0.02 bar.
- **V3** *leakage inflated either oracle* — yes iff the clean-minus-leaked difference excludes zero.
  Pre-registered as near-certainly "not established" at 12 versus 4.
- **V4** *the corrected ceiling overturns Phase 383's recommendation* — yes iff clean-12 `holo_struct` minus
  `apo` is at least **+0.08** (about double the published value) with its interval excluding zero. This is
  the only verdict that changes what the project does next, and the threshold is set now so that a wide
  interval around a flattering point estimate cannot be read as a green light afterwards.

## 5. What this phase cannot do

It cannot re-read the third bar. Phase 350's openability arms were scored on the union pool with per-pocket
features, and re-reading them on clean chains would need `p350_feats` rebuilt as well; that is Arm B's
machinery pointed at a different phase and is out of scope here. It also cannot change either oracle's
*design*: Phase 312 remains a test-time structure substitution on an apo-trained model, and Phase 341
remains complementarity from residue-class composition and pocket volume. A clean re-read bounds what those
designs measured, not what a different design would.
