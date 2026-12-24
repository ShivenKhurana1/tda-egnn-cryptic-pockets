# Phase 400 results — the pin restores the published flags exactly

Pre-registered in `prereg400.md`; the kernel log is `phase400/out/log_400.txt`, the artifact
`phase400/out/phase400_mmseqs_pin.json`.

## Gates

```
GATE 1 PASSED: pool partition is 7,004 trained-on + 335 never trained on
GATE 3: PASSED                      (CV 760 = CryptoBench train + val, folds 181/193/191/195)
  latest from mmseqs.com, sha256 58eca354d7a71855 (not pinnable)
  r20    release 20-ae60e  sha256 170e3e73e73449c4  OK
  r19    release 19-ab57c  sha256 f085b64d1cf72e9c  OK
  latest reports version 79655858e784fa74dbf2ceea97910208720dbdee
  r20    reports version ae60ef6964f3de689139bcfe290d9fad18f70b06
  r19    reports version ab57c0b9cd8893f1063e391c94cc845a3179bab1
GATE 2: PASSED -- both pinned tarballs match their recorded sha256; all three report a version
input: 8319 sequences, md5 0c24272e7afa3ed49338017304a07a3e
```

`latest` reports **the same commit hash Phase 399 printed**, `79655858…`, so the control binary really is
Phase 399's binary. The two release binaries report their own tag commits.

## The answer

One fasta, md5 `0c24272e7afa3ed49338017304a07a3e`, clustered by three binaries:

| binary | clusters | a_csb | b_csb | a_cbtest | b_cbtest | strict16 | chains differing from Phase 374 |
|---|---|---|---|---|---|---|---|
| **Phase 374 (published)** | **7,512** | 82 | 73 | 49 | 26 | 4 | — |
| `latest` (master build) | 7,506 | 82 | 73 | 50 | 27 | 4 | **1** (`1evy_A`, both readings) |
| **`r20` = 20-ae60e** | **7,512** | 82 | 73 | 49 | 26 | 4 | **0** |
| `r19` = 19-ab57c | 7,512 | 82 | 73 | 49 | 26 | 4 | **0** |

**V1 (control) HELD.** `latest` still gives Phase 399's 7,506 and still flips `1evy_A`, so the input is
what it is believed to be and the comparison is between binaries.

**V2 REFUTED, in the useful direction.** I predicted a pinned release would give "neither 7,512 nor 7,506"
— a third commit, a third answer. Release 20-ae60e gives **exactly 7,512 clusters and zero chain-level
differences in all four flag sets**. Phase 374 was therefore running a binary that agrees with the release
line, and **pinning restores the published flags rather than perturbing them**. There is no offset to
document and no correction to issue.

**V3 inverted my concern.** Two releases four days apart give the *same* answer, chain for chain. The
instability Phase 399 measured is a property of the rolling master builds served by `mmseqs.com/latest`,
not of MMseqs2 releases.

**V4 recorded.** The input's md5 is `0c24272e7afa3ed49338017304a07a3e` for the 8,319 sequences in Phase
374's order (`POOL7004, EXTRA335, CBTRAIN, CBTEST, CSB`). No earlier phase recorded this, so for phases
before this one the input order is assumed, not proven, to have been identical.

## The pin

Per the decision rule in `prereg400.md` §3, which required the cryptic-side flags to be unchanged:
**pinned to release 20-ae60e** in all 21 builders that install mmseqs. The rule's fallback and its
"pin anyway and document the deltas" branch were not needed.

Foldseek, the same defect in another tool from the same host, is pinned alongside to release
**11-b853a93** in the three builders that use it (298, 315a, 342a). That release ships `sse41` rather than
`sse2`, so the `for flavour in ("avx2", "sse2")` fallback in 298 and 315a was changed to `sse41`; left
alone it would have 404'd on any non-AVX2 machine.

Published notebooks under `phaseNNN/NNN/` keep the unpinned URL. They are the record of what ran; the
builder is the instrument going forward. Rebuilding all 24 builders changed exactly one source line per
notebook — the URL — and the notebooks were then restored from git.

## What this does and does not fix

- Every homology flag in this repository was produced by an unpinned binary. This phase shows that for
  **Phase 374's input and settings** the release line reproduces those flags exactly, and that the pin
  will keep reproducing them. It does not re-run the other homology phases, whose inputs differ.
- `phase251_clean_centers.ipynb` has no builder, so its install line is unpinned and stays that way.
- Three other moving sources remain, found while surveying and deliberately not changed here: the
  COACH420 and HOLO4K chain lists are fetched from `p2rank-datasets/**master**` (Phases 387, 388, 389),
  the PocketMiner dataset from the `Mickdub/gvp` **`pocket_pred` branch** (8 builders), and micromamba
  from `micro.mamba.pm/.../**latest**` (Phases 278, 281). P2Rank itself is already pinned, at 2.5.1.

  > **Phase 401 correction.** The COACH420 and HOLO4K lists are no longer among these: all four fetch
  > lines are pinned to `p2rank-datasets` commit `0236ecb38cbb60b89849a1ea36fbd9ee93f3e906`. Both
  > lists are byte-identical at `master`, at that commit and at the single 2018 commit that
  > introduced them, and reproduce the published 420 / 4,009 counts, so the pin changed no figure.
  > Two moving sources remain: the `Mickdub/gvp` `pocket_pred` branch and `micro.mamba.pm/.../latest`.
  >
  > **Phase 402 correction.** The `Mickdub/gvp` `pocket_pred` branch is pinned too, in all eight
  > builders, to commit `187062df3c94127e991669768009141a08fd5d8b`: the ids array, the label
  > dictionary and the `apo-structures` listing are identical at the branch tip, at that commit and
  > at the single 2023 data commit, and reproduce the published 35 / 35 / 61 counts, so the pin
  > changed no figure. One moving source remains: `micro.mamba.pm/.../latest` (Phases 278, 281).
  >
  > **Phase 403 correction.** micromamba is pinned to 2.9.0 in Phases 278 and 281 — and unlike the
  > three pins above, this reference *had* moved: `latest` now serves 2.10.0-1 where Phase 281's log
  > recorded 2.9.0, so a rerun would not have reproduced the published environment. A sweep run
  > afterwards also found three moving sources none of these phases had named: UniRef50
  > (Phases 296, 314a, 324), BioLiP (Phases 342a, 351) and the OSF file links
  > (Phases 291, 294, 295, 308b). "One moving source remains" above was wrong.
