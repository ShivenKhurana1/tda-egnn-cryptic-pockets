# Phase 401 pre-registration — pinning the COACH420 and HOLO4K chain lists

Written before any file was fetched or counted. Phase 400 pinned the *binary* that decides homology;
this pins the *lists that decide what is scored*.

## 0. The defect

Four builder lines fetch the benchmark chain lists from a moving branch:

    phase387/build_nb387.py:100   coach420.ds   from p2rank-datasets/**master**
    phase388/build_nb388.py:148   coach420.ds   from master
    phase388/build_nb388.py:167   holo4k.ds     from master
    phase389/build_nb389.py:120   coach420.ds   from master

`master` is a moving reference. If the lists change, every COACH420 and HOLO4K figure in this
repository silently becomes a figure about a different set of chains — and unlike a clustering
binary, nothing downstream would flag it, because the counts are printed but never asserted.

Phase 400 named this "arguably worse than a binary: it's the definition of what is being scored."

## 1. What the published runs recorded

Phases 387, 388 and 389 all printed, and their logs preserve:

    COACH420 entries: 420          (and: COACH420 sequences recovered: 420 of 420)
    HOLO4K entries in the .ds file: 4009  (unique PDB ids: 4009)

Those three numbers are the only record of the lists those runs actually read. They are the
reproduction target.

## 2. Candidate pin

Survey of `rdk/p2rank-datasets` before writing this file (GitHub API, commits by path):

  * `coach420.ds` — touched by exactly **one** commit, `e25657650e9f`, 2018-05-18.
  * `holo4k.ds`  — touched by exactly **one** commit, `e25657650e9f`, 2018-05-18.
  * `master` HEAD — `0236ecb38cbb60b89849a1ea36fbd9ee93f3e906`, 2024-11-08, "Update README.md".

Master has not moved since 2024-11-08, so it is the tree every one of this repository's runs read.
**Pin to `0236ecb38cbb60b89849a1ea36fbd9ee93f3e906`**, not to the 2018 file-introducing commit:
the goal is to freeze what actually ran, and the two give identical file content if V1 holds.

## 3. Verdicts, with predictions stated first

* **V1 — content identity.** Fetch each list at `master`, at `0236ecb3`, and at `e2565765`.
  *Prediction: byte-identical in all three, since one 2018 commit is the whole history.*
* **V2 — count reproduction.** Parse each with the exact `parse_ds` from `build_nb387.py` and
  compare against §1. *Prediction: 420 / 4009 / 4009 unique, matching exactly.*
* **V3 — record what no phase stored.** sha256 of each raw file and md5 of the parsed
  `(pdb, chain)` list. *No prediction; this is the missing provenance.*
* **V4 — chain granularity.** How many COACH420 and HOLO4K entries carry a chain letter.
  *Prediction: COACH420 entries carry one; HOLO4K entries do not.*

## 4. Decision rule, fixed before the numbers

Pin all four lines to `0236ecb38cbb60b89849a1ea36fbd9ee93f3e906` **if** V1 and V2 both hold.

* If V1 holds but V2 fails, the lists moved before the published runs read them: pin anyway, and
  record the count delta as a correction against Phases 387/388/389, not as a pin side-effect.
* If V1 fails (the pinned SHA and today's master disagree), do not pin to it; report and stop.

Published notebooks under `phase387/387/`, `phase388/388/`, `phase389/389/` are the record of what
ran and are **not** rewritten, matching the Phase 400 convention.

## 5. Limits, stated now

* This pins forward only. It does not prove any earlier run read this content — it proves only that
  the content is reachable at a fixed SHA and reproduces the counts those runs printed.
* `archived scripts/phase53_scaled3_coach420.ipynb` fetches `coach420.ds` from master too and is the
  original source the Phase 236/244-254/263/266b/270-274/317b builders inherit by splicing. It has
  no builder, so it is left alone, as `phase251_clean_centers.ipynb` was in Phase 400.
* Still unpinned after this phase: the `Mickdub/gvp` `pocket_pred` branch (8 builders) and
  `micro.mamba.pm/.../latest` (Phases 278, 281).
