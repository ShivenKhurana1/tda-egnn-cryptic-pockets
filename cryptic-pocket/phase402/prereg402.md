# Phase 402 pre-registration — pinning the PocketMiner dataset branch

Written before any file was fetched or counted. Phase 400 pinned the binary that decides homology;
Phase 401 pinned the benchmark chain lists; this pins **the labels themselves**.

## 0. The defect, and why it is the worst of the three

Eight builders read PocketMiner's held-out test set from a moving **branch**, in two ways each:

    BASE = "https://raw.githubusercontent.com/Mickdub/gvp/pocket_pred/data/pm-dataset"
    api  = "https://api.github.com/repos/Mickdub/gvp/contents/data/pm-dataset/apo-structures?ref=pocket_pred"

Builders: `phase277/build_nb277a.py`, `phase277/build_nb277c.py`, their two copies under
`phase277/results/`, `phase280/build_nb280a.py`, `phase311/build_nb311.py`,
`phase321/build_nb321e.py`, `phase376/build_nb376.py`.

Three things come from that branch: `test_apo_ids_with_chainids.npy` (which chains are evaluated),
`test_label_dictionary.npy` (**the per-residue labels those chains are scored against**), and
`apo-structures/` (the structures, enumerated by a directory listing). A change to the chain lists
in Phase 401 would have changed what is scored; a change here would change **what counts as right**.

## 1. What the published runs recorded

From `phase277/results/phase277a-pocketminer-featurize.log`:

    test proteins: 35  |  label dict entries: 35
    apo-structures files available: 61
    resolved and fetched 35/35 structures

and downstream, in Phases 280 and 376: `PocketMiner test sequences: 35`. These are the
reproduction target.

## 2. Candidate pin

Survey of `Mickdub/gvp` before writing this file (GitHub API, commits by path on `pocket_pred`):

  * `data/pm-dataset/test_apo_ids_with_chainids.npy` — **1** commit, `4e277120df44`, 2023-07-17.
  * `data/pm-dataset/test_label_dictionary.npy` — **1** commit, `4e277120df44`, 2023-07-17.
  * `data/pm-dataset/apo-structures` — **1** commit, `4e277120df44`, 2023-07-17.
  * `pocket_pred` HEAD — `187062df3c94127e991669768009141a08fd5d8b`, 2023-07-21,
    "updated README to reflect training data upload".

**Pin to `187062df3c94127e991669768009141a08fd5d8b`**, the branch tip every run read, not to the
2023-07-17 data commit — same reasoning as Phase 401, if V1 holds.

## 3. Verdicts, with predictions stated first

* **V1 — content identity.** sha256 of both `.npy` files at `pocket_pred`, at `187062df` and at
  `4e277120`. *Prediction: byte-identical at all three.*
* **V2 — reproduction of §1.** 35 ids, 61 files in `apo-structures` at all three refs with identical
  names, and 35/35 resolved by the `match_file` logic lifted out of `build_nb277a.py`.
  *Prediction: all four hold.*
* **V3 — provenance no phase stored.** sha256 of each array and md5 of the sorted
  `apo-structures` listing. *No prediction; this is the missing provenance.*
* **V4 — why 61 files for 35 chains.** *Prediction: the 35 resolved files are a strict subset of the
  61, and the other 26 are never read by any builder.*

## 4. How the label dictionary will be read — it will NOT be unpickled

`test_label_dictionary.npy` is a 0-d object array; the builders load it with `allow_pickle=True`,
which **executes** the pickle. It is downloaded data, so this phase will not do that locally.
Instead the key set will be recovered with `pickletools.genops`, which walks the opcode stream
without executing it, and compared against the ids array. If the opcode walk cannot be made to yield
a defensible key set, the count is reported as *not established locally* and only the sha256 stands —
it will not be asserted from the published log and presented as a measurement.

The ids array is a plain string array and will be loaded with `allow_pickle=False`.

## 5. Decision rule, fixed before the numbers

Pin all eight builders — both the raw `BASE` and the `?ref=` listing URL in each — to
`187062df3c94127e991669768009141a08fd5d8b` **if** V1 and V2 both hold.

* If V1 holds but V2 fails, the dataset moved before the published runs read it: pin anyway, and
  record the delta as a correction against Phases 277a/277c/280a/311/321e/376.
* If V1 fails, do not pin to that SHA; report and stop.

Published notebooks are the record of what ran and are **not** rewritten (Phase 400 convention).

## 6. Limits, stated now

* This pins forward only, as in Phases 400 and 401.
* The prose in the docstrings that says "pocket_pred branch" is left as prose; only fetch URLs change.
* After this phase the only moving source left in the repository is micromamba from
  `micro.mamba.pm/.../latest` (Phases 278, 281).
