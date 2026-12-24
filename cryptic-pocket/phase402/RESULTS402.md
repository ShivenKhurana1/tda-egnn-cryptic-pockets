# Phase 402 results — the PocketMiner dataset is pinned

Pre-registered in `prereg402.md` (commit `bf29fc1`) before anything was fetched. Pinned in `3494e2e`.

## What was wrong

Eight builders read PocketMiner's held-out test set from a moving **branch**, in two ways each — a
raw-file prefix and a directory listing:

    BASE = ".../Mickdub/gvp/pocket_pred/data/pm-dataset"
    api  = ".../contents/data/pm-dataset/apo-structures?ref=pocket_pred"

`phase277/build_nb277a.py`, `phase277/build_nb277c.py`, their two copies under `phase277/results/`,
`phase280/build_nb280a.py`, `phase311/build_nb311.py`, `phase321/build_nb321e.py`,
`phase376/build_nb376.py`.

Three things come from there: `test_apo_ids_with_chainids.npy` (which chains are evaluated),
`test_label_dictionary.npy` (**the per-residue labels they are scored against**), and
`apo-structures/` (the structures, enumerated by the listing). Phase 401 pinned what gets scored;
this pins **what counts as right**.

## What the survey found, before any file was read

`Mickdub/gvp`, GitHub API, commits by path on `pocket_pred`:

| path | commits touching it, ever | date |
|---|---|---|
| `data/pm-dataset/test_apo_ids_with_chainids.npy` | **1** — `4e277120df44` | 2023-07-17 |
| `data/pm-dataset/test_label_dictionary.npy` | **1** — `4e277120df44` | 2023-07-17 |
| `data/pm-dataset/apo-structures` | **1** — `4e277120df44` | 2023-07-17 |

`pocket_pred` HEAD is `187062df3c94127e991669768009141a08fd5d8b`, 2023-07-21, "updated README to
reflect training data upload" — the branch has not moved in three and a half years. **Pinned to
`187062df`**, the tip every run read.

## Verdicts

**V1 — content identity. PASSED, as predicted.** Both arrays are byte-identical at `pocket_pred`,
at `187062df` and at `4e277120df44`:

| file | sha256 | bytes |
|---|---|---|
| `test_apo_ids_with_chainids.npy` | `9e18792247c83b99475ca2a6c2e505f53c3f23e3174251413f1e26f68912a3c4` | 828 |
| `test_label_dictionary.npy` | `5dbf4072492158a17f6984bb77facad8f6adcdf9050f1f3a806631c728368cd9` | 85,277 |

The `apo-structures` listing is identical at all three refs **by name and by git blob sha**, not
merely by count — 61 files. (The listing JSON itself differs in byte size across refs because it
embeds the ref in every per-file URL; that is why the comparison is on names and blob shas.)

**V2 — reproduction. PASSED, as predicted.**

| | published (277a log) | pinned |
|---|---|---|
| test proteins | 35 | **35** |
| label dict entries | 35 | **35** |
| apo-structures files | 61 | **61** |
| structures resolved | 35 / 35 | **35 / 35** |

The resolution figure was produced by the `match_file` function lifted verbatim out of
`build_nb277a.py`, so a difference could only come from the data.

**V3 — provenance no phase stored.** The two sha256 values above, and the `apo-structures` listing
md5 over names and blob shas: `728d4c2276daec0a3fbd836975767dc8`.

**V4 — why 61 files for 35 chains. PASSED, as predicted.** Exactly 35 of the 61 are reached by the
builders' matcher; the other **26 are never read by any builder in this repository**. They are
carried in the pin because the pin is a commit, but nothing downstream depends on them.

## The label dictionary was never unpickled

`test_label_dictionary.npy` is a 0-d object array that the builders load with `allow_pickle=True`,
which executes the pickle. It is downloaded data, so §4 of the pre-registration committed to not
doing that locally, and to reporting the count as *not established* rather than asserting it from the
published log if the opcode walk could not be made to work. It worked: `pickletools.genops` parses
the stream without executing it, and the keys came out as **34 `U4` plus one `U5` numpy unicode
scalar — 35**, matching the 35 unicode dtype constants in the same stream, and every one of them
maps to an entry of the ids array.

That walk also recorded something no phase had: the dictionary is keyed by the **bare 4-character
PDB id** for 34 of the 35 chains, and by the full 5-character id (`5x8ua`, lowercase chain) for one.
Seven ids in the array are themselves 4 characters, with no chain letter.

**Two corrections to my own check, both caught by the check.** The first version collected only
Python `str` constants and found **0 of 35** keys; the keys are numpy scalars stored as UTF-32-LE
bytes, so nothing matched. The second tracked "the last dtype string seen" to spot key payloads and
decoded **65** items, mixing in label arrays. The third filters on payload length being a multiple of
four with a clean ASCII decode, and cross-checks the total against the dtype constants — which is
what a key actually looks like in the stream. The data was right all three times; the verdict
reported FAILED once because my parser was wrong, which is the behaviour I want from a gate.

## The published notebooks

All eight builders were rebuilt. Each changed cell was checked by applying the three known URL
substitutions — this phase's two, plus Phase 400's mmseqs pin, which `277c`, `280a` and `376` also
carry — to the committed cell and requiring the result to equal the rebuilt cell exactly: 2, 3, 2, 3
and 3 substitutions across the five notebooks that exist, nothing else. The notebooks were then
restored with `git checkout`. The builders stay pinned; the published notebooks stay as they ran.

`build_nb277c.py` writes to a **relative** `Path("277c")`, which is what created a stray directory in
Phase 400, so it was run from `phase277/` this time; the `results/` copies, whose relative and
`HERE`-based targets would have made strays, were run from a scratch directory.

## Limits

- This pins forward, as in Phases 400 and 401. It does not prove an earlier run read this content.
- The docstring prose naming the "pocket_pred branch" is left as prose; only fetch URLs changed.
- The three `pm_leak` `[clean]` metrics still awaiting a Kaggle scoring run are unaffected — this
  phase changed no figure.
- **The last moving source in the repository is now micromamba from `micro.mamba.pm/.../latest`
  (Phases 278, 281)** — an environment manager, not data, so of the three it is the least able to
  change a number.
