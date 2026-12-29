# Phase 401 results — the COACH420 and HOLO4K chain lists are pinned

Pre-registered in `prereg401.md` (commit `2cb44a6`) before anything was fetched. Pinned in `08aa527`.

## What was wrong

Four builder lines fetched the benchmark chain lists from a moving branch:

    phase387/build_nb387.py:100   coach420.ds   p2rank-datasets/master
    phase388/build_nb388.py:148   coach420.ds   p2rank-datasets/master
    phase388/build_nb388.py:167   holo4k.ds     p2rank-datasets/master
    phase389/build_nb389.py:120   coach420.ds   p2rank-datasets/master

These are not a tool version: they are the definition of what gets scored. A silent change to them
would turn every COACH420 and HOLO4K figure in this repository into a figure about a different set
of chains, and nothing downstream would catch it — the counts are printed but never asserted.

## What the survey found, before any file was read

`rdk/p2rank-datasets`, GitHub API, commits by path:

| file | commits touching it, ever | date |
|---|---|---|
| `coach420.ds` | **1** — `e25657650e9f` | 2018-05-18 |
| `holo4k.ds` | **1** — `e25657650e9f` | 2018-05-18 |

`master` HEAD is `0236ecb38cbb60b89849a1ea36fbd9ee93f3e906`, 2024-11-08, "Update README.md" — so
master has not moved at all since 2024-11-08, and the lists have not moved since 2018. Every run in
this repository read the same tree. **Pinned to `0236ecb3`**, the tree the published runs actually
read, rather than to the 2018 commit: V1 shows the two serve identical bytes, and `0236ecb3` is the
faithful record of what ran.

## Verdicts

**V1 — content identity. PASSED, as predicted.** Each list fetched at `master`, at `0236ecb3` and at
`e25657650e9f` is byte-identical:

| file | sha256 | bytes |
|---|---|---|
| `coach420.ds` | `4c33519448ae2df7107cf780cb0d8b38d02f3697173e0071c3751b3411c02bdd` | 7,980 |
| `holo4k.ds` | `442a1abb07ee5ff93721262ba270600d1acdf7a75b50eb4c1eb773bd32c9dda0` | 64,144 |

**V2 — count reproduction. PASSED, as predicted.** Parsed with the `parse_ds` lifted verbatim out of
`build_nb387.py`:

| | published (387/388/389 logs) | pinned |
|---|---|---|
| COACH420 entries | 420 | **420** |
| HOLO4K entries | 4,009 | **4,009** |
| HOLO4K unique PDB ids | 4,009 | **4,009** |

So the pin **restores** the lists the published runs read; there is no count delta to correct, and
the decision rule's primary branch applies.

**V3 — provenance no phase stored.** Parsed-list md5: `coach420` →
`c8dcfe7deb4bc6d0db1b3da5f3d7fea3`, `holo4k` → `3ea1ebde3a559f82b0414df3eecb07af`. Together with the
sha256 values above, this is the first record in the repository of *which* list was read, as opposed
to how many entries it had.

**V4 — chain granularity. PASSED, as predicted.** All 420 COACH420 entries carry a chain letter
(420 unique PDB ids, one chain each); **none** of the 4,009 HOLO4K entries does. This is why
`build_nb388.py` falls back to `next(iter(model))` for HOLO4K and keys COACH420 by `pid_chain`.

## How the verification was made honest

`verify401.py` does not reimplement the parser. It lifts the `parse_ds` definition out of
`build_nb387.py` with a regex, substitutes only its one network line for a local read, asserts that
**exactly one line changed** in the substitution, and `exec`s the result. A count difference can
therefore come only from the file, never from a parser I wrote to agree with the file.

The pin itself was applied as a pure URL-substring swap, with a per-file assertion that the line
count is unchanged, that exactly the expected number of lines differ, and that each differing line
differs **only** by the URL.

## The published notebooks

Rebuilding the three builders changes their notebooks, so git was used as the safety net: all three
were rebuilt, and each changed cell was checked by applying the two known URL substitutions (this
phase's `.ds` pin and Phase 400's mmseqs pin, which these same three builders carry) to the
committed cell and requiring the result to equal the rebuilt cell **exactly** — 2, 3 and 2 URLs
respectively, nothing else. The notebooks were then restored with `git checkout`. The builders stay
pinned; `phase387/387/`, `phase388/388/` and `phase389/389/` stay as they ran.

## Limits

- This pins forward. It does not prove an earlier run read this content; it proves the content is
  reachable at a fixed SHA and reproduces the counts those runs printed.
- `archived scripts/phase53_scaled3_coach420.ipynb` fetches `coach420.ds` from master too, and is the
  original source that the Phase 236/244-254/263/266b/270-274/317b builders inherit by splicing
  (they do not fetch it themselves). It has no builder, so it is left alone, as
  `phase251_clean_centers.ipynb` was in Phase 400. Since the list has not changed since 2018, what it
  spliced is the content pinned here.
- **Still unpinned**: the PocketMiner dataset from the `Mickdub/gvp` **`pocket_pred` branch**
  (8 builders) and micromamba from `micro.mamba.pm/.../**latest**` (Phases 278, 281). The gvp branch
  is the more consequential of the two — it carries the PocketMiner labels.
