# Phase 405 pre-registration — pinning the last two OSF file ids

Committed before anything is downloaded, verified or pinned.

## 0. The defect

Two builders fetch a CryptoBench data file from a bare OSF download link:

| builder | line | URL | what it is |
|---|---|---|---|
| `phase291/build_nb291.py` | 54 | `https://osf.io/download/ta2ju/` | `dataset.json` — CryptoBench itself: the apo/holo pairings and `apo_pocket_selection` that **define every residue label in this project** |
| `phase294/build_nb294.py` | 41 | `https://osf.io/download/37ztm/` | `noncryptic-pockets.json` — CryptoBench's annotated non-cryptic pockets |
| `phase308/build_nb308b.py` | 31 | `https://osf.io/download/ta2ju/` | a second, independent inline fetch of `dataset.json` |

As established in Phase 404, **an OSF file id is not content-addressed**: the id names a slot and OSF
serves whatever revision is current. A commit SHA names bytes; an OSF id does not. So, as in Phase 404,
the pin must add `?revision=1` *and* assert the file's contents.

`ta2ju` is the larger exposure of the two by a wide margin. It is not an auxiliary list like the fold
partition — it is the label source. If OSF ever served a different revision, every `y` in this project
would change and nothing would say so.

## 1. Where it can be pinned, and where it cannot

- **Authored in exactly three places**, all pinnable: `phase291/build_nb291.py:54` (generated cell 6),
  `phase294/build_nb294.py:41` (its own cell 4), `phase308/build_nb308b.py:31` (inline in a `rep`-style string).
- **Inherited automatically.** `phase292`, `phase293`, `phase294` and `phase295` each run
  `build_nb291.py` **as a subprocess** and splice its generated cells (`range(1,7)`, `range(3,7)`,
  `range(1,7)`, `range(1,7)` — all of which include cell 6). Unlike Phase 404's descendants, these
  re-derive the cell from the local pinned source every time, so pinning Phase 291 propagates to all
  four with no edit of their own. This is a prediction to be checked, not an assumption (V3).
- **Unaffected.** `phase308/build_nb308d.py:28` truncates its setup cell at the literal
  `cb_dataset = fetch_json(` — but it does so on `s48(4)`, a cell of the *archived* Phase 48 notebook,
  not on Phase 291's. Pinning Phase 291 cannot move that index. To be confirmed (V3).
- **Cannot be pinned without rewriting a published notebook**, so left alone, as in Phases 401/402/404:
  the committed `phase394/394b`, `phase397/397a`, `phase397/397b_stack` and `phase397/397c` notebooks,
  which splice the cell wholesale, and seven notebooks under `archived scripts/` that have no builder.

## 2. The OSF survey

| id | file | OSF file id | bytes | revisions ever | sha256 (OSF's own) |
|---|---|---|---|---|---|
| `ta2ju` | `dataset.json` | `66c328c87352852f68dbeac4` | 8,386,019 | **1** | `79519369a1d32b63efd86b907013cacb5e02a68e4d711cdde20a23cdfe16ba7c` |
| `37ztm` | `noncryptic-pockets.json` | `66c32918467db4bc475da14e` | 18,879,987 | **1** | `680f9d2d62917f60b753a4b96b4e384ddf9bb1c5d8268e5ac90cbdb8da9e9c72` |

Both created 2024-08-19, `current_version` 1, versions endpoint listing exactly one entry.

## 3. The reproduction targets

Unlike Phases 400–404, **this repository holds committed copies of both files**, so the pin can be
checked against the bytes the project actually used rather than only against a printed count:

- `phase276/cryptobench_dataset.json` and `./cryptobench_dataset.json` — sha256 `79519369…`, 8,386,019 bytes.
- `phase294/noncryptic-pockets.json` — sha256 `680f9d2d…`, 18,879,987 bytes.
- `phase348/phase348_noncryptic.json` — sha256 `35522fe00ecaed8c08ec096685773253e9ae1213b5a20b17b0cd9049c50a625c`,
  the committed output of `labels348.py` reading `noncryptic-pockets.json` and nothing else.
- `phase348/phase348_metrics.json` `nc_stats`: `chains_with_file` 553, `chains_used` 342, `pockets_seen` 5425,
  `dropped_near_site` 2921, `dropped_no_match` 0.
- `p327_records.pkl` — 760 `cv` records whose `y` was built in `records327.py:58` from
  `D[pdb]`'s main-holo `apo_pocket_selection`.

Structural shape of the two files, read from the committed copies: `dataset.json` holds **1,107** pdb ids
and 5,493 entries, with exactly one `is_main_holo_structure` per pdb id; `noncryptic-pockets.json` holds
**665** pdb ids and 14,493 entries. The 1,107 agrees with the 1,107 ids in Phase 404's `folds.json`.

## 4. Verdicts

- **V1 — the bytes.** Downloading each id at the bare URL and at `?revision=1`, into its own empty
  directory, must give files matching OSF's recorded md5, sha256 and size, **and** byte-identical to the
  committed copies above. *Prediction: PASSES.* The committed copies already match OSF's recorded sha256,
  so the only open question is whether `?revision=1` is accepted for these ids as it was for `5s93p`.
- **V2 — the labels.** Running `labels348.py` against the freshly downloaded `noncryptic-pockets.json`
  must produce output byte-identical to the committed `phase348_noncryptic.json`; and rebuilding the
  positive-residue sets from the freshly downloaded `dataset.json`, with `records327.py`'s own rule, must
  reproduce every one of the 760 `cv` records' positive counts in `p327_records.pkl` exactly.
  *Prediction: PASSES, and this is the verdict that matters* — it is the only one that shows the pinned
  bytes are the bytes the published labels came from.
- **V3 — the propagation.** After pinning Phase 291 alone, regenerating `phase292`, `phase293`,
  `phase294` and `phase295` must show the pinned URL and its assertion in each generated notebook, with
  no edit to those four builders; and `build_nb308d.py` must still build, its truncation index intact.
  *Prediction: PASSES for all four* — they re-derive cell 6 from local source. If any fails, that builder
  gets its own `pin_*` helper as in Phase 404.
- **V4 — coverage.** Record how much of each file this project actually reads. *Prediction: the dataset
  is nearly fully used (1,107 ids against 1,040 records) while `noncryptic-pockets.json` is mostly unused* —
  Phase 348 recorded 342 chains used, so I expect well under half of its 665 ids to be read.

## 5. The decision rule, fixed before the numbers

The pin is adopted only if V1 and V2 both pass. If V1 fails — `?revision=1` rejected, or a hash
mismatch — the URL is left alone and the content assertion is added by itself, since an assertion that
fires loudly is worth more than a URL parameter that silently does nothing. If V2 fails, the pin is
**reverted entirely** and the discrepancy reported as a finding about the labels, not patched over:
a dataset file that does not reproduce the published labels is a bigger problem than an unpinned URL.
V3 and V4 are descriptive and cannot block adoption.

## 6. Limits, stated up front

- This pins forward. It proves the content is reachable at a fixed revision and reproduces what this
  project's committed artifacts contain — not that an earlier run read it. Here, unlike Phase 404, the
  committed copies make that inference much stronger, but it is still an inference.
- The four published `394b`/`397*` notebooks and the seven archived notebooks keep the bare URL.
- `labels348.py`'s check is byte-level on its own output, which is a strong test of
  `noncryptic-pockets.json`, but it exercises only the fields that script reads.
- Nothing here re-runs any kernel. No figure in the repository is expected to change, and if one does,
  that is a finding to report rather than a result to adopt.
