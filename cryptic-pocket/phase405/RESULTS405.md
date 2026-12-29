# Phase 405 — the last two OSF file ids pinned: CryptoBench's dataset and its non-cryptic pockets

Pre-registered in `prereg405.md` (`3f0c16f`), verifier committed before any result (`b09f75b`), pin applied (`de224da`).
Both blocking verdicts passed and the pin is adopted.

## 1. V1 — the bytes

| id | file | OSF file id | revisions ever | bytes | sha256 | `?revision=1` | matches the committed copy |
|---|---|---|---|---|---|---|---|
| `ta2ju` | `dataset.json` | `66c328c87352852f68dbeac4` | **1** | 8,386,019 | `79519369a1d32b63…` | accepted | **yes, byte for byte** |
| `37ztm` | `noncryptic-pockets.json` | `66c32918467db4bc475da14e` | **1** | 18,879,987 | `680f9d2d62917f60…` | accepted | **yes, byte for byte** |

Each id was downloaded twice, at the bare URL and at `?revision=1`, into its own empty directory. All four files match
OSF's own recorded md5, sha256 and size, and all four are byte-identical to the copies committed in this repository
(`phase276/cryptobench_dataset.json`, `./cryptobench_dataset.json`, `phase294/noncryptic-pockets.json`).

**V1 PASSED**, as predicted.

## 2. V2 — the labels, and the reason this pin is stronger than Phase 404's

This is the verdict that matters, and here it could be settled end to end, because the repository holds committed
copies of both files and committed artifacts derived from them.

**V2a — `noncryptic-pockets.json`.** `labels348.py` was run, unmodified, against the freshly downloaded file in a
scratch tree, and its output compared to the committed `phase348_noncryptic.json`:

```
produced  sha256 35522fe00ecaed8c08ec096685773253e9ae1213b5a20b17b0cd9049c50a625c
committed sha256 35522fe00ecaed8c08ec096685773253e9ae1213b5a20b17b0cd9049c50a625c
```

Byte-identical, with the script reproducing its own printout: 696 chains, 7,583 distinct annotated non-cryptic
pockets, 17,462 residue tokens flagged.

**V2b — `dataset.json`.** For every one of the 760 CV records, the positive-residue vector was rebuilt from the
downloaded file with `records327.py`'s own rule (main-holo `apo_pocket_selection`, matched against `chain_parse`'s
residue order on the staged mmCIF) and compared to the stored `y`:

```
cv records 760 | rebuilt and compared 760 | main-holo entry missing 0 | label vectors differing 0
```

Not positive *counts* — the full boolean vectors, element for element, on all 760 chains. **V2 PASSED.**

So unlike Phase 404, where the fold pin rested on reproducing four published split sizes, this pin is anchored to a
bit-exact reproduction of the labels themselves. That matters because `ta2ju` is not an auxiliary list: it is the
source of every `y` in this project.

## 3. V3 — the pin propagates on its own

`ta2ju` is authored in `phase291/build_nb291.py` (generated cell 6) and, independently, inline in
`phase308/build_nb308b.py`; `37ztm` in `phase294/build_nb294.py` (its own cell 4). All three were pinned.

Four further builders inherit cell 6 — and, unlike Phase 404's descendants, they **run `build_nb291.py` as a
subprocess** and splice its output, so they re-derive the cell from local source every time. Pinning Phase 291 alone
was therefore expected to reach all four with no edit of their own. Rebuilding every affected builder confirms it:

| generated notebook | `ta2ju` pinned / bare | `37ztm` pinned / bare | assertions | code cells | compile errors |
|---|---|---|---|---|---|
| `phase291_cb3b_official_labels` | 1 / 0 | — | 3 | 6 | 0 |
| `phase292_motion_rank` | 1 / 0 | — | 3 | 7 | 0 |
| `phase293a_lora_esm650` | 1 / 0 | — | 3 | 7 | 0 |
| `phase293b_lora_esm650` | 1 / 0 | — | 3 | 7 | 0 |
| `phase294_incomplete_labels` | 1 / 0 | 1 / 0 | 5 | 7 | 0 |
| `phase295_cv_instrument` | 1 / 0 | — | 3 | 8 | 0 |
| `phase308b_cryptobank_extract` | 1 / 0 | — | 3 | 5 | 0 |
| `phase308d_cryptobank_graphs` | 0 / 0 | — | 0 | 10 | 0 |

No bare id survives in any generated notebook. `phase295_cv_instrument` carries Phase 404's `5s93p/?revision=1` pin
as well. `phase308d` carries neither, as predicted: it truncates its setup cell at the literal
`cb_dataset = fetch_json(`, but on a cell of the *archived* Phase 48 notebook, which this pin does not touch — its
truncation index is intact and it still builds. No notebook in the repository was modified (none of Phases 291–295
or 308 has a committed notebook directory, so there was nothing to overwrite). **V3 PASSED.**

The inserted assertion lines were then lifted back out of the generated notebooks and **executed against the
downloaded files** — all five pass on OSF revision 1, so they are proven rather than assumed:

```
assert len(cb_dataset) == 1107, "dataset.json pdb id count changed"
assert sum(len(_e) for _e in cb_dataset.values()) == 5493, "dataset.json entry count changed"
assert all(sum(1 for _x in _e if _x["is_main_holo_structure"]) == 1 for _e in cb_dataset.values()), ...
assert len(NC) == 665, "noncryptic-pockets.json pdb id count changed"
assert sum(len(_e) for _e in NC.values()) == 14493, "noncryptic-pockets.json entry count changed"
```

The 1,107 pdb ids agree exactly with the 1,107 ids in Phase 404's pinned `folds.json`.

## 4. V4 — coverage, and a prediction refuted

| file | ids held | entries | used here | unused |
|---|---|---|---|---|
| `dataset.json` | 1,107 | 5,493 | 942 ids appear among the 1,040 records | 165 |
| `noncryptic-pockets.json` | 665 | 14,493 | **448 ids touch the CV 760** | 217 |

**My prediction that `noncryptic-pockets.json` would be "mostly unused — well under half of its 665 ids" is
refuted.** 448 of 665, about two thirds, intersect the CV chains. That is consistent with Phase 348's record of 553
of 760 CV *chains* having an entry: several CV chains share a pdb id, so 448 ids cover 553 chains. I had conflated
Phase 348's count of *pockets kept after exclusions* (342 chains used) with how much of the file is read at all.

## 5. The guard earned its place again, and a correction to my own survey

The patcher refused the third file outright:

```
AssertionError: phase308/build_nb308b.py: the fetch shares its line with something else
('\'\'\', r\'\'\'cb = json.load(urllib.request.urlopen("https://osf.io/download/ta2ju/"))'); refusing to swallow it
```

This is the Phase 397 guard — the one added after an appended comment twice deleted a second statement on the same
line. In `308b` the fetch is preceded on its own line by `''', r'''`, which opens the generated cell's string. A
blind replace would have inserted the provenance comment between the string delimiter and the statement. The fix was
to replace the **whole line**, prefix kept, with an added assertion that the count of `''', r'''` is unchanged.
Phases 291 and 294 were already pinned when it fired, so the refusal cost nothing but a second step.

**A correction to what I reported at the end of Phases 403 and 404.** I listed UniRef50 as reached by Phases 296,
314a and 324 and BioLiP by Phases 342a and 351. That was wrong: Phase 296 and 324's `uniref50` hits are the
HuggingFace **model name** `Rostlab/prot_t5_xl_half_uniref50-enc`, not a UniRef50 download, and Phase 351's BioLiP
mention is prose about Phase 342a's artifact. Exactly **one** builder fetches each: `phase314/build_nb314a.py:46`
and `phase342/build_nb342a.py:56`. Corrected in place in both files rather than left standing.

## 6. What is left, stated without claiming completeness

A full host sweep of every builder after the pin, which is how the two corrections above were found:

- **Rolling releases, no revision parameter at all** — UniRef50 (`phase314/build_nb314a.py`) and BioLiP
  (`phase342/build_nb342a.py`). These can only ever be hash-asserted after the fact, never version-addressed.
- **HuggingFace model weights, 29 loads across 6 ids, none pinned to a revision** — `facebook/esm2_t36_3B_UR50D`,
  `facebook/esm2_t33_650M_UR50D`, `westlake-repl/SaProt_650M_PDB`, `Rostlab/prot_t5_xl_half_uniref50-enc`,
  `Rostlab/ProstT5`, `ElnaggarLab/ankh-large`. A HuggingFace repo can be re-uploaded under the same id, and
  `transformers` accepts a `revision=` argument that none of these calls passes. **On exposure this is larger than
  any file pinned in Phases 400–405**: the ESM-2 encoders are the feature source for every number in this project.
  I did not name it in Phase 403's sweep, which looked at URLs and so missed model ids entirely.
- **Already content-fixed and needing nothing** — the Zenodo record, P2Rank 2.5.1, MMseqs2 20-ae60e, foldseek
  11-b853a93, the two commit-pinned GitHub datasets, the four OSF ids now pinned to revision 1, and the
  `cryptic-site-benchmark` and CryptoBench repository links, which are citations in docstrings rather than fetches
  (`cryptic_benchmark.json`, the source of the 98 benchmark cryptic chains, is a committed file).
- **Live databases queried by accession** — RCSB, wwPDB, AlphaFold DB, UniProt REST. Entries are stable by
  accession but PDB entries can be re-versioned; not addressed here.

## 7. Limits

- This pins forward. It proves the content is reachable at a fixed revision and reproduces the labels this project's
  committed artifacts contain. With byte-identical committed copies the inference that earlier runs read these bytes
  is much stronger than in Phase 404, but it is still an inference.
- The committed `phase394/394b`, `phase397/397a`, `phase397/397b_stack` and `phase397/397c` notebooks, and seven
  notebooks under `archived scripts/`, keep the bare URL: they splice the cell wholesale and pinning them would mean
  rewriting a published notebook, which this project does not do.
- `labels348.py`'s byte-level check exercises only the fields that script reads; V2b exercises only the main-holo
  pairing, not the union-of-pockets labels Phase 291 introduced.
- No kernel was re-run and no figure in the repository changed.
