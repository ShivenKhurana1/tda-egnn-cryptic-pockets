# Phase 404 results — CryptoBench's fold partition is pinned, by hash rather than by URL

Pre-registered in `prereg404.md` (commit `880e693`) before the file was downloaded. Pinned in
`00fd6e7`.

## Why this one needed a different kind of pin

`https://osf.io/download/5s93p/` supplies `cb_folds`, which becomes `fold_of`, which assigns each of
the CV 760 chains to one of four folds. The `+0.02` adopt bar in `NULLS.md` is applied on that
instrument and five of the seven nulls were selected on it.

An OSF file id is **not content-addressed**. OSF serves the *current* revision of an id, and a new
revision can be uploaded under the same id at any time. A commit SHA names bytes; an OSF id names a
slot. So the URL alone cannot pin this, and the pin had to assert content.

## What the survey found, before the file was downloaded

OSF API, `guids/5s93p` → file `66c328d97352852f68dbead5`:

| attribute | value |
|---|---|
| name | `folds.json` |
| size | 17,826 bytes |
| created / modified | 2024-08-19 (identical) |
| `current_version` | **1** — and the versions endpoint lists exactly one |
| md5 | `536fe2cc06d9cb0713791b756ebcf5f9` |
| sha256 | `ced97a50b55504007216165167a1b3995312434ee50f7f93f8728fca3c6ac67d` |

## Verdicts

**V1 — the bytes are what OSF says they are. PASSED, as predicted.** The bare URL and
`?revision=1` both return 17,826 bytes with sha256 `ced97a50b555…` and md5 `536fe2cc06d9…`, matching
OSF's own recorded hashes, and `?revision=1` is accepted.

**V2 — the folds reproduce Phase 397c. PASSED, as predicted.** Applying `fold_of` to the 760 `cv`
records in the local records pickle:

| | fold 0 | fold 1 | fold 2 | fold 3 | sum |
|---|---|---|---|---|---|
| published (`log_397c.txt`) | 181 | 193 | 191 | 195 | 760 |
| **pinned `folds.json`** | **181** | **193** | **191** | **195** | **760** |

and zero CV pdb ids absent from the file.

**V3 — provenance no phase stored.** The hashes, byte size, OSF file id and revision count above, in
`out/phase404_folds_pin.json`.

**V4 — coverage. Holds, as predicted.** The file holds **1,107** pdb ids — `test` 222, and
`train-0..3` at 219 / 222 / 222 / 222 — of which the CV 760 uses 760 distinct ids, leaving 347
unused here (the 222 test ids plus 125 train ids this project's CV does not include).

## What the pin actually is

Two things, in the five builders that can reach the fetch:

1. the URL carries `?revision=1`; and
2. the generated cell now asserts the file's own contents:

        assert sorted(cb_folds) == ["test", "train-0", "train-1", "train-2", "train-3"], "folds.json keys changed"
        assert [len(cb_folds["train-%d" % _f]) for _f in range(4)] == [219, 222, 222, 222], "folds.json contents changed"

The assertion, not the URL, is the guarantee: if OSF ever serves a different revision the build fails
loudly instead of silently repartitioning the folds. Both inserted lines were lifted back out of a
generated notebook and executed against the downloaded file to prove they pass rather than assuming
it. The provenance note sits on its own comment lines above the fetch, never appended to a statement
— the Phase 397 and 402 lesson.

## Where it was pinned, and where it could not be

The URL is authored in exactly one place, `phase295/build_nb295.py`. Every other user inherits the
cell by splicing an ancestor notebook:

- **Pinned (5):** `phase295` (authors it) and `phase309`, `phase311`, `phase313c`, `phase321f`, which
  already locate the cell by searching for `fold_of = {pid: int(k.split` and so can rewrite it. Each
  got a `pin_folds()` helper that is a no-op if the cell is already pinned, so regenerating an
  ancestor from the pinned Phase 295 will not break them.
- **Not pinned:** builders that splice the cell wholesale without touching it — the `322b`, `394b`
  and `397*` lineage, whose committed notebooks carry the bare URL. Pinning those would mean
  rewriting a published notebook, which the Phase 400 convention forbids. This is a stated limit, not
  an oversight.

All five were rebuilt into a scratch directory: each generated notebook carries `?revision=1` and the
two assertions, all code cells compile, and no notebook in the repository was touched — these
builders take their output directory as an argument.

## Limits

- The pin is forward-looking. It does not prove an earlier run read these bytes; it proves these
  bytes reproduce the fold sizes Phase 397c printed.
- V2 leans on `p327_records.pkl`, which is a local rebuild of the CV record set, not an artifact of
  the published run. It reproduces the published fold sizes exactly, which is the check available.
- **Still unpinned, same defect class:** OSF ids `ta2ju` (Phases 291 and 308b — the CryptoBench
  dataset itself, a larger exposure than the folds) and `37ztm` (Phase 294), plus UniRef50
  (Phases 296, 314a, 324) and BioLiP (Phases 342a, 351), which are rolling releases with no revision
  parameter at all.

  > **Phase 405 correction.** `ta2ju` and `37ztm` are now pinned to OSF revision 1 with content
  > assertions, verified byte-identical to the committed copies and against a bit-exact rebuild of
  > all 760 CV label vectors. The Phase attributions for UniRef50 and BioLiP above are wrong — one
  > builder fetches each (`phase314/build_nb314a.py:46`, `phase342/build_nb342a.py:56`); the 296/324
  > hits are the ProtT5 model name and Phase 351's is prose. Still unpinned, and larger than anything
  > pinned in Phases 400-405: 29 HuggingFace model loads across 6 ids, no `revision=` on any.
