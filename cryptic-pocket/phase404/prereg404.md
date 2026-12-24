# Phase 404 pre-registration — pinning CryptoBench's fold partition

Written before the file was downloaded. Phases 400 to 403 pinned a binary, two chain lists, a label
set and a package manager. This pins the file that defines **the folds every selection in this
project was made on**.

## 0. The defect, and why a hash is needed rather than a URL

`https://osf.io/download/5s93p/` is fetched as `cb_folds` and turned into `fold_of`, which assigns
each of the CV 760 chains to one of four folds. The `+0.02` adopt bar in `NULLS.md` is applied on
that instrument, and five of the seven nulls were selected on it.

An OSF file id is **not** content-addressed. OSF serves the *current* revision of a file id, and a
new revision can be uploaded under the same id at any time — so unlike a commit SHA or a release tag,
the identifier in the URL cannot by itself name the bytes. A pin here has to assert content.

## 1. Where it is fetched, and where it can be pinned

The URL is **authored in exactly one builder**, `phase295/build_nb295.py:43`. Every other user
inherits the cell by splicing an ancestor notebook:

  * `phase309`, `phase311`, `phase313c`, `phase321f` each locate that cell by searching for
    `fold_of = {pid: int(k.split` and append to it, so each can pin the URL in the cell it finds.
  * `phase322b`, `phase394b`, `phase397*` and others splice the cell wholesale without touching it;
    their committed notebooks carry the bare URL. Pinning those would mean rewriting a published
    notebook, which the Phase 400 convention forbids.

So this phase pins **five** builders — the one that authors the line and the four that already target
the cell — and the rest are a stated limit, not an oversight.

## 2. Survey, before this file was written

OSF API, `guids/5s93p` → file `66c328d97352852f68dbead5`:

| attribute | value |
|---|---|
| name | `folds.json` |
| size | 17,826 bytes |
| created / modified | 2024-08-19 (identical) |
| `current_version` | **1** |
| md5 | `536fe2cc06d9cb0713791b756ebcf5f9` |
| sha256 | `ced97a50b55504007216165167a1b3995312434ee50f7f93f8728fca3c6ac67d` |

The versions endpoint reports **1** version, id `1`. So the file has never been revised, and
`?revision=1` should be a valid explicit pin.

## 3. Reproduction target

`phase397/out/log_397c.txt` records the CV 760 splitting as:

    fold 0: 181 chains   fold 1: 193 chains   fold 2: 191 chains   fold 3: 195 chains

(The 172 / 186 / 187 / 188 split in `log_397a.txt` and `log_397b_stack.txt` is the 733-chain
Phase 386 pool, not this instrument.)

## 4. Verdicts, with predictions stated first

* **V1 — the bytes are what OSF says they are.** Download the bare URL and `?revision=1`; both must
  be 17,826 bytes with sha256 `ced97a50…` and md5 `536fe2cc…`, matching OSF's own recorded hashes.
  *Prediction: all hold, and `?revision=1` is accepted.*
* **V2 — the folds reproduce Phase 397c.** Apply `fold_of` to the CV 760 chains in the local records
  pickle. *Prediction: 181 / 193 / 191 / 195, exactly.*
* **V3 — provenance no phase stored.** sha256, md5, byte size, OSF file id and revision count.
* **V4 — coverage.** How many PDB ids the file holds and how many the CV 760 uses.
  *Prediction: every CV pdb id is present — the published run would have raised a KeyError otherwise —
  and the file holds more, since it also carries a `test` key.*

## 5. Decision rule, fixed before the numbers

If V1 and V2 both hold, pin the five builders by (a) changing the URL to `?revision=1` and (b) adding
an assertion, in the generated cell, on the key set and the per-fold PDB counts of the file itself —
since the revision parameter alone cannot stop a new revision being served.

* If V1 holds but V2 fails, the file has already moved: pin anyway, and record the delta as a
  correction against Phase 295 and everything selected on those folds.
* If V1 fails — the bytes do not match OSF's own hashes — do not pin; report and stop.

## 6. Limits, stated now

* This is the first pin in the series that adds an **assertion** to generated code rather than only
  swapping a URL, so the notebook diff will be larger than one line and must be checked as such.
* Builders that splice the cell without touching it are not covered (see §1).
* The two other OSF ids, `ta2ju` (Phases 291, 308b — the CryptoBench dataset itself) and `37ztm`
  (Phase 294), are the same defect and are **not** touched here; this phase is the fold file only.
