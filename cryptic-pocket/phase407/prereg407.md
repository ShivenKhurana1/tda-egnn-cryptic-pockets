# Phase 407 pre-registration — pinning the HuggingFace encoder weights

Written before the HuggingFace API was queried, so every number in §2 and every verdict in §4 is a
prediction, not a transcription.

## 0. The defect

Twenty builders call `from_pretrained` 38 times across six model ids:

| model id | call sites | what it feeds |
|---|---|---|
| `facebook/esm2_t33_650M_UR50D` | 12 | the 650M residue features behind every adopted figure |
| `facebook/esm2_t36_3B_UR50D` | 6 | the 3B features (Phases 239/245/353a) |
| `westlake-repl/SaProt_650M_PDB` | 5 | the structure-aware frozen branch |
| `Rostlab/prot_t5_xl_half_uniref50-enc` | 2 | the ProtT5 frozen branch |
| `Rostlab/ProstT5` | 2 | Phase 307's 3Di branch |
| `ElnaggarLab/ankh-large` | 2 | Phase 298's Ankh branch |

Not one passes `revision=`. A HuggingFace repository is mutable: the owner can push new weights to
`main` under the same id at any time, and `from_pretrained` silently takes whatever `main` points at.
`transformers` itself is already version-pinned (`transformers==4.46.3`) in the install cells, so the
library is fixed and the weights are not — the exposure is larger than anything pinned in Phases
400-405, because the ESM-2 encoders are the feature source for **every number in this project**,
not an auxiliary list or a label file.

This phase cannot show that today's weights are the ones the published runs used: no log here records
a commit sha. It pins forward, like Phases 401-405. What it *can* decide is narrower and still worth
having: whether the weight files themselves have been touched since the runs, which §4 V1 tests.

## 1. The mechanism

`transformers` has no environment variable or global for the revision, and no `org/model@sha`
syntax; the only pin is the `revision=` keyword on each call. So each call site gains one keyword.

Every one of the 38 sites passes the model id as its first argument, as either a string literal or a
plain variable (`ESM_NAME`, `PLM_NAME`, `T5_NAME`, `name`). So the insertion is uniform:

    from_pretrained(X, ...)  ->  from_pretrained(X, revision=HF_REV[X], ...)

with `HF_REV` a literal dict defined in the same generated cell, above the first load. Re-evaluating
`X` is safe because it is a name or a literal in every case — never a call.

Two couplings found by reading before patching, both recorded here so that neither can be presented
afterwards as a discovery:

- `phase333/build_nb333a.py:179` rewrites the ESM load line by `.replace()` on text spliced from the
  **archived** Phase 48 notebook, which this project never edits. The search string therefore stays
  valid and the *replacement* string is what must carry the pin. Patching the search string instead
  would make the replace silently no-op — the Phase 397 failure mode.
- `phase324/tail_cell.py:11` holds the four ids in a `plms=dict(...)`, consumed by
  `phase333/build_nb333d.py`, which loads by variable inside two helper functions.

## 2. Reproduction targets

No model is run, so there is no figure to reproduce. The checks are structural:

- every patched builder regenerates, and every generated **code** cell compiles (filtering on
  `cell_type == "code"` and skipping `!`/`%` magics — the mistake Phase 406 made);
- no patched line loses a statement that shared it (`;`-separated tail, closing paren, or the
  `''', r'''` prefix that refused the Phase 405 patch);
- `HF_REV` is in scope at every load site in each generated notebook;
- no committed `.ipynb` is left modified.

## 3. What is pinned and what is not

Pinned: the 38 `from_pretrained` sites in the 20 builders, plus `phase333/build_nb333a.py`'s
replacement text and `phase324/tail_cell.py`'s dict.

Not pinned, and stated now rather than found later: the published notebooks under `phase*/`
directories whose builders splice a loader wholesale, and `archived scripts/*.ipynb`. Rewriting a
published notebook is not something this project does — it is the record of what ran.

## 4. Verdicts, with predictions

- **V1 — have the weights moved?** For each id, the full commit history with the paths each commit
  touched. Expectation: every repository has **more than one** commit, unlike the two GitHub data
  files of Phase 401 (model repos accumulate README, config and `.gitattributes` churn); but for at
  least five of six the **weight files** (`pytorch_model.bin` / `model.safetensors`) were written
  once at repo creation and not since. If a weight file has been rewritten since 2024, say so plainly
  and name which figures used it — that would be a finding about the project, not about the pin.
- **V2 — does the pin apply cleanly?** All 38 sites patched, zero lines losing a statement, zero
  compile errors across the regenerated notebooks, `HF_REV` in scope everywhere. Expectation: passes,
  with at least one site refused by the statement guard on the first attempt (it has fired in three
  of the last five pinning phases).
- **V3 — the 333a coupling.** Expectation: the `.replace()` search string still matches after the
  patch, because it targets archived text; the assertion `"ESM_DTYPE" in e16` still passes; and
  333a's generated notebook carries the pin through the replacement string.
- **V4 — does anything move?** Expectation: no figure changes, because no model is run. Recorded so
  that the absence of a figure change is a stated prediction rather than a silence.

## 5. Decision rule

If V1 shows a weight file rewritten after a published run used it, the pin still lands, and the
affected figures are annotated in `NULLS.md` as resting on weights that can no longer be recovered
by id alone. If V2's statement guard refuses a site, the whole patch is rejected and the refused line
is replaced in full with its prefix kept, as in Phase 405 — never patched blind.

A revision pin cannot change any measured value. Its only claim is that a rerun fetches the same
bytes. It is hygiene, and this write-up will not dress it as more.

## 6. Limits

- Pins forward only; no run log records the sha the published runs resolved.
- A HuggingFace repository can be deleted or made private, which no pin survives.
- The ids are pinned, not mirrored: reproduction still depends on HuggingFace serving that commit.
