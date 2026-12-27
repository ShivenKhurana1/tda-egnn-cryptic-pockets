# Phase 407 results — the HuggingFace encoder weights are pinned

Pre-registered in `prereg407.md` (`eb8fd3a`). No model is run, so no measured value can change; the claim is
only that a rerun fetches the same bytes.

## V1 — have the weights moved?

Surveyed through the public HuggingFace API, no token, no user data in any request:
`phase407/out/phase407_survey.json`.

| id | resolves to | commits | HEAD | weight files last written |
|---|---|---|---|---|
| `facebook/esm2_t33_650M_UR50D` | **`biohub/esm2_t33_650M_UR50D`** | 12 | `08e4846e5371` 2023-03-21 | `model.safetensors` 2023-03-21 (added), `pytorch_model.bin` 2022-12-01 (**rewritten**), `tf_model.h5` 2022-11-16 (rewritten) |
| `facebook/esm2_t36_3B_UR50D` | **`biohub/esm2_t36_3B_UR50D`** | 9 | `476b639933c8` 2022-12-01 | `.bin` shards 2022-12-01 (**rewritten**), TF shards 2022-11-16 / 2022-12-01 |
| `westlake-repl/SaProt_650M_PDB` | same id | 6 | `6f7468fdd0cd` 2024-12-11 | `pytorch_model.bin`, `SaProt_650M_PDB.pt` both 2023-10-02 |
| `Rostlab/prot_t5_xl_half_uniref50-enc` | same id | 7 | `94a6abc029ae` 2023-01-31 | `pytorch_model.bin` 2022-05-20 |
| `Rostlab/ProstT5` | same id | 7 | `d7d097d5bf9a` 2023-11-16 | `pytorch_model.bin` 2023-07-21 |
| `ElnaggarLab/ankh-large` | same id | 5 | `74b371dbfa3e` 2023-12-18 | `pytorch_model.bin` 2022-09-16 |

**The prediction was half right and the half it missed is the bigger one.** "Every repository has more than one
commit" held — 5 to 12 each. "For at least five of six the weight files were written once at repo creation and
not since" is **refuted**: both ESM-2 repositories had weight files rewritten after creation, so it holds for
four of six, not five.

What §4 did not anticipate at all is that **both `facebook/esm2_*` ids now redirect to `biohub/`** — the
repositories were transferred to a different owner. `from_pretrained("facebook/...")` still works because
HuggingFace follows the redirect, and the redirect carries the revision: all six
`https://huggingface.co/<id>/resolve/<sha>/config.json` requests return 200 under the ids the builders use,
which was checked before the patch was applied, because a pin that broke every load would be worse than no pin.

**No published figure here rests on weights that moved during this project.** Every weight write is 2022 or
2023; the project's runs are 2025-2026. The ESM-2 rewrites are the known December 2022 upstream correction,
long before anything in this repository. And the sha now pinned for the 650M is the commit that *added*
`model.safetensors` — the file `transformers` prefers when present, never rewritten since.

## V2 — does the pin apply cleanly?

```
sites patched 38 | HF_REV definitions inserted 20 | files 18 | refused 0
```

Exactly the 38 sites §0 inventoried, across 18 builders plus `phase324/tail_cell.py`. (§0 said "twenty
builders"; nineteen `.py` files hold a `from_pretrained`, of which `phase412/build_nb412a.py` was already
pinned, leaving eighteen to patch, plus `tail_cell.py` which holds ids without loading them. §0's count of
call sites was exact.)

Verified on the **generated notebooks**, not the builders, because that is where the pin has to land:

```
builders regenerated 17 | could not run 4 | notebooks 25 | code cells 176 | load calls 81
C1 PASSED -- every generated code cell compiles
C2 PASSED -- every from_pretrained carries revision=, read from the AST
C3 PASSED -- HF_REV in scope at every load
C4 PASSED -- every revision is one of the six surveyed shas
CHECKS ALL PASSED
```

C2 reads the keyword from the AST rather than by text, so a `revision=` inside a comment or a string cannot
pass. Magics are stripped with `ln.startswith(("!", "%"))` and not the `lstrip` form, which also blanks
indented printf continuation lines — the mistake Phase 406 made.

`phase238` and `phase239` cannot run as committed: they read `phase10_esm_dihedral_boost.ipynb` from the repo
root, where it is not (it is under `archived scripts/`). **This is pre-existing, verified by `git stash` —
they fail identically without the pin.** Their notebooks were regenerated anyway, with the archived input
temporarily linked, and are included in the counts above; the link was removed and the tree is clean. The
stale path is recorded here and not fixed, because fixing it is not this phase.

**§4 predicted "at least one site refused by the statement guard on the first attempt". It held, three times.**
The guard refused `phase407/pin407.py:116` — the patcher was matching its own docstring, which quotes a
`from_pretrained` line — and `ast.parse` refused `build_nb333a.py` twice: once because a bare `HF_REV = ...`
statement had been inserted into the middle of a `.replace()` argument list, and once because the definition
was wrapped in double quotes while every id and sha inside it is double-quoted. Nothing was written on any of
those attempts: §5 rejects the whole patch while any site is refused.

Two declared deviations from §1:

- §1 says `HF_REV` is defined once "above the first load". It is defined **before each maximal run of
  consecutive load lines, at that run's indentation** — 20 definitions for 38 sites — because several builders
  load inside functions in cells that need not contain the first load, and a text patcher cannot see cell
  boundaries. A per-run definition is provably in scope; a single one is not.
- `HF_REV` is written `dict([(k, v), ...])` rather than as a brace literal, because four builders hold their
  load lines inside f-strings (`ESM_NAME = "{CFG["esm_name"]}"`) where `{` and `}` would need doubling. The
  patcher asserts no brace reaches the definition.

## V3 — the 333a coupling

**Held, and incompletely predicted.** The `.replace()` search string still matches, `assert "ESM_DTYPE" in e16`
still passes, and the pin travels through the replacement text, all as §1 said. What §1 missed is that the
spliced Phase 48 cell holds **two** loads — the tokenizer first, then the model — and only the model line was
ever replaced. So after the first patch the generated notebook still had an unpinned tokenizer load at line 7,
and `HF_REV` landed at line 8, after it. **C2 caught it**; a text check would not have, because the cell does
contain `revision=` further down.

Fixed with a second `.replace()` on the tokenizer line, carrying `HF_REV` with it since it is the first load in
the cell, and guarded by its own assertion so it cannot silently no-op.

## V4 — does anything move?

**Held: nothing moves.** No model is run and no figure is recomputed. Recorded as a prediction so that the
absence of a change is stated rather than implied.

## One correction to something I wrote earlier

`phase412/build_nb412a.py:48` carried the comment "Phase 407 survey: HEAD, weights byte-identical to first
upload". That is wrong — `pytorch_model.bin` in that repository was rewritten on 2022-12-01. The sha is right;
the claim about it was not. Corrected in place to say what the survey actually shows: the sha is the commit
that added `model.safetensors`, which `transformers` prefers and which has never been rewritten.

## What is pinned, and what is not

Pinned: 38 call sites in 18 builders, `phase333/build_nb333a.py`'s two replacement texts, and
`phase324/tail_cell.py`, which now records `plm_revisions` beside `plms` so the deployed-model metadata names
commits and not only branches.

Not pinned, as §3 fixed in advance: the published notebooks under `phase*/`, and `archived scripts/*.ipynb`.
Rewriting a published notebook is not something this project does — it is the record of what ran. Also still
unpinned, and named here rather than found later: UniRef50 (`phase314/build_nb314a.py:46`), BioLiP
(`phase342/build_nb342a.py:56`), and `transformers` itself in the 394b/412a install cells, which takes the
Kaggle image's version.

## Limits, unchanged from §6

Pins forward only — no run log records the sha the published runs resolved. A repository can be deleted or made
private, which no pin survives, and the `facebook` → `biohub` transfer shows that ownership can change under a
stable id. The ids are pinned, not mirrored: reproduction still depends on HuggingFace serving that commit.
