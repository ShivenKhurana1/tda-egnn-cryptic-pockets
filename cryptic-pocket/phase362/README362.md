# Phase 362 — the stack3 comparison runner (awaiting its artifact)

Date 2026-12-08. `stack3_362.py` runs the Phase 361 extractor and the lacuna head-to-head against
any prediction dump, so the stack3 comparison is one command once the artifact exists.

## Status: blocked on the artifact, runner validated

The stack3 predictions are **not on disk anywhere** (home-wide search). What exists is the notebooks
(`push/322{a..e}/`), run logs, and graph-building summaries — nothing with per-residue predictions.
The nearest on-disk stack3 numbers are aggregates in `figures/isef/data/external_stack3.json`
(CryptoBench test ROC 0.914, PR 0.495), which are per-residue scalars and cannot produce pockets.

Needed, both `is_private: true` so there is no unauthenticated route:

| kernel | artifact |
|---|---|
| `blackpearls1/phase322e-afdb-all` | `phase322e_all_preds.pt` |
| `blackpearls1/phase322b-afdb-cv` | `phase322b_cv_preds.pt` |

Requires a working `~/.kaggle/kaggle.json` from Settings -> API -> Create New Token.

## Validation gate: passed

`--validate` runs the three on-disk arms and aborts unless it reproduces Phase 361 within 0.02:

    loc@1  0.610 vs 0.610  OK
    DCC@1  0.577 vs 0.577  OK
    DCC@3  0.764 vs 0.764  OK
    DCC@5  0.819 vs 0.819  OK
    DCC@10 0.852 vs 0.852  OK

182 chains x 24 models (phase286 full, phase287 base, phase287 global_attn, 8 seeds each).

## Two guards worth knowing about

- **Schema.** Arms are `{"arm": ..., "seeds": ...}`; stack3 is `{"stack3": {"seeds": ...}}`. Both are
  handled; an unrecognised top level is a hard error naming the keys it found.
- **`ps`/`pa` refusal.** Records carrying per-structure probabilities (PDB siblings / AlphaFold) are
  rejected with the name of the script that collapses them (`phase322/allavg_preds.py` or
  `phase321/sibavg_preds.py`). Scoring such a dump directly would silently use the apo-only
  probability and understate the headline, which relies on sibling-averaged inference. Same failure
  class as the silently-inert surface-fusion run in Phase 360; made loud on purpose.

## Bootstrap seed sensitivity (found by running the same comparison twice)

`compare361.py` (seed 3610) and `stack3_362.py` (seed 362) give identical point estimates on
identical data but disagree on two significance calls:

| k | seed 3610 | seed 362 |
|--:|---|---|
| DCC@1 | +0.082 [+0.000, +0.165] | +0.082 [+0.005, +0.165] |
| DCC@5 | +0.049 [−0.005, +0.104] | +0.049 [+0.000, +0.104] |
| Jac@5 | −0.071 [−0.137, −0.005] | −0.071 [−0.137, −0.005] |
| Jac@10 | −0.093 [−0.159, −0.027] | −0.093 [−0.159, −0.033] |

DCC@1 and DCC@5 sit on zero and their asterisks are resampling noise at 5000 draws, not findings.
**Robust under both seeds:** DCC@3 is ECLIPSE's only clean win; DCC@1/@5 straddle zero; DCC@10 ties;
lacuna wins Jaccard at k=5 and k=10. This matches what `RESULTS361.md` claims, so nothing published
needs correcting — but a 182-chain split cannot resolve an 8-point difference at k=1, and future runs
should fix one seed by convention and report bound instability rather than a bare asterisk.

## Usage

    python3 -I stack3_362.py --validate                                  # the gate above
    python3 -I stack3_362.py --dump phase322e_all_preds.pt --retune --out p362.json

`--retune` re-tunes extraction on the dump's own val split; without it, Phase 361's config
(r=14 A, N=10, w=0) tuned on the *arms'* val split is reused.

## Expectation stated before the numbers exist

stack3 should post a better per-residue row (ROC 0.914 vs the arms). But Phase 361 showed pocket-level
scores are dominated by extraction geometry, which stack3 does not change. So the lacuna gap should
move **less** than the ROC difference implies. Recorded here so it cannot be retrofitted either way.
