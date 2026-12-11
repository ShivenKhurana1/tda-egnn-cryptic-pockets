# Phase 360 — lacuna as a comparator row on ECLIPSE's own test split

Date 2026-12-07, **revised 2026-12-08**. First external cryptic-pocket tool actually executed against
this project's benchmark; every prior comparator (P2Rank, PocketMiner, Seq2Pocket) came in as published
numbers or a re-scored dump.

> **Correction, 2026-12-08.** The first version of this file concluded "ECLIPSE beats lacuna on both
> criteria once pocket extent is held fixed." **That conclusion was wrong**, and the cause was named in
> its own caveat 1: lacuna had been run without `transformers`, so its `surface-fusion` detector was
> unavailable and it ran in its weakest useful configuration. Re-run with the ESM-2 650M sequence pass,
> lacuna ties ECLIPSE on DCC at every k and beats it on size-matched Jaccard at k >= 5. The verdict
> below replaces the earlier one. The alpha-detector numbers are kept as a detector-ablation row, not
> as a comparator.

> **Second correction, 2026-12-08 (Phase 361).** The `ECLIPSE (grow)` column below is **miscalibrated
> and understates ECLIPSE by about 7 points at k=1**. Its pockets are 28 residues against Phase 327's
> median of 8. The reproduction check in the next section passed against the wrong chain population
> (see below). Corrected, ECLIPSE reads 0.577 / 0.764 / 0.819 / 0.852 and the "ties at every k" verdict
> becomes: ECLIPSE ahead at low k on DCC (clean only at k=3), lacuna holding the Jaccard tail at
> k >= 5. See `../phase361/RESULTS361.md` for the corrected head-to-head; the tables below are left as
> published.

## Setup

- **lacuna** v1.5.0, cloned from `mooreneural/lacuna` (MIT, 122 stars, bioRxiv preprint), run from the
  clone with no installation. Two configurations, both `--backend nma --rank-by learned --conformers 20
  --top 10`:
  - `--detector alpha` — no PLM. 8.7 s per chain.
  - `--detector surface-fusion` — alpha spheres + surface detector fused with an ESM-2 650M pass.
    ~130 s per chain, 182/182 chains, zero errors. **This is the configuration its paper reports** and
    the one that should be cited as lacuna's result.
- **Verifying the PLM actually ran.** lacuna degrades silently: if `import transformers` fails it falls
  back and still prints `ranked_by: learned-fused`. The first attempt did exactly this (`regex` missing
  from the venv, masked by `python -s`), so the label alone is not evidence. Accepted here only because
  all 182 stderr logs carry the `EsmModel` weight-initialisation warning, which transformers emits only
  when the model is constructed, and `models--facebook--esm2_t33_650M_UR50D` appeared in the HF cache.
- **Identical input to both tools.** Each test chain was written as a single-chain PDB holding exactly
  what `chain_parse` at residue map v1 gives ECLIPSE: one chain, the 20 standard residues plus MSE,
  residues with a CA, heavy atoms, no waters and no hetero groups. Every file was round-trip verified
  to the same residue count *and* sequence: 182/182. Any difference measured here is method, not input
  preparation.
- **ECLIPSE** from the three on-disk 8-seed dumps (phase286 `full`, phase287 `base`, phase287
  `global_attn`), scored two ways: the localization head's centre averaged over the 24 models, and a
  greedy-grow reimplementation of Phase 327's grouping (seed at the highest remaining probability,
  take residues within 12 A, probability-weighted centre, remove, repeat; 30 candidates).

### The reimplementation reproduces Phase 327

Phase 327 reports top-pocket 0.50 strict / 0.57 test other and success@3 0.693 strict / 0.777 test
other. The reimplementation here gives **DCC@1 0.500 and DCC@3 0.709** over all 182 test chains —
inside that range on both. The absolute numbers still should not be quoted as Phase 327's, but the
grouping behaves like it.

> **This check was a false positive (Phase 361).** 0.500 / 0.693 is the *strict* group — 114 chains,
> 98 of them from the benchmark set. The population scored here is the 182 CryptoBench **test** chains,
> whose correct comparison is *test other*, **0.572 / 0.777**. Against the right group the
> reimplementation was 7 points low at k=1, and its 28-residue pockets against Phase 327's median of 8
> were conclusive on their own. Matching a range without naming the chain population it belongs to is
> what let this pass.
>
> **The comparator itself has now been screened (Phase 373).** 43 of those 166 "test other" chains carry
> a >=30% identity training homolog, but on the clean 123 the bar is 0.569 / 0.781 — within a fifth of a
> point of the 0.572 / 0.777 used here. The correction above holds against a homology-clean comparator,
> and the gap between the two groups is in fact wider than these figures show.
>
> **(Phase 374: those flags over-called leakage; corrected, 22 of the 166 are leaked and the clean 144
> gives 0.576 / 0.785 — the bar still does not move.)**

### A frame bug caught before it produced numbers

The dumps' stored `true_center` sits 20-90 A from the labelled residues: it lives in the model's
**CA-centroid-centred** frame, not the file's. Verified exactly, `tc == centroid(labelled CA) -
centroid(all CA)`, error 0.000 A. The site centre used for both tools is therefore the labelled-CA
centroid in the file frame; the localization head is compared in its own centred frame. Scored against
the raw `tc`, lacuna would have registered near zero and the result would have been a fiction.

## Result 1 — DCC <= 8 A, the Phase 327 criterion

| k | lacuna alpha | lacuna surface-fusion | ECLIPSE (grow) | sf − ECLIPSE |
|--:|---|---|---|---|
| 1 | 0.374 | 0.495 | 0.500 | −0.005 [−0.093, +0.082] |
| 3 | 0.538 | 0.698 | 0.709 | −0.011 [−0.077, +0.060] |
| 5 | 0.621 | **0.769** | 0.758 | +0.011 [−0.055, +0.077] |
| 10 | 0.720 | 0.808 | 0.830 | −0.022 [−0.088, +0.044] |

**Statistical ties at every k**, all four intervals containing zero. The sequence pass is worth +0.12
to +0.16 to lacuna and erases the entire 11-to-17-point ECLIPSE margin the alpha row showed.

**The one ECLIPSE win that survives on this criterion is the localization head**, not the grouping
pipeline: **0.610 @1**, median centre error **5.73 A**, against lacuna@1 0.495 —
**−0.115 [−0.187, −0.038]**, interval excluding zero.

## Result 2 — Jaccard >= 0.25, lacuna's criterion, with extent controlled

Raw Jaccard is uninterpretable as a method comparison, for the same reason as in the first version:
it penalises extent mismatch through the union, and the three pocket sizes are far apart.

| | median residues |
|---|--:|
| labelled site | 14 |
| lacuna surface-fusion pocket | 11 |
| lacuna alpha pocket | 20 |
| my grow pocket | 28 |
| Phase 327's own grouping (reported) | 10 |

Keeping each grown pocket's N highest-probability residues, N matched per chain to lacuna's own median
pocket size (localization untouched), and an extent oracle at the true site size:

| k | lacuna sf | ECL raw | ECL size-matched | sf − ECL size-matched | sf − ECL extent-oracle |
|--:|---|---|---|---|---|
| 1 | 0.451 | 0.269 | **0.505** | −0.055 [−0.137, +0.027] | −0.044 [−0.126, +0.038] |
| 3 | 0.665 | 0.352 | 0.643 | +0.022 [−0.044, +0.093] | +0.016 [−0.055, +0.088] |
| 5 | **0.753** | 0.379 | 0.665 | **+0.088 [+0.027, +0.154]** | **+0.066 [+0.005, +0.126]** |
| 10 | **0.791** | 0.412 | 0.698 | **+0.093 [+0.027, +0.159]** | **+0.066 [+0.000, +0.132]** |

Ties at k=1 and k=3; **lacuna wins at k=5 and k=10 with intervals excluding zero**. The extent oracle
reproduces the same pattern, so unlike the first version's Jaccard row this is *not* an artifact of my
grouping rule — giving ECLIPSE the true site size does not recover the tail.

## Verdict

**ECLIPSE and lacuna-with-surface-fusion are not separated at low k; lacuna is ahead in the tail.**

- DCC, all k: tie.
- Jaccard size-matched, k <= 3: tie. k >= 5: lacuna by 9 points.
- ECLIPSE's **localization head** beats lacuna's top-ranked pocket on DCC@1 by 11.5 points. This is the
  architecture's own contribution and it holds up; what does not hold up is the grouping pipeline built
  on top of it.

The shape is the existence-versus-conversion split both projects report: lacuna's conformer ensemble
generates a broader candidate set (its oracle 0.736, conversion@5 0.901) against this project's
existence 0.930 and conversion 0.745. ECLIPSE finds the right region more often and more precisely;
lacuna's ranked list covers more ground by k=5.

## What this row does and does not license

1. **It does not establish that ECLIPSE loses.** The dumps are phase286/287 arms scored
   single-structure with no sibling averaging, not the stack3 8-seed headline ensemble. The matched
   comparison needs `phase322e_all_preds.pt` / `phase322b_cv_preds.pt`, still blocked on the Kaggle 401.
   Until then the correct claim is "unresolved", not a result in either direction.
2. **It does establish that the published alpha-detector row was misleading** and should not be cited.
   A comparator run below its documented configuration is not a comparator.
3. Both tools received hetero-stripped chains. That is the correct controlled comparison, but it is not
   how lacuna would be used in practice, and Phase 359 stage 2 showed stripped cofactors leave
   pocket-shaped voids — which an ensemble-based detector may chase more readily than ECLIPSE does.
   This plausibly flatters lacuna and is not controlled for here.

## Files

`build_inputs360.py` (inputs, round-trip verified), `score360.py` (both criteria),
`sizematch360.py` (the extent control). Alpha detector: `p360_scores.json`, `p360_sizematch.json`.
Surface-fusion: `p360sf_scores.json`, `p360sf_sizematch.json`.

## Raw lacuna reports

`lacuna_reports.tar.gz` (739 KB, force-added past `.gitignore`'s `*.tar.gz`) holds all 364
`pocket_report.json` files: `out360/` for the alpha detector and `out360sf/` for surface-fusion,
182 chains each. Kept because lacuna's NMA ensemble is not seeded identically run to run, so these
reports cannot be reproduced bit-for-bit and the rows above would otherwise be unverifiable. Their
`protein` field holds a scratchpad path that no longer exists; the inputs regenerate from
`../phase360/build_inputs360.py`.
