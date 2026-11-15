# Phase 336 pre-registration: does more cryptic training supply move the instrument?

Written after the census and the mining, which involved no model, and before any training run. The mining results are already
in the repo and are not revisable by this document: census336_result.json (3,719 candidates), final336.json (2,673 scored
pairs), final336_strict.json (493 verified strictly cryptic non-redundant chains), final336_primary.json (the 213 of those
with an unflagged ligand and a site of at least 8 residues, the supply definition argued in supply336.py).

## Gates already cleared

* Gate A, census: 3,719 candidate accessions against the 1,136 needed to project 100 chains. PASS.
* Gate B, mining: 493 verified non-redundant strictly cryptic chains against 100 needed. PASS.

Both gates were fixed in scope336.md before the census ran.

## What is being tested

The 760-chain fine-tuning pool is about 9% cryptic by this project's own strict rule. Phase 332 reweighted that 9% and found
nothing (cw3 +0.003 n.s., cw10 fails the guard), and concluded that only more cryptic supply was left. The primary supply adds
213 verified cryptic chains, taking the pool to 973 chains and the cryptic share from about 9% to about 29%.

Three earlier supply attempts failed and none of them tested this. Phase 280 added 1,997 correctly labelled chains that were
not selected for crypticity (test PR -0.0272). Phase 309 added CryptoBank with a borrowed site definition (-0.0114 mixed,
-0.0179 pretrained). Phase 317 enlarged the pretraining pool, not the fine-tuning one, and was null. This is the first arm
that adds chains verified cryptic by the project's own rule, with the site rule recovered empirically rather than imported.

## Arms

* `base`. Training pool = the three held-in CryptoBench folds. This is Phase 306 exactly, re-run in the same kernel rather
  than compared against stored numbers, so every contrast is paired on one machine.
* `expand` (PRIMARY). Training pool = the three held-in folds plus all 213 primary chains.
* `expand_all` (SECONDARY). Training pool = the three held-in folds plus all 493 strict chains. Runs only if `expand` moves
  the primary endpoint, and answers whether volume or label quality dominates.

The held-out set is unchanged in every arm: the 760 CryptoBench CV chains, in their own CryptoBench folds, predicted under the
deployment protocol. New chains never enter a held-out fold, so base and expanded differ in exactly one variable, and the
held-out predictions stay comparable chain by chain. New chains are homology-clean at 30% identity against all 760 by
construction, so their presence in all four training pools leaks nothing. The inner early-stopping split stays a random 8% of
the training pool, which now includes new chains, because that is what deployment would do. 8 seeds, 4 folds, stack3,
Phase 266b checkpoints, inner early stopping: all unchanged from Phase 306.

## Endpoints and decision rule

* PRIMARY: cryptic-enriched per-protein ROC-AUC on the held-out CV chains, the Phase 332 endpoint, 8-seed ensemble, with a 95%
  bootstrap interval over proteins and the paired per-protein difference against `base`.
* ADOPT BAR: pocket success@3 on the held-out CV chains must improve by at least +0.02 over `base`, the bar used in Phases
  331b, 334 and 335. This is the bar that matters for the project's goal, which is strict-114 top-3 at 80%.
* GUARD: pooled held-out PR-AUC must not fall with a 95% interval entirely below zero, the Phase 332c rule.
* Reported beside them, not decisive: candidate existence at K=100 (the Phase 331a ceiling, 0.825 on strict and 0.833 on CV),
  success@1, per-seed direction, and the same quantities on the cryptic-enriched subset alone.
* If the bar is met and the guard passes, and only then: strict-114 top-3, the held-out test sets, and the two prospective
  sets, by a Phase 321c-style deployment run. The Phase 333 prospective 65 stay a valid test set for every arm here, because
  all 731 of their accessions and all 30% homologs of them were excluded from the supply at the census.

## Recorded in advance

An honest expectation, so that the result cannot be reframed afterwards. Phases 280, 309, 317 and 332 all failed to find a
supply gain, and three post hoc routes (331 ranking, 334 objective, 335 geometry) each capped around 0.82 candidate
existence, which is consistent with the residue probabilities being the binding constraint rather than anything downstream.
If supply is the real constraint, the expected signature is candidate existence at K=100 rising above 0.833 on CV, since that
is the quantity every closed route ran into. A success@3 gain without a candidate-existence gain would be a reranking
accident and should be treated as such.

The pool grows 28% in `expand`, so fits take longer than the measured 1.25 min; the kernel keeps Phase 306's budget guard and
saves incrementally, and the GPU quota is not to be circumvented.

## Result, appended after the run

`base` and `expand`, 8 seeds x 4 folds each, kernel `blackpearls1/phase336d-expanded-cv`, 58 GPU minutes in one session.
Analysis by `analyze336.py`, written and committed before the kernel was pushed.

```
  base        cryptic-enriched AUC 0.7748 | rest 0.9473 | pooled PR 0.4618 | success@3 0.695 | exists@K100 0.836
  expand      cryptic-enriched AUC 0.7766 | rest 0.9481 | pooled PR 0.4656 | success@3 0.686 | exists@K100 0.817

expand vs base: PRIMARY cryptic-enriched AUC +0.0018 [-0.0029, +0.0067] p 0.4880 Holm 0.4880 -> not confirmed
                GUARD pooled PR +0.0038 [-0.0039, +0.0133] passes
  AP           +0.0082 [+0.0019, +0.0146]
  rest AUC     +0.0008 [-0.0006, +0.0023]
  success@3    -0.0092 [-0.0329, +0.0132]
  exists@K100  -0.0184 [-0.0408, +0.0026]
  per-seed primary +0.0031, 6/8 up, t p 0.326, W p 0.461
  ADOPT BAR success@3 0.686 vs base 0.695 = -0.009 against +0.02: NOT MET
  WATCHED exists@K100 0.817 vs base 0.836 = -0.018
  DECISION: not adopted
```

`expand_all` was not run, because the prereg makes it conditional on `expand` moving the primary endpoint and it did not. The
deployment run (strict-114, test sets, prospective sets) was not run either, because it is conditional on the adopt bar.

The expectation recorded in advance was that a real supply effect would show as candidate existence at K=100 rising above
0.833. It fell to 0.817, with an interval that includes zero, so the fall itself is not established, but the mechanism the
hypothesis predicted is absent and the direction is the wrong one.
