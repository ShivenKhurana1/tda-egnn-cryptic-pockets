# Phase 359 stage 2 — pre-registration (written before any stage-2 number was computed)

## Why this instrument and not the headline one

Stage 2 was scoped against `phase322e_all_preds.pt` (stack3, 8 seeds, sibling-averaged). That file is
gitignored, not on disk, and the Kaggle API key in `~/.kaggle/kaggle.json` is rejected
(401 Unauthenticated, confirmed on kaggle 1.7.4.5 and 1.6.17), so it cannot be fetched now.

Three earlier prediction dumps ARE on disk, each 8 seeds over the same 182 CryptoBench test chains
with per-residue `p` and `y`:

  phase286_full_preds.pt        arm "full"
  phase287_base_preds.pt        arm "base"
  phase287_global_attn_preds.pt arm "global_attn"

Residue order was verified to align with `chain_parse`: len(p) == n_res on 182/182 chains, zero
mismatches. These arms are not the headline model, but the question in stage 2 is about the
**featuriser**, which is identical across all of them and across stack3 — the same one-chain,
hetero-stripped parse. An effect that is a property of the input geometry should appear in any model
trained on that geometry, and having three architectures is a replication the headline file alone
would not give. A null here does not fully clear stack3; a positive here is a property of the input.

## Primary

For each test chain carrying a buried stripped cofactor (stage 1 definition: class "cofactor",
enclosure >= 25, within 5 A of the scored chain), among that chain's **negatives** (`y == 0`):

  cavity-lining = min heavy-atom distance to the stripped group <= 5 A
  matched control = non-cavity negatives of the SAME chain, nearest-neighbour matched on burial
                    (count of chain heavy atoms within 8 A of the residue's heavy-atom centroid),
                    greedy, without replacement, requiring |delta burial| <= 15 atoms

  delta_chain = mean(p | cavity-lining) - mean(p | matched)

`p` = mean over 8 seeds, then mean over the three arms (24 models). Report mean delta_chain over the
affected test chains with a 95% bootstrap CI over chains (5000 resamples, rng seed 0).

Burial matching is the whole point of the design. Cavity-lining residues are buried by construction,
and a model that has learned "buried implies pocket-like" would score them higher with no confound
present at all. The matched comparison asks whether the stripped void raises the score **beyond**
what burial alone explains.

**Material** if the CI excludes 0 and the mean is positive.

## Secondary

1. Unmatched delta (cavity-lining negatives vs all other negatives). Reported next to the primary to
   show how much of the raw gap is burial alone.
2. Top-20 enrichment: per affected chain, take the 20 highest-`p` residues; compute the share that are
   cavity-lining false positives, against that chain's base share of cavity-lining residues.
   Enrichment ratio, bootstrapped over chains.
3. Per-chain AP and per-chain ROC-AUC on affected vs unaffected test chains. Descriptive only —
   confounded by protein family (HEM/FAD proteins are a biased sample), and not a test of anything.

## Replication

The primary is computed per arm as well. The three arms must agree in sign for the finding to stand.
A result present in one arm only is reported as unreplicated and treated as noise.

## Control

The same burial-matched primary with **additive**-class groups (GOL, EDO, PEG, SO4, ...) as the probe
instead of cofactors. Additives are crystallisation artifacts; if the effect is about buried
ligand-shaped voids and not about hetero atoms in general, the additive statistic should be near zero.

## Interpretation fixed in advance

- Primary positive, replicated: the stripped-cofactor void raises predicted probability on residues
  the labels call negative, beyond burial. The featuriser's hetero blindness is a measurable source
  of false positives, and `--keep`-style occupancy features (crypsis) become a real route.
- Primary null: the 20.3% exposure found in stage 1 is exposure only; the model does not convert
  these voids into false positives at a measurable rate. Direction (a) closes, and the audit's
  standing result is stage 1's refutation of leakage plus the modified-residue bug.
- Control positive as well: the statistic is picking up something generic about hetero-adjacent
  surface, not the cavity mechanism, and the primary is not interpretable. Report as inconclusive.
