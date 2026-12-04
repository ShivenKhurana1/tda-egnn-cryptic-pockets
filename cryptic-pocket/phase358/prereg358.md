# Phase 358: the holo-structure oracle, scored on the pocket metric

## Why this is being run, and why it is not a repeat of Phase 312

Eleven routes are closed. Every oracle this project has measured caps well above the headline and nothing realises any of it:

| oracle | cap on strict top-3 | what tried to realise it |
|---|---|---|
| Phase 331a, ranking | 0.825 | Phase 331 null, Phase 338 null |
| Phase 335, re-centring (`oracle_site`) | 0.816 | Phase 335 null |
| Phase 337, union with P2Rank | 0.930 existence | 7 label-free arms null, Phase 338 scorer null |
| Phase 341, the true ligand's identity | +0.000 | nothing left to realise |

What every one of those phases held fixed is **the conformation**. All of them scored the apo chain, its ligand-free PDB
siblings and its AlphaFold model. All three are unbound states. None is the open form.

The conformation was varied exactly once, in Phase 312, which scored the model on each test chain's ligand-bound structure and
measured **+0.042 per-protein ROC-AUC on the 16 strictly cryptic chains, interval crossing zero** (holo_all +0.051). Phase
312's own pre-registered rule was: at least +0.10 open the route, at most +0.03 close it, in between look at the per-protein
detail before deciding. It landed in between and the route was treated as closed.

The problem is that **Phase 312 predates Phase 327**. The candidate-pocket machinery and the strict top-3 metric did not exist
yet, so the oracle was only ever scored on residue-level AUC. This project has since shown repeatedly that residue-level
metrics do not predict pocket selection:

- Phase 337: existence 0.930 against realised 0.693.
- Phase 354: ROC up +0.006 on 3 of 3 seeds while PR stayed flat.
- Phase 352: clustered PR excluding zero while pooled PR failed at -0.0279.

So "+0.042 AUC" is not evidence about strict top-3 in either direction, and the single largest remaining family of ideas in
this field (MD, AlphaFold subsampling, AlphaFlow, BioEmu, Boltz ensembles) is currently closed on the strength of a
measurement taken on the wrong endpoint. This phase takes the measurement on the right one.

**The oracle can never ship.** It reads the answer's conformation. Its only job is to decide whether conformational generation
is worth a large investment, in the same way Phase 341's ligand oracle and Phase 337's union oracle bounded their routes.

## Cost, and why there is no GPU in this phase

None. Phase 312's kernel output `phase312_holo_preds.pt` was recovered intact and already holds, for all 8 seeds and all 180
mapped chains: the per-residue probabilities for `apo`, `apo_re`, `holo_struct`, `holo_3di` and `holo_all`, the official and
main-site labels, and `holo_stats` naming each chain's holo structure with its mapped-residue count and apo-to-holo RMSD. The
one thing it does not store is coordinates, and those are reproducible on a CPU from the deposited structures.

So this phase re-reads an existing oracle through the pocket metric. No training, no inference, no Kaggle quota.

## What has to be rebuilt, and the stage 0 gate

Phase 312 mapped each holo chain onto the apo residue list by global pairwise alignment, keeping only positions where the two
residues are identical, then superposed the apo structure onto the holo frame by Kabsch on the mapped CA atoms so that
unmapped apo residues still have coordinates in that frame. The mapping is reproduced here from the same code path, with the
same aligner (`mode="global"`, match 2, mismatch -1, gap open -6, extend -1) and the same residue rule.

**Stage 0, run and read before any arm: the local reproduction must reproduce the stored `holo_stats` for all 180 chains.**
Four stored quantities per chain are checked, `n`, `n_map`, `rmsd_all` and `rmsd_site`. The counts must match exactly and the
RMSDs to within 1e-3 A. If they do not, the coordinates are wrong and no arm is read. This is the Phase 357 lesson: the
instrument gets verified before the hypothesis.

The probability side needs no gate. Phase 312 already reported `apo_re` against the stored `apo` predictions at max absolute
difference 8.6e-07, so the recompute path is known to reproduce the trained model's apo output.

## Arms: a 2x2 on where the probabilities come from and where the pockets are grouped

Conformation can help in two separate ways and they must not be confounded. A better structure can change the model's
residue probabilities, and it can change the geometry the grouper works in, because in the open state the cavity actually
exists. The 2x2 separates them:

| arm | probabilities from | pockets grouped in | isolates |
|---|---|---|---|
| `apo` | `apo_re` | apo coordinates | the baseline, matched single structure |
| `holo_probs` | `holo_all` | apo coordinates | better probabilities alone |
| `holo_frame` | `apo_re` | holo coordinates | open geometry alone |
| `holo_both` | `holo_all` | holo coordinates | **primary**, the full oracle |

Reported beside them, not gated: `holo_struct` and `holo_3di` in their own frames, which split the oracle into its structural
and its SaProt structural-alphabet halves.

Grouping is the shipped `group_pockets(p, cen)` at its release defaults, k=30, radius 12 A, min_size 3, with no modification.
The hit rule is Phase 327's and Phase 340's: a top-3 pocket centre within **8 A** of the site centre, where the site centre is
the mean of the labelled site residues' per-residue heavy-atom centroids. **The site centre is computed in the same frame as
the pockets**, so a rigid transform of either structure cannot change any arm's result and no cross-frame alignment enters the
metric.

The baseline here is a single apo structure, matched to the holo arm. It is not the deployed protocol, which averages the apo
chain with its PDB siblings and its AlphaFold model, so **the `apo` arm's absolute value is not expected to equal the
published 0.693** and a difference is not a failure. The comparison is internally matched, which is what the oracle needs.

## Populations

- **P1, the hypothesis population:** the 16 strictly cryptic test chains, Phase 276's crypticity labels, main-site labels.
  This is Phase 312's own primary population and the one where the open state should matter most.
- **P2, the powered population:** chains whose site actually moves between the two structures, `rmsd_site > 2.0 A`, official
  labels. Expected near 106 of 180. P1 carries the hypothesis but cannot resolve a small effect, so a second population is
  pre-registered that is defined by the mechanism rather than by the crypticity label.
- **P3, context:** all 180 chains, official labels.
- **The falsification control:** chains whose site barely moves, `rmsd_site <= 1.0 A`. Here the oracle is scoring what is
  nearly the same structure, so it should do close to nothing. **A large gain in the control invalidates the setup rather
  than supporting the hypothesis**, because it would mean something other than conformation separates the two structures,
  such as resolution, a different construct or crystal packing. This is declared now so a positive control result cannot be
  read as a positive finding later.

## Endpoints and the bar

Paired on chains, bootstrap over chains, 4000 resamples, exact sign test on discordant pairs reported beside every interval.

- **Primary: paired top-3 success, `holo_both` against `apo`, on P1.**
- **Co-primary: the same on P2.**
- Secondary: `holo_probs` and `holo_frame` against `apo` on P1 and P2, which attribute any effect to probabilities or to
  geometry; and the paired change in distance from the nearest top-3 centre to the site centre, which is better powered than
  a binary rate.

**The bar is the lower bound of the 95% interval above +0.05 on P1 or P2.** It is set above zero deliberately. A generated
ensemble recovers only a fraction of a true crystallographic open state, so an oracle gain that is merely non-zero does not
justify building one. Anything below +0.05 closes the conformational route properly, on the right endpoint.

**Power on P1 is poor and that is stated before the run.** With 16 chains one conversion is 0.0625, so clearing a +0.05 lower
bound needs roughly 3 net conversions and nothing regressing. P1 cannot resolve a one or two chain effect, which is why P2
exists and why P2 is co-primary rather than secondary. Phase 349's lesson applies directly: a two-seed or two-chain movement
under a spread this wide resolves nothing.

## What each outcome means

- **At least +0.05 lower bound.** Conformational generation is the route, Phase 312's dismissal was an artifact of the wrong
  endpoint, and the next phase builds generated ensembles (AlphaFold subsampling or BioEmu or Boltz) and scores them. The
  oracle's value becomes the target to recover a fraction of.
- **Below +0.05, with the control flat.** The open state does not fix pocket selection. That closes MD, subsampling,
  AlphaFlow, BioEmu and Boltz ensembles in one measurement, on the metric that matters, and it means the twelve closed routes
  are one finding: **the identity of the cryptic site is underdetermined by the apo chain, and it stays underdetermined even
  when the open conformation is handed over**. That is the headline, not a twelfth null.
- **Below +0.05 on P1 but the control also moves.** The setup is confounded and neither reading stands; report that and stop
  rather than interpreting the primary.
