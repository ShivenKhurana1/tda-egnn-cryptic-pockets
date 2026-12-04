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

## Result

**Stage 0 passed on all 180 chains.** The local reproduction of Phase 312's apo-to-holo mapping matched the stored
`holo_stats` exactly: `n` and `n_map` identical on every chain and both RMSDs within 1e-3 A. Zero chains rejected. The
coordinates are therefore Phase 312's coordinates and the arms were read. No GPU was used in this phase.

### The gate is CLOSED

| population | n | apo baseline | `holo_both` | 95% interval | gained | lost | sign p |
|---|---|---|---|---|---|---|---|
| **P1 strictly cryptic** | 16 | 6/16 = 0.375 | **+0.1875** | [+0.000, +0.375] | 3 | 0 | 0.250 |
| **P2 site moves > 2 A** | 107 | 84/107 = 0.785 | **+0.0187** | [-0.037, +0.075] | 6 | 4 | 0.754 |
| P3 all | 180 | 132/180 = 0.733 | +0.0444 | [+0.000, +0.089] | 12 | 4 | 0.077 |
| control, site moves <= 1 A | 27 | 13/27 = 0.481 | +0.0741 | [+0.000, +0.185] | 2 | 0 | 0.500 |

P1's lower bound is +0.0000 and P2's is -0.0374. **Neither clears the +0.05 bar, so the pre-registered verdict is that the
conformational route does not open.**

One correction to my own pre-registration. It projected that "roughly 3 net conversions and nothing regressing" would clear a
+0.05 lower bound on P1. Three conversions with zero regressions is exactly what happened and the lower bound came out at
+0.0000, because with 3 movers in 16 chains about 5% of bootstrap resamples contain none of them. The power projection was
optimistic by at least one chain.

### The open cavity's geometry does nothing, which is the most solid finding here

The 2x2 separates the two ways conformation could help, and the answer is one-sided:

| arm | isolates | P1 | P2 | P3 |
|---|---|---|---|---|
| `holo_probs` | better probabilities alone | +0.1875 | +0.0280 | +0.0389 |
| `holo_frame` | **open geometry alone** | **+0.0625 (1 chain)** | **+0.0000** | +0.0167 |
| `holo_both` | the full oracle | +0.1875 | +0.0187 | +0.0444 |

Handing the grouper the real open cavity, while leaving the probabilities as they are, buys **exactly nothing** on the 107
chains whose site moves (4 gained, 4 lost). The full oracle is no better than the probability half of it on either P1 or P2.
So the pocket machinery is not failing for want of an open cavity to group; it is failing because the residue probabilities do
not mark the right place. That is Phase 337's "selection, not detection" again, now shown to survive even when the site is
physically open.

### The control is not flat, and the per-chain detail explains why

The control gained 2 of 27 and the point estimate (+0.0741) **exceeds P2's (+0.0187)**. The effect is largest where the site
barely moves, which is the opposite of the mechanism's signature. The per-chain numbers show what is happening: both control
conversions are chains that were already sitting just outside the hit radius, at 8.48 A and 8.21 A, and got nudged across it.

Sorting all 48 apo misses by how far they start from the site makes the artifact plain:

| apo misses | n | converted | rate |
|---|---|---|---|
| already within 10 A of the site | 13 | 8 | 0.615 |
| 10 A or further | 35 | 4 | 0.114 |

Most of the headline movement is chains tipping across an 8 A threshold, not pockets being found. Two of P1's three
conversions are of this kind: `5e0v_A` at 8.16 A and `3jzg_A` at 8.21 A. `3jzg_A` is the clearest case, because its site moves
**0.43 A**, so whatever converted it cannot be conformational change. Only `1bzj_A` is a real conformational conversion,
20.93 A to 5.25 A on a site that moves 4.76 A.

### Post hoc, and labelled as such: a hypothesis the gate did not test

Removing the boundary cases leaves a cell where the mechanism could show up cleanly, and it does lean the right way:

| apo misses 10 A or further | n | converted | rate |
|---|---|---|---|
| site still, <= 1 A | 11 | 0 | 0.00 |
| site moves, > 2 A | 18 | 4 | 0.22 |

Fisher exact p = 0.268. The four are `1bzj_A` (20.9 to 5.3 A), `3v55_A` (23.4 to 4.7 A), `5igh_A` (12.8 to 7.9 A) and
`6g6y_A` (10.8 to 2.8 A), and those are not marginal movements.

**This split was not pre-registered and is not a finding.** Phase 349 and Phase 351 are the precedents for what post-hoc
subsetting does in this project, and 0 of 11 against 4 of 18 at p = 0.27 is not resolved by any standard this phase set. It is
a hypothesis: that an 8 A binary threshold mixes real conformational conversions together with boundary noise at a rate that
hides the former inside populations the size of P1 and P2.

### Verdict

The pre-registered reading stands: **the oracle does not clear the bar, so conformational generation is not opened by this
phase.** Two things are now established that were not before, both on the right endpoint:

1. The open cavity's geometry contributes nothing to pocket selection (`holo_frame`, +0.0000 on P2). Any conformational
   benefit would have to arrive through the residue probabilities.
2. The apparent benefit of the true open structure is dominated by chains already within 10 A of the site crossing an 8 A
   line, at 0.615 against 0.114 for chains further out, and it appears in the control where no conformational change exists.

What this phase does **not** establish is that the far-miss effect is absent, because P1 holds 16 chains and the clean cell
holds 29. The bounded experiment that would settle it is extending this oracle to the `csb98` chains, taking the strictly
cryptic count from 16 to about 114, which needs the holo state featurised and scored for 98 chains. That is a GPU job of a
few hours, and it is the only follow-up this result justifies.

Two caveats on its value, stated now. The baseline here is a single apo structure, 6/16 on the strictly cryptic chains against
the shipped 0.693 on the 114-chain instrument, because the deployed protocol averages the apo chain with its PDB siblings and
its AlphaFold model and that was not reproduced. A depressed baseline gives the oracle more room, so the null on P2 is
conservative, but part of P1's three conversions may be recoverable by structure averaging alone, which already ships. And
every conversion above uses the deposited open structure: a generator would have to produce a 4.76 A site rearrangement
correctly to convert `1bzj_A`, which is the bar Phase 312 was right to be sceptical of.

Strict top-3 on the shipped instrument is unchanged at 0.693.
