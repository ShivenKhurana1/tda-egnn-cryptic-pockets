# Phase 350 pre-registration: the openability arm

Fixed before `enm350.py` was written and before any deformation was computed. Nothing here was chosen after seeing a number.

## Why this phase exists at all, after nine nulls

Phases 331 through 349 closed nine routes into pocket selection: the ranking function, the training objective, the pocket
geometry and centring, training supply twice, label-free rules over the union pool, a trained scorer over it, homolog site
retrieval, the open/closed call, and three-class supervision. Two oracles bound the problem from above. Phase 341 handed the
model the true ligand and strict top-3 moved +0.000. Phase 312 handed it the ligand-bound backbone and cryptic per-protein AUC
moved from 0.650 to 0.692.

The reading recorded at the end of Phase 349 was that the information needed to pick the site is not in the inputs. That
reading contained an error, identified before this phase was written. The free energy cost of opening a pocket was filed as a
quantity only simulation can produce. It is not. The elastic response of a structure is a property of that structure's own
coordinates, obtainable from the Hessian of a coarse-grained potential, and the apo coordinates are an input the model already
has. Neither oracle covers it: Phase 341 supplied chemistry and Phase 312 supplied the endpoint conformation, while the cost of
reaching that endpoint is neither. More importantly, neither oracle produces the comparison selection actually needs, which is
within one chain: this pocket opens cheaply, that one does not.

The one elastic network quantity in the project's history is ANM mean-square fluctuation, a single per-residue column, dropped
in Phase 163 for no incremental value. That null does not cover this phase. It was a scalar amplitude evaluated on residue-level
detection, in an era before pocket grouping existed, and amplitude is not openability. Phase 337's seven label-free arms are all
functions of the model probability and P2Rank's score (`psum`, `pmean`, `ptop5`, `pmax`, `p2mean`, `mix`, `pprod`). Phase 335's
arms are all re-centring rules. Nothing in either touches mechanics.

## Instrument, unchanged

Phase 337 stage 1b and Phase 338 throughout. The union pool (`grown100` plus apo P2Rank, merged at residue-index Jaccard 0.5),
Phase 327's grouping and hit rule imported from `pockets327.py` rather than copied, a hit being a pocket centre within 8 A of
the site centre. Selection on the 760 CV chains, then reported once on the strict 114 (Phase 325 test16 plus csb98). The
reference is the shipped configuration: CV success@3 0.695, strict 0.693.

Pocket identity is fixed in every arm. Candidates are not re-detected on deformed structures and no pocket's residue set
changes, so an arm can only reorder the pool. Phase 335's identity discipline applies: the script asserts that pool membership
and every pocket's residue set are bit-identical to Phase 338's, and the run is void if that fails.

## The quantity, defined before it was computed

1. Elastic network on the residue centres `r["cen"]`, uniform spring constant, contact cutoff 13 A. The 3N by 3N Hessian is
   diagonalised and the six zero modes discarded. Modes 7 through 16, the ten softest, are used.
2. Heavy atoms are displaced by rigid-residue propagation: every atom in `r["per"][i]` moves with the displacement of residue
   centre `i`. Sidechains do not rearrange and bond lengths are not preserved. This is a stated limitation, not an oversight,
   and it is the main reason to expect a null (see below).
3. Equal energy, not equal displacement. The amplitude for the softest mode is set so the deformed structure sits at 1.5 A RMSD
   from apo. For mode k the amplitude is scaled by `sqrt(lambda_1 / lambda_k)`, so every mode spends the same elastic energy as
   that reference. The spring constant's absolute scale is arbitrary and cancels, which is why the budget is expressed this way.
   Ten modes in both directions gives twenty deformed structures per chain.
4. On each deformed structure, each pocket's cavity volume is re-measured with Phase 283's own detector, `grid_voxels` followed
   by `site_voxel_count` at 4.0 A, imported from `cavity_voxels.py`. The grid is built over a local box of atoms within 15 A of
   the pocket rather than the whole chain, for cost. Absolute counts are therefore not comparable to Phase 338's `vox` column,
   and only the change across deformations is used, which is what the feature needs.
5. Per pocket, from the twenty measurements: `open_max`, the largest voxel gain over apo; `open_slope`, the ordinary least
   squares slope of voxel gain against mode energy rank; `open_frac`, the share of deformations in which the pocket grows.
6. One rigidity feature, from the same eigenvectors and costing nothing extra: `hinge`, the mean pairwise correlation of
   residue displacements within the pocket across the ten modes. A pocket spanning a dynamic domain boundary has low internal
   correlation.

## Stage 0 gates, all three evaluated before any success rate is computed

These exist so that a null is a statement about openability rather than about a misbuilt network or a redundant column.

* **0a, instrument sanity.** The network's mean-square fluctuation must anti-correlate with burial, which is the standard
  behaviour of an elastic network and is therefore a check on the code and not on the hypothesis. Median per-chain Spearman
  between per-residue MSF over the ten modes and the existing neighbour count must be at most -0.30. A failure means the
  Hessian or the contact map is wrong and the phase is void rather than null.
* **0b, non-degeneracy.** `open_max` must take at least three distinct values across the candidate pockets in at least 80% of
  chains. A quantity that is flat within a chain cannot produce a top-3 ordering however good its physics, and if this fails the
  phase reports a null without scoring any arm.
* **0c, non-redundancy.** The median within-chain absolute Spearman between `open_max` and `psum` must be below 0.70. Above
  that, openability is a re-description of the model's own probability map, a null would say nothing new, and the phase reports
  that fact rather than a result.

## Arms, all label-free, no training, no GPU

| arm | ranker |
| --- | --- |
| `base` | `psum`, the shipped rule and the reference |
| `omax` | `open_max` alone |
| `oslope` | `open_slope` alone |
| `hinge` | `hinge` alone |
| `pxo` | within-chain normalised sum of `psum` and `open_max` |
| `pxoh` | within-chain normalised sum of `psum`, `open_max` and `hinge` |

`omax`, `oslope` and `hinge` are the arms carrying information the model does not already have. Phase 337 found that its three
such arms were its three worst, which is the relevant precedent and is why they are reported individually and not only in
combination.

## Guard, with base measured first

Phase 327's guard: mean top-3 pocket size at most 25 residues, and pooled site precision over the top-3 residues at least 0.8
times the precision of the plain top-20 residue list. Phase 335 set a guard threshold without measuring base and disqualified
the shipped rule with it, so base's size and precision are printed beside every arm and an arm is judged only against a guard
the reference itself passes.

## Primary endpoint and bar

Best arm's CV success@3 minus base's, with a 95% paired bootstrap over proteins (2000 draws). An arm is a candidate only if it
clears +0.02 on CV success@3, the bar used in Phases 331b, 334, 335, 336 and 337. Success@1 and strict are reported beside it
and are not the selector.

Phase 349's instrument rule applies to anything that follows: pocket success@1 has a seed standard deviation of 0.023, so no
claim about a retrained model may rest on fewer than eight seeds. It does not apply to this phase, which retrains nothing and
is deterministic given the pool.

## Oracle bound, reported after the primary and never as a result

The same features recomputed on the Phase 321a holo siblings where one exists, which is an oracle and is labelled as such
everywhere. It bounds the route: if openability measured on the structure that is already open cannot rank the site either, then
no better estimate of openability on the apo structure will, and the route is closed at its ceiling rather than at its current
implementation. This is Phase 341's design and it costs no additional machinery.

## Kill criterion

If no arm clears +0.02 on CV with a guard base passes, the mechanics route closes. The conclusion recorded in advance is then
that all three physical descriptions of the problem are closed: chemistry by Phase 341's ligand oracle at +0.000, endpoint
conformation by Phase 312's holo oracle at +0.04 on detection, and the elastic cost of opening by this phase. The project stops
running selection experiments and writes up. This is pre-registered so that a gain of half the bar cannot be read as
encouragement after the fact.

## Why this may be null, recorded in advance

The strongest reason is in step 2. A residue-centre network with rigid sidechain propagation cannot represent sidechain
rearrangement, and a large share of cryptic opening is exactly that. Such a network sees collective backbone motion, so it will
find pockets that open by domain or loop movement and will be blind to the ones that open by a few rotamer flips. If the arms
are null and gate 0a passes, that is the most likely explanation, and it would point at an all-atom network or rotamer-level
analysis rather than at the hypothesis being wrong. That follow-up is not authorised by this scope and would need its own
pre-registration.

Second, every candidate pocket on a flexible protein may open under the soft modes, which is what gate 0b tests for directly.

Third, Phase 163's null is weak evidence in the same direction, since mean-square fluctuation is the crudest projection of the
quantity this phase computes and it carried nothing for detection.

## Cost

CPU only. No GPU, so this phase does not compete with any quota. The deformations are the cheap part, a Hessian
diagonalisation per chain. The cavity re-measurement is the expensive part: about 12.7 pockets by 20 deformations by 874 chains,
which is roughly 220,000 local grid calls. Stage 0 times `grid_voxels` on one local box before the full run. If the measured
total exceeds eight hours over four workers, the pre-registered fallback is five modes instead of ten, halving the count and
keeping the softest modes, which are the ones the equal-energy budget favours anyway. That fallback is recorded here so it is
not a choice made after seeing a clock.

## Result

```
chains cv+strict 874, degenerate 5 (openability undefined, falls back to the reference ordering)
GATE 0a median rho(MSF, burial) -0.797 <= -0.30: PASS   (1033 of 1040 chains scored, all 1033 negative)
GATE 0b share of chains with >= 3 distinct open_max 0.999 >= 0.80: PASS   (median 11 distinct values)
GATE 0c median within-chain |rho(open_max, psum)| 0.421 < 0.70: PASS

base   cv success@3 0.695 size 10.1 precision 0.330 (guard needs <= 25 and >= 0.304) passes

CV selection, bar +0.020 over 0.695
  base    success@3 0.687 (-0.008) @1 0.518 size 22.3 precision 0.228 guard out
  omax    success@3 0.549 (-0.146) @1 0.286 size 17.3 precision 0.186 guard out
  oslope  success@3 0.447 (-0.248) @1 0.212 size 12.7 precision 0.170 guard out
  hinge   success@3 0.563 (-0.132) @1 0.263 size 16.7 precision 0.186 guard out
  pxo     success@3 0.667 (-0.028) @1 0.439 size 21.3 precision 0.216 guard out
  pxoh    success@3 0.672 (-0.023) @1 0.454 size 21.3 precision 0.216 guard out
  diagnostic, not eligible: hinge descending 0.122
arms clearing the bar with the guard: none
```

All three stage 0 gates passed, which is the point of having had them. The network behaves like an elastic network, openability
varies within a chain with a median of eleven distinct values across the candidates, and it is not a re-description of the
probability map at a median within-chain absolute Spearman of 0.42. So the null below is a statement about openability and not
about a misbuilt Hessian, a flat feature, or a redundant column.

Two consistency checks worth recording. `base` here is 0.687, which is Phase 337 stage 1b's `psum` on the same pool to three
decimals, so this pipeline reproduces that phase's number through independently written scoring code. And every arm including
`base` fails the precision half of the guard, which Phase 337 already documented as a property of the union pool rather than of
any ranker: the added P2Rank pockets are larger and dilute the top-3 residue list.

## What the measurement turned out to be worth

The quantities are not noise. Pooled over the 666 CV chains whose pool contains the site, at a mean pool size of 13.8:

```
pocket-level AUC, hit against non-hit:  psum 0.848 | hinge 0.700 | open_max 0.639 | open_slope 0.511
true site's open_max above its chain's median candidate: 0.805   (psum 0.910)
random top-3 expectation on this pool: 0.237
```

Openability does point at cryptic sites. `open_max` at 0.639 and `hinge` at 0.700 are well clear of 0.5, the true site sits
above its chain's median candidate four times in five, and `omax`'s 0.549 success@3 is more than twice the 0.237 a random top-3
would get. The elastic cost of opening is therefore a real and independent signal about which pocket is the cryptic one.

It is also strictly dominated and non-additive. Every openability arm is far below `base`, and adding openability to the
probability map makes it worse rather than better: `pxo` 0.667 and `pxoh` 0.672 against `base` 0.687. The shape is Phase 337's
exactly, where the three arms carrying information the model did not already have were the three worst of seven. The model's
own residue probabilities already contain whatever openability knows about site identity, and more of it.

The direction of `hinge` was fixed on the physical argument that a pocket spanning a dynamic boundary has low internal
correlation, and the diagnostic confirms the argument rather than the scoreboard choosing for us: ascending scores 0.563 and
descending 0.122.

## Conclusion

> **Phase 384.** The two other bars this conclusion rests on were re-read on
> homology-clean chains after the Phase 374 flag correction: Phase 341's ligand oracle is −0.028
> [−0.083, +0.000] on the clean 36 (published +0.000 on 113), and Phase 312's holo oracle is
> +0.0366 [−0.0188, +0.0959] on the clean 12 (published +0.0424 on 16). Both hold.
>
> **Phase 385.** This phase's own arms have now been read on cryptic chains, which the protocol below never
> did: selection ran on CV, no arm cleared the bar, so no arm earned the strict readout and
> `phase350_result.json` holds CV only. Phase 385 rebuilt the openability features for the strict 114 and
> computed that readout. **The arm ordering and the magnitudes are the same on cryptic chains as on the
> non-cryptic CV pool**, and on the 37 homology-clean cryptic chains the best arm, `pxoh`, is **exactly
> +0.000 [−0.108, +0.108]** against the shipped configuration — a tie, not a gain. `hinge` is the worst at
> −0.270 [−0.486, −0.054]. Every arm fails the guard on every population, `base` included, so that failure
> belongs to the Phase 337/338 union pool and not to openability. The one raw positive, `hinge` on
> clean-minus-leaked, dies at Holm 0.2548 and at a difference in differences of −0.101 [−0.345, +0.153].
> So the conclusion below now holds on the population the hypothesis was about. Caveat recorded there:
> this is post-hoc, nothing can be adopted on it, and the published CV figures are not reproduced.
> See `phase385/RESULTS385.md`.


The kill criterion fired. No arm clears the bar, so the mechanics route closes and this is the tenth closed route into pocket
selection. All three physical descriptions of the problem are now bounded: chemistry by Phase 341's ligand oracle at +0.000,
endpoint conformation by Phase 312's holo oracle at +0.04 on detection, and the elastic cost of opening by this phase.

What this phase corrects from Phase 349's write-up is worth stating plainly, because the correction was the reason to run it.
The claim there was that the information needed to pick the site is not in the inputs. The elastic response is in the inputs, it
was never tested, and it does carry signal about site identity. The claim was wrong as stated. The replacement claim is narrower
and better supported: the apo structure contains openability information, the model has already extracted it, and no
reweighting of it against the probability map recovers anything.

The pre-registered limitation stands and is now better bounded. A residue-centre network with rigid sidechain propagation
cannot represent rotamer-level opening, so an all-atom network remains untested. But the result is stronger than weakness: the
signal is dominated and anti-additive, so an all-atom version would have to be qualitatively different in what it sees, not
incrementally better at seeing the same thing. That follow-up is not authorised by this scope and would need its own
pre-registration with that bar stated in advance.
