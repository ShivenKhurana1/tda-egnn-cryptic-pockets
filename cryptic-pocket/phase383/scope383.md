# Phase 383 scope — the ENM-conformer run, and why I do not recommend it

This is a scope, not a pre-registration and not a result. Nothing was computed for it; every number below is
read from an existing artefact and cited.

## 0. A correction I owe before anything else

Across Phases 371-374 and in four messages since, I described Phase 350's elastic-network result as a
premise that still holds, quoting "the ENM openness anti-correlation, −0.820 on the corrected clean set"
and calling the mechanics route the one live hypothesis. **That is wrong, and it inverts what Phase 350
found.**

The −0.797 median (and the −0.820 / −0.825 / −0.831 variants I quoted on the clean subsets) is Phase 350's
**gate 0a**: the anti-correlation between the network's mean-square fluctuation and burial, which
`prereg350.md` states is "the standard behaviour of an elastic network and is therefore a check on the code
and not on the hypothesis." It passing is what makes the null credible, not what keeps the route open.

Phase 350 tested the hypothesis. All three stage-0 gates passed, and every arm lost:

```
base 0.687 | omax 0.549 | oslope 0.447 | hinge 0.563 | pxo 0.667 | pxoh 0.672     (CV success@3)
arms clearing the bar with the guard: none
```

Openability is real signal — pocket-level AUC 0.639 for `open_max`, 0.700 for `hinge`, against 0.5 — and it
is **strictly dominated and anti-additive**: adding it to the probability map makes the ranking worse. Phase
350's kill criterion fired, and its pre-registered conclusion was explicit: the mechanics route closes, all
three physical descriptions of the problem are bounded, and "the project stops running selection experiments
and writes up." I should have been reporting that, and instead I offered the route as alive.

## 1. What an ENM-conformer run would be, and how it differs from Phase 350

Phase 350 held pocket identity fixed — "candidates are not re-detected on deformed structures and no
pocket's residue set changes, so an arm can only reorder the pool" — and used mechanics as a **re-ranking
feature**. That is an output transformation, the same family as Phase 335 (re-centring), Phase 379
(candidate count), Phase 381 (ranking rule) and Phase 382 (learned scorer), all of which are now null.

An ENM-conformer run is a different experiment: deform the apo structure along the soft modes, **recompute
every structure-derived input**, run the model on each conformer, aggregate the residue probabilities, and
only then group and rank. It changes the model's input rather than rearranging its output, which is what
Phase 382's conclusion pointed at. So the idea is not refuted by Phase 350. It is bounded by something else.

## 2. The ceiling is already measured, and it is small

> **Re-read on homology-clean chains (Phase 384).** Both bars below have now been re-read after the
> Phase 374 flag correction. The conformation-sampling ceiling is **+0.0366 [−0.0188, +0.0959] on the
> homology-clean 12** (published +0.0424 on the mixed 16), and the ligand oracle is **−0.028
> [−0.083, +0.000] on the clean 36** (published +0.000 on the mixed 113). Neither moved in the
> direction that would reopen a route, so the recommendation below stands and is slightly
> strengthened. See `phase384/RESULTS384.md`.
>
> **Phase 385** then read Phase 350's own openability arms on cryptic chains for the first time —
> the protocol there selected on CV and never reached strict. On the 37 homology-clean cryptic
> chains the best arm ties the shipped configuration at exactly +0.000 and the rest lose, with the
> same ordering CV showed. All three bars are therefore closed on homology-clean cryptic chains.
> See `phase385/RESULTS385.md`.

Phase 312 exists precisely for this. Its own docstring: *"This is the ceiling for any conformation-sampling
approach (MD, BioEmu, AF2 subsampling): if the trained model cannot find a cryptic pocket even in the
structure where it is open, generating open states cannot help."* It hands the trained 8-seed model the true
ligand-bound backbone at test time, sequence-mapped, ligand atoms never used:

| group | n | apo | holo_struct | holo − apo [95%] |
|---|---|---|---|---|
| **cryptic16** | 16 | 0.6496 | 0.6920 | **+0.0424 [−0.0048, +0.0994]** |
| rest | 164 | 0.8931 | 0.8995 | +0.0064 [+0.0004, +0.0124] |

`holo_all` (structure and 3Di) reaches 0.7007, so +0.051 is the most the true open state is worth. 8 of 8
seeds win and 11 of 16 proteins improve, so the *direction* is solid; the magnitude is +0.04 protein AUC
with a bootstrap interval that includes zero.

Two further discounts apply to that ceiling:

1. **It is detection AUC, not the project's metric.** The primary endpoint is top-3 pocket success. There is
   no measured conversion, and the one oracle that tested the conversion went nowhere: Phase 350 records
   that Phase 341 "handed the model the true ligand and strict top-3 moved +0.000."
2. **ENM conformers approximate the holo endpoint badly, by Phase 350's own construction.** Deformations are
   1.5 A RMSD, rigid-residue propagation, "sidechains do not rearrange and bond lengths are not preserved" —
   `prereg350.md` calls this "the main reason to expect a null". A large share of cryptic opening is rotamer
   rearrangement, which this network is blind to.

So the run would be chasing a fraction of +0.042 AUC on a metric that has never been shown to convert, with
an approximation the repo already documents as unable to represent the relevant motion.

## 3. Three things Phase 312 does not bound — the honest case for running something

(a) **Training-time augmentation.** Phase 312 trained on apo and substituted the structure at test time
    only. Training on conformer ensembles changes what the model learns, not merely what it sees. Untested.

(b) **Ensemble aggregation over conformers.** Phase 312 used one holo structure. Averaging predictions over
    many conformers could reduce variance even if no single conformer is better. Partly measured already:
    `records327.py`'s `dep()` averages apo with sibling and AlphaFold structures, and Phase 322's structure
    averaging is in the deployed pipeline, so the mechanism is live and its value is bounded by those.

(c) **Perturbation versus opening.** The model might respond to *any* coordinate perturbation — a
    test-time-augmentation effect — rather than to opening specifically. This is the control that decides
    whether (a) and (b) mean anything, and it is cheap: random-direction deformations at matched RMSD.

Without (c), a positive result from (a) or (b) is uninterpretable.

## 4. What it would cost, and what already exists

Most of the machinery is built and validated:

- `phase350/enm350.py` (94 lines) already builds the Hessian (13 A contact cutoff on residue centres),
  diagonalises it, discards the six zero modes, and generates equal-energy deformations. Gate 0a passed, so
  the network is known-good.
- `phase312/build_nb312.py` already recomputes **every** structure-derived input for an alternative
  structure with Phase 48's code, and asserts the apo path reproduces the stored features — Phase 312's own
  check came back at `apo_re_vs_apo_max_dp = 8.6e-07`, and its `apo_re` arm equals `apo` to 13 decimals.

Costs, from the logs:

| arm | work | cost |
|---|---|---|
| test-time only, (b) + (c) | feature recompute for 182 chains x (1 + N) states, then inference on the 8 existing checkpoints | Phase 312 did 182 x 2 states; N=20 is roughly 10x that feature work, **no training** |
| training augmentation, (a) | pretrain + finetune, 8 seeds, with the pool multiplied by (1 + N) | pretrain alone is **60.6 min for 8 seeds on a Tesla T4** at 7,004 chains (`phase266b` log), so N=4 is about **5 GPU-hours of pretrain**, plus 8 finetunes, and Phase 349's rule requires 8 seeds for any retrained claim |

The test-time arm is cheap. The training arm is the expensive one and is the only one that tests something
Phase 312 does not already bound.

## 5. Gates and bars I would fix in advance, if it runs

- **Identity gate.** The apo recompute reproduces the stored features, reusing Phase 312's own assertion.
  Void the run if it fails.
- **Control gate.** Random-direction deformations at matched RMSD, reported beside the mode-direction arms.
  If random matches modes, the effect is perturbation robustness and the phase says so.
- **Ceiling gate.** The same arms on the Phase 321a holo siblings. If ENM conformers beat the true holo
  state, the pipeline is wrong, not the physics.
- **Bar.** The project's +0.02 on CV success@3 under the Phase 327 guard, with residue AUC reported beside
  it and **not** as the selector — the last five phases all turned on that distinction.
- **Populations.** `strict_clean` 37 primary, per Phase 374; never the mixed 114.
- **Kill criterion**, stated before running, since Phase 350's has already fired once.

## 6. Recommendation

**Do not run the training-augmentation arm.** The ceiling for conformation sampling is +0.042 protein AUC on
16 cryptic chains with an interval including zero, the metric it moves is not the project's primary one, the
one oracle that tested the conversion moved +0.000, and the conformer generator cannot represent the motion
most cryptic sites use. Spending 5+ GPU-hours and eight seeds against that is not a good trade.

**If anything runs, run the cheap test-time arm (b) with the random-direction control (c)** — no training,
reuses two validated scripts, and settles whether conformer averaging adds anything beyond the structure
averaging already deployed. Treat it as a bounded measurement for the write-up, not as a route to +0.02.

**The cheaper and more valuable measurement is elsewhere.** Phase 312's ceiling was computed on `cryptic16`,
and Phase 374 later showed that **4 of those 16 chains are leaked** (`1bzj_A`, `2rfj_B`, `6n5j_B`, `7f2m_B`).
The conformation-sampling ceiling has therefore never been read on homology-clean chains, and the same is
true of Phase 341's ligand oracle. Those two oracles are the bars that four separate nulls are judged
against, including this one. Re-reading them on the clean 12 needs the Phase 312 prediction dump from
Kaggle and no GPU — the same pattern as Phases 377 and 378, where re-reading published figures on corrected
flags changed them by up to 7 points.

My recommendation is therefore: correct the oracles first, and let the corrected ceiling decide whether any
conformer run is worth a GPU-hour.
