# The nulls: what this project has measured and closed

A single reading of the seven refuted or bounded hypotheses behind the current deliverable, with the
figure each one actually turned on. Written after Phases 374-385 corrected the homology flags, so every
figure here is on the corrected split; where a phase's original reading differed, both are given.

Nothing in this file is new evidence. It is a consolidation, and its purpose is to make the shape of the
remaining problem legible: **the loss is not in the pocket stage, and it is not in any of the three
physical descriptions of crypticity this project has been able to compute.**

## 0. The standard each null was judged against

Fixed before any of these phases ran, and unchanged throughout:

* **Primary metric** top-3 pocket success at DCC <= 8 A. Goal 0.80.
  > **Audited by Phase 406.** The DCC is measured to the mean centroid of *all* labelled site residues, so a
  > multi-lobe site is scored against a point that may lie on neither lobe. 29.8% of the cryptic 114 and ~46% of
  > CV and test-other have multi-lobe sites at 8 A single-linkage; only **3 chains in the whole project** are
  > unhittable (centroid > 8 A from every residue of its own site) and **none of them is in the clean 37**.
  > Against a nearest-lobe rule the all-114 success@3 is understated by **+0.061 [+0.009, +0.114]** while the
  > clean-37 figure is **unchanged (+0.000)**. The published rule is kept as the primary metric, since nothing
  > external reports the repaired one; the nearest-lobe figure is a reported companion. Note it is not a
  > relaxation: it fails 2 chains on the 114 and 1 on the clean 37 that the published rule passes.
* **Adopt bar** +0.02 on the CV 760, which is the selection instrument. Phase 341 used an absolute
  equivalent (CV 0.715 against a 0.695 baseline).
* **Guard** (Phase 327) mean top-3 pocket size <= 25 **and** pooled top-3 site precision >= 0.8 x p20,
  computed per population. An arm that wins on the metric and fails the guard is not adoptable.
* **Selection on CV, reported once on the held-out instruments.** Strict 114 is the cryptic instrument
  (16 CryptoBench strict cryptic + 98 cryptic-site-benchmark chains); test-other 166 is the
  general-difficulty comparator.
* **Intervals** 10,000-resample chain bootstrap, seed 0, paired within chain for differences.

Two populations matter for reading everything below. **Strict clean 37** is the homology-clean cryptic
set after Phase 374/376: 37 of the 114 cryptic chains have no training-side homolog at 30% identity.
**CV 760** is the population used for selection. ~~The Phase 96 pool proteins; it is not cryptic and has
never been homology-screened at all.~~ **Corrected by Phase 399:** the CV 760 is **CryptoBench train (700)
plus val (60)**, apo chains, built in `records327.py` from `cryptobench_dataset.json` and scored
held-out-by-fold on CryptoBench's own published 4-fold partition. They are not Phase 96 pool chains. They
are now screened: see the Phase 399 addendum below.

Current deliverable on those populations: strict 114 top-3 **0.693**, strict clean 37 top-3 **0.622**
[0.459, 0.784], per-chain residue AUC 0.740-0.753, test-other 166 top-3 **0.777**.

> **Phase 406, the hit criterion.** Under a multi-site-aware rule (DCC to the nearest lobe centroid instead of to
> the mean of the whole site) these become strict 114 **0.754**, strict clean 37 **0.622** (unchanged), test-other
> 166 **0.795**, CV 760 **0.730**. Under a pure membership rule (the pocket contains a site residue) they are
> 0.851 / 0.730 / 0.868 / 0.837, which is an upper bound on criterion generosity rather than a better
> measurement, since membership ignores pocket size. The selected grouping configuration is `("grow", 30, 12.0)`
> under both rules, and Phase 398's pool exhaustion is unchanged on the clean 37: **14 of 37 chains have no hit
> at any depth under either criterion**, so that finding is not a scoring artefact.

## 1. The nulls in one table

| phase | hypothesis tested | selection | result | verdict |
|---|---|---|---|---|
| **335** tier 1 | re-centre the reported pocket by a label-free rule (7 rules) | CV 760 | best `top8` **-0.009**; strict 0.693 -> 0.667, paired **-0.026** [-0.061, +0.000] | not adopted |
| **341** | condition pocket scoring on the ligand's chemistry (9 interaction features) | CV 758 | best `A+LX` gbm CV **0.693** (-0.003) vs bar 0.715; strict **+0.000** [-0.062, +0.062] | kill criterion fired |
| **350** | rank by the elastic cost of opening (6 ENM openability arms) | CV 760 | best `pxoh` **-0.023**; every arm guard-out | kill criterion fired |
| **379** | report more candidates, or more of them | clean 37 + CV | no guard-passing K beats **0.622**; K=120/depth-12 is +0.162 and **guard-infeasible** | not adopted |
| **381** | a better pocket ranking rule (16 label-free rules) | CV 760 | best `max` **+0.0040**; clean 37 **+0.0000** [+0.0000, +0.0000] | not adopted |
| **382** | a *learned* pocket-level scorer (27 features, logreg + HGB, 12,119 pockets) | CV out-of-fold | depth 3 **+0.0132**; clean 37 rank 1 **+0.0000** [-0.0811, +0.0811] | not adopted |
| **385** | the Phase 350 arms, read on cryptic and homology-clean chains for the first time | — (post-hoc) | best `pxoh` **+0.000** [-0.108, +0.108]; worst `hinge` -0.270 [-0.486, -0.054] | nothing adoptable |

And the two oracles these are judged against, re-read on homology-clean chains in Phase 384:

| oracle | what it bounds | published | **homology-clean** |
|---|---|---|---|
| Phase 312 holo-structure | **every** conformation-sampling method (MD, BioEmu, AF2 subsampling) | +0.0424 [-0.0058, +0.0963] protein AUC, n=16 | **+0.0366** [-0.0188, +0.0959], n=12 |
| Phase 341 ligand | knowing the exact molecule that made the label | +0.000 [-0.062, +0.062] top-3, n=113 | **-0.028** [-0.083, +0.000], n=36 |

Both bars survived the homology screen and both moved **against** the project.

## 2. Group A: every post-hoc transformation of a fixed residue-probability map

Five of the seven nulls share a structure. The EGNN emits a residue probability map; each arm takes that
map as given and transforms what is built or reported from it. They are now exhaustive over that space:

| what is transformed | phase | best guard-passing gain, clean 37 |
|---|---|---|
| which residues become a pocket centre | 335 tier 1 | -0.026 on strict 114 (clean split not read) |
| how many candidates, and how many are shown | 379 | **+0.000** |
| the order the pockets are reported in (closed-form rules) | 381 | **+0.0000** |
| the order the pockets are reported in (learned, 27 features) | 382 | **+0.0000** at rank 1 |
| the order, using elastic-network openability | 350 / 385 | **+0.000** |

**The reason they all fail is one fact, and Phase 380 located it.** At the adopted geometry the generator
produces 2.89-3.03 pockets per chain, so "top 3" is very nearly "all of them": pool reach equals
success@3 exactly on the clean 37, 0.622 = 0.622. There is nothing for a ranker to reorder. Enlarging the
pool does create ranking headroom - on CV, `grow_K60_d6_m2` reaches 0.875 against success@3 0.609, and on
the clean 37 the best guard-passing reach is 0.811 against 0.568 - and then nothing in Group A can collect
it. Phase 381's rule family closes 6.8-7.9% of the gap at the rich geometries; Phase 382's learned scorer
closes **5.3%** of a 0.493 rank-1 gap out-of-fold.

> **Phase 408 (`5523e08`) quantified the cause this paragraph names, and added what it did not say.**
> The three-pocket budget is a property of `pockets()`: the candidate set is the **K most probable
> residues**, K = 30 adopted. Varying only K, pool reach on the clean 37 climbs 0.6216 (K=30) ->
> 0.7027 (40) -> 0.7838 (120) -> **0.8378** (480), and on strict 114 to **0.8860**, while **hit@3
> stays flat** (0.6216 -> 0.6486; 0.6930 -> 0.7018). So the bottleneck is coverage at K = 30 and
> **ranking at K >= 80** — and Phases 381 and 382 swept ranking at K = 30, where no ranking problem
> existed. Their "no" is sound at the adopted configuration and **says nothing about K = 120**; that
> is a scope limit on the two rows above, not a reversal.
>
> Two further facts, neither previously recorded. **The guard's precision limb is what forbids every
> expansion**: pooled top-3 precision fails from K = 40 on both populations (clean 37 by 0.0105,
> 0.2230 against 0.2335) while the size limb passes until K = 320, at a mean top-3 pocket of 11.6
> residues — not the bloated pocket the guard was written to prevent. And **the probabilities are not
> the limit**: on a chain the model hits, its most probable residue is a site residue (median rank 1);
> on a chain it misses, a site residue still sits at median rank 32 of 191. Of the 14 unreachable
> clean chains, 6 are already candidates at K = 30 (a centroid failure, matching Phase 406's
> criterion B), 7 more arrive by K <= 480, and **exactly 1 of 37** has no site residue in the top 480.
> Separately, P2Rank reaches 5 of those 14 and 15 of strict 114's 34, giving union coverage of
> **0.7568** and **0.8333** — the two generators are complementary, not nested.
>
> **Phase 409 (`c38d82c`) closed the scope limit above, and the two nulls survive it.** Both published
> scripts were re-run with K = 40/80/120/240 added to their grid (the published grids and both output
> files reproduce **byte-identically** with the override unset). At K = 120 the oracle headroom at
> depth 3 is **+0.1434** on CV, +0.1404 on strict 114 and +0.1351 on the clean 37 — about sixteen times
> what exists at K = 30. Against that, the best of Phase 381's sixteen label-free rules gains
> **+0.0026 on CV** (1.8% of it, nothing clearing the bar at any K), and Phase 382's learned scorer is
> **negative at depth 3 at every geometry** (logreg −0.0013 to −0.0053; HGB −0.0026 to −0.0053),
> positive only at rank 1 (+0.0171, +0.0237) — the same dissociation Phase 382 found, at a budget four
> times larger and with 7,511 training pockets instead of 2,301.
>
> So the rows above are confirmed rather than rescoped, and for a stronger reason than they could give
> themselves: not "there was nothing to rank" but **"these features cannot tell a cryptic site from a
> decoy pocket."** Beyond K = 40 coverage and the shipped metric move in *opposite* directions — CV
> reach 0.7118 -> 0.8776 while success@3 falls 0.7105 -> 0.6868. Every K >= 40 cell also fails the
> guard's precision limb on CV, so none was adoptable in any case, as Phase 409 pre-registered before
> computing anything.

> **Phase 410 (`2a77ec1`) closed the last object in this group.** Phases 380-382 and 409 all sweep or fit
> over the same two things: 27 hand-made scalars and a monotone function of residue probability. Phase 410
> tested the remaining one — the pocket as a **geometric set of residues** (per-residue atom counts, atomic
> radius of gyration, burial at 6/8/10/12 A) through three E(3)-invariant message-passing layers, trained
> with a listwise softmax over each chain's pockets. Three arms separate the two changes: A = Phase 382's
> scalars with its classifier (reproduced exactly, 1e-12, 8 figures), B = the same scalars with the listwise
> loss, C = the structural set with the listwise loss. On CV at K=120, depth 3, against `sum` 0.6921:
> A 0.6895, B 0.6888, **C 0.6487**. `B - A` = **-0.0007** (the objective is worth nothing), `C - B` =
> **-0.0401** (the representation actively hurts). Nothing beats `sum` at depth 3 at either budget or on any
> population; **100% of the +0.1434 headroom is uncollected**. Arm C's deficit grows with the budget
> (-0.0026 at K=30, -0.0434 at K=120) on a fixed architecture and schedule, which is the signature of
> under-training rather than of an uninformative representation — so this closes **this encoder trained
> this way** (~40k parameters, 20 epochs, two seeds, 760 chains, CPU), not structural pocket ranking as
> such. Two gate notes, recorded rather than smoothed over: **G5 was pre-registered and the script never
> implemented it** (verified by hand afterwards, all eight arm-A figures match Phase 409 to 1e-12), and
> **G3's script form was two-sided where the pre-registration is one-sided** — the shuffled-label arm scores
> 0.2842 against `sum` 0.6921, a gain of -0.4079, which passes the pre-registered "gains at most 0.02" and
> fails `abs(gap) <= 0.02`. As pre-registered the control passes: permuted targets find nothing.

> **Phase 411 (`4a8ffbd`) closed the standing guard item, and it was not the guard.** Three routes had
> died on the same half of the Phase 327 guard — Phase 337's P2Rank union ("the added P2Rank pockets are
> larger and dilute the top-3 residue list"), Phase 408's budget ladder (the precision limb fails from
> K = 40 while the size limb passes to K = 320) and Phase 409's high-K ranking. Phase 411 swept the one
> free degree of freedom nobody had: a **ceiling** on the displayed pocket (`min_size` is a floor; there
> was no cap), truncating each selected pocket to its `m` most probable residues and recomputing Phase
> 327's probability-weighted centroid. 280 cells, K in (30,40,60,80,120) x m in (none,25,20,15,12,10,8) x
> two modes. **The limb is recoverable**: at K = 40, m = 15, CV precision goes from a 0.0170 deficit to a
> 0.0004 surplus and success@3 is **0.7118, +0.0171** over the shipped 0.6947 — the best guard-passing
> depth-3 cell measured. **It does not clear the +0.02 bar**, and the cell that would (K = 60, m = 15,
> +0.0197) fails precision by 0.042. So the pre-registered second branch fires: **the precision limb was
> never the binding constraint — the ranking was**, and Phases 337, 408 and 409 were not rejected by an
> unjust guard. Three caveats kept with it: the winning cell's guard margin of 0.0004 is smaller than
> Phase 397's reseed variance and the same cell *fails* the guard on strict114 and test-other; the cell
> that passes everywhere (K = 40, m = 12) *loses* 0.0175 on strict114 and 0.0270 on the clean 37; and
> truncation at the shipped K = 30 is a free cost reduction (24.9 residues shown instead of 26.7, success
> equal or better on all four populations) that the bar still does not make adoptable. One prediction of
> mine was refuted in an informative direction: success@3 is **not** monotone in m — truncation *adds*
> DCC hits at every K >= 40 (K=120: 0.6921 -> 0.7066), because dropping a pocket's lowest-probability
> members pulls its weighted centroid toward the high-probability core. A gate defect is recorded in
> `phase411/RESULTS411.md` Section 1: G3 version 1 compared against two **invented** full-precision
> constants and against the raw `p20` instead of `0.8 * p20`; the sweep's own guard was always correct and
> all 280 cells are bit-identical between versions, and the gate now reads Phase 408's artifact instead
> of retyping any constant.

**Phase 382 is the sharpest of these, because it is the one with a dissociation.** The same learned
scorer, same geometry, same fold structure, at rank 1:

| population | n | `grow_K30_d6_m2` | `grow_K60_d6_m2` |
|---|---|---|---|
| testother_clean | 144 | **+0.1250** [+0.0764, +0.1806] | **+0.1181** [+0.0625, +0.1806] |
| strict114 | 114 | +0.0175 [-0.0351, +0.0702] | +0.0263 [-0.0175, +0.0702] |
| **strict_clean** | **37** | **+0.0000** [-0.0811, +0.0811] | **-0.0270** [-0.0811, +0.0000] |

It learned something real - a negative weight on summed probability beside a positive weight on summed
*squared* probability, a preference for concentrated over merely large pockets that none of Phase 381's
monotone rules could express. That is worth +0.12 at rank 1 on general-difficulty chains and **0.00 on
cryptic ones**. The shuffled-label control was clean (0.678 / 0.526 / 0.400 against `sum`'s 0.695 / 0.626
/ 0.609), which is what licenses reading the rest.

So the rank-1 gap on cryptic chains is **not in the pocket representation.**

## 3. Group B: all three physical descriptions of the problem

Phase 350's kill criterion names these as the three ways to describe what makes a pocket cryptic. Each
has now been measured on homology-clean cryptic chains:

| description | instrument | figure, homology-clean |
|---|---|---|
| **chemistry** - what the ligand is | Phase 341 oracle, re-read in 384 | **-0.028** [-0.083, +0.000] top-3, n=36 |
| **endpoint conformation** - the structure where the pocket is open | Phase 312 ceiling, re-read in 384 | **+0.0366** [-0.0188, +0.0959] protein AUC, n=12 |
| **the elastic cost of opening** - how the pocket would have to move | Phases 350 and 385 | **+0.000** at best, n=37 |

The chemistry row is worth stating plainly: an oracle that is *told the exact molecule* which produced the
label changes nothing about which pocket is ranked first, second or third, and on the clean 36 it **loses**
0.028 with an upper bound of exactly +0.000 - no bootstrap resample has it helping. Phase 341's secondary
analysis says why: complementarity between a pocket and its true ligand separates the site from its best
decoy on 55-65% of chains, where a scorer needs something near 90% to rearrange a top-3 list that is
already right 70% of the time. The signal is real and an order of magnitude too small. Size fit - the
feature most people would bet on - carries no information at all (p 0.64 CV, 0.38 strict).

The endpoint-conformation row is the one that bounds an entire class of future work. Phase 312's design
note: "if the trained model cannot find a cryptic pocket even in the structure where it is open, generating
open states cannot help." It gains **+0.0366 protein AUC with an interval including zero**, on residue AUC
rather than on the primary metric, against the +0.08 that Phase 383 fixed in advance as the threshold for
reopening conformer work.

## 4. The guard voided two of these, and in both cases it is independent of the hypothesis

Worth separating out, because it is easy to misread as "the hypothesis failed the guard".

* **Phase 335 tier 1.** Base centre support was 0.823 against the pre-registered 0.95 threshold, so the
  guard is void for the whole arm family including the baseline. The arms still lost on the metric.
* **Phases 350 and 385.** Every arm fails the guard on every population **including `base`, which uses no
  openability at all**: the Phase 337/338 union pool shows 15-20 residues per top-3 pocket against the
  shipped grouping's 10.7, at precision 0.123-0.176 against the required 0.234. The guard half of the
  verdict belongs to the pool construction, not to openability. Phase 350's own CV table marks `base`
  guard-out for the same reason.

In both cases the verdict is doubly determined: the arms lose on the primary metric *and* the guard is
void for reasons that have nothing to do with what was being tested. That makes the nulls more robust,
not less - the hypothesis is not being blamed for a bookkeeping constraint.

## 5. What survived

One thing, and it is not in Group A or B. Phase 380 swept the grouping **geometry**, the only axis of the
pocket stage that had never been re-examined, and found two guard-passing candidates that buy recall by
enlarging the reported answer:

| candidate | change | clean 37 | test-other clean 144 | cost |
|---|---|---|---|---|
| **A** | `grow_K30_d6_m2` at depth 12 | 0.6216 -> **0.7027**, +0.0811 [+0.0000, +0.1892] | +0.0556 [+0.0139, +0.0972] | success@1 0.459 -> 0.405; on test-other 0.572 -> 0.361 |
| **B** | `grow_K30_d12_m2` at depth 6 (`min_size` 2, six shown) | 0.6216 -> **0.6757**, +0.0541 [+0.0000, +0.1351] | +0.0417 [+0.0139, +0.0764] | success@1 **unchanged** on all four populations |

Phase 381 showed that the rule contributes nothing to candidate A: at 8.05 pockets per chain, depth 12
shows every pocket, so **all 16 label-free rules tie at exactly 0.7803** and a 256-cell search reselects
it unchanged. The gain is geometry and depth, and both candidates buy recall by **enlarging the reported
answer** rather than by ranking better - which is why Group A's nulls and these gains are consistent.
Both candidates' clean-37 lower bound is exactly +0.0000, and selection ran over 352 guard-passing pairs,
so candidate A's CV +0.0855 is optimistically biased. They remain the only adoptable gains this line of
work produced.

Phase 379 also recorded a free, guard-passing near-miss: reporting 6 pockets instead of 3 at the adopted
geometry gains **+0.017 on CV**, just under the +0.02 bar, and +0.000 on the clean 37.

## 6. What these nulls do NOT close

Stated explicitly, because a consolidated null summary is exactly where overreach would hide.

* **Power.** The clean cryptic group is 37 chains, minimum detectable top-3 difference about **+-0.19**.
  Every "no" on that population is underpowered as well as negative. Phase 382's is the only one with a
  point estimate of exactly 0.000 backed by a three-times-larger population pointing the same way.
* **Atomistic chemistry.** Phase 341 tested complementarity from residue-class composition and pocket
  volume. A learned ligand-protein representation or an atomistic interaction model is not refuted - it
  would start with no evidence from this project that the information it needs is present at a usable
  strength.
* **Training-time conformer augmentation.** Phase 312 substituted the structure at **test** time only.
  Aggregation over many conformers, and training on them, are unbounded by it. Phase 383 scoped that work
  and recommended against it on cost (~5 GPU-hours for the pretrain alone, plus 8 finetunes under Phase
  349's seed rule) chasing a fraction of +0.0366 on a metric not shown to convert.
* **Whether the ENM can represent the opening at all.** Phases 350 and 385 cannot separate "openability
  does not help" from "this generator cannot express it": rigid-residue propagation at 1.5 A RMSD, no
  sidechain rearrangement, which `prereg350.md` itself names as the main reason to expect a null.
* **The rule and feature families are families, not proofs.** Sixteen rules, seven re-centring rules, 27
  features, six openability arms - all fixed before any result, but all chosen by me from one view of the
  problem.
* **CV has never been homology-screened.** Five of the seven nulls were *selected* on the CV 760, which
  are pool proteins, not cryptic, and carry no leak flags. Phase 350 in particular killed a cryptic-site
  hypothesis on a population containing no cryptic sites; Phase 385 is what closed that gap, and only for
  Phase 350.
* **Phase 385 is post-hoc.** Phase 350's protocol reports strict only for a *selected* arm and none was
  selected, so nothing in Phase 385 is adoptable whatever it showed. Its six published CV arm figures are
  also **not reproduced** - that needs the 8.4-hour rebuild of the CV 760.
* **The ~20 arms refuted in Phases 331-358** were judged against the mixed-population 0.693 when the
  clean bar is 0.622. Some may have helped on clean chains. Their per-chain outputs are aggregate-only
  and off this machine, so this is mostly unrecoverable rather than a to-do.

## 7. The one honest summary sentence

Every lever that leaves the residue probabilities untouched has been measured and is worth about zero on
homology-clean cryptic chains, and all three physical descriptions of crypticity this project can compute
are bounded at or below +0.04. What remains is the residue probabilities themselves and the number of
chains the answer is read on: at 37 clean cryptic chains the headline interval is **+-0.16**, which no
model change shrinks.

> **Addendum (Phase 386).** The second of those is now costed. Extending the exclusion screen to the 98
> benchmark cryptic chains, iterated to a fixpoint, needs **77 pool chains (1.10%) and 27 fine-tuning
> chains (3.86%)** removed; that makes the whole strict 114 homology-clean and takes the interval to about
> **+-0.09**. It requires a pretrain and a fine-tune across 8 seeds, so until that runs every figure above
> stands as written and the clean cryptic set is still 37. Phase 386 also found that the single-pass
> screens used by **Phases 251 and 266a are not fixpoints**; and that one benchmark chain, `1QWY_A`, is
> in the pretraining pool as the **identical chain**. See `phase386/RESULTS386.md`.
>
> **Phase 387 settled the fixpoint question.** Both screens were reproduced exactly (332 COACH420
> exclusions; Phase 266a's 174 drops chain for chain, zero mismatches) and neither is a fixpoint: the
> 7,004-chain pool the shipped checkpoints trained on holds **25 chains homologous to CryptoBench
> val/test** (converged) and **at least 50 homologous to COACH420** (not converged at a cap of 5
> rounds) — at least 60 chains, 0.86%. **No figure here changes**, because the leak flags are measured
> against the pool as it actually is. What it does mean: 8 CryptoBench test chains are leaked
> *avoidably*, and COACH420 — a benchmark this project reports on — had **no leak flag anywhere**.
> See `phase387/RESULTS387.md`.
>
> **Phase 389 produced the COACH420 flags, closing that gap on the membership side.** One mmseqs2
> clustering per training side, four gates passed. Against the **7,178-chain list Phase 253/254
> actually trained on**, 53 of 420 entries are leaked (12.6%); against the raw blob 371 (88.3%), so
> Phase 251's screen cleared 318 of them and 53 survived it. The 53 have 33 distinct witnesses and
> **all 33 lie inside Phase 387's 50-chain residual** — the COACH420 leak *is* that non-idempotence,
> seen from the benchmark side.
>
> **Phase 390 rescored COACH420 on the clean subset, and it is the first of these corrections that
> leaves a headline figure intact.** All four gates passed, including reproduction of all 32
> published per-seed values at 1e-9. On the 361 clean ligand-bearing structures the arms move by at
> most 0.022 — no-topo 0.5012 → 0.4792, full 0.5860 → 0.5679, geom 0.6199 → 0.6122, geom+topo
> 0.5884 → 0.5900 — because only 12.6% of entries are leaked, against 68% of the cryptic 114. Two
> things did change. **Geometry's advantage over topology becomes established**: `geom − full` goes
> from +0.0339 [−0.0024, +0.0726] at 6/8 seeds to **+0.0443 [+0.0055, +0.0831] at 8/8**, so the
> Phase 236–247 conclusion is *strengthened* by the screen. And leaked structures score higher, but
> only for the arms that lean on sequence: no-topo −0.1746 [−0.3068, −0.0291] and full −0.1437
> [−0.2727, −0.0063] clear zero, while geom −0.0609 and geom+topo +0.0131 do not. Suggestive of
> geometry being the leak-independent signal; the interaction itself was not pre-registered and is
> not tested. See `phase390/RESULTS390.md`.
>
> **Phase 391 re-verified the other COACH420 line — the one Phase 15 had already screened — and found
> the benchmarks disagree.** Reloading Phase 236's 32 checkpoints reproduced all 100 published
> figures at 1e-9. Re-running Phase 15's benchmark-side screen and iterating it to a fixpoint left
> **10 residual chains over 6 structures, 0.53% of 1,142**, converging at round 2; removing them moves
> every arm by ≤0.0016. So those figures were already clean, and that is now verified rather than
> assumed — for all three phases, since the benchmark set and pool are identical across them. The
> finding is in the split the project never reported: **on COACH420 geometry beats topology**
> (`geom − full` +0.0694 [+0.0116, +0.1272]) **and topology adds nothing on top of geometry**
> (−0.0289); **on HOLO4K the opposite** — geometry over topology is null (+0.0135) while topology on
> top of geometry is a clear gain (+0.0353 [+0.0135, +0.0571]). HOLO4K is 85% of the pooled set, so
> the pooled conclusions are mostly HOLO4K's. ~~Phases 246/247 saved no checkpoints and cannot be rescored exactly~~ — **wrong, corrected by
> Phase 392: both save 32 checkpoints, spliced from Phase 236's training cell, so both were
> rescored exactly.**
>
> **Phase 392 rescored both, and the cross-scale picture does not support the line's own premise.**
> All eight gates passed; `GATE 1 PASSED -- these ARE the published checkpoints`, 100 figures at
> 1e-9 each, both scales. Removing the 6 residual-leaked structures moves every arm by ≤0.0023, so
> all three scales are confirmed clean. With the structure bootstrap — never previously available
> for 246/247, because per-structure hits were not saved, and now are — **the localization residual
> `geom+topo − geom` is not monotone in scale**: pooled **+0.0255\*** at 35M, +0.0062 at 650M,
> **+0.0194\*** at 3B, and on COACH420 alone it is *negative* at 35M (−0.0289) and 3B (−0.0347).
> `geom − full` peaks at 650M (**+0.0493\***) and is **exactly +0.0000 at 3B**. Both effects are
> carried entirely by HOLO4K, 85% of the pooled set. Phases 246/247 asked whether the localization
> residual becomes confirmed at scale as the classification residual did; on this evidence it does
> not, consistently. One clean fact: the sequence-only arm on COACH420 rises from 0.3931 at 35M to
> 0.5202 and 0.5145, which is where 35M's large side-channel gains came from. See
> `phase392/RESULTS392.md`.
>
> **Phase 393 retrained both scales with fresh seeds and the cross-scale pattern does not survive.**
> Seeds 8–15 trained from scratch; the published seeds 0–7 **loaded into the same kernel and
> re-scored**, reproducing all 100 published figures at 1e-9 — so a retrain keeps a hard
> reproduction gate and old-versus-new differs only in the training run. Pooled
> `geom+topo − geom` moves +0.0062 → **−0.0044** at 650M and +0.0194 → **+0.0414** at 3B:
> |difference| 0.0106 and **0.0220** against a pre-registered threshold of 0.0193, the published
> cross-scale range itself. **The non-monotonicity is within training-run noise and is not
> established.** Over all 30 contrasts the median |new − old| is **0.0185** and the maximum 0.0925
> (COACH420 at 3B, where `geom − full` goes +0.0462 → −0.0462). Five contrasts change sign between
> runs, including two of the observations Phase 392 reported. **Only side-channel-versus-sequence
> contrasts keep their sign across both runs at both scales** — nothing comparing geometry against
> topology, or geometry+topology against geometry, does. Two consequences for the whole line: the
> structure bootstrap and run variance are independent sources of roughly ±0.02 each, and no
> interval in Phases 391–392 combines them, so all of them are narrower than the true uncertainty.
> See `phase393/RESULTS393.md`. Two bookkeeping facts also resolved: the published `n_structures` 1,149 is the
> grouped count against 1,142 scored (7 have no ligand atoms, named in `RESULTS391.md`), and 22 PDB
> entries are scored under *both* benchmarks, so the pooled rate double-counts them.
>
> **Phase 388 screened HOLO4K, and corrected a claim Phase 387 ended on.** HOLO4K had *not* gone
> unscreened: Phase 15 screened it on the benchmark side and Phase 24 on the training side, both at these
> settings, and Phases 33/39/54/94/99/100 re-ran the Phase 24 screen verbatim — Phase 54 onward against the
> round-3 7,513-cluster blob. What had never been screened is the **7,004-chain pool** and the
> CryptoBench-train fine-tune set, and against those HOLO4K is **76.2% leaked** (3,056 of 4,009 structures;
> 5,283 of 7,331 chains), with 809 chains leaked via the fine-tune set alone. Cleaning it takes **759 pool
> chains (10.84%) and 238 fine-tune chains (34.00%)**, converging at round 13 and verified to zero — an order
> of magnitude more than the 77 and 27 that Phase 386's benchmark screen needs, and the two lists do not
> compose. **No figure here changes**: Phases 236/246/247 train on the 2,055-chain pool, which this does not
> touch. See `phase388/RESULTS388.md`.

## 8. Provenance

| phase | pre-registration | result | re-read on corrected flags |
|---|---|---|---|
| 312 | - | `phase312_summary.json` | Phase 384 arm A (`8370a56`) |
| 335 | `phase335/prereg335.md` | `p335_tier1.log`, `phase335_tier1.json` | - |
| 341 | `phase341/prereg341.md` | `phase341_result.json`, `p341_oracle.log` | Phase 384 arm B (`8370a56`) |
| 350 | `phase350/prereg350.md` | `phase350_result.json`, `p350_rank.log` | Phase 385 (`4c974c3`) |
| 379 | `phase379/prereg379.md` (`f64d6b3`) | `phase379/RESULTS379.md` | computed on corrected flags |
| 380 | `phase380/prereg380.md` (`20876de`) | `phase380/RESULTS380.md` | computed on corrected flags |
| 381 | `phase381/prereg381.md` (`78495f7`) | `phase381/RESULTS381.md` | computed on corrected flags |
| 382 | `phase382/prereg382.md` (`1e466ab`) | `phase382/RESULTS382.md` | computed on corrected flags |
| 383 | - (scope document) | `phase383/scope383.md` | - |
| 384 | `phase384/prereg384.md` | `phase384/RESULTS384.md` | - |
| 385 | `phase385/prereg385.md` (`0fd9548`) | `phase385/RESULTS385.md` | - |

Authoritative homology flags: `phase374/out/phase374_homology.json` (`csb_leak`, `cbtest_leak`) and
`phase376/out/phase376_homology.json` (`pm_leak`). Superseded: `phase277/results/phase277c_homology.json`,
which screened against a 7,339-chain pool instead of the 7,004 the checkpoints trained on and produced
**35 false-positive leak calls out of 166**.

Defects found in my own code during these phases are disclosed where they occurred, not only here:
`phase377/RESULTS377.md` section 4 (a protein-level AUC estimator mismatch, caught by a gate), a CLI
positional-argument bug that `phase378` caught in the `homflags` join fix before it could produce a
figure, and `phase385/RESULTS385.md` section 6 (a JSON key collision that wrote an arm's figures where
the reference's belonged; console output was correct, the artifact was not, and both scripts were
re-run).

## Addendum (Phase 396) — the cryptic instrument has measured run variance now

Phase 396 V4: disjoint 4+4 seed halves of one training run differ by **+0.0789 [+0.0261, +0.1404]**
top-3 on the cryptic 114, clearing zero, against this line's **+0.02 adopt bar**. That is an upper
bound (4-seed halves are noisier than the 8-seed ensembles the arms used), but even halved it is 2x
the bar. Every null in this file was selected or judged on that bar with no run-variance term.
The clean-114 figure is **0.6491 +/- 0.0877** (Phase 396 V1), narrowing the clean-37 +/-0.16 by 46%;
the 37 were a **hard** subset, scoring 0.5946 where the full 114 scores 0.6491.

---

## Addendum — Phase 397: measured run variance, and what it does and does not license

Phase 396 reported a 4+4 seed-half difference of +0.0789 on the cryptic 114 and I read it as an upper
bound suggesting the +0.02 adopt bar sat inside the noise. Phase 397 measured it like-for-like, 8-vs-8,
on two arms (finetune-only, and full two-stage). The result corrects that reading in both directions:

* **Net differences are much smaller than 0.0789**: +0.0263 (finetune-only) and +0.0088 (two-stage) on
  cryptic success@3. On the pre-registered rule the first clears the bar and the second does not.
* **But the net is a lossy statistic at this n.** One chain is 0.0088 on the cryptic 114. Both arms flip
  **exactly 7 of 114** chains on success@3 and **exactly 19 of 166** on test-other success@1; their nets
  differ only in how the flips cancel. The stable, transferable quantity is the churn: **reseeding one
  protocol moves 5–11% of chains on every population measured.**
* **Test-other is the least stable population, not the most.** 11.4% churn at rank 1 in both arms, and
  the only two paired contrasts that exclude zero are both on test-other. In this design excluding zero
  means the run-to-run difference is real.

**What this does NOT license.** The adopt bar is +0.02 **on the CV 760** (§1), and Phase 397 measured
only the cryptic 114 and test-other 166 — neither arm ran CV. At n=760 one chain is 0.0013. So the
twenty refutations in §2–§4 are **not** shown to be underpowered by run variance; the churn rate makes
that a live concern, but **run variance on the CV 760 is unmeasured.** Every interval in §2–§4 still
lacks a run-variance term, as the Phase 396 addendum states, and that remains the honest caveat.

**One same-population statement that does hold.** Phase 382's learned scorer gained +0.0175 and +0.0263
at rank 1 on strict114; reseeding alone moves rank 1 on strict114 by 0.0000 and −0.0263. Same
population, metric and depth. That gain is the size of a reseed on that instrument — which explains the
non-adoption rather than overturning it.

### Addendum, Phase 397c — the CV 760 was then measured, and the bar survives

The caveat above said "**run variance on the CV 760 is unmeasured**". It has now been measured, on the
exact analogue of Phase 397's arm A: finetune seeds 8–15 over the same published Phase 266b pretrain
checkpoints, same 760 chains, same 4 folds, same ES rule, same scoring code. All gates passed, including
reproduction of CV success@3 **0.6947368421** and success@1 **0.5223684210** through the same code path.

**CV success@3: 0.6947 → 0.6842, net −0.0105 [−0.0303, +0.0092] — 8 chains against a 15.2-chain bar.**
success@1: 0.5224 → 0.5092, −0.0132 [−0.0355, +0.0092]. Churn 56 of 760 (7.4%) at rank 3, 76 of 760
(10.0%) at rank 1; flips balanced (24 up, 32 down, skew 0.14).

**The concern raised above does not transfer, and the twenty refutations in §2–§4 are not weakened by
run variance.** The churn rate is roughly constant across populations; what changes is what +0.02 is
worth. On the CV 760 it is 15.2 chains against a reseed net of 8 (ratio 1.90). On the cryptic 114 it is
2.3 chains against 3 (0.76), and on test-other 166 it is 3.3 against 8–9 (0.37–0.42). Phase 397 measured
populations 4.6–6.7× smaller than the one the bar is applied to.

**Two qualifications that stay on the record.** The bootstrap interval reaches **−0.0303**, so the
verdict is a point estimate whose uncertainty extends past the bar; two runs give one paired difference,
not an interval on the spread. And this is the variance of an *absolute rate*; the bar is applied to an
arm-vs-arm contrast at shared seeds, which is partly correlated and may be more stable. Measuring
contrast variance needs a second arm reseeded, which no phase has done.

**What the reseed also located.** Pooled held-out PR-AUC (all structures) is reproducible to **+0.0004
in the mean** — 0.4081 vs 0.4085, with a slightly *narrower* per-seed range on the reseed — while the
success@3 built on it churns 56 of 760 chains. The run-to-run instability is in the **thresholded pocket
readout, not the trained model**: chains flip by crossing an 8 Å DCC boundary at rank 3. The
run-variance caveat on §2–§4 is therefore a caveat about the metric's discretisation, not about whether
the model trains reproducibly.

Full write-up: `phase397/RESULTS397c.md`; figures `phase397/out/phase397c_runvar.json`.

### Addendum, Phase 398 — the pocket stage is closed, and one earlier worry of mine was overstated

Phases 379, 380, 381 and 382 each swept one axis of the pocket stage on a single training run and each
landed just short of the +0.02 bar. Phase 398 re-ran Phase 380's 168 geometry cells on **two** CV runs
and re-checked the cryptic set on **three**. All five gates passed, including reproduction of the
published cryptic (0.6929824561403509), published CV (0.6947368421052632) and Phase 397c reseeded CV
(0.6842105263157895) figures through the same code path.

**Geometry is guard-bound.** 84 of 168 cells pass the Phase 327 guard on both runs; of those, **exactly
one** has a positive mean Delta success@3, at **+0.0053** — half the adopted cell's own CV reseed net.
`grow_K60_d16_m2` does clear the bar reproducibly (+0.0237 and +0.0289, R1+R2+R3 all passed) and is
rejected **by the guard's precision limb alone**: precision 0.3284 -> 0.2081 (a 37% relative drop) while
mean pocket size doubles, for a pool-reach rise of only 0.7118 -> 0.7382. It buys hits by showing more
residues. The size limb would have let it through.

**Ranking is pool-exhausted.** At the adopted geometry on the clean-pool cryptic runs, pool reach
**equals** success@3 exactly on two of three runs (B 0.6491/0.6491, C 0.6754/0.6754; D 0.6579/0.6842,
A 0.6930/0.7018). Phase 379 saw this on one run; it now holds exactly on two, with a largest gap of 3
chains. **Phase 381's 16 ranking rules and Phase 382's learned scorer were searching a pool with nothing
left in it.** That is the explanation for those near-misses, and it does not overturn them.

**A correction to the Phase 397 addendum's implication, and to my own framing.** Phase 398 predicted
that single-run sweeping admitted at least 5x more cells than replication-gated sweeping. The measured
ratio is **0/0**: the guard blocks every cell on *both* runs, so **the single-run protocol of Phases
379-382 would have reached the same conclusion on this grid.** The run-variance concern is real for a
*contrast near the bar*; it did not change any decision in the geometry sweep. Replication's only
contribution here was to show the one positive admissible cell is positive on both runs, which at
+0.0053 changes nothing.

**NSE is MORE run-variable than top-3, not less** — relative spread across B, C, D of **0.0564 vs
0.0203**, nearly 3x. I had predicted the opposite from Phase 397c V4, reasoning that the instability
lives in the distance threshold. That was a misreading: success@3 is a step function most chains sit far
from the edge of, so discretisation *stabilises* the population mean, while NSE is continuous in pocket
membership and union size and inherits probability noise on every chain (its censoring rate also moves,
0.149 to 0.184). Phase 395's recommendation of lift for cross-population comparison stands; **nothing
recommends NSE for cross-run comparison**, and `phase395/RESULTS395.md` should be read with that added.

**Consequence for where headroom can be.** Geometry is at the optimum of the admissible region and
ranking has a ceiling of zero on two of three clean runs. Any real improvement to the cryptic figure has
to come from the probabilities themselves, not from how they are grouped or ordered: on runs B and C the
candidate pool contains no hit at all for 35 and 37 of the 114 chains.

Full write-up: `phase398/RESULTS398.md`; figures `phase398/out/phase398_sweep.json`.

---

## Phase 399 addendum — the selection instrument, screened

The sentence above said the CV 760 had never been homology-screened. Phase 399 screened it, at the same
criterion as every other population here (mmseqs2 `--min-seq-id 0.30 -c 0.8 --cov-mode 1`).

**The rates.**

| query | leaked | rate |
|---|---|---|
| CV 760, homolog in a **different fold** | 61/760 | 0.0803 |
| CV 760, homolog in **POOL7004** (what the checkpoints pretrained on) | **494/760** | **0.6500** |
| CV 760, reading (a), + the 335 never trained on | 642/760 | 0.8447 |
| CryptoBench test against the same pool, for comparison | 26/182 | 0.1429 |
| CV 760 clean of **both** fold and pool leakage | 226/760 | — |

**Two-thirds of the instrument every selection in this file was made on has a pretraining-pool homolog,
against one-seventh of the instrument the results are reported on.** That is Phase 266a's design showing
through: it removed pool chains homologous to CryptoBench **val/test** and was never asked to protect
train, which is what the CV 760 mostly is.

**It changes nothing measurable, and the sign of the effect refutes a standing assumption.** At the adopted
geometry, removing the leaked chains moves CV success@3 **up**, not down: +0.0267 (run P) and +0.0107 (run
Q) on the pool-clean 266, +0.0173 and +0.0011 on the 226 clean of both, −0.0023 and −0.0018 on the
fold-clean 699. No interval excludes zero and the two runs disagree by more than the effect, so the reading
is **no effect**; but every point estimate has the opposite sign to the one this project's "leaked chains
are easier" assumption predicts. On the cryptic instrument Phase 374 found leaked chains scoring 0.727
against 0.622 clean. On the selection instrument, pool homology confers no advantage at all.

**The nulls are therefore bounded, not overturned.** Phase 398's 168-cell geometry grid re-run on the 226
clean chains gives **0 survivors and 0 changed pass/fail decisions**; five cells flip on the guard and none
becomes a survivor. `grow_K60_d16_m2` still clears the bar on both runs (+0.0398, +0.0221) and still fails
on precision alone. The arms of Phases 335, 341 and 350 were **not** re-run — their dumps are not on this
machine — so V3's bound is what covers them, not a re-decision.

**The clean subset is not a better instrument.** At n = 226 the +0.02 bar is 4.5 chains while the adopted
cell's own run-to-run spread there is 0.0266, about six chains — the bar inside the noise, as on the cryptic
114. On the full 760 the ratio is 1.90 and the bar survives (Phase 397c). Selection stays on the full 760.

**One caveat on every homology flag in this repository.** Every homology phase installs mmseqs2 from
`https://mmseqs.com/latest/`, which is not pinned. Phase 399 proved `easy-cluster` is deterministic (the
same binary, the same 8,319 sequences, twice: 7,506 clusters both times, zero membership differences), so
re-running Phase 374's exact input twelve days later and getting 7,506 clusters instead of 7,512 is the
**version**, not chance. One CryptoBench test chain (`1evy_A`, `preformed`) moves. csb and the strict 16
match chain for chain, so **no cryptic figure in this file is affected** — but these flags are reproducible
to about one chain in 182, not exactly.
>
> **Corrected by Phase 400.** The builders are now pinned to MMseqs2 release **20-ae60e**, and that release
> reproduces Phase 374's published flags **exactly**: 7,512 clusters and zero chain-level differences in all
> four flag sets. Release 19-ab57c gives the same. So the one-chain tolerance above is a property of the
> rolling master builds that `mmseqs.com/latest` serves, not of the release line, and it no longer applies
> going forward. The flags in this file remain the ones an unpinned binary produced; Phase 400 shows the pin
> agrees with them rather than displacing them. The input is md5 `0c24272e7afa3ed49338017304a07a3e`.

---

> **Phase 412a (`dac0d36`): the encoder is the first thing that moves coverage — and it does not move
> the cryptic figure.** Every route in this file from Phase 379 onward rearranges the output of a
> frozen featurizer, and all of them are closed. Phase 412a changed the featurizer: ESM-2 650M with a
> linear readout, arm F frozen against arm T with the top 6 of 33 blocks unfrozen, identical folds,
> labels, epochs, seeds, data order and head initialisation, two seeds.
>
> **CV pool reach at K = 30 rose +0.0246** (+0.0232, +0.0259), clearing the pre-registered +0.02 rule,
> so stage 412b is authorised. Three qualifications belong with that number. The paired evidence is
> weak — 69 gain / 52 lose and 71 / 52, binomial p = 0.1455 and 0.1042, so **120-odd chains change
> state to buy a net 18**; what is solid is stability, the contrast being about six times the
> within-arm reseed spread of 0.0041 and 0.0014. Residue PR-AUC gained only +0.0095 against a
> predicted +0.02 to +0.08, and residue **ROC-AUC fell** 0.0175. And **on the strict 114 reach
> reverses**, −0.0219, with success@3 down 0.0482; on the clean 37 at K = 30 the gain is +0.0135, one
> chain at n = 37. So no cryptic figure in this file moves, and the clean-37 headline would not change.
>
> The largest effect was not pre-registered. **At K = 120 the tuned encoder reaches a site residue for
> 31 of the 37 homology-clean cryptic chains against 23 frozen — +0.2027 — while clean-37 success@3 is
> 0.4865 for all four arms, identical to four decimals.** The coverage arrives and the ranking cannot
> use any of it. That is Phase 409's finding reproduced on a different featurizer, and it is now the
> second independent demonstration that **candidate coverage and top-3 success are decoupled in this
> system**. Nothing in this file is reversed; the ranking nulls are strengthened.

> **Phase 413 (`7a40a6e`): no ranking rule converts the K = 120 coverage, and the bottleneck is now
> located in the pocket definition itself.** The Phase 381 rule family was lifted out of
> `sweep381.py` by text and run on the Phase 412a dump's probabilities — 16 published label-free
> rules, 2 references and 3 cross-arm rules added by this phase, at K = 30, 40 and 120, on four arms
> and three populations. All gates passed, GATE A reproducing all 108 `sum`-rule cells of
> `phase412a_scored.json` to 1e-12. **The best published rule gains +0.0082 over the shipped rule on
> CV at K = 120; nothing clears +0.02 on any arm; the best label-free rule closes 6.6% to 11.5% of
> the oracle gap.** The pre-registered decision rule is CLOSED: 0 of 76 cells clear the bar against
> the best `sum` cell among these arms.
>
> Two predictions were refuted and both matter. **`cross_sum`** — arm T's pockets ordered by arm F's
> probabilities — gains **+0.0205 and +0.0109**, beating *both* arms' own rule, which is the
> dissociation Phase 412a's ROC-vs-reach split implied: the frozen encoder ranks better, the tuned
> one covers better. And **the ranking gap is not larger for the tuned arm** — 122, 122, 130 and 111
> chains of 733, mean 0.1644 against 0.1664 — so unfreezing changes how much coverage exists, not how
> rankable it is. `p2r_sum` is *worse* than the shipped rule on three of four arms, so an external
> ranker does not help either; `rg` collapses to 0.08, so shape alone carries nothing.
>
> **A correction to how Phase 412a's headline should be read.** That entry records clean-37
> success@3 as "0.4865 for all four arms, identical to four decimals." The post-hoc diagnostic
> (`out/phase413_overlap.json`) shows **it is not the same 18 chains**: intersection 15, union 21, no
> two arms agreeing exactly. The count is identical; the sets are not. Four chains — `1LKF_A`,
> `1VJG_A`, `5e0v_A`, `5yj2_C` — are reachable by every arm and found by none, and on the
> best-covered arm **eleven chains hold a candidate within 8 Å that no ordering of 21 rules brings
> into the top three**.
>
> Three independent attacks on the same 0.14–0.18 now agree: the rule family on the stack
> (Phase 409), the pocket representation (Phase 410), and the rule family on a second, independently
> trained featurizer with 20 points more coverage (this phase). What is left is **what a pocket
> candidate is**: a connected component of high-probability residues scored by a function of those
> same probabilities cannot separate a cryptic site from any other compact high-probability blob —
> and the only rule that helped, `cross_sum`, helped because it scored the pocket with information
> the pocket was not built from. No cell in Phase 413 passes the guard at any K, and none of its
> figures may be compared to a published one.

> **Phase 414 (`a0c89f3`): cross-signal ranking adds nothing, and the headroom moves to generation.**
> Five probability signals — the shipped stack's 8-seed mean and Phase 412a's four probe arms — were
> crossed as generator against ranker at K = 30, 40 and 120. All six gates passed, including three
> independent reproductions: the stack path reproduces Phase 409's published cells on the full
> 760 / 114 / 37, and the arm path reproduces Phase 413's `sum` and `cross_sum` to 1e-12. **Zero of
> 72 mixed cells clears +0.02 on CV with the guard passing.** The best cell in the entire grid is
> `stack -> T_s1` at K = 30, **+0.0055** — a quarter of the bar and at Phase 413's 0.005
> resolvability floor. Generating from the tuned probe and ranking with the stack *loses* 0.0532 and
> 0.0505 at K = 120, because the stack generates better coverage there too (reach 0.8336 against
> 0.7872). Cross-signal ranking is closed.
>
> **Two refutations reshape what the ranking stage is.** `T -> stack` beats `T -> T` by only +0.0286
> and +0.0164, not the +0.04 predicted. And at K = 30 the arm is **not** the worse ranker of the
> stack's own pockets: `stack -> T_s1` +0.0055, `stack -> F_s0` +0.0014, `stack -> F_s1` exactly
> 0.0000. **A linear probe on one encoder orders the stack's pockets as well as the stack does at the
> shipped budget.** So the ranking role is close to signal-independent at K = 30, and Phase 413's
> `cross_sum` gain came from independence between two signals rather than from either being good.
> That is a fourth null on the ranking stage and the most general of them: it is not that our rule is
> wrong or our features are thin, it is that at K = 30 ordering three blobs is nearly insensitive to
> *which* competent signal does the ordering.
>
> **The union diagnostic is the one positive number.** Pooling the pockets built from the stack's
> top-K with those built from arm T's top-K, reach only: at the shipped **K = 30**, CV
> **0.7735 against 0.7149** (+0.0586) and the clean 37 **26 of 37 against 23**; at K = 120, CV 0.8977
> against 0.8336 and the clean 37 **33 of 37 against 29**. The generators are not nested. Unlike
> Phase 337's P2Rank union these are the same kind of object — same `pockets()` call, same d and
> min_size — averaging 6.5 per chain at K = 30 against 3.0.
>
> **[Corrected by Phase 415 (`a5e5cd5`).]** The union rows above are a property of candidate
> count, not of complementary signal. Phase 415 added the control this entry lacked: a generator
> whose residue ranking is a uniform random permutation. At K = 30 on CV it reaches **0.7653 —
> equal to stack+T_s1 and above stack+T_s0** — and on the clean 37 it reaches **28 of 37 against
> the tuned encoder's 26** and the stack's 23. Pool reach at any depth rises when more pockets are
> scattered over a protein, whatever built them, so reach is not a usable headroom measure for a
> pooled generator. "The generators are not nested" stands as a statement about the pocket sets;
> "the one positive number" does not stand, and was my error.
>
> **What this does not show, and it is the open question.** Only the union's *reach* was computed.
> Nothing here says whether a union-generated top three passes the guard's precision limb, which is
> what killed Phases 337, 408, 409 and 411. The next test is exact: does a two-generator union at
> K = 30, ranked by the stack, convert +0.0586 of reach into success@3 without breaching the guard?

> **Phase 415 (`a5e5cd5`): the guard was never the blocker, and Phase 414's union reach was an
> artifact of candidate count.** The two-generator union was scored in full at K = 30 and 40 — six
> generators including two controls, three containment-dedup thresholds, four output-budget
> truncations, 360 cells — with all six gates passing, including reproductions of Phase 414's grid
> and union diagnostic to 1e-12. **Adoption: CLOSED, 0 cells.**
>
> **V2 was refuted, and that is the significant finding.** Phases 337, 408, 409 and 411 each died on
> the guard's **precision** limb, and I predicted a fifth. At K = 30 with containment dedup the
> doubled pool **passes both limbs** — precision 0.3342, 0.3321, 0.3294, 0.3284 against the threshold
> 0.3037, higher than the stack's own 0.3337 on one arm — and the best cell shows **24.2 residues,
> inside the 26.7 budget**. So a pooled generator is not forbidden by the guard; it simply does not
> help. The obstacle was never the criterion. It is that extra candidates carry nothing the top three
> can use.
>
> **The closest cell in many phases, and why it is not real.** `K30|stack+T_s1|dd0.5|m10` gains
> **+0.0164** with both guard limbs passing and inside the budget — satisfying every adoption
> criterion but the bar, missing by 0.0036. In the *identical* cell the other seed of the same arm,
> `stack+T_s0`, gains **+0.0014**. The spread is 0.0150, three times Phase 413's resolvability floor;
> the mean over both seeds is **+0.0068** against the random control's **+0.0024**. One seed of one
> arm carried the whole apparent effect, and at the pre-registered reference cell (dedup 0.8, no
> truncation) the union is outright **worse**, −0.0095 and −0.0150.
>
> **The random control is the phase's main instrument and it refutes Phase 414 above.** A generator
> whose residues are ranked by a uniform random permutation adds as much coverage as the tuned
> encoder or more: CV reach 0.7653 at K = 30, and **28 of 37 clean cryptic chains against the tuned
> encoder's 26**. Pool reach at any depth rises when more pockets are scattered over a protein,
> whatever built them. Reach is not a usable headroom measure for a pooled generator, and Phase 414's
> "one positive number" has been corrected in place, there and in `RESULTS414.md`.
>
> With this the pocket stage is closed on every axis this project can vary while a pocket candidate
> remains *a connected component of high-probability residues*: grouping (380), ranking rules (381,
> 409, 413), a learned scalar scorer (382), a structural set encoder (410), the budget (408), the
> output truncation (411), the ranking signal (414) and now the generator pool (415).

> **Phase 416 (`c593a29`): the first candidate family that beats its own random control — and it
> still does not move the cryptic figure.** A purely geometric generator was built: fpocket-style
> alpha spheres from a Delaunay tetrahedralization of the heavy atoms, radius window [3.4, 6.2] Å, a
> LIGSITE-style buriedness filter, single-linkage clustering, and the `m` residues nearest each
> cavity centre. All six gates passed, GATE D proving the generator is model-free by recomputing every
> cavity with each probability vector reversed and getting bit-identical sets, and GATE A reproducing
> all four published success@3 figures exactly.
>
> **X3 is the finding.** Against a count-matched and size-matched random pocket set the geometric
> generator wins by **+0.2516** on CV success@3 (0.6961 against 0.4445), by +0.2355 to +0.3484 across
> all 24 parameter cells, every one outside the five-draw random spread. **This is the test
> Phase 415's pooled-probability union failed**, where a random generator matched the real one. The
> geometric family carries rankable signal; threshold-on-probability pooling did not.
>
> **X1 was refuted on CV and the refutation does not generalise.** Geometry plus the model as ranker
> scores **0.6961 against the shipped pipeline's 0.6947** — a dead heat on the selection instrument,
> from a generator that never sees a probability. But the tie is CV-only: **−0.0060 on test-other,
> −0.0351 on strict 114, −0.0541 on the clean 37**. Ranking the same cavities by sphere count alone,
> with no model, gives 0.5092 — so geometry enumerates well and discriminates badly, the model
> discriminates well and enumerates no better than geometry.
>
> **Nothing is adoptable, and for the first time the blocker is the output budget alone.** The union
> of stack and geometric pockets gains **+0.0250 and +0.0276 on CV, clearing the bar, with both guard
> limbs passing** — and shows **35.1–35.3 residues against the adopted cell's 26.7**. The gain also
> fails to cross to the instruments that matter: **+0.0301 on test-other, 0.0000 on the clean 37,
> −0.0175 on strict 114**. Truncation was deliberately left out of the pre-registration and that was a
> mistake; Phase 411's machinery is the obvious test of whether the gain survives equal output.
>
> **X5 held weakly and the weakness repeats Phase 415's lesson.** Of the 14 clean-37 chains the
> stack's K=30 pool misses, geometry's pool reaches 12 — and the matched random control reaches 9, 10,
> 11, 10, 10. Geometry's pool reach of 0.9250 on CV comes with 36.7 pockets per chain and is not
> headroom. Reach complementarity is candidate count; success@3 complementarity is signal.
>
> **A defect of mine:** X5 was pre-registered and `sweep416.py` never implemented it, as with
> Phase 410's GATE 5. It was supplied by a separately committed script (`30a3c27`) rather than folded
> into the sweep.

---

> **Phase 417 (`37ca65a`): the first cell in 39 phases to clear every pre-registered condition — and a paired test that says not to act on it.** Phase 416 left one blocker: the geometric union gained +0.0250 to +0.0276 on CV with both guard limbs passing, while showing 35.1–35.3 residues against the shipped 26.70. Phase 411's per-pocket truncation was applied to it, across all 24 cells × 6 truncation levels × 4 populations, with the stack arm, a geometry-alone arm and a five-draw matched-random **union** control. All six gates passed.
>
> **Y1 was refuted and I had predicted the opposite.** At `b55_l3_m12_s4`, m_t = 8, the union scores **0.7184 on CV, +0.0237 over the shipped 0.6947, showing 23.96 residues** — a tenth below budget — with size3 and prec3 (0.3644) both inside the guard, and a margin of **+0.0400 over its own count-matched random union**. Three cells of 144 satisfy all four §5 conditions, including the new one Phase 415 forced: a pooled generator must beat its own matched control, not just the baseline. Nothing had ever passed that set before. I had predicted −0.010 to +0.015 on the reasoning that truncation costs coverage; it does, but the union pays less for it than the stack does, because its extra candidates are fixed-size geometric pockets that lose only periphery.
>
> **Y3 held and is the durable result.** Geometry beats a count- and size-matched random union at **every** truncation level — +0.0671, +0.0655, +0.0547, +0.0516, +0.0408, +0.0421 — a quarter of Phase 416's +0.2516 for geometry alone versus random alone, because the stack's own three pockets dominate the top of the ranked list either way, but positive throughout and robust to the control that destroyed Phase 414's union claim.
>
> **The post-hoc paired test is why nothing was adopted.** §5's bar is an *unpaired* +0.02; both configurations score the same chains, so the discordant pairs carry the evidence. Exact two-sided McNemar on the three selected cells: against the shipped configuration the CV gain is **+52/−34, p = 0.0662** (and 0.0567, 0.0970) — 18 net chains of 760. Against the *truncated stack at the same m* it is significant (+51/−26, p = 0.0059), but that comparator scores 0.6855, **below** the shipped 0.6947, so part of the win is recovering what truncation costs. The pre-registered rule and the paired evidence disagree, and that disagreement is the finding: a bar set on an unpaired difference is weaker than the paired test it should have been. **The adopted configuration is unchanged** — `("grow", K=30, d=12.0, min_size=3)`, untruncated.
>
> **Y4 held, and the cryptic side is where this still fails.** The best in-budget cell loses on all three non-CV instruments: strict 114 −0.0439, clean 37 −0.0270, test-other 166 −0.0120. Those losses are **not resolvable either** — 11 discordant pairs on strict 114 (p = 0.2266) and **3** on the clean 37 (p = 1.0000). The point estimates move down; the evidence establishes neither harm nor gain. A gain that appears only on the selection instrument, at p = 0.066, and points the wrong way on every cryptic instrument, is not an improvement to the thing this project is for.
>
> **GATE B earned its place.** Version 1 deduped the geometry-alone arm; Phase 416 deduped only its union arm. All 40 stored failures were on that completeness arm (n_pockets 34.48 vs 36.72) and **every union cell reproduced bit-identically**, so the arm under test was never affected. Separately, two of the four §2 budget constants had been typed from a two-decimal printout and were corrected (`85b542a`) before any code existed; GATE A now asserts them against the computed values.
>
> **[Corrected here]** The Phase 416 entry above gives the union's cross-population figures as "+0.0301 on test-other, 0.0000 on the clean 37, −0.0175 on strict 114" next to CV gains of "+0.0250 and +0.0276". Those three are all from `b55_l3_m10_s4`, the +0.0250 cell. `b65_l3_m10_s4`, the +0.0276 cell, gives +0.0241, −0.0270 and −0.0088. The numbers were right; attaching them to both cells was not.

---

> **Phase 383a (`82bb690`): the conformer route closes on geometry, before a GPU-hour.** `scope383.md` §6 said to correct the oracles and let the corrected ceiling decide. Phases 384 and 385 did that — the conformation-sampling ceiling is **+0.0366 [−0.0188, +0.0959]** on the clean 12 and Phase 341's conversion to top-3 was **+0.000** — so this stage asked the question upstream of all of it: can Phase 350's elastic network **reach** the open state? Local, CPU, no training, no model. For each strictly cryptic CryptoBench test chain, the apo→holo displacement against the twenty equal-energy conformers the project would generate, with a matched-random control on both the RMSD and the overlap. All five gates passed.
>
> **The instrument works and the route still closes.** Whole-chain cumulative overlap with the ten softest modes is **0.493 against a null of 0.106** (11/12, p = 0.0010), and the unconstrained subspace fit reduces **global** CA RMSD on **12 of 12** chains, median +0.094 Å. At the site it collapses: the best of twenty conformers recovers **6.4%** of the site displacement where a matched-random deformation already recovers **3.6%**, giving a margin of **+0.0282** against §5's proceed bar of 0.25 and close bar of 0.10 → **CLOSED**. Paired, post-hoc: **+0.0141, 6 of 12 chains, Wilcoxon p = 0.1549** — indistinguishable from noise.
>
> **The binding number is the subspace ceiling, +0.0464.** That is the best least-squares fit of the true displacement inside the ten-mode subspace with unconstrained coefficients, so it bounds *any* sampling scheme on this network at any N and any amplitude. It **exceeds 0.25 on none of the twelve chains**. The one chain whose best conformer clears 0.25 is `3jzg_A`, whose site moves 0.43 Å between apo and holo and has nothing to recover. So the finding is about the subspace, not the conformer set, and `prereg350.md`'s own caveat — "sidechains do not rearrange" — is the binding constraint rather than a footnote.
>
> **GATE B is what makes it comparable.** `n`, `n_map`, `rmsd_all` and `rmsd_site` reproduce Phase 384's stored `cryptic16_rows` to 1e-6 through an independently written fetch, parse, alignment and Kabsch path, so this is the same geometry Phase 312's oracle used. It also establishes that the Phase 327 records' `y` equals Phase 312's `y_main` on these chains.
>
> **A defect of mine, and the diagnostic that caught it.** Version 1 compared eigenvectors in the apo frame against a displacement measured in the holo frame. It was caught because the least-squares fit reduced global RMSD on only **6 of 12** chains before the fix and **12 of 12** after — a fit that fails to reduce the quantity it minimises is a bug, not a result. The error moved the overlaps (0.368 → 0.493) and the ceiling (−0.0116 → +0.0464); the decision statistic, which re-superposes each conformer, was never affected. Version 1 also supplied only the RMSD half of the control §1.7 asks for, omitting the overlap null — the same class of omission as Phase 410's GATE 5 and Phase 416's X5.
>
> **This says nothing about MD, BioEmu or AF2 subsampling**, which are different generators. It says that whatever they produce still faces +0.0366 [−0.0188, +0.0959] in detection and +0.000 in conversion. Neither the training-augmentation arm nor the cheap test-time arm was run: §5 declines both, and the reason is that the conformers the arm would score do not reach the state it would score them for.

---

> **Phase 407 (`9b2061b`): the encoder weights are pinned, and the ids turned out to have moved.** The last authorised reproducibility gap: 38 `from_pretrained` calls across 18 builders, not one passing `revision=`, feeding the ESM-2, SaProt, ProtT5, ProstT5 and Ankh branches behind every figure in this project. `transformers` was already version-pinned; the weights were not. Each site now carries `revision=HF_REV[X]`, keyed on the id so that changing a model id without changing the sha raises `KeyError` instead of silently fetching another repository's commit.
>
> **V1's real finding is one §4 did not predict: both `facebook/esm2_*` ids now redirect to `biohub/`.** The repositories were transferred to a different owner. Loads still work — HuggingFace follows the redirect and it carries the revision, checked on all six ids before the patch was applied — but the id alone no longer names an owner. §4's prediction that "for at least five of six the weight files were written once at repo creation and not since" is **refuted**: it holds for four of six, with both ESM-2 repositories having had weight files rewritten (the known December 2022 upstream correction). **No published figure here rests on weights that moved during this project** — every write is 2022 or 2023 against runs in 2025–2026 — and the 650M sha now pinned is the commit that *added* `model.safetensors`, the file `transformers` prefers, never rewritten since.
>
> **V2 passed on the generated notebooks, which is where it counts:** 25 notebooks, 176 code cells, 81 load calls; every cell compiles, every call carries `revision=` **read from the AST** rather than by text, `HF_REV` is in scope at every load, and every revision is one of the six surveyed shas. §4 predicted the statement guard would refuse at least one site on the first attempt; it refused three times — the patcher matching its own docstring, and `ast.parse` twice on `build_nb333a.py` — and nothing was written on any of them, because §5 rejects the whole patch while any site is refused.
>
> **V3 held but was incompletely predicted, and C2 is what caught the gap.** §1 named the 333a coupling — a `.replace()` over text spliced from the archived Phase 48 notebook — but not that the spliced cell holds **two** loads. Only the model line was ever replaced, so after the first patch the tokenizer load was still unpinned and `HF_REV` landed on the line after it. A text check would have passed, because the cell does contain `revision=` further down; the AST check did not. Fixed with a second guarded `.replace()`.
>
> **Two declared deviations from §1:** `HF_REV` is defined before each maximal run of load lines at that run's indentation (20 definitions for 38 sites) rather than once above the first load, because several builders load inside functions in cells that need not contain the first load; and it is written `dict([(k, v), ...])` rather than a brace literal, because four builders hold their load lines inside f-strings where braces would need doubling.
>
> **V4 held: nothing moves.** No model was run. A revision pin cannot change a measured value and this entry does not dress it as more.
>
> **[Corrected here]** `phase412/build_nb412a.py:48` carried my comment "Phase 407 survey: HEAD, weights byte-identical to first upload". The sha was right; the claim was false — `pytorch_model.bin` in that repository was rewritten on 2022-12-01. Corrected in place to what the survey shows.
>
> **Still unpinned, named rather than left to be found:** UniRef50 (`phase314/build_nb314a.py:46`), BioLiP (`phase342/build_nb342a.py:56`), `transformers` itself in the 394b/412a install cells, and the published notebooks under `phase*/` plus `archived scripts/*.ipynb`, which §3 excluded in advance because a published notebook is the record of what ran. Separately: `phase238` and `phase239` cannot regenerate as committed — they read `phase10_esm_dihedral_boost.ipynb` from the repo root, where it is not — which `git stash` confirms is pre-existing and which this phase did not fix.

## Phase 418 — the two rolling data sources, pinned as far as they can be

> **The claim.** `prereg418.md`: UniRef50 (`phase314/build_nb314a.py:46`) and BioLiP (`phase342/build_nb342a.py:56`), the last two unpinned data sources, can be given a pin — and §0 said before any code that it would be a **version assertion**, not the content pin Phases 400–405 and 407 delivered, because neither source offers a revision parameter or a published hash of the file as used.
>
> **V1 held for both, and the consequence is the finding.** UniRef50's live URL now serves release **2026_04** (41,243,524 clusters); Phase 314a used **2026_03** (38,840,027). BioLiP's file is dated 25-Dec-2026, two days before this phase. So **both builders now fail at their gate on any fresh run** — the published figures cannot be reproduced from the live URLs by anyone, and the pin's job is to say so rather than let a rerun quietly produce different numbers against the same stored artifacts. The UniRef50 gate was exercised, not asserted to work: lifted out of the generated notebook and run, its archived assertion passed and its live assertion fired, naming both releases.
>
> **The release was identified, not assumed.** `phase314/conservation_stats.json` records `uniref50_n = 38840027`; scanning UniProt's archived per-release notes over 2024_01–2026_04 gives exactly one match, and `pin418.py` asserts that uniqueness rather than taking the first hit. The count is a sharp discriminator because it moves and is **not monotonic** — UniRef50 roughly halved between 2025_03 (70,198,728) and 2026_02 (38,794,121) — so a match to the unit across fourteen candidates is not a coincidence.
>
> **V2 held for UniRef50, refuted for BioLiP, as predicted.** UniRef50's recorded identity is checkable against an immutable upstream file (the 311-byte archived `uniref50.release_note`), so the transcription is checked rather than trusted. BioLiP publishes no release number, no dated snapshot and no archive: its gate can only check the counts its own parse produces (813,433 rows over 389,275 chains, from `p342a_retrieval.log` and `phase342a_stats.json`), and only *after* the 85 MB download.
>
> **V3 held, with a wrinkle worth acting on.** No hash of either file as used is obtainable — UniProt's `RELEASE.metalink` carries md5 and byte size but only for the **current** release, and the archived per-release metalink covers the release-note files alone. Phase 405 §6's claim that these "can only ever be hash-asserted after the fact" is confirmed. Its forward-looking half is the useful part: a conservation run made *from now on* can be hash-pinned at the time it runs.
>
> **V4 held: nothing moves.** `sites patched 5 | files 2 | refused 0`, and on the generated notebooks D1–D4 all passed (12 code cells, 4 gate constants, AST-read, no committed `.ipynb` modified). Phase 314a's conservation features and Phase 342a's retrieval votes are unchanged, as is every figure derived from them. A version assertion cannot change a measured value and this entry does not dress it as more — nor is a count match proof the file was byte-identical, since a release could in principle be re-spun under the same number.
>
> **[Corrects the Phase 407 entry above]** That entry's closing list named UniRef50 and BioLiP as "still unpinned". Both are now gated as described here. What remains unpinned is `transformers` itself in the 394b/412a install cells, and the published notebooks under `phase*/` plus `archived scripts/*.ipynb`, which `prereg407.md` §3 excluded in advance because a published notebook is the record of what ran. The `phase238`/`phase239` path staleness is unrelated to pinning and still unfixed.

## Phase 419 — the learned cavity scorer, and the fact that learning makes the ranking worse

> **The claim.** `prereg416.md` §5 named a learned cavity scorer on geometric features as the next step while X3 held, which it did in both Phase 416 and Phase 417. Five arms over the same geometric cavity sets: G0 summed residue probability, G1 the cavity's own `nsph`, G2 learned on geometry alone, G3 learned on geometry plus Phase 382's 27 probability scalars, G4 message passing over the cavity's alpha spheres. Two cells, one of them (m=9, 27 residues shown) budget-matched by construction to the adopted configuration's 26.698684.
>
> **DECISION: nothing adoptable — NULL.** `prereg419.md` §3 required all four of a +0.02 CV margin, paired McNemar p < 0.05, both guard limbs, and no cryptic instrument moving down. **No arm satisfies even one of them.** Every arm, G0 included, also fails the guard's precision limb (best `prec3` 0.2978 against 0.303684), as all 24 of Phase 416's cells did.
>
> **Y3 held, more strongly than predicted — this is the verdict the phase existed to settle.** G3 does not merely fail the +0.02 bar; it lands *below* both the probability sum on the same cavities and the adopted figure, with paired p = 0.2174 (m=9) and 0.1745 (m=10) in the losing direction. **Y2 held**: learning on geometry beats the raw sphere count (0.5224 → 0.5671) and stays far below probability. **Y5 held**: the best clean-37 figure across all ten arm-cells is 0.6216216216216216, which *equals* the published stack figure and never exceeds it — 23 of 37 on both sides, a coincidence of counts, paired +3/−3, p = 1.0000.
>
> **The post-hoc test is the sharper finding: learning degrades the ranking, significantly.** G3 against G0 on the same cavities gives **+19/−40, p = 0.0086** at m=9 and **+26/−44, p = 0.0414** at m=10. A listwise scorer holding the geometry *and* every probability scalar is significantly beaten, on two cells independently, by "sum the residue probabilities". Phases 381, 409, 410, 413 and 414 each found the sum rule hard to improve on; this is the first time a trained scorer has been shown to be *worse* than it at conventional significance.
>
> **One positive result, and it is about the generator, not any scorer.** Phase 416 called geometry-plus-probability a "dead heat" with the shipped pipeline on CV and I reported it as a point-estimate tie. Paired, it is a genuine statistical tie: **+67/−62, p = 0.7249** (m=9) and **+63/−62, p = 1.0000** (m=10). A purely geometric enumerator with the model used only to order the result is indistinguishable from the four-encoder stack on the selection instrument — while losing 0.05 on the clean 37, the same apo-premise pattern Phase 383a measured directly.
>
> **Y4 held, and is weaker than the rest by a stated amount.** G4 is below G3 everywhere and below even G2 on CV (0.5579 against 0.5671), but it ran at cap 24 / h 32 / 12 epochs / one seed rather than the pre-registered cap 64 / h 64 / 20 epochs / two seeds, because that grid **measured 176 hours** — found by the sweep sitting 21 minutes in the arm with no output, then timed. The sphere set network has been shown to fail at a reduced budget, not at the pre-registered one.
>
> **[Corrected here]** Two of my own claims in this phase. §0 of `prereg419.md` said the generator's own geometry "has never been used to rank anything" — Phase 416 swept `geom|nsph`, so Y1 became a 48-cell reproduction gate instead of a prediction (withdrawn before training, first amendment). And after the first results I reported G3's cryptic figures as a pattern running opposite to every geometric result so far; paired, that pattern does not exist — the clean-37 "gain" is **two chains**, +2/−0, p = 0.5000, and zero chains either way at m=10. Also recorded rather than treated as headroom: `geom|oracle`'s 0.9250 on CV looks like +0.2289 of ranking room, but oracle@1 equals pool reach (Phase 416 GATE F) and pool reach rises with candidate count (Phase 415) — these cells carry 36.7 cavities a chain against the adopted 3.
>
> **What this closes.** The *scoring* of this cavity family. Not the family: the alpha-sphere window [3.4, 6.2] Å is fpocket's published one and was not swept, lining-atom contact was not tried in place of the *m* nearest centroids, and G4's architecture was not tested at capacity. The adopted configuration is unchanged.

## Phase 420 — the alpha-sphere radius window: fpocket's value is the optimum, and its upper bound is inert

> **The claim.** `cavity416.py` fixes the alpha-sphere window at fpocket's published `[3.4, 6.2]` with the comment "not swept", and Phases 416, 417 and 419 all inherited it. `RESULTS419.md` named it as the first of three things left open. This phase swept 36 windows — `R_MIN ∈ {2.8, 3.0, 3.2, 3.4, 3.8, 4.2}` × `R_MAX ∈ {5.0, 5.6, 6.2, 7.0, 8.0, 10.0}` — with the grid set from the measured circumradius distribution (median 2.42 Å, p90 5.01, p99 37.91) rather than from round numbers, everything else held at Phase 416's best cell, and ranking by G0 only, since Phase 419 settled the ranker question.
>
> **DECISION: nothing adoptable — NULL.** No window satisfies even one of the four conditions in `prereg420.md` §4, and **0 of 36 pass both guard limbs**.
>
> **Z1 held emphatically.** The best of 36 windows beats fpocket's by **+0.001316** on CV — four chains gained, three lost, **p = 1.0000** — and differs from it only in an `R_MAX` that is inert. `R_MIN` traces a clean unimodal curve (0.5895 / 0.6303 / 0.6724 / **0.7013** / 0.6750 / 0.5579) peaking exactly on the published 3.4. A window tuned on ligand-bound structures transfers to cryptic apo chains without adjustment.
>
> **`R_MAX` does no work at all, which is the clearest finding here.** Across the six upper bounds, at every `R_MIN`, there are **2 distinct CV figures over all six and 1 from 5.6 upward**. The mechanism is redundancy: a large circumradius means a large void, a large void means few atoms within 8 Å, and the LIGSITE buriedness filter (`nb ≥ 55`) removes those spheres before they can cluster. fpocket's upper bound and the buriedness filter overlap, and the filter is the one doing the work.
>
> **Z2 held, and the matched control is the demonstration.** Lowering `R_MIN` 3.4 → 2.8 nearly doubles the cavity count (36.7 → 68.4) and lifts the matched random control 0.4211 → 0.4890 while success@3 *falls* 0.7013 → 0.5895. The gap over noise rises monotonically with `R_MIN` to 4.2, where success@3 has collapsed to 0.5579. Ranking these windows by pool reach would invert the order — Phase 415's lesson, on a parameter that changes candidate count directly.
>
> **Z3: the verdict held and my stated mechanism was wrong.** I predicted that a higher `R_MIN` would buy `prec3` at the cost of success@3, so that no window passed both limbs. No window does pass both — but `prec3` **peaks at the same `R_MIN = 3.4`** as success@3 (0.297807) and *falls* at 3.8 (0.292261) and 4.2 (0.242774). Precision and success@3 are not in tension across this parameter; they optimise together and the limb still fails, short by 0.004805. The conclusion was right for the wrong reason, and the reason is the part worth keeping.
>
> **Z4 and Z5 held.** The best clean-37 figure over all 36 windows is 0.594595 (`R_MIN = 3.2`), below the stack's 0.621622; nothing is adoptable.
>
> **The one window better on the cryptic instruments is a null, not a trade-off.** `R_MIN = 3.2` gives the best strict 114 (0.675439) and clean 37 (0.594595) of any window, but paired it is **significantly worse than fpocket's window on CV** (+24/−46, p = 0.0115) and better than the adopted configuration nowhere (clean 37 +1/−2, p = 1.0000). Its cryptic advantage is one chain, bought with a significant loss on the selection instrument — the same shape as the G3 pattern Phase 419 retracted.
>
> **Soundness.** GATE W is load-bearing: buriedness is computed on a sphere's centre and so is independent of the radius filter, which let 36 windows cost about what one costs by subsetting a single wide cache — and GATE W checks that filtering that cache to `[3.4, 6.2]` reproduces `cavity416.spheres()`'s centres, radii *and* buriedness bit-identically. The anchor's CV figure also equals Phase 419's G0 at m=9 exactly. The adopted configuration is unchanged.

## Phase 421 — the lining-atom rule: parsimony, not better residues; and the first arm to pass both guard limbs

> **The claim.** `cavity416.to_pockets()` collapses a cavity to its mean centre and takes the `m` nearest residue centroids, discarding the cavity's shape and extent. fpocket instead takes the residues owning each alpha sphere's four **contact atoms** — the vertices of its Delaunay tetrahedron — which needs no new parameter; `cavity416.spheres()` computes those vertices and throws them away. `RESULTS419.md` named this as the last remaining lever acting directly on *which residues a pocket contains*. Nine arms, G0 ranking throughout, 6.0 min.
>
> **DECISION: nothing adoptable — NULL.** No arm satisfies all four conditions of `prereg421.md` §4.
>
> **W3 held, and it is the phase's result.** `L_pad9` — lining, then padded or trimmed to exactly 9 residues **by distance, not probability** — returns to the incumbent: CV +10/−12, p = 0.8318; strict 114 +1/−1, p = 1.0000; clean 37 **+0/−0, zero discordant chains**. **Lining does not pick better residues than the centroid rule; its entire effect is parsimony — it picks fewer.** Bare `L`'s apparent cryptic advantage (81/114 and 24/37 against C9's 73 and 21) survives nothing once the residue count is matched. Confirmed independently: `L_pad9` and `L_pad9_mean` are identical to machine precision, because with fixed-size pockets summing and averaging residue probability give the same ordering.
>
> **W1 refuted for bare lining, and the reason was not foreseen.** §1's probe measured a per-cavity mean of 7.4 lining residues and I predicted a precision gain; `L`'s `prec3` is **0.2391**, below the incumbent's 0.2978. Cause, recorded in an amendment before the post-hoc arms ran: pockets are ranked by **summed** residue probability, so a larger residue set has a larger sum and **the ranker itself prefers large pockets** — `L`'s top-3 size is 15.96 against a per-cavity mean of 7.36. Phases 419 and 420 settled the ranker question for *fixed*-size pockets, where summing and averaging differ by a constant; for variable-size pockets they do not. Ranking by mean (`L_mean`, post-hoc) pulls top-3 size to 11.64 and `prec3` to 0.2923, confirming the diagnosis without rescuing the arm.
>
> **The first arm in this investigation to pass both guard limbs.** Capping membership rather than re-ranking is what works: **`L_trunc9`** gives `prec3` 0.3288 against the 0.303684 threshold with `size3` 8.34 — a limb that 24 Phase 416 cells, 10 Phase 419 arm-cells and all 36 Phase 420 windows failed. Counted in chains it is up or level on **every** instrument at once, which has not happened before: CV 534 vs 528, strict 114 79 vs 79, clean 37 24 vs 23, test-other 130 vs 129.
>
> **But it ties rather than beats, so W2 is refuted in an unhelpful direction.** I predicted precision would be bought at the cost of success@3; success@3 did not fall (0.7026 against 0.7013). What replaced the predicted trade is a **tie**: the CV margin is +0.0079 against §4's required +0.02, and paired it is +60/−54, n = 114, **p = 0.6398**. The clean-37 gain is one chain (+3/−2, n = 5, p = 1.0000); strict 114 is a tie. The fair statement is that L_trunc9 matches the shipped pipeline's success@3 while showing **25.02 residues against 26.70** and clearing the precision guard — a cheaper configuration of equal accuracy, not a better one. Caveat belonging beside every L_trunc9 figure: its membership depends on the probabilities through the truncation, so it is excluded from GATE B; the cavity generator stays probability-free.
>
> **W4 refuted on point estimates, unsupported when paired.** Three arms reach 24/37 against the published 23/37, but paired that is one chain, p = 1.0000.
>
> **A defect in my own decision code, found here and corrected.** Phases 419, 420 and 421 all compared against a hard-coded `0.6929824561404` for the published strict-114 figure — a 13-digit truncation **larger** than the exact 79/114 by 4.9e-14, so an arm that *ties* the published figure failed its `>=` test. L_trunc9 is the first arm in any of the three phases to tie it. `fixpub421.py` recomputes every condition from integer chain counts, keeping the original block under `decision_v1_truncated_literal`; exactly one condition changed (`L_trunc9.cryptic False -> True`) and the decision is unchanged. **Phases 419 and 420 were checked and are unaffected** — their best strict-114 arms were 0.6754385964912 and 0.675439, both below 79/114.
>
> **Soundness.** GATE L checks the defining identity — all 411,484 contact atoms sit at exactly their sphere's circumradius — which is what would catch a misalignment between the simplex rows and the kept-sphere rows. A dispatch bug (`arm.startswith("L_t")` also matching `L_trunc9`) crashed v1 after three arms; it is recorded in the amendment, and C9, C10 and L were unaffected. The adopted configuration is unchanged.

---

## Phase 423 — real fpocket as an external baseline (1040 chains, 0 failures, 159.6 min)

**What it answers.** Two gaps: this project reported only one external baseline (P2Rank), and
`cavity416.py` — the generator behind Phases 416–421 — had never been checked against the tool it was
written to imitate. fpocket 4.2.4 was installed from a sha256-pinned conda-forge package inside a
disposable Kaggle kernel and run at its defaults on all 1040 chains, in two arms: the isolated apo chain
and the whole deposited entry.

**NULL, and a decisive one.** fpocket is worse than the adopted configuration on every instrument,
paired and significant: CV 0.3566 vs 0.6947 (+44/−301, p = 3.2e-48), strict 114 0.4474 vs 0.6930
(p = 2.5e-05), clean 37 0.4054 vs 0.6216 (+2/−10, p = 0.0386), test-other 0.3735 vs 0.7771
(p = 9.1e-15). It fails **both** guard limbs on all four populations. It is also below **P2Rank raw**
on the clean 37 (0.4054 vs 0.4324), which refutes U1.

**But the null is about ranking, not detection.** fpocket's depth-3 pool reaches the site on **83.4% of
CV chains — above the shipped pipeline's 71.2%** — and converts 35.7%. Reach minus s3 is **+0.478**
against the adopted configuration's +0.017. The site is found and then buried under nineteen other
pockets. The whole-entry arm sharpens this: its reach is *higher* still (0.8461) and its s3 *lower*
(0.2776), because interface pockets crowd the ranking — refuting U2, which predicted entry would win.

**The finding with the widest reach — `cavity416.py` is not fpocket.** Mean rank-1 Jaccard between the
two is **0.1934 on CV** (median 0.0417; **48.7% of chains share no rank-1 residue at all**), 0.2801 on
strict 114, 0.3349 on the clean 37, against the 0.3–0.7 I predicted. So Phases 416–421 remain valid as
what they measured — a Delaunay alpha-sphere family with a LIGSITE buriedness filter — but **none of
their nulls may be read as "fpocket was tried and failed"**. Correction applied to those entries.

**And the family beats the tool.** `cavity416.py` ranked by raw sphere count scores 0.5092 on CV against
fpocket's 0.3566 — a gap of **0.153**, refuting U4's ≤0.08. Not better engineering: fpocket's Score is a
trained *druggability* score built to rank apparent, open pockets, which is exactly what a cryptic site
is not. Sphere count is blunter and, here, better. fpocket's 0.8342 reach is the evidence that its
detection is not what fails.

**A defect of mine, caught by GATE M.** The scorer's first version assumed a positional residue join;
63 chains differ in residue count and 131 more agree in count but differ by 0.02–0.15 Å, because the
kernel driver required N/CA/C but accepted any residue *name*, while `chain_parse` filters by name and
reads biopython's selected altloc. Fixed with the coordinate join the pre-registration had actually
specified (nearest record CA within 0.2 Å, required unique). A tier-1 sensitivity over the 696 exactly
matching CV chains moves every figure by less than 0.02.

**Not resolved:** the pinned package is conda-forge's 4.2.4 by sha256, but the binary's banner prints
"fpocket 4.0". Recorded in the artifact beside the label rather than asserted either way.

Artifacts: `phase423/out/phase423a_fpocket.json`, `phase423/out/phase423_scored.json`,
`phase423/RESULTS423.md`.

---

## Phase 425 — the Boltz-2 ligand-conditioning mechanism probe (4 chains, 8 runs, 12.6 min on a T4)

**What it answers.** `scope424.md` section 10 item 2 authorised exactly one thing after the Boltz-2
*method* was closed on contamination grounds: can a co-folding model place the open state at all when it
is handed the ligand? A no closes the co-folding route without building a post-cutoff population; a yes
says the route is worth that build.

**NULL — and the specific finding is "not answerable offline", which the pre-registration fixed in
advance as a distinct outcome from a null.** Both arms ran with `msa: empty`, because MSAs require
`--use_msa_server` and that egress decision is the user's. **Five of eight runs fail the pre-registered
pLDDT floor of 50**, and the two largest chains are globally wrong (`rmsd_all` 13.6–15.4 Å — not the
right fold). `prereg425.md` section 6 says that case puts the MSA-server decision to the user rather
than yielding a verdict.

**On the one chain with both arms valid, ligand conditioning made it dramatically worse.** `5tvi_V`'s
unliganded prediction is good (`rmsd_all` 1.55 Å, pLDDT 91.8) and closes **+0.0513** of the site gap,
against a matched random control of −0.028 and the ENM's 0.064. Handed a 14-atom fatty acid it collapses
to `rmsd_all` **10.95 Å** and `frac` **−2.6833**.

**V1 held on the letter and is reported as an artifact, not a result.** "PL beats P0 on 3 of 4 chains"
counts three chains where *both* predictions are wrong and PL is merely less wrong (−4.41 → −3.89), and
misses that the one correct structure is the one PL loses, by 2.73. The defect is in how I wrote the
predicate, not in Boltz-2 — same class as the G3 "cryptic gain" retracted in Phase 419. **V2 refuted**:
the only row above +0.25 is one best-of-five sample (+0.368) whose own median is −0.533, indistinguishable
from its random control (−0.509), and whose P0 partner is below the floor. **V3 refuted**, because the
folds are wrong rather than the directions. **V4 held** emphatically.

**The load-bearing column is the post-hoc random control** (Phase 415's lesson: a displacement must be
judged against a random one of the same magnitude). Six of eight rows sit within 0.6 of it and three are
*worse* than it. **Boltz-2 at `msa: empty` is not directionally better than random motion of the same
size on seven of eight runs.**

**What it does not establish:** ligand conditioning under competent prediction. Boltz calls `msa: empty`
"not recommended" and the pLDDT column is that warning being right. The `scope424.md` contamination still
attaches — all four holo structures are inside the 2023-06-01 cutoff — but it never became limiting,
because the model did not get far enough for recall to be the explanation.

**Measured, not estimated:** 70–137 s per arm for 90–165 residues on a T4 with `--no_kernels`, 5 diffusion
samples. A four-chain MSA run is cheap; the cost is the MSA server, not the GPU. **Peak GPU memory was
not measured** — `boltz` ran in a subprocess with its own CUDA context, so the parent probe read zero and
the table prints −1.00 GiB. W5 (726 residues on a T4) remains untested.

Artifacts: `phase425/out/phase425a_boltz.json`, `phase425/out/phase425_scored.json`,
`phase425/RESULTS425.md`.

---

## Phase 425b — the Boltz-2 MSA arms (NOT a null; recorded here for continuity)

`phase425/RESULTS425b.md`. Kernel complete, 43.4 min, boltz 2.2.1, T4, 5 samples, `--use_msa_server`.
GATE I/A/B/L/S/Q/G all passed.

This entry is in NULLS.md because Phase 425a is, and the two are one experiment. **425b is not a null.**
With MSAs every one of the ten runs clears the pLDDT floor (site 90.7–98.8, against 43.9–88.6 and five
of eight below 50 at `msa: empty`), and the predictions move decisively toward holo: B2 closes 0.72,
0.85 and 0.80 of the apo→holo site gap on three of four chains, against an ENM best-of-80 of 0.024–0.092
on the *same* chains and matched random controls that are negative everywhere.

**What it does not establish.** All four pre-registered holo structures are inside Boltz-2's 2023-06-01
cutoff, and here, unlike in 425a, the predictions are good enough for recall to be the explanation.
`5b0e_B` closes **0.897 with no ligand at all** (V3 refuted) — a near-holo conformation from sequence
alone is the signature of recall, and nothing in this stage separates it from generalisation. The one
chain outside the cutoff, `7o1i_A`, is exploratory, excluded from every verdict, has a 3-residue site,
and gives B1 +0.5464 against its own control spread of 0.5035 and B2 below that spread.

**V1b held marginally**: 2 of 4 qualifying chains, `5tvi_V` by +0.6867 over spread 0.1362 and `3nx1_B`
by +0.2155 over spread **0.2106** — clearing by 0.0049. Weak evidence of ligand conditioning, not a
demonstration. The large effect is B1, not B2.

**`3pbf_A` is wrong in both arms** (frac −0.43/−0.47, `rmsd_all` 4.3 Å) at site pLDDT 94.6/96.5 — high
confidence, wrong answer, and pLDDT does not flag it.

**W5 refuted, measured**: 726 residues fit a T4 at 14,649 MiB of 15,360 (95.4%), 836–900 s per arm.
Per-arm cost 78–110 s at 90–165 residues; peak 3.1–7.2 GiB. Both 425a defects fixed (memory sampled from
`nvidia-smi`; artifact written after every run).

**Consequence.** The live hypothesis is no longer ligand conditioning but B1 — sequence and MSA alone —
and B1 cannot be read on contaminated chains. `scope424.md` section 10 item 1, a cryptic population whose
holo entries postdate mid-2023, is now the blocking prerequisite rather than a nice-to-have. Nothing is
adopted; the shipped pipeline is unchanged.

---

## Phase 426 — scoping a post-cutoff cryptic population (scope only; one correction it forced)

`phase426/scope426.md`. No GPU, no training. Three measurement scripts against RCSB's public APIs and
artifacts already in this repository.

**The correction, which is the main result.** `scope424.md` concluded that `7o1i_A` is the only clean
uncontaminated chain in Phase 383a's population, and `RESULTS425b.md` repeated it as the one row not
confounded by recall. Both are wrong: they screened the *entry's* release date. The protein, UniProt
**O53872**, has 32 PDB entries, 14 pre-cutoff, **8 of them carrying a non-trivial ligand**, one released
the same day as the apo structure. **Phase 425b contains no uncontaminated chain at all.** Both files are
amended in place. Standing lesson: a release date is a property of an entry, not of a protein — screen
contamination at the protein level or not at all.

**The funnel, measured.** 942 CryptoBench pairs → **52** with post-cutoff holo entries (train 41, test 8,
val 3; CryptoBench's own coverage stops 2024-05-01) → **21 screened-clean** of pre-cutoff liganded
siblings (train 13, test 5, val 3), 29 contaminated, 2 unscreened → **2 cryptic** by the authors' own
rule applied to this project's voxel counts (15 preformed, 4 degenerate). None of the 21 is in the
strict 114; 16 are in the CV pool and 5 in `test other`. The two implementations of the crypticity rule
**disagree on the deciding chain** (`8ias_B`: authors preformed 66/144, this project cryptic 0/184).

**A defect found and fixed, not reported.** Two accessions returned zero entries from RCSB's search —
not even the pair's own apo and holo — and the first screen marked them clean by default. Reclassified
`unscreened`; original flags kept as `clean_v1_search_blind`.

**A rebuild from RCSB**, at CryptoBench's own measured yield (942 pairs from 103,009 X-ray protein
entries = 0.91%) over the 34,276 post-cutoff entries, projects ~310 pairs → ~125 sibling-clean → **~12
cryptic**, and then the unscreened homology layer cuts again — plausibly to **~4**, on this project's own
68% homology-removal rate. **Recommendation: do not build it.**

**What to do instead**, if anything: Boltz-2's B1 arm on all 52 post-cutoff pairs, the 21 clean against
the 29 contaminated — no curation, no new labels, ~5.6 GPU-hours at the n^1.5 fit to 425b's ten measured
runs — with the minimum detectable effect computed *before* the spend, since 21-vs-29 may not carry it.
36 of the 52 are preformed, so it is a contamination contrast and must never be reported as a
cryptic-pocket result. Nothing adopted; the shipped pipeline is unchanged.

> **[Retracted by scope426.md section 13, the power calculation it required]** The 52-chain run **cannot
> carry the comparison and should not be bought**. MDE on the pre-registered outcome is **0.4219** against
> Y1's 0.10; detecting 0.10 needs **434 chains per stratum**, 0.20 needs 109, 0.30 needs 49. The ICC of
> `frac` across diffusion samples is **0.9636** (design effect 4.85 of 5), so 21 x 5 samples is an
> effective n of **21.6** and more samples buy nothing — only more chains do. Even the full-recall
> scenario (clean behaving like the ENM, 0.0952 +/- 0.0959; contaminated like 425b's B1, 0.3267 +/-
> 0.5256; true difference 0.2316) has **power 0.641** under the most favourable Welch reading, and the
> rank test is worse (true theta 0.6676 against a detectable 0.7317). **The reframe:** a contamination
> contrast does not need *cryptic* chains, so a **pairing-only** rebuild — apo/holo pairing, 4.5 A site
> extraction, the sibling screen, no crypticity criterion — yields **~125 clean / ~188 contaminated** from
> the 34,276 post-cutoff entries and does reach 49 per stratum. That, or nothing: Phase 425b then stands
> as a measurement whose dominant confound is unresolved and, on the data available, unresolvable.

---

## The Boltz-2 line — CLOSED (phases 424–427)

See **`BOLTZ.md`** for the full record. Closed at the user's instruction on 2026-12-28 after 56 minutes
of T4 time across the whole line.

**It does not close because the contamination confound is unresolved** — though it is, and Phases 426
and 427 showed it is not resolvable at useful power on obtainable data (MDE 0.4219 against a 0.10
target; ICC 0.9636 so more diffusion samples buy nothing; 434 chains per stratum for 0.10; a rebuild
reaching 109 per stratum costs ~5,400 entries screened and 21.2 GPU-hours).

**It closes because the route's ceiling was already measured and is small.** Phase 312 handed the model
the true holo structure — a perfect conformer, which no generator can beat — and Phase 384 re-read it on
homology-clean chains: **+0.0366 residue AUC [−0.0188, +0.0959]**, an interval containing zero, against
the **+0.08** that Phase 384's own pre-registered V4 had fixed in advance as the threshold for
overturning Phase 383's conclusion. V4 was recorded as "no" then and nothing since has changed it. Even
the most favourable answer to the Boltz question leads to a bounded and small gain. Stated limit: that
bound is on residue AUC, and the success@3 oracle was never computed on the homology-clean cryptic
chains — which is the one cheap piece of work that could reopen the line on its merits.

What the line did establish: Boltz-2 with MSAs predicts conformations **far** closer to holo than an ENM
can reach on the same chains (0.72–0.85 of the gap against the ENM's 0.024–0.092, 9–36x, with every
matched random control negative) — the largest conformational effect this project has measured — and
**it does not need the ligand to do it**. Nothing is adopted; the shipped pipeline is unchanged.

---

## Phase 428 — re-ranking fpocket's pockets with the residue probabilities: NULL, with one real finding

`phase428/RESULTS428.md`. No GPU. Phase 423 ran six fpocket arms and every one kept fpocket's own rank
order; this supplied the ordering Phase 395 gave P2Rank and never gave fpocket.

**The finding, and it is not a null:** summed residue probability nearly doubles fpocket's conversion —
CV 0.3566 to **0.6816**, test-other 0.3735 to **0.7108** — at **membership identical to fpocket's own
on every clean-37 chain** (GATE B). The whole gain is the ranking rule, on a candidate pool this
project did not generate, so the rule is not an artefact of the generator it was tuned on. Re-centring
each pocket on the probability-weighted mean also adds 0.037 of pool reach at unchanged membership,
because DCC is measured to the centre.

**The null:** nothing beats the shipped pipeline and nothing is significant on any instrument (smallest
p = 0.0614, the adopted configuration winning). F3 ties exactly on the clean 37, 23/37 both ways,
p = 1.0000. F1 reaches 0.8711 on CV and converts 0.6816 — **fpocket's extra detection does not convert
even with the ranker that works**, which reproduces the shipped generator's own failure on an
independent pool and makes it a property of the probability map rather than of either generator. The
union arm F4 has the highest pool reach in the project (0.8108 on the clean 37) and is **below its own
count- and size-matched random control there** (0.5405 against 0.5676).

**A defect of mine, in this script's reporting:** v1 printed F4's clean-37 paired result as +3/−0 beside
a table showing 20/37 against the adopted 23/37. `mcnemar(a, b)` takes the baseline first; v1 passed the
candidate first and reversed every label. Phases 417, 420 and 421 pass the baseline first and are
unaffected. **Phase 423 does not**, so the `gained`/`lost` fields stored in its JSON are reversed with
respect to their names — its own results table and conclusions are correct and are annotated to say so.
GATE F now makes a paired test unable to disagree with the table beside it.

---

## Phase 429 — the holo oracle on success@3: NOT a null, and it amends the Boltz closure

`phase429/RESULTS429.md`. No GPU — the Phase 312 dump was still on Kaggle. This phase was written to
audit my own conclusion, and it overturned part of it.

`BOLTZ.md` section 3 closed the conformer route on `holo_struct − apo_re` **residue AUC = +0.0366
[−0.0188, +0.0959]**, while stating in its own text that the success@3 oracle had never been computed
and that the bound was therefore "strong but not complete". **On success@3 the same oracle, from the
same dump, gives +0.1667 [+0.0000, +0.4167]** — 4.6x larger, and above the +0.08 bar `prereg429.md`
fixed in advance for reopening. My prediction Y2 ("it is below +0.08, so the closure stands") is
**refuted**; Y6 ("the relative gain will be larger on a thresholded metric") held. GATE H reproduced
Phase 384's published AUC figures from the same dump to 1e-4, so the cohort and estimator are the
published ones.

**Three bounds that travel with the number, and must.** It is **2 chains of 12** (4/12 to 6/12), with no
chain moving the other way, which is why the interval's lower bound is exactly zero. **Only 2 of 8
individual seeds improve** — per-seed differences `+0.000 −0.083 +0.083 +0.083 +0.000 +0.000 +0.000
+0.000`, mean **+0.0104**, sixteen times smaller than the ensemble's figure; GATE L was pre-registered to
catch exactly this. And the baseline is Phase 312's **0.3333**, not the shipped pipeline's 0.6216, so
**headroom measured at 0.33 does not transfer to 0.62** (GATE K). **O2 is not met**: +0.1667 is below the
+0.178 the clean 37 needs to reach 0.80, so even a perfect conformer would not close that gap alone.

**Status of the conformer route: open and bounded, not closed.** The Boltz-2 *method* stays closed on
contamination (Phases 424–427, unaffected). What would settle the ceiling is the same oracle computed
against the **shipped** stack instead of Phase 312's single run, which needs that kernel re-run on a GPU.
Controls behaved as predicted: the non-cryptic `rest` cohort gains +0.0352 with 5 of 8 seeds positive,
`holo_all` is within 0.03 of `holo_struct`, `apo` and `apo_re` are identical, and the leaked cryptic
chains gain more than the clean ones (+0.2500 against +0.1667) — leakage inflates the apparent ceiling,
as Phase 384 found for AUC.

> **[Corrected by Phase 428]** Two defects in how Phase 423 and the first version of Phase 428 reported
> their arms, both found by arithmetic that did not reconcile rather than by re-reading the code.
> **(1)** `mcnemar(a, b)` takes the baseline first; `score423.py` and `rerank428.py` v1 passed the
> candidate first, so the `gained`/`lost` fields stored in `phase423_scored.json` are reversed with
> respect to their names. **(2)** Phase 327's size limb is the **mean** top-3 pocket size (`size3`) <= 25;
> both scripts tested `shown3`, the **sum** over the top three, which is about three times stricter — so
> every fpocket arm actually **passes** the size limb and fails only on precision, and Phase 428's F4
> passes **both** limbs on all four populations. Phases 417, 419, 420 and 421 use the correct field and
> argument order throughout and are unaffected. No verdict in Phase 423 or 428 changes: 423's verdicts do
> not depend on the guard, and no 428 arm meets the CV +0.02 bar. GATE F and GATE G now make a paired test
> unable to disagree with its own table, and the size limb unable to drift from Phase 327's source.

---

## Phase 430 — the fine-tuned map crossed with the guard-legal pocket stage: NULL, and it closes a hypothesis

`phase430/RESULTS430.md`. No GPU — Phase 412a's dump was on disk. All six gates passed, including **GATE
C, which reproduces all 24 of Phase 412a's published per-seed reach figures** at K = 30, 40 and 120.

**The central number.** Across the whole 15-cell grid (K in {30,40,60} x m in {none,8,10,12,15}) and both
arms, clean-37 **reach spans 0.5405 to 0.7297 — seven chains — while clean-37 success@3 takes exactly two
values: 20/37 or 19/37.** At K=60 the tuned encoder reaches 27 of 37 and converts 19, the same 19 the
frozen encoder converts from a pool of 24. Reach is not the binding constraint; this is the third
independent confirmation, after Phase 409 (ranking rules at high K) and Phase 428 (fpocket's pool).

**Z2 refuted, and it matters.** Arm T beats arm F on CV success@3 by **+0.0259**, above the +0.02 bar I
fixed in advance and did not expect it to reach — but p = 0.1182, and it is **worse on both cryptic
instruments** (strict 114 0.6316 to 0.5789, clean 37 0.5405 to 0.5135). Z3 is refuted only on
`testother166`: T converts better at 16 of 18 such cells and **never** on the clean 37. Fine-tuning buys
non-cryptic performance and loses cryptic performance.

**Z1 refuted by something worth remembering**: a seed-mean arm is **not** bounded below by its seeds —
T's clean-37 reach at K=30 is 0.5135 under the seed-mean while both its seeds beat both of F's, because
averaging probability vectors changes which residues enter the top K. Every phase here that uses a
seed-mean estimator inherits this.

**A correction to this phase's own pre-registration**: its motivation quoted `RESULTS412.md`'s "23/37 to
31/37 at K=120", which mixes estimators — 31 is arm T seed 0, 23 is arm F seed 1; the per-seed figures
are F 22/23 and T 31/29. GATE C v1 inherited the mixture and failed on its expectation rather than the
computation, and was replaced by the full published ladder.

**What it closes:** "the residue map is the bottleneck, so a better map will convert" is tested and false
as stated. What is untested is a map better **on cryptic chains specifically**, which fine-tuning on a
mostly non-cryptic training set does not produce — pointing at the training distribution (Phase 427's
machinery), not the encoder or the pocket stage.

---

## Phase 431 — the clean-37 deficit, decomposed (not a null: a mechanism)

Zero GPU, zero network. Ten pre-registered Mann-Whitney tests plus a labelled post-hoc
addendum. All four gates passed.

**All 14 clean-37 misses are reach failures. None is a ranking failure.** The mean number of
pockets generated per chain is **2.89 against a budget of 3**, so on most chains the pipeline
shows everything it generated and the top-3 cut never binds. The ceiling if ranking were
perfect is **23/37 — exactly the figure we already have.** This is the measured reason Phases
381, 382, 409, 410, 413, 419, 420, 428 and 430 returned nulls: each optimised pocket ordering
or the pool it draws from, and ordering has zero headroom on this instrument.

**The strongest input-side predictor of success is the apo pocket volume already present at
the site** (`crypt_apo`, from `phase300/crypticity_counts.json`). On the clean 37 it separates
hit from miss *perfectly* — hits 117 to 480 voxels, misses 0 to 18, p = 3.66e-03, rank-biserial
1.000 — and on the CV 760 its effect size (0.566) is the largest of seven input variables.
Two limits travel with it: the clean-37 test is **6 chains against 6** after excluding the 25
with no stored count, and the variable is computed *near the known site*, so it is a diagnosis
and **not a feature that can be given to the model**. Predictions A3 and A5 are both refuted
by it; A1, A2 and A4 held.

**Correction inside the phase.** The addendum's first version called 4 of the 14 "criterion
failures" from `judge()`'s bare `overlap` flag. Those pockets hold 1 to 4 of 18 to 23 site
residues (4% to 17%) — incidental edge contact, not detection — and the DCC printed beside
them was the pool-best, from a different pocket. `COVER_FRAC = 0.25` now gates the category and
all four reclassify as reach failures.

**Also null:** no K=30 truncation cell recovers a missed chain. Phase 411's fourteen clean-37
cells at K=30 run 0.5676 to 0.6216 and none exceeds the untruncated 0.6216.

Nothing adopted.

---

## Phase 433 — the deficit is the probability map on closed sites, and it is systematic (terminal)

Three pre-registered local tests plus one post-hoc follow-up, no GPU. All four predictions held.

- **Not seed noise.** Across the eight independently seeded runs in the Phase 312 dump, the
  per-chain miss fraction is **7.4×** over-dispersed relative to binomial (chi² p 6.7e-13), and
  **10 of 12** clean cryptic chains are missed by all eight seeds or by none.
- **Not closed-example scarcity.** The CV training pool is **50.7% closed-site** (379 of 747
  counted) with 137 chains at zero apo cavity, against ~90% closed in the cryptic instruments.
- **A 0.56 monotone openness gradient.** Adopted success@3 on the CV pool runs 0.3533 → 0.5600
  → 0.7919 → 0.8784 → 0.9133 across apo-voxel quintiles; Spearman rho +0.4513, p 9.2e-39.
  The cryptic instrument is the closed tail of the same task, not a different task.
- **Detection is not the lever.** POST-HOC: on the most-closed quintile the fpocket union arm
  raises reach 0.3733 → 0.7667 and success@3 *falls* 0.3533 → 0.3267, against a random control
  of 0.2933 on the same pool. The same ranking rule gains +0.0533 on the most-open quintile.

> [Corrected by Phase 433] Phase 432a concluded that no input-side structural descriptor
> separates hit from miss. That holds on the clean 37, where the crypticity count covers 12
> chains of narrow range. On 747 CV chains with full range, apo openness separates decisively.
> The Phase 432a negative is a property of its population, not of the variable.

What remains untested is the slope: whether more closed-site data moves 0.353. That needs a
learning curve, and a learning curve needs a GPU.
