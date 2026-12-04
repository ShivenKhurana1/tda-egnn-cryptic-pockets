# Phase 356 pre-registration: is the Boltz trunk inferring the site, or recalling it?

Written and committed before the kernel runs. Phase 355b found that Boltz-2's trunk single representation adds
+0.0572 pooled PR (+17.4%) on top of frozen ESM2-650M, and Phase 355c's three controls established that the gain is
residue-level rather than capacity, chain-level statistics, or feature marginals. One threat survived both phases
and it is the one that decides whether the route is real.

## The threat

Boltz-2's structural training set runs to a **2023-06-01** PDB cutoff, with an initial-release window extending to
January 2024. CryptoBench's chains and their ligand-bound complexes are overwhelmingly older than that. So the
trunk may not be inferring that a site can open; it may be recalling a holo complex it was trained on. Phase 342 is
why this is not a formality: retrieved homolog sites did find binding sites, and did not pick the right one, so a
signal can be real, residue-level, and still fail to convert. Every arm in 355c was built from the same trunk
features, so that phase was blind to this by construction.

## The instrument

Phase 333's prospective set, 65 strictly cryptic chains, manifest `final333_strict.json`. The relevant property was
checked before this pre-registration was written:

- **Every one of the 65 site-defining holo structures was deposited after Boltz-2's cutoff.** The holo dates run
  from 2024-05-15 to 2026-10-28. Zero fall before 2023-06-01, and zero fall before 2024-01-31 either, so the
  extended release window does not reach them.
- All 65 chains are distinct `cluster95` accessions, so there is no redundancy inside the set.
- The apo structures split naturally: **29 were deposited before the cutoff and 36 after.** Boltz may have seen the
  fold of the first group and has seen neither structure of the second.

Boltz never receives a structure here in any case, only the apo sequence, exactly as in 355b.

## Design

The probe trains on 355b's 186 CV chains and is evaluated on the 65 prospective chains. This is a train and test
split, not the 4-fold CV of 355b and 355c, so absolute PR values will not match those phases and are not comparable
to them. Every comparison in this phase is paired within this phase. The epoch is chosen on an 8 percent carve of
the 186 training chains, never on the prospective set. Test features are standardised with the training mean and
standard deviation. Hyperparameters are otherwise 355b's, unchanged. 5 seeds, 4000 bootstraps drawn over the 65
test chains.

Arms, with the controls carried over so the new split can be sanity-checked rather than trusted:

| arm | columns |
|---|---|
| `esm` | 1280 |
| `both` | 1664 |
| `boltz` | 384 |
| `noise` | 1664 |
| `shuffle_within` | 1664 |

## Primary and gate, fixed now

**`both` against `esm`, pooled PR on the 65 prospective chains, +5% relative with the 95% chain bootstrap excluding
zero.** The same bar 353a, 354, 355b and 355c used.

The two outcomes, with their consequences written down before the numbers exist:

- **Pass.** 355b's gain survives on proteins whose site-defining complexes Boltz-2 cannot have trained on. Together
  with 355c that leaves no identified confound, and the project's first open route since Phase 330 is real. Stage 2
  follows: extract the trunk for all 940 CV chains and the test sets, roughly 31 h of T4 time, put the features
  into the EGNN as node features, and measure the real CV gate and strict top-3.
- **Fail.** The gain is a property of this benchmark and not of the protein. The route closes the way Phase 342
  closed, and 355b becomes a documented contamination finding rather than a lead. This would be worth stating
  plainly in the write-up, because it would be the second time an apparently strong structural signal turned out to
  be retrieval.

## Secondary, descriptive only

The delta within the 36 apo-unseen chains against the delta within the 29 apo-seen chains. If recall of the fold
drives the result, the apo-seen group should show the larger gain. With 29 and 36 chains the intervals will be wide;
this is a gradient to look at, not a gate, and it is declared as such now so that a favourable split cannot be
promoted to a finding afterwards.

## What this phase cannot do

It cannot exclude memorisation of a **homolog's** holo complex. Boltz-2 trained on essentially the whole pre-2023
PDB, so most proteins have some relative with a pre-cutoff ligand complex, and no temporal split can remove that.
The partial answer already exists and is not from this phase: Phase 342 measured homolog-site retrieval directly and
it did not pick the right site, so if the trunk succeeds here it is doing something retrieval could not.

It also says nothing about strict top-3, which stays 0.693 until features enter the real pipeline.

## Cost

65 Boltz runs at a median 168 residues against 355b's median 283, so under 355b's own 119 s median per chain, call
it 2 h with a 7 h guard. Plus ESM caching for 251 chains and five probe fits per arm.

---

# Result

Kernel `blackpearls1/phase356-memorisation`, 1.85 h on a T4. 64 of the 65 chains extracted, median 69 s/chain,
1.58 h of that in Boltz. 12,298 test residues, 721 positives (5.86%). One chain lost, `38XX_A` at n=751: Boltz
exited 0 and wrote `38XX_A.npz`, `38XX_A.npz` and `38XX_A_0.npz` but no embeddings file. The fixed extractor
reported that directly instead of 355b's misleading `allow_pickle` error, which is what it was written for. The
remaining 64 keep the temporal property intact: holo dates 2024-05-15 onward, 29 apo-seen and 35 apo-unseen.

## The gate fails

| arm | dims | pooled PR | ROC |
|---|---|---|---|
| `esm` | 1280 | 0.2200 | 0.7310 |
| `both` | 1664 | 0.2183 | 0.7522 |
| `boltz` | 384 | 0.1406 | 0.7272 |
| `noise` | 1664 | 0.2167 | 0.7288 |
| `shuffle_within` | 1664 | 0.2186 | 0.7381 |

**Primary, `both` against `esm`: -0.0009 (-0.4%), 95% CI [-0.0266, +0.0226].** Bar +0.0110. Per-seed
[-0.0023, -0.0012, -0.0008, -0.0075, -0.0018], seed sd 0.0027, so every seed is negative and seeds are not the
limit. **GATE: FAIL.**

## What is excluded and what is not

The interval is wide, 64 chains wide, so the statement has to be made at the right strength.

- **355b's effect is excluded.** +17.4% relative on this base is +0.0382, and the absolute gain was +0.0572. The CI
  upper bound is +0.0226. Neither figure transfers.
- **The +5% bar is not excluded.** It sits inside the interval at +0.0110. Anything above +10.3% relative is ruled
  out; a small residual below that is not resolvable here.

So the finding is not "the trunk contributes nothing." It is "the trunk does not contribute at anything like the
magnitude 355b measured, on proteins it has not been trained around."

## The controls collapsed too, and that is the diagnostic

This was not anticipated and it is the most informative part of the result. The two controls carried over from 355c
report nothing on this split:

| comparison | 355c (CV, 186 chains) | 356 (test, 64 chains) |
|---|---|---|
| `both` vs `noise` | +0.0644 [+0.0498, +0.0795] | +0.0022 [-0.0206, +0.0230] |
| `both` vs `shuffle_within` | +0.0608 [+0.0468, +0.0746] | +0.0010 [-0.0225, +0.0236] |
| `noise` vs `esm` | -0.0073 [-0.0116, -0.0030] | -0.0031 [-0.0104, +0.0038] |

On the prospective chains the real trunk is worth no more than 384 columns of Gaussian noise, and no more than its
own rows put in the wrong order. In 355c both of those comparisons excluded zero by a wide margin. The whole
384-column block is inert here, real or fake. That rules out a broken-pipeline explanation in the direction that
would have rescued the route: the features are present and standardised, the head simply finds nothing in them that
holds on new proteins.

`boltz` alone makes the point hardest. On CV it slightly beat 1280-dim ESM2 (+2.4%) and beat it on ROC by +0.0279.
Here it loses -0.0788 (-35.8%), CI [-0.1381, -0.0234], excluding zero. A representation that carried the task on
its own in distribution falls apart out of it.

One pattern repeats from Phase 354: `both` gains +0.0212 ROC over `esm` while losing on PR. Extra information
improves bulk ordering and not the high-precision region, which is the only region pocket selection uses. That is
now the second phase where ROC and PR disagree in exactly this direction.

## Secondary, descriptive, and it does lean the wrong way

| stratum | n | positives | `esm` PR | `both` PR | delta | 95% CI |
|---|---|---|---|---|---|---|
| apo-unseen | 35 | 6.00% | 0.2687 | 0.2589 | -0.0091 (-3.4%) | [-0.0421, +0.0236] |
| apo-seen | 29 | 5.67% | 0.1450 | 0.1613 | +0.0157 (+10.8%) | [-0.0157, +0.0523] |

The gradient points the way the memorisation hypothesis predicts: the trunk helps only where Boltz-2 has seen the
apo deposition, and hurts where it has seen neither structure. The gap is +0.0248. This was declared descriptive
before the run and it stays descriptive. Both intervals cross zero, they overlap each other, and the two strata have
very different `esm` baselines (0.269 against 0.145), which makes the relative figures not comparable. It is also
not a clean test of the mechanism: seeing an apo structure does not hand Boltz the open conformation that defines
the site. Suggestive, not evidence.

## Verdict, as written in advance

The pre-registered consequence of a fail was: "The gain is a property of this benchmark and not of the protein. The
route closes the way Phase 342 closed, and 355b becomes a documented contamination finding rather than a lead."

That is adopted, with one correction to its wording. This phase does not establish contamination. The apo-date
gradient hints at it and cannot carry the claim, and the homolog route was never testable here. What the phase
establishes is the thing that actually matters for the decision: **355b's gain does not survive a
deployment-matched evaluation.** Under this project's own standing rule since Phase 306, that is the gate, and the
mechanism is not needed to close the route. Stage 2 is cancelled; the 31 h of extraction for all 940 CV chains
would have optimised an in-distribution number.

355b and 355c stay in the record as correct results about CryptoBench, not as a lead. The representation route is
closed across all four of its phases: 353 frozen depth null, 354 LoRA null with the gate excluded, 355 positive in
distribution, 356 not transferring. Strict top-3 stays 0.693.

## Cost

1.85 h against the 2 h estimate and the 7 h guard. Boltz ran faster than projected, 69 s median against 119 s,
because the prospective chains are shorter.
