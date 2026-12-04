# Phase 357 pre-registration: assembly-aware inference, and a correction to Phase 340

Written before the kernel runs. Phase 340 scoped this fix, measured the case for it, and closed it on the count half of its
gate. Two things have changed since, one of them a bug of mine found while scoping this phase.

## Why it is being reopened

**The instrument, not the hypothesis, was what failed.** Phase 340 ended with a sentence that names the real obstacle: the
limitation "is not fixed, because no instrument this project owns could show that a fix worked." Its arithmetic was on
CryptoBench, where the interfacial share is tiny and closing the deficit entirely would gain 0.006. Phase 356 has since
re-established, at the cost of a route, that deployment-matched evaluation is the gate that decides. On the deployment-matched
instrument the arithmetic is different: Phase 340's own stage 1b counted 7 of the 65 prospective chains as interfacial misses
whose partner chain sits near the site in the apo entry, so the ceiling there is about +0.1 rather than +0.006. Stage 0 below
measures that ceiling exactly and puts it at **6 of 65**.

## Correction to Phase 340, recorded before this phase uses any of it

`powered340.py` compares `e["holo_chain"]` against Biopython chain ids, one character each. **13 of the 940 CryptoBench records
carry a multi-chain label such as `A-B`, which can never equal a chain id**, so for those rows `own` is 0 and the external
fraction is 1.0 by construction. All 13 were classified interfacial, and they are 13 of the 15 chains the powered result rests
on. The 2 interfacial chains measured correctly are `1nd7_A` at 0.5 and `6ace_A` at 0.25, both misses.

So Phase 340's powered claim, "the deficit is real" at -0.378 with the interval excluding zero, **is withdrawn**. It was computed
on 13 artifact rows and 2 real ones.

**Stage 0b has now recounted all 13** (`recount357.py`), resolving the labelled apo chain to a holo chain by sequence identity
and recounting contacts against it. The result is not ambiguous:

| reading | still interfacial | corrected count in the 940 |
|---|---|---|
| resolved single chain | 2 of 13 (`3h11_B`, `6dau_E`) | **4 of 940, 0.43%** |
| the label's own chain set | 0 of 13 | 2 of 940, 0.21% |

Eleven of the thirteen come out at an external fraction between 0.000 and 0.188, and under the label-set reading every one of
the thirteen is 0.000, meaning the ligand touches only chains the record itself names. Two of the four survivors are shaky in
their own right: `3h11_B` resolves at only 0.43 identity, and `6dau_E` resolves to a chain the ligand does not touch at all,
which is the same class of mismatch. So the corrected CryptoBench interfacial share is between 0.2% and 0.4%, four to eight
times smaller than reported, and on 2 to 4 chains **the interfacial deficit is not measurable on CryptoBench at all**.

Three consequences, recorded before this phase uses any of them:

1. **Phase 340's "first confirmed mechanism behind the project's misses" is downgraded.** The only remaining evidence is the
   prospective measurement, 0.333 against 0.623, difference -0.289 with an interval of -0.577 to +0.017, which includes zero. The
   weakness is consistent in sign and size across two independent instruments and it is not established.
2. **The benchmark-bias finding is strengthened, not weakened.** 18.5% of the prospective set against 0.43% of CryptoBench is a
   difference of +0.180, interval +0.174 to +0.294, Fisher p = 2.9e-12, against the +0.169 and p = 1.6e-08 reported. A factor of
   forty rather than twelve.
3. **Phase 340's decision not to build for CryptoBench is reinforced.** The cap there falls from +0.006 to about +0.002.

The released tool's README stated the withdrawn numbers and **has been corrected** in this phase's commits. The public Kaggle
copy of the dataset is now behind the repository until it is republished.

**This weakens the motivation for the present phase and does not undermine its design.** Phase 357 does not test the group-level
deficit; it tests directly whether assembly-aware grouping converts 6 named misses, and those 6 are misses whatever the group
comparison says.

Three things this does not touch:

- **The prospective measurement stands.** `final333_strict.json` carries no hyphenated `holo_chain`: 64 single-character values
  and one legitimate two-character chain id. `interface340.py` resolves a single chain and its 12 interfacial chains are sound.
  That is the instrument this phase uses.
- **Phase 340's decision for CryptoBench stands and is strengthened.** A smaller true interfacial share makes the +0.006 cap
  smaller, not larger.
- **The benchmark-bias finding needs recomputing**, since the 1.6% CryptoBench figure is the one affected. Stage 0b below does
  it. The released tool's README states this limitation and will be corrected to whatever the recount says.

## The instrument, and a check on it that must pass first

The 65 Phase 333 prospective chains, apo probabilities from the released `stack3` weights in the deployed protocol, the mean over
the apo chain, its ligand-free PDB siblings and its AlphaFold model, then over 8 seeds. Recovered from the
`phase333d-prospective-inference-gpu` kernel output and converted by `phase322/allavg_preds.py`, which is the conversion Phase
340 used and which overwrites `p` with the structure-averaged value.

**Stage 0 gate: my re-derived single-chain baseline must reproduce `phase340_apo.json` chain for chain.** The paired comparison
is against that baseline, so if it is not the same baseline Phase 340 measured, nothing may be claimed. 12 interfacial chains at
an external fraction of 0.25 or more, 53 others, top-3 success 37 of 65 overall and 4 of 12 on the interfacial group.

**This has been run and it passes**: 37 of 65, 4 of 12 interfacial, zero per-chain disagreements over all 65. It passes only
under the deployed structure-averaged protocol; apo-only probabilities give 36 of 65 and flip `7UAV_A`, which is why the arm
table below carries `consistent` separately instead of quietly using apo-only everywhere.

## What assembly-aware inference means here, exactly

No retraining, as in Phase 340's stage 2. The model scores each chain of the apo entry on its own; what changes is the grouping.
`group_pockets` takes the 30 most probable residues, grows each greedily to everything within 12 A, drops groups under 3 and
ranks by summed probability. Pooling residues across chains in deposited coordinates lets a candidate pocket span an interface,
which the single-chain grouping cannot express at all.

Partner chains are every protein chain of the same deposited entry that passes two filters, **neither of which looks at the
site**, because the site is the answer:

- **At least 30 and at most 1500 residues**, which is the released model's own trained domain; it refuses anything else.
- **A heavy atom within 12 A of the labelled chain.** This is not a convenience cut. `group_pockets` grows a group to residues
  within 12 A of its seed, and under the primary arm every seed lies on the labelled chain, so a chain further than 12 A from
  that chain provably cannot enter any group. The same set is used for the `pool` arms, where it is a real restriction rather
  than an identity: pooling over an entire crystal entry is not a configuration anyone would ship, and one entry here is a
  ribosome with 105 partner chains. The contacting neighbourhood is what "the assembly" means in this phase.

Measured: 205 partner chains across the 64 entries, of which **75 pass both filters** (10 outside the size domain, 120 beyond
12 A), 61 unique sequences, 13,288 residues. 35 of the 65 chains gain at least one partner, including 10 of the 12 interfacial
chains. The largest surviving assembly carries 7 partners.

Partner chains
get apo-only predictions, 8 seeds, since they have no sibling or AlphaFold set. This asymmetry is declared and it does not
inflate the fix: partner probabilities are the noisier of the two, so they can add spurious candidates and harm, not help. Arm
`consistent` below removes the asymmetry at zero extra cost.

Limitation stated now: the deposited asymmetric unit is used, so symmetry-generated partners are missed. On this set that costs
no upside. Both interfacial chains whose apo entry is a monomer, `1T8K_A` and `9IB6_A`, are already hits.

| arm | grouping |
|---|---|
| `single` | baseline, the labelled chain alone, the shipped configuration |
| `extend` | **primary.** the 30 candidate seeds come from the labelled chain exactly as shipped, and a group may absorb partner residues within 12 A of its seed |
| `pool` | Phase 340's literal stage 2 text: the 30 most probable residues over all pooled residues of the assembly |
| `pool_scaled` | exploratory: `pool` with the candidate budget scaled by residue count so each chain keeps its share |
| `consistent` | `extend` with apo-only probabilities for the labelled chain too, removing the asymmetry |

**`extend` is primary and the reason is fixed now.** With the budget held at 30, `pool` lets partner chains consume candidate
slots that the labelled chain would have used, so a failure under `pool` would be attributable to the budget rather than to the
hypothesis, and the budget is an implementation detail of the shipped tool rather than a fact about proteins. `extend` changes
pocket extent, centre and summed score while leaving the shipped ranking of seeds intact, which is the narrowest change that can
express the hypothesis.

## Endpoints and the gate

Everything is paired on the same chains, bootstrap over chains, 4000 resamples, and the discordant-pair sign test reported
beside it because the counts are small enough that the exact test matters.

- **Primary: paired top-3 success on the 12 interfacial chains, `extend` against `single`, with the 95% interval excluding
  zero.** That is where the mechanism lives and where Phase 340's stage 1b located the headroom.
- **Co-primary, safety: top-3 success on the 53 non-interfacial chains must not fall, with the lower bound of the interval above
  -0.05.** Pooling moves pocket centres toward interfaces everywhere, not only where the site is, so this can hurt. A gain on
  the 12 bought with a loss on the 53 is not a fix and will not be reported as one.
- Reported beside them, not gated: the net on all 65, which is the deployment number, and the same three on `pool`,
  `pool_scaled` and `consistent`.
- **Secondary, continuous and better powered: the paired change in the distance from the nearest top-3 pocket centre to the site
  centre**, on the 12 and on all 65. A binary hit rate throws away most of what 65 chains can tell us, and this is the measure
  that says whether partner residues move candidates toward the site even when they do not cross the 8 A line.

## The ceiling and the power, both measured before the run

Of the 12 interfacial chains, 8 are current misses. **6 of those 8 have a partner that both contacts the labelled chain and
brings residues within 12 A of the site centre**, so 6 is the most that can convert: `5B3J_C`, `5E0S_A`, `5MDR_A`, `5VZ4_B`,
`7EOD_A`, `9JQS_A`. The ceiling is **+0.500 on the 12 and +0.092 on the 65**.

The other two are worth naming, because they are a finding in themselves and they are not fixable by this route. `3QR7_A` and
`8CM0_A` are 61% and 80% interfacial in the holo structure and their apo entry does carry the partner chain in contact, but that
partner's nearest atom is 13.9 A and 17.6 A from the site centre. The partner is present and is not at the site. Phase 340's
stage 1b counted 7 of 8 rather than 6 because it asked whether any partner residue comes within 6 A of any site residue, which
`3QR7_A` passes on the edge of an elongated site while contributing nothing within reach of its centre. The stricter count is
the one that predicts convertibility under the 8 A hit rule, so 6 is used.

Power, on the 12-chain primary, with 6 convertible and the bar at an interval excluding zero:

| conversions | delta on the 12 | chain bootstrap | sign test |
|---|---|---|---|
| 6 of 6 | +0.500 | excludes zero | 0.016 |
| 4 of 6 | +0.333 | excludes zero | 0.062 |
| 3 of 6 | +0.250 | excludes zero, barely | 0.125 |
| 2 of 6 | +0.167 | touches zero | 0.250 |

**So the bootstrap resolves 3 or more conversions provided nothing regresses, and cannot resolve 2.** Any regression on the 12
raises that floor. This is the honest limit of a 65-chain instrument with a 12-chain interfacial subset, it is why the
continuous secondary is pre-registered alongside, and it is stated now so that a 2-conversion result is not written up
afterwards as encouraging.

## What each outcome means

- **Pass.** Assembly-aware grouping is a real fix, obtained without retraining, on the only instrument that could show it. It
  goes into the released tool, and the README limitation becomes a fixed limitation.
- **Fail with the continuous secondary null.** Inference-only pooling does not convert these cases. The remaining form of the
  idea is training on multi-chain inputs, which Phase 340 put out of scope and which this result would not justify.
- **Fail with the continuous secondary positive.** Partner residues move candidates toward the site without crossing 8 A. That
  is a lead for the retraining version and would be reported as such and no more.

## Stage 0b, the recount, independent of the above

For the 13 affected CryptoBench records: resolve which holo chain corresponds to the labelled apo chain by sequence identity,
recount the ligand contacts, and report the corrected interfacial count and the corrected CryptoBench-against-prospective share
comparison. Local, CPU, the 13 apo structures are already staged. The outcome changes the README's limitation text and nothing
in this phase's design, which is why it is run separately and reported separately.

## Cost

One Kaggle kernel: the released `predict()` on 75 partner chains, 13,288 residues, siblings and AlphaFold off, 8 seeds. The
tool's own per-chain cost on a T4 sets the bill, so about 1 h with a 4 h guard. The analysis is local CPU on cached
probabilities, so all five arms cost nothing extra.

## Result

Stage 1 ran on a T4: 73 of 73 partner chains scored, zero failures, 1.61 h, median 89 s a chain. The baseline check passed
first, before any arm was read: arm `single` reproduces Phase 340 on all 65 chains, 37/65 overall and 4/12 interfacial, with no
per-chain disagreement.

**The gate FAILS, on both halves of it.**

| endpoint | arm | delta | 95% interval | gained | lost |
|---|---|---|---|---|---|
| **primary**, top-3 on the 12 interfacial | `extend` | **+0.0000** | [+0.000, +0.000] | 0 | 0 |
| **co-primary safety**, top-3 on the 53 others | `extend` | **-0.0189** | [-0.057, +0.000] | 0 | 1 |
| net, all 65 (the deployment number) | `extend` | -0.0154 | [-0.046, +0.000] | 0 | 1 |
| secondary, distance to site, the 12 | `extend` | -0.71 A | [-1.95, +0.00] | 2 closer | 0 further |
| secondary, distance to site, all 65 | `extend` | -0.10 A | [-0.57, +0.34] | 5 closer | 3 further |

The primary is not a small effect that the instrument could not resolve. It is exactly zero: **none of the 6 convertible
interfacial misses converted**, and no interfacial chain changed state in either direction. The power table reserved a verdict
for 2 conversions and that caution is not needed, because the count is 0. The safety endpoint fails separately: its lower bound
is -0.057, below the pre-registered -0.05, on a single lost chain.

The other three arms are worse, monotonically in how much freedom the partner chain is given:

| arm | 12 interfacial | 53 others | all 65 | distance, the 12 |
|---|---|---|---|---|
| `extend` (primary) | +0.000 | -0.019 | -0.015 | -0.71 A |
| `consistent` | -0.083 | -0.019 | -0.031 | -0.04 A |
| `pool` | -0.083 | -0.038 | -0.046 | +7.60 A |
| `pool_scaled` | -0.083 | -0.057 | **-0.062 [-0.123, -0.015]** | +2.76 A |

`pool_scaled` is the only arm whose interval excludes zero, and it does so on the wrong side. Letting partner residues seed
candidates, rather than only join groups seeded on the labelled chain, moves the nearest top-3 centre **7.6 A further** from the
site on the interfacial chains, 8 chains further against 2 closer. Admitting the partner chain creates high-scoring groups on
the partner, away from the site.

### The plumbing worked, which is what makes this a real null

The arms were not inert. Of the 65 chains, 35 gained at least one partner under the label-free filters, and partner residues
entered a top-3 group on 18 of those 35, 132 residues in total (491 under `pool`, across 34 chains). So partner residues were
available, were admitted, and did join candidates. What they did not do is move them: **only 8 of 65 chains had the distance
from their nearest top-3 centre to the site centre change at all**, and 5 of those 8 moved closer.

The mechanism is visible in the per-chain table. On `8CM0_A`, `5VZ4_B` and `3QR7_A` no partner residue joined any top-3 group
despite 159, 108 and 115 residues passing the filters, because every candidate seed comes from the labelled chain's own top 30
and none of those seeds sits within 12 A of a partner residue. On `5MDR_A` and `7EOD_A` partner residues did join (4 and 2, and
3) and the distance did not move one hundredth of an angstrom. Partner residues join the groups the model already liked and
tug their centres; they never create a candidate at the interface, because nothing elevates interface residues into the seed
set. This is Phase 337's finding again in a new place: the pool contains the site and the selection step does not reach it.

### The two movers, and the one loss

Named so that neither is oversold:

- `9JQS_A` went from 15.78 A to 8.33 A, which is 0.33 A short of the 8 A hit radius. One chain, one third of an angstrom. It is
  not a conversion and a 65-chain instrument cannot make it into evidence.
- `5B3J_C` went from 14.43 A to 13.42 A. Still a miss by a wide margin.
- `7UCC_F` is the lost chain and it is the case the safety endpoint was written for. Its external fraction is 0.00, meaning the
  site is entirely on its own chain, so the partner has no business near it. Two partner residues joined its third top-3 group
  and pulled a 5.08 A hit out to 8.78 A. The harm is not hypothetical and it lands on a chain the route was never meant to
  touch.

### Verdict, as pre-registered

**Fail with the continuous secondary null.** On the 12 the secondary is directionally toward the site, 2 chains closer and 0
further, but its interval touches zero, which the power table classified in advance as unresolved; on all 65 it is flat and its
interval spans zero in both directions. There is no resolved continuous signal to carry forward.

So the pre-registered reading applies without adjustment: inference-only pooling does not convert these cases. The remaining
form of the idea is training on multi-chain inputs, which Phase 340 put out of scope and which this result does not justify.
Taken with stage 0b, which withdrew the CryptoBench half of Phase 340's deficit, the interfacial weakness stands as a
documented limitation measured on one instrument, and the README's "known weak point" section stays a known weak point.

Strict top-3 is unchanged at 0.693. This is the eleventh closed route.
