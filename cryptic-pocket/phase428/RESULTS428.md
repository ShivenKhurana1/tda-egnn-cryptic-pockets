# Phase 428 results — re-ranking fpocket's pockets with the residue probabilities

Pre-registered in `prereg428.md`. No GPU, no training: `phase423a_fpocket.json` and `p327_records.pkl`
were both already on disk. **All seven gates passed. All five predictions held. Nothing is adoptable.**

```
GATE M PASSED -- the published coordinate join, lifted verbatim from score423.py
GATE D PASSED -- the adopted configuration against the four published figures, from integer counts
GATE A PASSED -- F0 reproduces phase423_scored.json's FP-chain on all four populations
GATE B PASSED -- F1's pocket membership is identical to F0's on every clean-37 chain
GATE C PASSED -- every truncated pocket is a subset of its untruncated original
GATE E PASSED -- the random control draws the same candidate count and size multiset
GATE F PASSED -- every paired test reconciles with its arm's own success@3
GATE G PASSED -- the size limb is Phase 327's own: MEAN top-3 pocket size (size3) <= 25
```

## 1. The ranking rule transfers to someone else's detector, and the gain is large

Phase 423 ran six fpocket arms and every one kept fpocket's own rank order. Supplying the ordering that
Phase 395 gave P2Rank and never gave fpocket:

| population | F0 fpocket's order | **F1 summed probability** | gain |
|---|---|---|---|
| CV 760 | 0.3566 | **0.6816** | **+0.3250** |
| strict 114 | 0.4474 | **0.6316** | +0.1842 |
| clean 37 | 0.4054 | **0.5676** | +0.1622 |
| test-other 166 | 0.3735 | **0.7108** | +0.3373 |

**GATE B is what makes this readable**: the membership is byte-identical to F0's on every clean-37 chain.
Only the order and the centre changed, so the entire gain is the ranking rule, not a different pocket
set. This is the strongest evidence yet that summed residue probability is a good ranker in general and
not an artefact of the generator it was tuned on — it nearly doubles an external tool's conversion.

An incidental finding with it: **F1's pool reach is 0.8711 against F0's 0.8342 on CV, at identical
membership**, because DCC is measured to a pocket's centre and the probability-weighted centre sits
closer to the site. Re-centring alone adds 0.037 of reach without changing a single residue.

## 2. It still does not beat the shipped pipeline, and the reason is the familiar one

| arm | CV s3 | CV reach | clean 37 s3 | clean 37 reach | CV size3 | CV prec3 | guard |
|---|---|---|---|---|---|---|---|
| **adopted** | **0.6947** | 0.7118 | **0.6216** | 0.6216 | 10.07 | 0.3299 | both |
| F1 untruncated | 0.6816 | 0.8711 | 0.5676 | 0.7027 | 15.04 | 0.2403 | size only |
| F2 truncated to 9 | 0.6658 | 0.8605 | 0.5946 | 0.7297 | 8.62 | 0.3133 | both on CV and clean 37 |
| F3 truncated to 12 | 0.6697 | 0.8658 | **0.6216** | 0.7568 | 10.50 | 0.2914 | size only |
| **F4 union, truncated** | 0.6855 | **0.9132** | 0.5405 | **0.8108** | 8.83 | **0.4025** | **both, all four** |
| R4 F4's random control | 0.5211 | 0.8021 | **0.5676** | 0.7730 | 7.52 | 0.0548 | size only |

**F4 is a fully guard-legal arm** — mean top-3 pocket size 8.6-8.8 against the cap of 25, and top-3 site
precision 0.31-0.46 against thresholds of 0.23-0.35, on **all four** populations — with the highest pool
reach in the project. It is not adoptable because it does not beat the adopted configuration's
success@3, not because the pockets are unusable. F1 and F3 fail on **precision**, not size.

Paired against the adopted configuration, **nothing is significant on any instrument** (smallest
p = 0.0614, and that one is the adopted configuration winning). F3 ties exactly on the clean 37 —
23/37 both ways, +4/−4, p = 1.0000.

**F1 reaches 0.8711 and converts 0.6816**, a gap of 0.19. fpocket's extra detection does not convert
even with the ranker that works. That is the same failure the shipped generator has, now reproduced on
an independent candidate pool — which makes it a property of the probability map, not of either
generator.

## 3. The union is worse than its own random control on the clean 37

F4 is the best CV arm here at 0.6855 and sits 0.164 above its matched random control. On the clean 37
it is **0.5405 against a random control of 0.5676** — below it. Phase 415's lesson earns its place for
the third time: a pooled generator's pool reach (0.8108, the highest in the project) says nothing, and
without the count- and size-matched control this arm would have looked like a near-miss instead of a
null. On the cryptic instrument the union's gain over random is **negative**.

## 4. A defect in this script's own reporting, found by the arithmetic not matching

Version 1 printed `F4 clean37 +3/−0` beside a table showing F4 at 20/37 against the adopted 23/37.
Both cannot be true, and the table was right. `paired417.py`'s `mcnemar(a, b)` documents `gained` as
"a missed, b found", so **the baseline is the first argument**; v1 passed the candidate first, which
silently reverses both labels. Phases 417, 420 and 421 all pass the baseline first and are unaffected.

**Phase 423 passes the candidate first** (`mcnemar(h, base)`), so the `gained`/`lost` fields stored in
`phase423_scored.json` are reversed with respect to their names — `gained: 301` on CV is the *adopted*
configuration's wins, not fpocket's. `RESULTS423.md`'s table reports it correctly as fpocket +44/−301,
and the p-value is symmetric, so no Phase 423 conclusion changes; only a reader of that JSON could be
misled, and a note now says so in both places.

**A second defect, found the same way.** Phase 327's guard is `res[c]["size"] <= 25` — the **mean
top-3 pocket size**, which `measure` calls `size3`. `score423.py` tested **`shown3`**, the *sum* over the
top three, which is about three times stricter, and v1 of this script lifted that idiom and inherited it.
Phases 419, 420 and 421 all test `size3` and are unaffected. Correcting it changes this phase's guard
column substantially — F4 goes from "precision only" to passing **both limbs on all four populations** —
but not its decision, because no arm meets the CV +0.02 bar (F4's margin is −0.0092). **GATE G** now
asserts the limb against two literal strings in `phase327/pockets327.py` itself.

**GATE F exists because of this**: every paired test must reconcile with the success@3 of the arm it
sits beside, to 1e-9, or the phase fails. A test that cannot disagree with its own table.

## 5. What this leaves

The ranking rule is now confirmed to transfer, which is a real finding, and the conversion ceiling is
now confirmed on two independent candidate pools, which is a real limit. Neither moves the headline.
The remaining diagnosis is unchanged: the residue probability map does not score the right residues
highly enough, and no amount of candidate generation or re-ordering downstream of it compensates.
