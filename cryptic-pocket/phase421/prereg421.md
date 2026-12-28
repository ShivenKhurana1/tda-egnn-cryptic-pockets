# Phase 421 pre-registration — lining-atom contact in place of the *m* nearest centroids

Written before any arm is computed. The feasibility probe in §1 was run first and **changed my prediction**;
§5 states the revised prediction and says plainly what it replaces.

## 0. The claim

`cavity416.to_pockets()` turns a cavity into a pocket by collapsing the whole cavity to its **mean centre**
and taking the `m` residues whose centroid is nearest that point:

```python
ctr = g.mean(0)
idx = np.argsort(np.linalg.norm(cen - ctr, axis=1), kind="stable")[:m]
```

Two things are discarded. The cavity's **shape** — an elongated cleft collapses to a point in its middle, and
the ball of residues around that point can include buried core residues that line nothing. And the cavity's
**extent** — a huge cavity and a tiny one both yield exactly `m` residues.

fpocket does not do this. Its lining residues are the residues owning the **contact atoms** of each alpha
sphere: every sphere is circumscribed by exactly the four vertices of its Delaunay tetrahedron, so the lining
set is well defined and **needs no new parameter**. `cavity416.spheres()` computes `Delaunay(A).simplices` and
throws the vertex indices away. This phase keeps them.

`RESULTS419.md` named this as one of three things left open. It is the only remaining lever that acts directly
on *which residues a pocket contains*.

## 1. The feasibility probe, run before this document

40 chains, `RandomState(0)`, published window `[3.4, 6.2]`, `bury=55, link=3.0, minsph=4`, 1,435 cavities:

```
cavities/chain 35.9  (Phase 416 reports 36.7 -- consistent)
lining-set size:  p10 4   p25 5   p50 6   p75 8   p90 11   p99 29   mean 7.4   max 80
fraction with <= 9 lining residues: 0.833 ;  <= 25: 0.989
```

**The lining rule is more parsimonious than the incumbent, not less.** Mean 7.4 residues against the fixed 9,
and 98.9% of cavities are already inside the guard's size limb. I had expected lining sets to be large and to
fail that limb outright; they are smaller than what they replace.

That matters because the guard's **precision** limb is the one every geometric arm has failed. `prec3` is site
residues found over residues shown. Showing 3 × 7.4 ≈ 22 residues instead of 27, if the same site residues are
found, raises precision by about 27/22 ≈ 1.23×, which would take the incumbent's 0.2978 to roughly 0.37 —
above the 0.303684 threshold. This is the first mechanism in this investigation with a plausible route to that
limb. It is only a route: precision falls instead if lining misses site residues.

## 2. Arms

All on the published window, `bury=55, link=3.0, minsph=4`, ranked by **G0 (summed residue probability) only**,
since Phase 419 settled the ranker question and Phase 420 the window. Pocket `centre` stays
`cen[idx].mean(0)` for every arm, so the only thing that varies is `idx`.

| arm | residue set | size |
|---|---|---|
| **C9**, **C10** | incumbent: the `m` nearest centroids | fixed 9, 10 |
| **L** | fpocket's own rule: residues owning the 4 contact atoms of each sphere in the cavity | variable, mean ≈ 7.4 |
| **L_trunc9** | L, then Phase 411's `truncate` to the 9 most probable | ≤ 9 |
| **L_pad9** | L, then padded to exactly 9 by nearest centroid (distance, not probability) | exactly 9 |
| **L_t45**, **L_t50** | any heavy atom within 4.5 / 5.0 Å of any sphere centre in the cavity | variable, larger |

**L_trunc9 is the one arm whose membership depends on probability**, through the truncation. It is excluded
from GATE B by construction and labelled as such wherever reported.

## 3. Gates

- **GATE A** — C10 reproduces Phase 416's stored `{pop}|b55_l3_m10_s4|geom|stack` across six statistics and
  all four populations, with an assertion that the comparisons happened. C9 reproduces Phase 419's G0 at m=9
  (CV 0.701316).
- **GATE A2** — the adopted configuration against the four published figures.
- **GATE L** — the contact-atom bookkeeping: for a sample of chains, every residue in L for a cavity must own
  at least one atom that is a Delaunay vertex of at least one sphere in that cavity, recomputed independently
  of the cache; and the cached sphere centres must equal `cavity416.spheres()` bit-identically.
- **GATE B** — every arm except L_trunc9 is bit-identical under reversed probabilities.
- **GATE C** — C9/C10 have exactly `m` residues; L_pad9 has exactly 9; L_trunc9 has at most 9.
- **GATE F** — a random control matched on cavity count **and on that arm's own mean pocket size**, so no arm
  is read against a control of a different size. Three seeds.

## 4. Decision rule

The same four-part rule as `prereg419.md` §3 and `prereg420.md` §4, all four required, on the CV:

1. CV success@3 at least **+0.02** over the adopted 0.6947368421052632;
2. exact two-sided McNemar against the adopted configuration with **p < 0.05** and more gained than lost;
3. **both** guard limbs — mean top-3 size ≤ 25 **and** pooled top-3 precision ≥ the Phase 408 threshold;
4. no cryptic instrument below its published figure.

Paired tests are also run against **C9** on the same cavities, to separate "better than the centroid rule"
from "better than the shipped pipeline".

## 5. Verdicts

- **W1 — lining passes both guard limbs.** Predict L's `prec3` rises above the incumbent's 0.2978 and clears
  0.303684, with the size limb passing comfortably, making L the **first arm in this entire investigation to
  pass both limbs together**. *This replaces what I told the user one turn ago* — that the precision limb
  looked unreachable because Phase 420 found precision and success@3 optimise together rather than trading.
  The probe in §1 is why: the window could not change how many residues a pocket shows, and this rule can.
- **W2 — but success@3 falls.** Fewer residues per pocket is less coverage per pocket, so predict CV
  success@3 **below** 0.7013: precision bought at the cost of success@3, the trade Phase 420 could not
  produce from the window but this rule can.
- **W3 — L_pad9 lands within noise of C9.** The sharpest test here. If lining's only advantage is parsimony,
  padding it back to exactly 9 residues should return it to the incumbent's figure. **If L_pad9 beats C9,
  lining picks genuinely better residues and that is the real finding of the phase** — it would mean the
  centroid rule was choosing the wrong residues, not merely too many.
- **W4 — clean 37 not above 0.621622** for any arm.
- **W5 — nothing adoptable**, because condition 1 needs success@3 *up* by +0.02 and W2 predicts it down.

## 6. Limits

Only the residue-assignment rule is swept. The window, `bury`, `link`, `minsph`, the ranker, the grouping and
the depth are all held, so interactions with them would not be seen. The guard's precision limb is evaluated
exactly as Phase 408 defines it; a rule that passes it is not thereby shown to be better for any downstream
use. And a pocket that shows fewer residues is easier to score precisely and harder to score inclusively, so
`prec3` and success@3 must be read together, never one alone.

---

## Amendment, written after v1 crashed and before the post-hoc arms were computed

**A dispatch bug, and a finding it exposed.** v1 reached arm `L_trunc9` and crashed: `arm.startswith("L_t")`
also matches `L_trunc9`, so the truncation arm fell into the contact-distance branch and tried
`float("runc9")`. Fixed to an explicit test. Arms `C9`, `C10` and `L` had already run and are unaffected; the
reproduction gates and GATE L are unaffected.

**What v1 showed before it died, which this document did not foresee.** `L`'s **top-3** mean pocket size is
**15.96**, against the per-cavity mean of 7.4 that §1's probe measured. The cause is a selection effect in the
ranker: pockets are ordered by **summed** residue probability, and a larger residue set has a larger sum, so
with variable-size pockets **the ranker itself prefers large pockets**. §1 reasoned from the per-cavity mean
and so predicted a precision gain; the top three are not a random sample of cavities.

Phases 419 and 420 settled the ranker question for **fixed**-size pockets, where summing and averaging are
equivalent up to a constant. For variable-size pockets they are not, and that was not anticipated here.

**Two post-hoc arms are therefore added, and labelled as post-hoc in the artifact's `declared` field:**

| arm | generator | ranker |
|---|---|---|
| **L_mean** | L | mean residue probability |
| **L_pad9_mean** | L_pad9 | mean residue probability |

They are not covered by §5's predictions and cannot satisfy §4 on their own merits without being named as
post-hoc wherever reported. W1 is already refuted by `L`'s `prec3` of 0.2391 against the incumbent's 0.2978,
and the refutation stands whatever the new arms show.
