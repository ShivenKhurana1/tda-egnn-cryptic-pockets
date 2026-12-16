# Phase 393 pre-registration — is the cross-scale localization pattern training-run noise?

Committed before any retrained model exists.

## 1. The question, and why it is well posed

Phase 392 measured the localization residual `geom+topo − geom`, pooled and residual-free, with a
structure bootstrap:

| scale | pooled delta |
|---|---|
| 35M (236) | **+0.0255 [+0.0053, +0.0467]** |
| 650M (246) | +0.0062 [−0.0132, +0.0264] |
| 3B (247) | **+0.0194 [+0.0009, +0.0379]** |

The project's reading of this line turns on whether that non-monotonicity is real. Every interval
above is a **structure** bootstrap: it quantifies which benchmark structures were scored, not which
models were trained. Phase 237's seed-subset sweep reuses the same eight trained models, so it does
not measure training-run variance either. **Nothing in this project has ever measured how much a
contrast moves when the same configuration is trained again.** That is what this phase measures.

## 2. Design — old and new seeds scored by identical code, in one kernel

For each scale, one kernel that:

1. loads the **existing 8 checkpoints** (seeds 0–7) from the phase's own output;
2. **trains 8 fresh models per arm with seeds 8–15** — `fit()` does
   `torch.manual_seed(seed); np.random.seed(seed)`, so seeds 8–15 are genuinely independent runs of
   an identical configuration; the 92/8 train/val split stays fixed at `RandomState(42)`, since the
   split is part of the published protocol and is not what varies here;
3. saves those 8 as `loc393_{scale}_{arm}_seed{8..15}.pt` — no collision with `loc246_*`/`loc247_*`;
4. scores **all 16 seeds together**, with the phase's own scoring cell spliced verbatim.

Scoring old and new in the same kernel is the point: it removes scoring-code and environment
differences as a confound, and it **restores a hard reproduction gate to a retrain**, which a
standalone retrain could never have.

## 3. Gates

- **G1 (hard)** — the **old** eight seeds, scored by this kernel, reproduce all 100 published
  figures at 1e-9: 32 per-seed pooled DCC, 4 ensemble rates, 64 per-benchmark per-seed values. If
  this fails, the kernel's scoring differs from the published one and nothing is adopted.
- **G2** — 64 checkpoints load per scale: 32 old (seeds 0–7) and 32 new (seeds 8–15), with the new
  files written under distinct names.
- **G3** — the protocol is structurally identical: pool 2,055 chains, benchmark 2,082 chains, 1,149
  grouped / 1,142 scored / 174 COACH420 + 968 HOLO4K, the same seven no-rate structures and the
  same six Phase 391 residual-leaked structures.

**A deliberate non-gate.** Each arm's new 8-seed mean is also compared to the old mean in units of
the old per-seed SD, and printed. **This is diagnostic, not a gate.** A large divergence is exactly
what the phase is built to detect, so treating it as a failure would be circular. It is flagged for
investigation above 4 SD only because that would more likely mean a code difference than run
variance, and the §5 limits say what could cause one.

## 4. Verdicts, with the decision rule fixed now

All statistics are computed on the residual-free 1,136 structures.

- **V1 — the direct run-to-run difference.** `geom+topo − geom` on the new 8-seed ensemble (seeds
  8–15) minus the same contrast on the old 8-seed ensemble (seeds 0–7), per scale. Same for
  `geom − full`, `full − no-topo`, `geom − no-topo`, and for each arm's own rate.

  **Decision rule, fixed before any result.** The observed cross-scale range of the pooled
  `geom+topo − geom` is 0.0255 − 0.0062 = **0.0193**.
  - If |new − old| ≥ 0.0193 at **either** scale, the cross-scale pattern **lies within training-run
    noise** and the non-monotonicity is not established. This holds whatever 35M's own run variance
    is, because the 35M value sits inside the same range.
  - If |new − old| < 0.0097 (half the range) at **both** scales, the pattern is **larger than the
    run-to-run noise measured here**, and survives as a candidate effect.
  - Between those, the answer is reported as indeterminate at this sample size — two retrains give
    one paired difference per scale and that is a weak estimate, which §5 states.

- **V2 — the disjoint-halves spread.** With 16 seeds in hand, the contrast on seeds 0–7 against the
  contrast on seeds 8–15 is the cleanest single comparison; also reported over all 6,435 8-of-16
  subsets (mean, SD, fraction positive), noting that subsets share models and so understate true run
  variance.

- **V3 — per benchmark.** The same run-to-run difference on COACH420 173 and HOLO4K 963 separately.
  Phase 392 found `geom+topo − geom` negative on COACH420 at 35M and 3B and positive on HOLO4K; this
  asks whether that split is itself stable across training runs.

- **V4 — the 16-seed ensemble.** Each arm and contrast on all 16 seeds, which is the best available
  point estimate and is reported as such, not as a correction to the published figures.

## 5. The expectation I am held to

**I expect the retrains to show that the cross-scale pattern is within run noise.** The published
per-seed SDs in this line run to roughly 0.02–0.03 on the pooled rate, so an 8-seed ensemble's
contrast plausibly moves by ~0.01 between runs, and the whole cross-scale range is 0.0193. I also
note the structure-bootstrap intervals are ±0.02 wide, so two independent sources of variation of
that size make a 0.019 spread hard to read as signal.

If instead both retrains land within 0.0097, I will have been wrong, and the non-monotonicity
survives.

**Cost, stated plainly:** about 2 GPU-hours per scale, ~4 in total, against 12 minutes for Phase
392's exact rescore. This buys one number per scale that nothing else in the project can supply.

## 6. Limits

- Two retrains give **one paired difference per scale**. That is a point estimate of run variance,
  not an interval; the disjoint-halves and subset statistics in V2 partly compensate but share
  models.
- Only initialization and batch order vary. The train/val split, hyperparameters, data and
  benchmark are fixed, so this measures run variance *within* the published protocol, not variance
  across reasonable protocol choices, which is larger.
- Phase 236 at 35M is **not** retrained here, so its own run variance is unmeasured. The decision
  rule is written not to need it.
- cuDNN nondeterminism means even seeds 0–7 retrained would not reproduce bit-exactly; that is why
  the old checkpoints are loaded rather than retrained.
- Phase 24's objection is untouched: 174 of 420 and 968 of 4,009.
- DCC is 4 Å to a ligand centre of mass.

---

# Addendum — Phase 236 at 35M (written after seeing the 650M and 3B results, before 236 runs)

§6 above said Phase 236 was **not** retrained and that the decision rule was written not to need it.
The user asked for it after the first two landed, so it is now included. **Everything in this
addendum is post-hoc with respect to the original pre-registration** — the thresholds below were
fixed before the 236 kernel ran, but after I had seen 650M and 3B, and that is a weaker guarantee
than §§1–6 carry. It is stated plainly rather than presented as if planned from the start.

The builder was generalised rather than copied, and the generalisation was **verified not to change
the 246 notebook** (md5 identical before and after), so the two completed runs are untouched.

## What is at stake at 35M

Phase 236 carries the strongest claims in this line, and several are now suspect by analogy:

| claim at 35M (Phase 392, residual-free) | value | why it matters |
|---|---|---|
| pooled `geom+topo − geom` | **+0.0255 [+0.0053, +0.0467]** | largest of the three scales; one end of the pattern |
| COACH420 `geom − full` | **+0.0694 [+0.0116, +0.1272]** | the **only** starred COACH420 contrast in the line; its 3B twin flipped by 0.0925 |
| COACH420 `geom+topo − geom` | −0.0289 | the "topology hurts on COACH420" reading; its 3B twin already flipped |
| COACH420 `full − no-topo` | **+0.1040 [+0.0405, +0.1734]** | largest effect anywhere in the line |
| COACH420 `geom − no-topo` | **+0.1734 [+0.1040, +0.2428]** | ditto |
| COACH420 `no-topo` arm rate | **0.3931** | 0.12 below 650M (0.5202) and 3B (0.5145); the stated *cause* of the two rows above |

## Verdicts, thresholds fixed now

- **V1 — pooled `geom+topo − geom`.** Same 0.0193 threshold as §4. Already answered for the
  cross-scale question by 3B's 0.0220, so this adds a third data point on run variance rather than
  re-deciding it.
- **V2 — does COACH420 `geom − full` keep its sign?** The one starred COACH420 contrast. I am
  **genuinely unsure**: +0.0694 is large, but the identical contrast at 3B moved 0.0925 and mirrored
  its sign exactly.
- **V3 — the sharpest test: does the COACH420 `no-topo` rate of 0.3931 reproduce?** This is a single
  arm rate, not a contrast, and the 0.12 gap to the larger scales is far outside anything measured
  so far — arm-level |new − old| maxed at 0.0202 across 650M and 3B. **If the fresh run returns
  ~0.52, then 35M's two largest effects were a training-run artifact rather than a scale effect,
  and the explanation I gave for them — that the sequence-only baseline is simply low at 35M — is
  wrong.** If it returns ~0.39, that explanation stands.
- **V4 — three scales × two runs.** With 236 done, every scale has both runs. Report which contrasts
  keep their sign across **all six** cells. This is the deliverable: the set of claims in this line
  that survive both benchmark resampling and retraining.

## The expectation I am held to

**I expect V3 to reproduce** — 0.3931 ± ~0.03 — because the diagnostic z-scores at 650M were all
under 1 old-SD and arm rates have been the most stable quantity measured. I expect V1 to land in
the same 0.01–0.02 band as the other two scales, and I will not predict V2.

**Cost:** the original run was 96.8 min of training plus 6.1 min of inference, so ~1.9 GPU-hours
with 16-seed scoring.
