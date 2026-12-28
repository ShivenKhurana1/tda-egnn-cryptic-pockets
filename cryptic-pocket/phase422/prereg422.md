# Phase 422 pre-registration — G4 at its pre-registered capacity

Written before any G4 weight is trained at full capacity.

## 0. The claim, and why it is worth GPU hours

`prereg419.md` pre-registered G4 — three E(3)-invariant message-passing layers over a cavity's alpha spheres —
at **cap 64 spheres, hidden 64, 20 epochs, 2 seeds**. The grid then measured **2603.8 ms per chain-step,
175.9 hours for the two cells**, and the second amendment cut it to cap 24 / h 32 / 12 epochs / 1 seed,
recording explicitly that this **weakens Y4**. `RESULTS419.md` named G4 at capacity as one of three things
left open, and Phase 421 closed another of the three.

At reduced capacity G4 scored CV success@3 **0.557895** (m=9) and **0.551316** (m=10), against G0's 0.701316
and the adopted 0.694737. Y4 — that a structural set encoder over spheres does not beat summing residue
probabilities — therefore rests on a run at roughly a hundredth of the pre-registered compute.

**My expectation, stated before running.** For full capacity to overturn Y4, G4 must move from 0.5579 to past
0.7013 — a +0.143 gain from more capacity alone. I do not expect that. What makes the run worth doing anyway
is that Y4 is the one verdict in Phase 419 I flagged as weakened by my own budget cut, and a verdict resting
on a run I curtailed is not a verdict I should leave standing on the strength of my expectation.

Later measurement showed the 2603.8 ms probe itself **understated** the true cost, because cost scales as
`P x S^2` and the cavity count `P` is right-skewed, so the cost at the mean `P` is below the mean cost. The
real CPU figure is therefore above 176 h. This phase runs on a Kaggle T4.

## 1. What changes, and what does not

Changed: `SPH_CAP` 24 -> **64**, `H_G4` 32 -> **64**, `EPOCHS_G4` 12 -> **20**, `SEEDS_G4` (0,) -> **(0, 1)**,
and the device. **Nothing else.** The folds, the labels, `GroupKFold(n_splits=5)`, the data order
`RandomState(1000 * seed + nmod)`, `torch.manual_seed(seed)`, the optimiser, the learning rate, the weight
decay, the listwise loss, the geometric features, the cavity generator and the two cells are all held, and
`SphereNet`, `listwise`, `sphere_tensors` and the training loop are **lifted verbatim by text** from
`scorer419.py`, as standing practice requires, so they cannot drift.

The cavity sphere tensors are precomputed **locally at cap 64** and uploaded, so the GPU kernel is pure
training. This avoids shipping the per-residue heavy-atom field and makes the port auditable.

## 2. Structure

- **422a** — a short validation and timing kernel. It establishes that the port is faithful and measures the
  true GPU throughput, so the full run is budgeted from measurement rather than from a second guess.
- **422b**, **422c** — full capacity, one kernel per cell, budgeted from 422a's measurement, saving per
  (cell, seed, fold).

## 3. Gates

- **GATE F — the real faithfulness check.** One forward pass of `SphereNet` with fixed weights and a fixed
  input, CPU against GPU, must agree to **1e-4**. This checks the port's arithmetic without the chaos of
  training, which is what a metric-level comparison cannot do.
- **GATE S — the data prep.** Taking the first 24 columns of the cap-64 tensors must reproduce
  `sphere_tensors(pk, cap=24)` **bit-identically**, because `sphere_tensors` orders spheres by buriedness
  (`argsort(-sph_b)[:cap]`) before padding, so the cap-24 set is a prefix of the cap-64 set. If this fails,
  the uploaded data is not the data Phase 419 trained on and every figure here is incomparable.
- **GATE R — a weak gate, named as weak.** The GPU port at *reduced* capacity must reproduce Phase 419's
  stored G4 CV success@3 (0.5578947368421053 at m=9, 0.5513157894736842 at m=10) to within **0.0263**, the
  reseed variance Phase 397c measured on the CV. Bit-identity is impossible across CPU/GPU BLAS, and training
  is chaotic enough that a different rounding can change the optimisation path. **This gate would not catch a
  port error that shifts the result by less than reseed noise**; GATE F is what covers that.
- **GATE T** — the measured throughput and the resulting budget table are printed before the full run starts.
- **GATE D** — results are written per (cell, seed, fold), so a kernel timeout loses no completed work. This
  is Phase 412's lesson: v1 lost 2.4 hours of finished folds by saving per arm.
- **GATE A2** — the adopted configuration against the four published figures, scored locally on the dump.

## 4. Decision rule

The same four-part rule as `prereg419.md` §3, all four required, on the CV, and evaluated from **integer
chain counts** rather than decimal literals (Phase 421 found that a 13-digit literal for the published
strict-114 figure exceeds the exact 79/114 and so fails an arm that ties it):

1. CV success@3 at least **+0.02** over the adopted 528/760;
2. exact two-sided McNemar against the adopted configuration with **p < 0.05** and more gained than lost;
3. **both** guard limbs — mean top-3 size <= 25 and pooled top-3 precision >= the Phase 408 threshold;
4. no cryptic instrument below its published count (79/114, 23/37, 129/166).

Paired tests are also run against **G0** on the same cavities, and against **G4 at reduced capacity**, to
separate "capacity helped" from "capacity closed the gap".

## 5. Verdicts

- **V1 — the gap does not close.** Predict CV success@3 **below 0.65**, leaving G4 well short of G0's
  0.701316, so Y4 stands.
- **V2 — but capacity does help.** Predict full capacity beats reduced capacity (0.557895 at m=9), because a
  model this far below a one-parameter baseline is more likely underfitting than overfitting. A result *below*
  0.557895 would instead say the architecture is actively harmful at scale, which would be the more
  interesting outcome.
- **V3 — the precision limb still fails for G4**, as it did at reduced capacity (`prec3` 0.2066 and 0.2007).
  Phase 421 showed that limb is reached by capping membership, which G4 does not do.
- **V4 — clean 37 not above 23/37** for either cell.
- **V5 — nothing adoptable.**

## 6. Limits

Only G4's capacity is raised. The cap still truncates the largest cavities — at cap 64 the top decile of
cavities (p90 31 spheres) is now fully inside it, but the extreme tail is not, and the discarded spheres
reach the head only through the geometric globals. Two seeds remain a weak basis for a reach difference
against Phase 397c's reseed variance of 0.0263. And a GPU result is not bit-comparable to a CPU one, which is
why GATE F checks the forward pass and GATE R is labelled weak.
