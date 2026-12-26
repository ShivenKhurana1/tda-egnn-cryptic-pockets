# Phase 414 pre-registration — generate with one signal, rank with another

Written before any code for this phase exists and before any number is computed.

## 0. Why

Phase 413 closed re-ordering: 21 rules on the tuned encoder's K = 120 pool bought +0.008 from the
published family and +0.016 from the best addition, and nothing cleared the bar. But the one rule
that helped at all was **`cross_sum`** — arm T's pockets ordered by arm F's probabilities, +0.0205
and +0.0109 over arm T's own rule, beating *both* arms' own ordering. It helped because it scored a
pocket with information the pocket was not built from.

That is a principle, and `cross_sum` tested it with the weakest possible second signal: another
single-encoder linear probe of the same family. The project has a far stronger second signal sitting
in the records — the **shipped four-encoder stack's** per-residue probabilities, held out by fold on
CV and never trained on the test chains. This phase tests the principle properly.

## 1. What is computed

Nothing is trained and no model runs. Three signals, each a per-residue probability vector:

- **stack** — `r["p"]` from the Phase 327 records: the shipped system's 8-seed mean, out-of-fold on
  CV by CryptoBench's published 4-fold partition, test-set predictions on the strict 114.
- **F_s0, F_s1** — Phase 412a's frozen-encoder probe.
- **T_s0, T_s1** — Phase 412a's tuned-encoder probe.

Every (generator, ranker) pair is scored: the generator's probabilities choose the top-K residues and
build the pockets through the unmodified Phase 327 `pockets()`; the ranker's probabilities, summed
over each pocket's residues, order them. **9 generator x ranker combinations** (stack, F, T each
way), at **K in {30, 40, 120}**, geometry `("grow", K, 12.0, min_size 3)`, depths {1, 3, 6, 12},
DCC cut 8 Å, on **CV, the strict 114 and the clean 37**, both seeds.

`oracle_dcc` is scored against every generator as the per-generator ceiling. It is a reference and
is not adoptable.

**One diagnostic beyond ranking.** The union of two generators' pocket sets — every pocket built
from the stack's top-K plus every pocket built from arm T's top-K — is scored for **reach only**.
That is the ceiling any cross-signal scheme could reach, and it is reported as a diagnostic, not as
a candidate configuration.

## 2. What may and may not be concluded

Unlike Phases 412a and 413, **a cell here may be adoptable.** The arms are used only as *generators*
or *rankers* inside the real pipeline; the stack is the published signal, and `stack -> stack` at
K = 30 **is** the shipped configuration. So the project's ordinary rules apply:

- The comparison is against **`stack -> stack` at the same K, on the same chains**. The arms cover
  733 of the CV 760, so every CV contrast is computed on those 733, and `stack -> stack` is
  recomputed on the same 733 rather than read off a published 760-chain figure.
- A cell is **adoptable** only if it beats `stack -> stack` by **>= +0.02 success@3 on CV** *and*
  passes the Phase 327 guard — mean top-3 pocket size <= 25 and pooled top-3 site precision
  >= 0.8 x p20, read from Phase 408's artifact rather than retyped.
- CV is the selection instrument; the clean 37 is the reporting instrument.

**A stated asymmetry, not a defect but a limit.** The records' `r["p"]` comes from a stack trained
before the Phase 386 exclusion, so the two signals do not share a training pool. Each chain's stack
probability is still out of fold for that chain and each chain's arm probability is still out of fold
for that chain, so no cell leaks a label; but this phase compares **pipelines**, not encoders, and no
figure here says anything about which encoder is better.

## 3. Hard gates — if any fails, no figure is reported

- **GATE A (stack path).** `stack -> stack` must reproduce Phase 409's `grow_K30_d12_m3|sum` and
  `grow_K120_d12_m3|sum` reach and success@3 on the full CV 760, strict 114 and clean 37, to 1e-9:
  cv 0.7118/0.6947 and 0.8355/0.6921, strict114 0.7018/0.6930 and 0.8421/0.7018, clean 0.6216/0.6216
  and 0.7838/0.6486. Read from `phase409/out/phase409_rules.json`, not retyped into the comparison.
- **GATE B (arm path).** `T -> T` and `F -> F` must reproduce Phase 413's `sum` cells to 1e-12.
- **GATE C (cross path).** `T -> F` must reproduce Phase 413's `cross_sum` cells to 1e-12.
- **GATE D (pool invariance).** For a fixed generator and K, reach and pocket count must be identical
  across all rankers, to 1e-12.
- **GATE E (oracle sanity).** Every generator's `oracle_dcc` success@1 must equal its pool reach.
- **GATE F (join).** 733 CV and 114 strict chains per arm; every probability in [0, 1]; every vector
  the record's length.

Three independent reproductions — of Phase 409, of Phase 413's `sum`, and of Phase 413's `cross_sum`
— is the point: the stack path and the arm path must each be shown inert before any mixed cell is
read.

## 4. Verdicts, predicted before running

- **W1 — a better ranker helps a lot.** `T -> stack` beats `T -> T` at K = 120 on CV by **>= +0.04**.
  The stack is a four-encoder system and arm T a linear probe; this should be large and uninteresting.
- **W2 — but it does not beat the stack ranking its own pockets.** `T -> stack` does **not** beat
  `stack -> stack` at K = 120 on CV. *Predicted: it loses by 0.02 to 0.08*, because the stack
  generates better coverage there too — its K = 120 CV reach is 0.8355 against arm T's 0.7872.
- **W3 — nothing is adoptable at K = 30.** At the one K where the guard is live, no mixed cell beats
  `stack -> stack` by +0.02 on CV. *Predicted: every mixed cell loses*, because the stack is the
  better generator at K = 30 on every population (CV 0.7118 vs 0.6412; clean 37 0.6216 vs 0.5676).
- **W4 — the generators are complementary, and this is the open question.** On the clean 37 at
  K = 120 the stack reaches 29 of 37 and arm T_s0 reaches 31. *Predicted union: >= 33 of 37.* If the
  union is 29 or 30 the two generators are nested and the whole cross-signal idea is dead; if it is
  33 or more, generation is where the headroom is.
- **W5 — the two roles are not symmetric.** `stack -> T` is worse than `stack -> stack` at every K on
  CV, i.e. the arm is the worse ranker as well as the worse generator, so Phase 413's `cross_sum`
  gain came from *independence* between the two signals and not from arm F being good.

## 5. Decision rule

If any mixed cell beats `stack -> stack` by >= +0.02 on CV at a K where it passes the guard, it is a
candidate configuration and the next step is to confirm it on the clean 37 and the test-other 166.

If none does, **cross-signal ranking is closed**, and the phase's value is W4: whether the headroom
has moved from ranking to **generation**, in which case the next experiment pools candidate
generators rather than re-ordering one generator's output.

## 6. Limits stated before the result

- Two seeds per arm; the stack is a single 8-seed mean with no reseed spread available here. A
  CV difference below 0.005 is not resolvable (Phase 413's floor).
- n = 37 on the reporting instrument: one chain is 0.027, so clean-37 differences below ~0.08 are
  not resolvable.
- The union diagnostic measures reach only. A union of two pocket sets roughly doubles the candidate
  count, so its success@3 is not comparable to a single generator's and is not reported as one.
- This phase cannot say whether a *third* signal would add more; it tests the two that exist.
