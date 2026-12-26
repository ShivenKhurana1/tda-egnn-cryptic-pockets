# Phase 414 results — cross-signal ranking is closed; the headroom has moved to generation

Pre-registered in `prereg414.md` (`43ba635`); script committed at `f0a1a54` before any number
existed. Artifact: `out/phase414_cross.json`.

Nothing was trained and no model ran. Five per-residue probability signals — the shipped four-encoder
stack's 8-seed mean from the Phase 327 records, and Phase 412a's four probe arms — were crossed as
**generator** (whose top-K residues build the pockets) against **ranker** (whose probabilities,
summed over each pocket's residues, order them), at K = 30, 40 and 120, on CV 733, the strict 114 and
the clean 37.

## Gates

```
GATE F PASSED -- joined 733 CV, 114 strict, 37 clean (full: 760 / 114 / 37)
GATE A PASSED -- stack -> stack against phase409_rules.json, 12 cells
GATE B PASSED -- generator == ranker against phase413 sum, 108 cells
GATE C PASSED -- T->F against phase413 cross_sum, 108 cells
GATE D PASSED -- pool invariance over 288 cells
GATE E PASSED -- oracle@1 equals pool reach for every generator
GATES ALL PASSED
```

Three independent reproductions: the stack path reproduces Phase 409's published `grow_K30_d12_m3`
and `grow_K120_d12_m3` cells on the full 760 / 114 / 37, and the arm path reproduces Phase 413's
`sum` and `cross_sum` cells to 1e-12. Both paths were shown inert before any mixed cell was read.

## The grid — CV 733, success@3, rows = generator, columns = ranker

**K = 30** (the shipped budget; `*` = the Phase 327 guard passes)

| generator | stack | F_s0 | F_s1 | T_s0 | T_s1 | oracle | reach |
|---|---|---|---|---|---|---|---|
| **stack** | **0.6971\*** | 0.6985\* | 0.6971\* | 0.6930\* | **0.7026\*** | 0.7149\* | 0.7149 |
| F_s0 | 0.6030 | 0.5948 | 0.5962 | 0.6030 | 0.6057 | 0.6180 | 0.6180 |
| T_s0 | 0.6207 | 0.6098 | 0.6085 | 0.6057 | 0.6016 | 0.6412\* | 0.6412 |
| T_s1 | 0.6194 | 0.6221 | 0.6221 | 0.6180 | 0.6166 | 0.6398\* | 0.6398 |

**K = 120**

| generator | stack | F_s0 | F_s1 | T_s0 | T_s1 | oracle | reach |
|---|---|---|---|---|---|---|---|
| **stack** | **0.6917** | 0.6876 | 0.6903 | 0.6685 | 0.6726 | 0.8336 | 0.8336 |
| F_s0 | 0.5730 | 0.5566 | 0.5539 | 0.5675 | 0.5525 | 0.7231 | 0.7231 |
| T_s0 | 0.6385 | 0.6303 | 0.6303 | 0.6098 | 0.6085 | 0.7872 | 0.7872 |
| T_s1 | 0.6412 | 0.6371 | 0.6357 | 0.6276 | 0.6248 | 0.7763 | 0.7763 |

## Verdicts against section 4

**W1 REFUTED on magnitude.** `T -> stack` beats `T -> T` at K = 120 on CV by **+0.0286** and
**+0.0164**, not the >= +0.04 predicted. A four-encoder system ranking a linear probe's pockets is
worth about two points, not four — the ranking role turns out to be far less signal-sensitive than I
assumed, which is the same lesson W5 gives below.

**W2 HELD.** `T -> stack` does not beat `stack -> stack`: **−0.0532** and **−0.0505** at K = 120 on
CV, inside the predicted 0.02–0.08 loss. The stack is the better generator there (reach 0.8336
against 0.7872), and ranking its own pockets beats ranking the probe's.

**W3 HELD — nothing is adoptable.** At K = 30, where the guard is live, the best mixed cell is
`stack -> T_s1` at **+0.0055**, guard passing; then `stack -> F_s0` at +0.0014 and `stack -> F_s1` at
exactly 0.0000. **Zero of 72 mixed cells clears +0.02 with the guard passing.**

**W4 REFUTED on the letter, confirmed in substance.** I predicted the union of the two generators
would reach >= 33 of 37 on the clean 37 at K = 120 for both arms. It reaches **33 of 37** for T_s0
and **32** for T_s1, so the `all` form fails — but against the stack's 29 that is **+4 and +3
chains**, and the generators are plainly not nested.

**W5 REFUTED, and this is the finding I did not expect.** I predicted the arm would be the worse
ranker everywhere. **At K = 30 it is not:** `stack -> T_s1` is **+0.0055**, `stack -> F_s0` +0.0014,
`stack -> F_s1` exactly 0.0000, and only `stack -> T_s0` is negative at −0.0041. At K = 120 all four
are negative (−0.0014 to −0.0232). So at the shipped budget a linear probe on a single encoder orders
the stack's own pockets **as well as the stack does**. The ranking role is close to
signal-independent at K = 30, and Phase 413's `cross_sum` gain came from *independence* between two
signals, not from either being good.

## Section 5 decision rule: CLOSED

```
0 mixed cells clear +0.02 on CV AND pass the guard -> CLOSED
    K30|stack->T_s1        s3 0.7026  gain +0.0055  guard True
    K30|stack->F_s0        s3 0.6985  gain +0.0014  guard True
    K30|stack->F_s1        s3 0.6971  gain +0.0000  guard True
    K120|stack->F_s1       s3 0.6903  gain -0.0014  guard False
```

The best cell in the whole grid, `stack -> T_s1` at K = 30, gains +0.0055 — barely above Phase 413's
0.005 resolvability floor and a quarter of the bar. Cross-signal **ranking** adds nothing.

## The union diagnostic — where the headroom actually is

> **Corrected by Phase 415 (`5f2ee7e`).** A signal-free generator — residues ranked by a
> uniform random permutation — reaches 0.7653 on CV at K = 30, equal to stack+T_s1 and above
> stack+T_s0, and 28 of 37 on the clean 37 against the tuned encoder's 26. The reach gains in
> this section are therefore a property of candidate count, not of complementary signal, and
> reach is not a usable headroom measure for a pooled generator. The section heading's claim
> that this is "where the headroom actually is" does not stand.

Reach only, every pocket built from the stack's top-K plus every pocket built from arm T's top-K:

| population | K | stack alone | arm alone | **union** | pockets |
|---|---|---|---|---|---|
| CV 733 | 30 | 0.7149 | 0.6412 | **0.7735** | 6.5 |
| CV 733 | 40 | 0.7490 | 0.6726 | **0.7981** | 8.2 |
| CV 733 | 120 | 0.8336 | 0.7872 | **0.8977** | 20.8 |
| clean 37 | 30 | 0.6216 (23) | 0.5676 (21) | **0.7027 (26)** | 6.5 |
| clean 37 | 40 | 0.7027 (26) | 0.6216 (23) | **0.7568 (28)** | 8.5 |
| clean 37 | 120 | 0.7838 (29) | 0.8378 (31) | **0.8919 (33)** | 20.5 |

**At the shipped K = 30 budget the two-generator union reaches 0.7735 on CV where the stack alone
reaches 0.7149** — +0.0586, and **26 of 37 clean cryptic chains against 23**. The union of two
*residue-probability* generators at the same geometry is a different object from Phase 337's P2Rank
pocket union: these pockets are built by the same `pockets()` call at the same d and min_size, so
they are the same kind and roughly the same size, averaging 6.5 per chain at K = 30 against 3.0.

## What is NOT shown, and it is the next experiment

**The union's top-3 precision and size were not computed — only its reach.** The pre-registration
said so in section 6 and it still holds: a union roughly doubles the candidate count, so nothing here
says whether a union-generated top three passes the Phase 327 guard. Phase 337's P2Rank union died
on exactly that limb, and Phases 408, 409 and 411 each died on it too. The question this phase hands
forward is therefore precise and testable: **does a union of two probability generators at K = 30,
ranked by the stack, convert its +0.0586 of reach into success@3 without breaching the guard?** The
grid above says ranking is nearly signal-independent at K = 30, so most of that reach should be
reachable by the ordinary rule — but that is a prediction, not a result.

## Limits

- Two seeds per arm; a CV difference below 0.005 is not resolvable, so `stack -> T_s1`'s +0.0055 is
  at the floor, and the K = 30 row's three non-negative mixed cells are a pattern, not four
  significant gains.
- n = 37 on the reporting instrument; one chain is 0.027.
- The records' `r["p"]` comes from a stack trained before the Phase 386 exclusion, so the two signals
  do not share a training pool. Every chain's probability from each signal is still out of fold for
  that chain, so no cell leaks a label — but this phase compares **pipelines**, not encoders, and no
  figure here says which encoder is better.
- The union diagnostic measures reach only and is not a candidate configuration.
