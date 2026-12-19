# Phase 395 pre-registration — a metric built for this problem, and a benchmark of every model on it

Committed before any value of the new metric is computed.

## 1. What is wrong with the metrics this project uses

| metric | what it throws away |
|---|---|
| top-3 success @ DCC ≤ 8 Å | **binary per chain.** A miss at 8.1 Å scores the same as one at 80 Å; a hit at rank 1 the same as at rank 3. At n=37 the half-width is **±0.16** and the MDE **±0.19** — four nulls and three bounded hypotheses were judged against that. |
| per-chain residue AUC | not the task: nobody is handed a residue ranking. Pooled-vs-per-chain ambiguity already cost a gate failure (Phase 377). |
| DCC thresholds | 8 Å here, **4 Å to a ligand centre of mass** for COACH420/HOLO4K — a different definition, non-comparable, and a documented footgun in Phases 391–392. |
| all of them | **no size normalisation.** An 8 Å hit on a 100-residue protein is far easier than on a 900-residue one, and both score 1. If the cryptic and general sets differ in size distribution, part of the 0.622-vs-0.781 gap is protein size, not crypticity. Nothing in this project has checked that. |
| all of them | chain variance and training-run variance are independent and **never combined** (Phase 393). |

## 2. The proposed metric — NSE, Normalised Search Effort

For a chain with residues *R* (|R| = n), annotated site residues *S* ⊆ *R*, and model pockets
*P₁…P_k* in the model's own rank order:

- Uⱼ = | ⋃_{i≤j} Pᵢ |  — the **union**, so residues shared between pockets are not double-counted
- j\* = min { j : (⋃_{i≤j} Pᵢ) ∩ S ≠ ∅ }
- **NSE = U_{j\*} / n**, and **NSE = 1.0** when no pocket contains a site residue

It is the fraction of the protein a chemist must inspect, following the model's ranking, before
reaching any true site residue. Lower is better. It is continuous, rank-aware with no cutoff,
normalised by protein size, and threshold-free in distance — it asks whether a pocket *contains* site
residues rather than whether its centroid falls within an arbitrary radius.

Two companions, both reported:

- **NSE-lift = log₂(NSE_perm / NSE)**, where NSE_perm is NSE under a uniform random permutation of
  **the same pockets** (exact expectation by Monte Carlo, 200 permutations, fixed seed). This isolates
  *ranking* skill from the generator, so a model cannot look good merely by generating few pockets —
  the artifact Phase 380 found hiding inside success@3. Zero means the ranking carries no information.
- **censoring rate** — the fraction of chains with NSE = 1.0 by definition. A metric that is only
  better because it censors a lot is not better, so this is reported beside every NSE.

## 3. The pre-registered test of whether NSE is actually better

Novelty is not a reason to adopt a metric. The claim is **more statistical power on this project's own
question**, and it is tested against a contrast whose answer is already known for the other two:

Phase 374's clean-vs-leaked difference on the 114 cryptic chains —

| metric | effect | 95% CI | |effect| / half-width |
|---|---|---|---|
| top-3 success | −0.106 | [−0.292, +0.080] | **0.57** (does not clear zero) |
| per-chain residue AUC | −0.111 | [−0.192, −0.031] | **1.38** (clears zero) |

|effect| / half-width is dimensionless, so it compares across metrics with different units.

- **V1 — power.** NSE is better-powered than top-3 if its |effect| / half-width on this same contrast
  **exceeds 0.57**, computed on the same chains with the same 5,000-draw chain bootstrap. The ambitious
  bar is beating residue AUC's **1.38**.
- **V2 — agreement.** NSE must agree with top-3 where top-3 is confident: Spearman correlation between
  per-chain NSE and per-chain top-3 hit, and the mean NSE of chains top-3 hits versus misses. A metric
  that disagrees with the established one is measuring something else, which is a finding, not a win.
- **V3 — the size confound.** Spearman correlation between protein length and (a) top-3 hit, (b) NSE.
  If top-3 correlates with length and NSE does not, the normalisation does what it claims. **Also:
  is the clean-37 cryptic set systematically larger than the test-other comparator?** If it is, part of
  the published cryptic-vs-general gap is protein size.
- **V4 — the benchmark.** NSE, NSE-lift and censoring for every model this project can run on the same
  chains, on all four populations (clean 37, all 114, test-other, CV 760):
  stack3 deployed (adopted geometry), stack3 at Phase 380's richer geometry, **P2Rank** raw rank,
  P2Rank rescored by the model, the probability-only top-20 blob, and a uniform-random-ranking null.

## 4. Gates

- **G1 (hard)** — the rebuilt records reproduce Phase 327a's published strict figures
  (0.5000 / 0.6930 / 0.5263 / 0.8509 / 0.3417) and Phase 335's class counts, exactly as Phase 379
  gated them. Without that, nothing computed on this pickle means anything.
- **G2 (hard)** — NSE is computed from the same `pockets()` output that produces top-3, so the two
  metrics differ only in how a ranked pocket list is scored, never in the list itself. Asserted by
  computing both from one call.
- **G3 (hard)** — NSE ∈ (0, 1] for every chain; NSE = 1.0 exactly when no pocket meets a site residue;
  and for a single-pocket chain NSE = |P₁|/n. Checked on every record, not sampled.
- **G4** — the random-ranking null's NSE-lift is 0 within Monte-Carlo error (|lift| < 0.05), since a
  random ranking is its own permutation null.

## 5. The expectation I am held to

I expect NSE to be **better-powered than top-3 and worse than residue AUC** — |effect|/half-width
between 0.6 and 1.3 — because it recovers within-chain information that binary success discards but
still collapses each chain to one number, where AUC uses every residue. I expect V3 to show a real
size effect on top-3, because nothing has ever controlled for it.

I do **not** expect NSE to change any conclusion in `NULLS.md`. If it reverses one, the first
hypothesis is a bug in NSE, not a discovery.

## 6. Limits, stated before any number

- **NSE is not comparable to any published figure.** No external paper reports it, so it cannot support
  a SOTA claim and must never replace top-3 in external comparison — only supplement it internally.
- It depends on the pocket **generator**, so like top-3 it conflates detection with ranking. NSE-lift
  is the partial control; a fixed candidate pool across models is the other, and V4 holds the geometry
  fixed per row for exactly that reason.
- The censoring rule (NSE = 1.0) is a choice. A different rule would change absolute values; the
  censoring rate is reported so the reader can see how much rides on it.
- Site labels are the annotated union-of-pockets labels, which inherit whatever the annotation misses
  — Phase 379's multi-site observation (7 clean chains with several annotated sites averaging 0.563
  against 0.692) applies to NSE exactly as it does to top-3.
- All four populations still carry the external-pretraining limit: ESM2-3B, ProtT5 and SaProt saw
  homologs of everything.
