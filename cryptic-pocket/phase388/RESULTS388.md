# Phase 388 — screening HOLO4K against the pool the shipped checkpoints use

Pre-registered in `prereg388.md`. Kernel `blackpearls1/phase388-holo4k-screen`, 15 clusterings, CPU.
Every figure below is read off `out/phase388_holo4k.json` by `read388.py`, not transcribed.

## 0. The claim that prompted this phase was wrong

Phase 387 ended with "HOLO4K has never been screened at all, in any phase." **False.** HOLO4K has been
screened repeatedly, in both directions, at exactly the settings this project uses everywhere else
(`easy-cluster --min-seq-id 0.30 -c 0.8 --cov-mode 1`):

| screen | direction | pool | HOLO4K coverage |
|---|---|---|---|
| Phase 15, cell 20 | benchmark side: leaked units dropped | Phase 10, 2,056 chains | all 4,009 screened, 968 kept |
| Phase 24, cell 7 | training side: homologous pool chains dropped | Phase 10, 2,056 chains | seeded 1,000-structure sample |
| Phases 33, 39 | the Phase 24 screen, verbatim | 2,056; round 2, 5,339 | the same sample |
| **Phases 54, 94, 99, 100** | the Phase 24 screen, verbatim | **round 3, 7,513 — the Phase 96 blob** | the same sample |

Phase 24's header states why the second direction exists: Phase 12/15/16 "always filtered the *benchmark*
side there instead, which Phase 12 already showed produces an easier, non-comparable subset." Every one of
those phases samples with `np.random.RandomState(2024)` and `holo_ids[:1000]`, described in each notebook as
"identical to Phase 24/33/39".

**How much Phase 15's benchmark-side filter removed is not stated anywhere, but it is recoverable** from the
per-seed rates in `phase236_summary.json`: every seed's value must be an integer over the same denominator.

| | `.ds` entries | surviving Phase 15's filter | kept |
|---|---|---|---|
| COACH420 | 420 | 174 | 41.4% |
| HOLO4K | 4,009 | **968** | **24.1%** |

So the HOLO4K figures in Phases 236/246/247 rest on a real screen, over a 24% subset chosen by dropping the
leaked structures. 174 + 968 = 1,142 against the stated `n_structures` 1,149; the remaining 7 are unaccounted
for and this phase does not explain them.

## 1. What was actually unscreened, and is now

1. The **7,004-chain pool** — the blob minus COACH420 homologs minus CryptoBench val/test homologs — is a
   different exclusion of the same blob and had never been compared to HOLO4K in any direction. Nor had the
   700-chain CryptoBench-train finetune set.
2. Coverage: every prior screen used 1,000 of 4,009 structures, or Phase 15's leaked-removed 968. This run
   uses **all 4,009, every chain, 7,331 sequences**.
3. All prior screens were single-pass, so by Phase 387 none is a fixpoint.
4. There was no `holo4k_leak` artifact. There is one now.

## 2. Gates — all five passed

```
GATE 1  7004 + 335 = 7339; Phase 251 list 7178; Phase 266a drops 174
GATE 2  reading (b): cbtest 26/182, csb 73/98, mismatches 0 and 0   (Phase 374's stored flags)
GATE 2a reading (a): cbtest 49, csb 82                              (Phase 374's own reading_a)
GATE 3  332 COACH420-homologous blob chains                         (Phase 251 stored 332)
GATE 4  4009 of 4009 entries fetched, 4009 with a usable chain, 7331 chains
```

Gate 2 is chain for chain, not a count match. Gate 2a was added after version 1 of this kernel failed
(section 5); gating both readings makes that particular confusion impossible rather than merely corrected.

**A free reproduction.** Version 2 and version 3 of this kernel ran the H screen independently. Rounds 1-6
agree **chain for chain** in both drop lists, in the HOLO4K-leaked count, in the full round-1 witness map and
in the 3,056 leaked structures.

## 3. The screen

```
round   pool   drop   finetune  drop   HOLO4K chains still leaked
 1      7004    679      700     234        5283
 2      6325     55      466       3         349
 3      6270     10      463       0          71
 4      6260      5      463       1          32
 5      6255      2      462       0          23
 6      6253      2      462       0          23      <- the pre-registered cap
 7-12   ...     1 each   462       0          12       POST-HOC
13      6245      0      462       0           0       POST-HOC, converged and verified
```

- **V1 — is the 7,004 pool clean with respect to HOLO4K? No.** Round 1 alone removes 679 pool chains and 234
  of the 700 finetune chains.
- **V2 — as pre-registered (cap 6): not converged, so a lower bound of >= 753 pool and >= 238 finetune.**
  Continued post-hoc, it converges at round 13: **759 pool chains (10.84%) and 238 finetune chains (34.00%)**,
  pool 7,004 -> 6,245 and finetune 700 -> 462. The continuation is labelled `post_hoc` in both the console and
  the artifact, because raising a cap after seeing that it bound is post-hoc by definition.
- **V3 — HOLO4K is overwhelmingly leaked against the pool as it is: 5,283 of 7,331 chains (72.1%) and 3,056 of
  4,009 structures (76.2%).** 809 chains are leaked via the finetune set alone, so no change to the pretraining
  pool could fix them.
- **V4 — yes, 3,056 of 3,056, and it carries almost no information.** Both sides are read off the same round-1
  clustering, so agreement is close to determined by construction. The informative number is the verification:
  the final re-clustering leaves **0 of 7,331 HOLO4K chains leaked**.

**The tail is real and it is one chain per round.** 679 of the 759 pool chains come from round 1 and **80 from
later rounds** — more than Phase 386's 7 and Phase 387's 25 — with rounds 7 through 12 each surrendering
exactly one chain. An iteration that stops when the count gets small stops too early.

## 4. Structure of the leak

913 distinct training-side witnesses account for the 5,283 leaked chains, a median of 4 HOLO4K chains each.
The largest single cluster holds **355 HOLO4K chains across 268 PDB entries** (chain letters H and L prominent
among them: thrombin and related serine proteases) together with 8 training-side chains, 7 of them CryptoBench
train. That cluster is the widest by a long way, but it accounts for only **6.7% of leaked chains and 8.8% of
leaked structures** — so the 76% figure is broad overlap, not one fold inflating a headline.

**The exclusion lists do not compose.**

| | HOLO4K | Phase 386 | both | union |
|---|---|---|---|---|
| pool | 759 | 77 | 32 | 804 |
| finetune | 238 | 27 | 18 | 247 |

Two thirds of Phase 386's finetune drops are HOLO4K homologs too. A pool clean for both would hold about
6,200 chains — but that union is an estimate, not an answer: Phase 387 showed removal reshuffles clusters, so a
screen for both benchmarks must be run with both query sets present and re-verified. 109 PDB ids appear in both
COACH420 and HOLO4K, which is a concrete reason the three screens interact.

## 5. Errors in this phase

1. **Version 1's EXTRA335 was wrong.** I wrote `blob - pool7004`, which is 509 chains. Phase 374 defines it as
   `blob - the 174 Phase 266a drops - pool7004` = 335: the chains Phases 277c/372 screened but the checkpoints
   never saw. Caught by Gate 1, in cell 2, before any fetching.
2. **Version 2's Gate 2 failed, and the gate was the bug.** I wrote the training-side predicate as
   `POOL7004 | EXTRA335 | CBTRAIN`, which is *reading (a)* — the exact error Phase 374 exists to diagnose — and
   compared its output to reading (b)'s stored flags. It returned cbtest 49 and csb 82, which are Phase 374's
   own `reading_a` figures, and the 23 + 9 mismatching chains were **precisely** Phase 374's recorded `flipped`
   sets. So the clustering was right and the expected value was wrong. Per `prereg388.md` section 4 no exclusion
   list was adopted on that run; version 3 gates both readings and passes both.
3. **An unverified claim in my own reporting.** Before measuring it I described the 355-chain cluster as
   accounting for "a large slice" of the leak. It is 6.7% of chains and 8.8% of structures. Corrected above.

## 6. Limits

- **Nothing is retrained and no metric changes.** Phases 236/246/247 train on the 2,055-chain pool, which this
  phase does not touch; their HOLO4K figures stand. This phase produces membership and an exclusion list.
- **The criterion is inherited**, not justified here, and Phase 386's V3 measured it as input-set dependent at
  the few-percent level.
- **The drop counts from Phases 24/33/39/54 remain unrecoverable**: those notebooks carry no saved outputs and
  no run logs survive, so there is no stored HOLO4K number in this repository for this phase to reproduce. That
  is why the gates lean on COACH420 and Phase 374 instead.
- **A fixpoint of this criterion is not a guarantee** under an all-against-all search, which would name more.
- **COACH420 still has no leak flag.** Phase 387's gap is untouched; only HOLO4K's is closed here.
