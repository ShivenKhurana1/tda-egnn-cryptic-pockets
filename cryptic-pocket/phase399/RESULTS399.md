# Phase 399 — the CV 760 is two-thirds homologous to the pretraining pool, and it does not matter

The selection instrument screened at last. Pre-registered in `prereg399.md`, with one post-hoc
relaxation of GATE 2 recorded in that file's addendum before the rerun. Every gate passed in version 2.

## The instrument is not version-pinned, and that is worth knowing

Version 1 **failed GATE 2** by one chain: on Phase 374's exact input, with Phase 374's exact settings,
this run gave 7,506 clusters where Phase 374 gave 7,512, and `1evy_A` flipped to leaked in both readings.

Version 2 settled the cause instead of assuming it. The same binary clustered the same 8,319 sequences
twice:

```
  X: 8319 sequences -> 7506 clusters
  X2: 8319 sequences -> 7506 clusters
  sequences whose cluster membership differs between the two runs: 0 []
GATE 2b: PASSED -- deterministic, so any drift from Phase 374 is the unpinned mmseqs version
mmseqs version: 79655858e784fa74dbf2ceea97910208720dbdee
```

`easy-cluster` is deterministic. The drift is therefore the **unpinned install**: every homology phase in
this repository fetches `https://mmseqs.com/latest/`, so each one ran on whatever release was current that
day. **The repository's leak flags are reproducible to about one chain in 182, not exactly.** The one
chain that moved is `preformed`, so it sits in the test-other 166; csb matched Phase 374 chain for chain in
both readings and the strict 16 matched at 4/16, which is why the relaxed gate passes. **No published
cryptic figure is affected.** Pinning the version is a one-line change and is not made here, because
changing the instrument mid-audit would be worse than recording its tolerance.

> **Phase 400 made the change and measured it.** Pinned to release **20-ae60e**, which reproduces Phase
> 374's flags exactly (7,512 clusters, zero differing chains in all four flag sets); release 19-ab57c does
> too. The drift measured here belongs to `mmseqs.com/latest`'s master builds, not to the release line, so
> this phase's relaxed GATE 2 would have passed strictly on a pinned binary. Phase 400 also records the
> input's md5, `0c24272e7afa3ed49338017304a07a3e`, which this phase did not.

Adding the 60 val sequences moved **no** flag at all (`a_cbtest 0, a_csb 0, b_cbtest 0, b_csb 0`).

## V1 — fold leakage: 61 of 760, and it explains nothing

```
  CV chains with a homolog in a different fold: 61/760 = 0.0803
  by fold: {0: 16, 1: 17, 2: 15, 3: 13}
  CV clusters holding >1 CV chain: 53
```

**Pre-registered prediction held** (< 10%). CryptoBench's published folds are close to homology-respecting
at this project's own criterion: one chain in twelve sees a relative in the three folds it was scored
against, spread evenly over the four folds. Dropping those 61 moves the CV figure by **−0.0023** (run P)
and **−0.0018** (run Q) — a third of the reseed net, inside any interval.

## V2 — pool leakage: 494 of 760, against 26 of 182 for the reported chains

```
V2 -- POOL7004 leakage into the CV 760
  reading (b), the 7,004 the checkpoints trained on: 494/760 = 0.6500
  reading (a), + the 335 never trained on:           642/760 = 0.8447
  comparator, CryptoBench test against the same pool: 26/182 = 0.1429
  by fold: {0: 111, 1: 124, 2: 125, 3: 134}
```

**Pre-registered prediction held** (> 40%), and by a wide margin. **Two-thirds of the selection instrument
has a homolog in the pretraining pool, against one-seventh of the reporting instrument.** That asymmetry
is not an accident and it is not a bug: Phase 266a was asked to remove pool chains homologous to
CryptoBench **val/test**, and it did exactly that. The CV 760 is 700 CryptoBench **train** chains plus the
60 val chains, and 266a was never asked to protect train — correctly, since train is training data. But CV
*scores* folds of train as held out, and for that purpose nothing ever protected them.

The 61 and the 494 barely overlap: **fold-only 40, pool-only 473, both 21, clean of both 226.**

A further 48 of the 760 cluster with a chain of the reporting instruments. That direction was already
screened — Phase 374 treated CryptoBench train as a training side for cbtest and csb — so those chains are
already inside the published `cbtest_leak` and `csb_leak`.

## V3 — the consequence, and my prediction was wrong

I predicted the clean CV figure would be **lower**, on the standing assumption that a leaked chain is an
easier chain. It is **higher**, on both runs and on every subset:

| subset | n | run P success@3 | clean − full | run Q success@3 | clean − full |
|---|---|---|---|---|---|
| full | 760 | 0.6947 | — | 0.6842 | — |
| clean of fold leakage | 699 | 0.6924 | −0.0023 [−0.0116, +0.0074] | 0.6824 | −0.0018 [−0.0113, +0.0081] |
| clean of pool leakage | 266 | 0.7218 | **+0.0267** [−0.0175, +0.0705] | 0.6955 | **+0.0107** [−0.0344, +0.0542] |
| clean of both | 226 | 0.7124 | +0.0173 [−0.0331, +0.0674] | 0.6858 | +0.0011 [−0.0488, +0.0509] |

No interval excludes zero, and the two runs disagree by more than the effect (+0.0173 against +0.0011 on
the same subset). So the honest reading is **no measurable effect in either direction** — but the point
estimate's sign is the opposite of the one I predicted, four times out of four.

**This cuts against an assumption used throughout this project.** On the cryptic instrument, Phase 374's
leaked chains scored *higher* than its clean ones (0.727 against 0.622), and every phase since has read
"leaked" as "flattered". On the selection instrument, with 65% of chains leaked and 494 of them to resample,
pool homology confers **no advantage at all**. Whatever makes a cryptic chain with a training-side homolog
easier, it is not simply that the pretraining pool contained a relative.

## V4 — leakage did not drive the geometry selection

**Pre-registered prediction held.** Phase 398's 168-cell grid, re-run on the 226 clean chains with the
guard recomputed there:

```
  cells passing the guard on both runs: 87/168
  survivors (sign + guard + bar + reseed net): 0 none
  cells whose PASS decision differs from Phase 398's full-760 answer: 0 []
  cells whose guard decision differs: 5 ['link_K60_d4_m2', 'link_K60_d4_m3', 'grow_K40_d4_m4', 'grow_K60_d6_m2', 'grow_K60_d6_m3']
```

Three more cells clear the guard on the clean subset and five flip in total; **none of them becomes a
survivor**. `grow_K60_d16_m2` still improves reproducibly (+0.0398, +0.0221, mean +0.0310 — larger than on
the full 760) and is still rejected on the precision limb alone, 0.2137/0.2126 against a threshold of
0.3119/0.3113. The best guard-passing positive is `grow_K30_d10_m2` at **+0.0044**, a fifth of the bar.
Phase 398's conclusion that the pocket stage is closed survives the screen.

## What the screen does *not* license

The clean CV subset is **not** a usable selection instrument. At n = 226 the +0.02 bar is 4.5 chains, and
the adopted cell's own run-to-run spread there is 0.7124 against 0.6858 = **0.0266**, about six chains. The
bar sits inside the noise on the clean subset, which is the situation Phase 397c found on the cryptic 114
and did *not* find on the full 760 (where the ratio is 1.90). Selecting on the clean subset would be worse
than selecting on the full 760, not better.

## Limits

* **The nulls are bounded, not re-decided.** Phases 335, 341 and 350 selected on CV with arm dumps that are
  not on this machine. V3 bounds how much their CV figures could have been distorted — on this evidence,
  not at all — and V4 re-decides only the geometry grid. The twenty-odd refuted arms were not re-run.
* **A rate, not a fixpoint.** Phase 387 showed the exclusion direction must be iterated; this phase measures
  a rate off one clustering and does not iterate.
* **"Leaked" means leaked with respect to this project's own training data.** ESM2-3B, ProtT5 and SaProt
  were pretrained by others on databases containing homologs of all 760, and nothing here addresses that.
* **Whether any reported chain is leaked only through a CV val chain was not measured.** `CBVAL__` was a
  query side in this screen, never a training side, because the question asked was about the CV 760.
* One correction to the repository: `NULLS.md` §0 described the CV 760 as "the Phase 96 pool proteins used
  for selection". They are CryptoBench train + val apo chains, built in `records327.py` from
  `cryptobench_dataset.json`. V2's 65% is itself evidence — pool members would have clustered with
  themselves at 100%. Corrected in place.
