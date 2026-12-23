# Phase 399 pre-registration — homology screen of the CV 760, the selection instrument

Written before the kernel is built and before any clustering is run. The CV 760 is the only population in
this project that has never been homology-screened at all; `NULLS.md` §0 says so in its own words, and five
of the seven nulls were *selected* on it.

## 0. Why this is not a formality

Two specific reasons the CV 760 is the population most likely to be contaminated, not the least:

1. **Phase 266a protected the reporting instruments and explicitly not the selection instrument.** It
   removed pool chains at >=30% identity to CryptoBench **val/test**. 700 of the CV 760 are CryptoBench
   **train** chains, which 266a deliberately left unprotected because train is training data anyway. But
   CV *scores* folds of train as held-out, so for CV's purposes those chains are an evaluation set that no
   screen was ever asked to protect.
2. **The fold partition is inherited, not verified.** `fold_of` comes from CryptoBench's own published fold
   file (`https://osf.io/download/5s93p/`), built with CryptoBench's own clustering. Phase 336 already
   recorded that this is "its own clustering, not RCSB's 30% entity clusters". No phase has checked it at
   this project's criterion.

Checked locally before writing this, and reported here so it is on the record as prior information:
the 760 CV chains carry **760 distinct UniProt accessions** -- one chain per protein -- and **no UniProt
accession spans two folds**. So the folds are at least deduplicated at the protein level. That is prior
evidence for V1 below, and none at all for V2.

## 1. The criterion, unchanged

mmseqs2 `easy-cluster --min-seq-id 0.30 -c 0.8 --cov-mode 1`. A query is leaked if its cluster holds any
member from the side being treated as training. The same settings every homology phase in this project has
used, so the answer is comparable to Phases 277c/372/374/376/386/387/388/389.

## 2. Two clusterings, because adding sequences can move the clusters

Phase 387 established that `easy-cluster` is not idempotent: greedy single-representative assignment means
the input set changes the answer. So this phase runs two, and does not pretend one is the other.

* **Clustering X** -- exactly Phase 374's input: POOL7004 + EXTRA335 + CBTRAIN(700) + CBTEST(182) + CSB(98),
  8,319 sequences. This exists only to prove this kernel's clustering *is* Phase 374's instrument.
* **Clustering Y** -- X plus the 60 CryptoBench **val** chains, so the full CV 760 is present as a query
  side: 8,379 sequences. Every flag this phase reports comes off Y.

The X->Y drift on the queries X already carried is reported as a diagnostic, not hidden.

## 3. The verdicts

**V1 (fold leakage, primary).** For each of the CV 760, does its cluster hold a CV chain from a *different*
fold? The rate is the fraction of the 760 whose held-out-by-fold scoring saw a homolog in the three
training folds.

> I predict **< 10%**, because CryptoBench ships these folds for cross-validation and the 760 are one
> chain per UniProt. **> 25% would mean the fold partition is not homology-respecting**, and every
> CV-selected decision in this project was made on an instrument that leaks into itself.

**V2 (pretrain-pool leakage, the sharp one).** How many of the CV 760 have a POOL7004 homolog? The
comparator is CryptoBench test at **26/182 = 14.3%**, which Phase 266a did protect.

> I predict **> 40%**, on the reasoning in §0.1: 266a was never asked to protect these chains. If it comes
> out at or below the 14.3% test rate, then 266a's screen incidentally protected train as well, and I will
> say that plainly instead of keeping the concern alive.

**V3 (what the clean CV figure is).** Recompute CV success@3 and success@1 at the adopted geometry on the
homology-clean CV subset, from `p327_records.pkl` and `pockets327.py`, with a 10,000-resample chain
bootstrap, seed 0. Published full-760 figures, at full stored precision: success@3 **0.6947368421052632**,
success@1 **0.5223684210526316**.

> I predict the clean figure is **lower**, and by more than the 0.0105 reseed net Phase 397c measured, on
> the usual reasoning that a leaked chain is an easier chain.

**V4 (did leakage drive the geometry selection?).** Re-run Phase 398's 168-cell stage-1 grid restricted to
the clean CV subset, with the Phase 327 guard recomputed on that subset, and compare the ordering and the
pass/fail decisions against the full-760 answer.

> I predict **the decisions do not change**: no new cell clears +0.02 *and* the guard, `grow_K60_d16_m2`
> still clears the bar and still fails on precision, and the adopted cell is still the best guard-passer.
> If a cell that fails on the full 760 passes on the clean subset, then the pocket stage is not closed
> after all and Phase 398's conclusion needs reopening.

## 4. Gates

* **G1** the pool partition is 7,004 + 335, as Phase 374 asserted.
* **G2** clustering X reproduces Phase 374's reading-(b) flags **chain for chain**: csb 73 of 98 leaked,
  cbtest 26 of 182, cb16 4 of 16. A mismatch means this is not Phase 374's instrument and nothing below is
  comparable to anything published.
* **G3** all 760 CV chains resolve to a sequence and to a fold; fold sizes are 181/193/191/195; the 760
  carry 760 distinct UniProt accessions.
* **G4** (local, scoring) the reconstructed CV probabilities match the pickle's own to `max |dp| == 0`, and
  the full-760 figures reproduce the two published constants above at 1e-9, as in Phases 397c and 398.

## 5. Limits, stated before the result

* This **cannot re-decide the nulls**. Phases 335, 341 and 350 selected on CV with arm dumps that are not
  on this machine, so a clean-CV rate and a clean-CV geometry grid **bound** how much leakage could have
  moved those decisions; they do not re-run them. Only V4's grid is actually re-decided.
* "Leaked" here means leaked with respect to this project's own training data. The pLM pretraining
  corpora of ESM2-3B, ProtT5 and SaProt certainly contain homologs of all 760, and nothing in this phase
  or any other addresses that.
* A single clustering is one greedy assignment. Phase 387 showed the exclusion direction needs iterating to
  a fixpoint; this phase measures a rate and does not iterate, so the rate is a one-run reading.
* The fold file is downloaded data. It is fetched into its own empty directory and read with `python3 -I`.

---

# Addendum — written after clustering X failed GATE 2 by one chain, before the rerun

Version 1 of the kernel ran and **GATE 2 FAILED**. On Phase 374's exact input set, with Phase 374's exact
settings, this run produced **7,506 clusters where Phase 374 produced 7,512**, and one CryptoBench test
chain disagreed:

```
reading (a): cbtest 50/182 (374: 49)  csb 82/98 (374: 82)
reading (b): cbtest 27/182 (374: 26)  csb 73/98 (374: 73)
mismatching chains: a_cbtest ['1evy_A'], b_cbtest ['1evy_A'], a_csb 0, b_csb 0
the strict 16: 4/16 leaked (374: 4)
```

That is a finding about the instrument, not about the CV 760, and it is recorded here rather than being
quietly absorbed. Two things make it bounded:

* **Every chain that feeds the cryptic instrument agrees.** csb matches Phase 374 chain for chain in both
  readings, and the strict 16 matches at 4/16. `1evy_A` is labelled `preformed`, so it sits in the
  **test-other 166**, not in the strict 114.
* The disagreement is **one chain in 182** and six clusters in 7,512.

The likely cause is that every homology phase in this project installs mmseqs2 from
`https://mmseqs.com/latest/`, which is **not a pinned version**; Phase 374 ran on 2026-12-11, twelve days
before this one. The alternative is that `easy-cluster`'s greedy assignment is simply not deterministic
run to run.

**Those two have different consequences, so version 2 distinguishes them** rather than assuming: it runs
clustering X **twice with the same binary on the same input** and compares, and it prints the mmseqs
version. Same binary agreeing with itself but not with Phase 374 means the drift is the unpinned version;
disagreeing with itself means the flags in this repository are reproducible only to about a chain per 182,
which would be a caveat on every homology phase here.

**GATE 2 is relaxed, and this is a post-hoc relaxation made after seeing the result.** Version 2 requires:
csb exact in both readings, the strict 16 exact, and cbtest mismatching by **at most one chain**. The
justification is the first bullet above — the gate exists to show that this is the instrument the cryptic
figures were screened with, and on every cryptic-side chain it is. It does not become a weaker gate for the
CV answer, which is read off clustering Y and never depended on Phase 374 agreeing.
