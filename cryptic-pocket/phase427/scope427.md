# Phase 427 scope — the pairing-only rebuild

Scoped, not run. Every rate here was **measured**, not extrapolated: `phase426/yield426.py` drew a
random sample of 200 post-cutoff liganded PDB entries (seed 4260) and ran the pairing logic on
metadata. Artifacts: `phase426/out/phase426_yield.json`, `phase426_siblings.json`, `phase426_mde.json`.

---

## 0. What this is, and what it is not

**It is not a cryptic-pocket population.** `scope426.md` section 5 showed the post-cutoff ∩
sibling-clean ∩ cryptic intersection is 2 chains inside CryptoBench and projects to ~4 after a full
rebuild, and section 13 showed the crypticity filter is both the most expensive step and the one whose
two implementations disagree on the deciding chain. This build **drops crypticity entirely.**

**It is a contamination instrument**, and it answers one question: *is Phase 425b's result recall?*
Nothing else. Its chains will be mostly preformed pockets, and no number from it may ever be reported
as a cryptic-pocket result.

## 1. Why it exists

Phase 425b's B1 arm — sequence and MSA, **no ligand** — closed up to **0.897** of the apo→holo site
gap, beat the ENM's best-of-80 by 9–36× on the same chains, and beat every matched random control. Its
dominant confound is that every chain it ran on is inside Boltz-2's 2023-06-01 cutoff, and
`scope426.md` section 0 established that even `7o1i_A`, which I had twice called the uncontaminated
one, is contaminated at the protein level. **425b contains no uncontaminated chain.**

`scope426.md` section 13 then showed the obvious cheap test — 21 clean against 29 contaminated inside
CryptoBench — cannot carry the comparison: MDE **0.4219** against a target of 0.10, and only 64% power
for the single most favourable scenario. More chains is the only lever; more diffusion samples is not,
because the per-chain ICC of `frac` is **0.9636**.

## 2. The yield, measured

Pool: **29,224** X-ray protein entries released after 2023-06-01 carrying a non-polymer entity. Random
sample of 200.

| stage | n | share |
|---|---|---|
| no non-trivial ligand (buffers, ions, sugars only) | 57 | 28.5% |
| zero or multiple UniProt accessions | 17 | 8.5% |
| no apo sibling of the same protein | 34 | 17.0% |
| **pairable** | **91** | **45.5%** |
| of those, sibling search complete | 71 | — |
| of those, **sibling-clean** | **23** | **32.4%** |
| distinct proteins among the clean | **19** | 9.5 per 100 entries sampled |

**The clean rate cross-validates across two independent frames**, which is the most reassuring number
in this document:

```
CryptoBench post-cutoff pairs   21 / 50 = 42.0%
random RCSB sample, cap-fixed   23 / 71 = 32.4%
```

Different sampling frames, different eras, different selection history, same ballpark. The
sibling-clean rate is roughly **one in three**.

The pairable rate of 45.5% is a **lower bound**: "apo" here means ligand-free *anywhere*, while a real
pair needs only the *site* to be free, and the pagination cap of section 3 can hide apo siblings but
cannot invent them.

## 3. Two defects found while measuring, and what they cost

**The pagination cap produced false cleans.** The per-accession sibling search requests 500 rows and
does not paginate, so a protein with more than 500 PDB entries is screened against an arbitrary 500 of
them. `P0DTD1` — SARS-CoV-2 replicase polyprotein 1ab, the Mpro fragment campaigns — has thousands of
entries and hundreds of pre-2023 liganded ones, and **all 14 of its sampled entries were called clean
with `n_pre_ligand = 0`. All 14 are false.** `fixyield426.py` reclassifies the 20 capped rows as
`unscreened`; the clean rate fell from 40.7% to **32.4%**.

This is the same defect class as `fixup426.py`'s: *the screen could not see the contaminating entries
and called the row clean by default*. Twice now in one phase. **Any production version of this screen
must query pre-cutoff liganded siblings directly with a date filter, so the result is a small exact set
rather than a truncated large one** — that is a design requirement, not a tuning fix.

**The CryptoBench screen is not affected, and that is asserted rather than assumed.** Exactly one of
its 52 rows reached the cap (`8cgk_l`) and it was already classified contaminated on the entries that
were visible, so no false clean is possible there. `GATE C` in `fixyield426.py` checks it. The
21-clean count in `scope426.md` stands.

## 4. The design

| | |
|---|---|
| **strata** | sibling-clean (post-cutoff holo, no pre-cutoff liganded sibling) vs contaminated |
| **arm** | **B1 only** — sequence + MSA, no ligand. 425b showed B1 carries the effect |
| **outcome** | `frac` = fraction of the apo→holo site RMSD gap closed, best of 5 samples per chain |
| **test** | Welch two-sample on chain-level `frac`, with the per-chain matched random control carried in every row |
| **target size** | **≥ 50 per stratum** (detects 0.30); 109 detects 0.20; 0.10 needs 434 and is out of reach |
| **deduplication** | **one pair per protein**, mandatory — 23 clean entries in the sample came from 19 proteins, and one protein contributed 5 |

The 50-per-stratum target comes straight from `phase426_mde.json`. It is chosen because it is the
largest effect worth detecting that the build can reach, not because 0.30 is the interesting number.

## 5. What metadata cannot decide, which is the dominant risk

Section 2's 45.5% is a *metadata* pairing rate. A usable pair additionally needs the apo structure to
cover the site region, to be apo **at that site** specifically, to be the same construct rather than a
distant mutant or truncation, to meet a resolution bar, and to align residue-for-residue. None of that
is visible in the fields queried here, and in `prep425.py` the aligner already mapped fewer residues
than the chain had on 3 of 5 chains.

The only calibration available is CryptoBench's own end-to-end yield, decomposed against the rates
measured here:

```
CryptoBench end-to-end          0.91%  (942 pairs from 103,009 entries)
  = pairable 45.5%  x  structural QC  x  cryptic 9.4%
=> implied structural-QC survival  21.3%
```

So **structural QC should be expected to remove about four in five metadata-pairable candidates.**
Applying it to the measured 9.5 distinct clean proteins per 100 entries:

```
after QC:  ~2.0 clean QC-passing proteins per 100 entries screened
  50 proteins  -> ~2,500 entries screened
 109 proteins  -> ~5,400 entries screened
```

That 21.3% is a derived figure resting on CryptoBench's curation choices being comparable to the ones
this build would make, which is an assumption and not a measurement. It could be 10% or 40%. It is the
single number most likely to be wrong, and it sets the whole build size.

## 6. Cost

**Curation.** ~2,500 entry metadata fetches and ~1,200 date-filtered accession screens for the clean
arm, plus the same machinery on the contaminated arm, which is the commoner case and costs less. Then
structural QC on roughly 1,100 surviving candidate pairs: two CIF downloads and an alignment each.
Call it a few hours of API work and a few hours of CPU, on a few GB of cache. The new code is the real
cost: apo/holo pairing, 4.5 Å site extraction, the apo-at-site test, alignment, and the QC thresholds —
this project owns pieces (`phase167_extract_sites.py`, Phase 312's aligner, `crypticpocket.structure`)
but not the pipeline.

**GPU.** At the n^1.5 fit to 425b's ten measured runs (`t ≈ 0.0538 · n^1.5` s per arm, 5 samples,
`--no_kernels`, T4), at CryptoBench's median chain length of 348:

```
one arm, 50 + 50 chains   ->   9.7 GPU-hours
one arm, 109 + 109 chains ->  21.2 GPU-hours
```

The 50+50 run fits a Kaggle week. The 109+109 run is a whole week's GPU quota.

**Egress, and it needs a fresh decision.** 425b's MSA authorisation covered **four** sequences. This
build sends **100 to 220** public PDB sequences to `https://api.colabfold.com`. Still nothing of the
user's own — no identifiers, no file names, no project context — but it is a different scale and it is
the user's call, not mine. Nothing here assumes it.

## 7. Gates and bars fixed in advance

- **GATE P** — every sibling screen is a *date-filtered* query, and any accession whose pre-cutoff
  liganded set cannot be enumerated completely is `unscreened`, never clean. Section 3 is why.
- **GATE D** — each holo entry's release date is re-read inside the kernel and asserted post-cutoff.
- **GATE U** — one pair per UniProt accession, asserted; and the two strata asserted disjoint.
- **GATE Q** — the apo baseline reproduces each pair's stored site RMSD, as in 425a and 425b.
- **GATE S** — every sample carries one chain of exactly the record's residue count.
- **GATE H** — the strata are compared on chain length, resolution, site size and MSA depth before any
  `frac` is read; a stratum imbalance in any of them is a confound and must be reported, since large
  drug-target families are both more contaminated *and* better covered by MSAs.
- **The bar**: the MDE is recomputed on the *realised* sizes and variances before the test is read, and
  if it exceeds the effect in hand the result is reported as **underpowered**, not as a null.

## 8. Predictions

- **Z1** — structural QC survival will come out **below** the 21.3% derived in section 5, because this
  build's QC will be stricter than CryptoBench's in at least the apo-at-site test.
- **Z2** — the strata will differ on MSA depth and on sibling count, and `GATE H` will flag it. Heavily
  studied proteins are both more contaminated and more deeply covered.
- **Z3** — the clean stratum's median `frac` will be lower than the contaminated stratum's, but by less
  than 0.30, so the test will come back **underpowered** at 50 per stratum.
- **Z4** — within the clean stratum, `frac` will still beat the matched random control.

Z3 is the prediction that matters, and if it is right the build does not answer the question either. I
state it because it is what I expect, not because it recommends the build.

## 9. Limits

The sibling screen is UniProt-exact and never sees homologs; `scope426.md` section 4 estimates that
layer at ~68% further removal on this project's own history, and this build does not address it — a
"clean" chain here may still have a close homolog's liganded structure in training. The cutoff is
Boltz-2's alone. `formula_weight ≥ 150` is a crude ligand proxy. The 200-entry sample gives the pairable
rate to ±7 points and the clean rate to ±11. Nothing here ran on a GPU; every runtime figure is 425b's
fit extrapolated, and memory is explicitly not extrapolated because 425b measured it non-monotonic in
chain length.

## 10. Recommendation

**The build is feasible and now fully specified.** It is roughly two to three days of new pipeline plus
~10 GPU-hours plus a fresh egress decision at 100–220 sequences, and it would deliver a clean-vs-
contaminated contrast at 50 per stratum.

**I do not recommend building it**, for the reason in Z3: at 50 per stratum the MDE is 0.30, I expect
the true effect to be smaller, and the most likely outcome is a correctly-executed study that reports
"underpowered". Reaching 109 per stratum — where the MDE is 0.20 — costs a full week of GPU quota and
roughly 5,400 entries of screening, and even that does not reach the 0.10 in the original prediction.

**What I would do instead:** close the Boltz line and record Phase 425b as what it is — a measurement
with a large, directional, control-beating effect whose dominant confound is unresolved and, on
data this project can obtain, not resolvable at useful power. That is an honest terminal state, it is
already written up in `RESULTS425b.md` and `NULLS.md`, and it costs nothing further.

If the line is worth resolving anyway, build it at **109 per stratum or not at all** — 50 buys the
appearance of an answer without the power to be one, which is the failure mode this project has spent
twenty phases learning to refuse.
