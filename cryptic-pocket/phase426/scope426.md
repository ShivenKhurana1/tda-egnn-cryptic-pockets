# Phase 426 scope — a post-cutoff cryptic population, and what the measurements say about building one

Scoped, not run. Every number here was measured by `dates426.py`, `siblings426.py` and `fixup426.py`
against RCSB's public search and data APIs (no token, no user data, generic User-Agent), and against
artifacts already in this repository. Artifacts: `out/phase426_dates.json`, `out/phase426_siblings.json`.

---

## 0. A correction I owe before anything else

`scope424.md` section 10 concluded that **`7o1i_A` is the only clean uncontaminated chain** in Phase
383a's population, and `RESULTS425b.md` section 5 repeated it as "the one chain where a result is not
confounded by recall". I told the user that twice.

**It is wrong.** That conclusion rested only on the *entry's own* release date. `7o1i_A`'s protein,
UniProt **O53872**, has **32 PDB entries, 14 of them released before the 2023-06-01 cutoff, and 8 of
those carry a non-trivial ligand**:

```
4B3I 2013-03-27  COA, ADP      7O4S 2021-08-25  PAP, ADP, COA
4B3J 2013-03-27  COA, ADP      7O4T 2021-08-25  PAP, COA
7O1L 2021-08-25  COA           7O4V 2021-08-25  NAD
7O4R 2021-08-25  COA           7O4U 2021-08-25  NAD
```

`7O1L` was released on the very same day as the apo `7O1I`. A liganded conformation of this protein was
in Boltz-2's training set under seven other accessions. **`7o1i_A` is contaminated**, the exploratory row
in 425b was not the uncontaminated test I described, and the honest reading of 425b is that it contains
**no uncontaminated chain at all**. `scope424.md` and `RESULTS425b.md` are amended in place.

The generalisable error: *a release date is a property of an entry, not of a protein.* Any future
contamination screen in this project must be run at the protein level, and the one below is.

## 1. The question

Boltz-2's MSA arms (Phase 425b) closed up to **0.897** of the apo→holo site gap, beating the ENM's
best-of-80 by 9–36× and every matched random control — and did so **without the ligand** on the chain
with the largest effect. Nothing in that stage separates generalisation from recall of the holo
structure, because every chain it ran on is inside the training cutoff.

So: **can a cryptic population be assembled whose holo structures Boltz-2 has not seen?** And if so, is
it large enough to answer the question it exists for?

## 2. What already exists, measured before proposing to build anything

`cryptobench_binding_mapping.csv` carries **942 apo/holo pairs** with sites, ligands, UniProt accessions
and CryptoBench's own pRMSD. `dates426.py` dated all 1,883 distinct entries at RCSB (one entry not
found).

| | count |
|---|---|
| CryptoBench pairs | 942 |
| holo released after 2023-06-01 | **52** (train 41, test 8, val 3) |
| of those, apo also post-cutoff | 23 |
| post-cutoff holo by method | 49 X-ray, 3 EM; resolution 1.10–2.43 Å |
| pRMSD of the 52 | 2.01 – 6.59 Å (median 2.74); 21 at ≥ 3.0 Å |
| last holo release anywhere in CryptoBench | **2024-05-01** |

So a post-cutoff stratum **already exists** and did not need building. CryptoBench's own coverage stops
in May 2024, which bounds it.

## 3. The sibling screen, which is the screen that matters

A post-cutoff *entry* says nothing if another entry of the same protein, released earlier, shows the
pocket occupied. `siblings426.py` asks RCSB, per UniProt accession, for every entry of that protein,
when it was released, and what non-polymer components it carries. A pair is clean only if **no
pre-cutoff sibling entry carries a non-trivial ligand**.

"Non-trivial" is fixed in the script as: not in a 100-entry ignore list of waters, buffers,
cryoprotectants, ions and common sugars, **and** formula weight ≥ 150. The list was written before the
screen ran; it is in the artifact as `ignore`. It is deliberately permissive toward calling a sibling
liganded — a false "contaminated" costs a chain, a false "clean" costs the whole conclusion.

| | count |
|---|---|
| post-cutoff pairs screened | 52 |
| **screened-clean** | **21** (train 13, test 5, val 3) |
| contaminated by a pre-cutoff liganded sibling | 29 |
| unscreened — the UniProt search returned nothing | 2 |

**The two unscreened rows are a defect I found and fixed rather than reported.** `Q6PVL0` (`8j8o_A`)
and `A0A9W3L9M6` (`8wl9_A`) returned **zero** entries from the accession search — not even the pair's own
apo and holo, which map to that accession by construction. The first version of the screen marked them
clean by default. "Clean" and "the screen could see nothing" are different states, so `fixup426.py`
reclassifies them `unscreened` and keeps the original flags under `clean_v1_search_blind`. Both are
train chains, so the correction does not touch the test or val counts.

## 4. The layer this screen does not reach

The screen is **UniProt-exact**. A *homolog's* pre-cutoff holo structure leaks the open conformation
just as effectively, and nothing here looks for one. That screen needs MMseqs2 against the pre-cutoff
PDB — pinned in this project at **20-ae60e** — and it has never been run against a date-filtered
reference.

This project's own history bounds what it would cost. Homology screening took the strict 114 cryptic
chains to **37** (Phases 371–377): **68% removed**. If a comparable rate applies here, **21 becomes
about 7**, and the 5 clean test chains become 1 or 2. That is not a prediction — the reference set is
different and the rate could be anything — but it is the only calibration available, and it is not
encouraging.

## 5. Why the 21 cannot be the instrument, for two independent reasons

**They are mostly not cryptic.** Applying the CryptoBench authors' own rule (`apo_vox ≤ 30` and
`holo_vox ≥ 30`) to this project's own voxel counts in `phase300/crypticity_counts.json`, the 21
screened-clean chains are:

```
cryptic 2    preformed 15    degenerate (apo 0 / holo 0) 4
```

The two are `8ias_B` (test, OXL) and `8hyn_A` (train, C2E). Across all 52 post-cutoff pairs the counts
are 3 cryptic, 36 preformed, 13 degenerate — and the third cryptic one, `8iy0_B`, is contaminated.

**The one chain with both readings disagrees between them.** The CryptoBench authors label `8ias_B`
**preformed** (apo_vox 66, holo_vox 144); this project's counts call it **cryptic** (0 / 184). Two
implementations of the same criterion disagree on precisely the chain that decides the count. The
crypticity filter is therefore implementation-dependent at the exact margin that matters, and the
"2" above should be read as "somewhere between 0 and 6".

**And the splits are wrong for half the comparisons.** Of the 21, **16 sit in this project's CV pool**
(13 train, 3 val) — the selection instrument — and the other 5 sit in `test other`, the non-cryptic
166. **None is in the strict 114.** The only post-cutoff chain in `strict` was `7o1i_A`, and section 0
disqualified it. Boltz does not know this project's splits, so all 21 are valid for a Boltz-vs-ENM
comparison; only the 5 test chains could support a Boltz-vs-this-pipeline comparison, and those 5 are
preformed or degenerate.

## 6. What a rebuild from RCSB would yield, from measured rates

| | measured |
|---|---|
| X-ray protein entries, 2012-06-01 → 2023-06-01 | 103,009 |
| CryptoBench pairs drawn from that era | 942 → **0.91% yield** |
| X-ray protein entries, 2023-06-01 → today | **34,276** (29,224 with a ligand) |
| beyond CryptoBench's coverage (2024-05-01 →) | 25,501 |

At CryptoBench's own yield, a rebuild over the post-cutoff window gives **~310 pairs**; at the measured
sibling-clean rate (40%), **~125**; at the cryptic rate (~9–10%, consistent between the authors' labels
at 17/180 and this project's counts at 2/21), **~12 cryptic, sibling-clean, post-cutoff chains**, with
a plausible range of roughly 8 to 25 — and then section 4's homology screen cuts it again, plausibly to
**~4**.

The work is a reimplementation of CryptoBench's curation: apo/holo pairing by UniProt, structural
alignment, binding-site extraction at 4.5 Å, pRMSD, the voxel crypticity criterion, then the homology
screen. This project owns pieces of all of it (`phase167_extract_sites.py`, Phase 312's aligner,
`phase325/holo_voxels.py`, `phase283/cavity_voxels.py`, MMseqs2 pinned), but not the pipeline.

**So the honest answer to "can it be built" is: yes, and it would probably yield single digits after
homology screening.** That is below what any of this project's instruments needs.

## 7. The cheaper measurement that answers the actual question

The question 425b could not resolve is *whether its result is recall*. That does not require a cryptic
population. It requires **contaminated and uncontaminated chains measured side by side**, and the
52 post-cutoff pairs already provide both arms:

> **Run Boltz-2 with MSAs on all 52 post-cutoff CryptoBench pairs and compare the 21 screened-clean
> against the 29 contaminated.** If 425b's gap closure is recall, the clean stratum must be markedly
> worse. If the two strata agree, recall is not the explanation, and the 425b result survives its
> largest threat.

This needs **no new population, no curation and no new labels** — CryptoBench already supplies the
pairs, the sites and the ligands, and `siblings426.py` already supplies the strata. It is the strongest
available test of the confound, and it is available now.

Its honest limit: 36 of the 52 are **preformed**, so it measures "does Boltz reach the holo
conformation" and not "does Boltz open cryptic pockets". That is the right scope for a *contamination*
contrast, which is what it is for — but it must not be reported as a cryptic-pocket result.

## 8. Cost, from Phase 425b's measurements rather than an estimate

425b's ten runs fit **t ≈ 0.0538 · n^1.5 seconds** per arm (five diffusion samples, `--no_kernels`,
T4) with residuals of −153 to +217 s; the n^1.0 and n^2.0 fits are both worse. On the 52 chains
(lengths 54–736, median 348, 18,582 residues in total):

- **one arm: ~5.6 GPU-hours. Both arms: ~11.3 GPU-hours**, or ~5.6 h wall across the two concurrent
  Kaggle GPU sessions.
- 425b showed the effect is carried by **B1**, the no-ligand arm, so the one-arm run is the one to
  buy first.
- Memory **cannot be predicted from length**: 425b measured 3,937 MiB at 90 residues, 6,717 at 145,
  **3,139 at 165** and 14,649 at 726. It is non-monotonic, so MSA depth drives it, not chain length.
  The only guard available is the measured anchor — 726 residues fit at 95.4% of a T4 — and exactly one
  chain here (`7o1i_A`, 736) exceeds it.

## 9. Gates and bars I would fix in advance, if section 7 runs

- **GATE D** — every chain's holo release date re-read from RCSB inside the kernel and asserted
  post-cutoff, not taken from this artifact.
- **GATE X** — the strata are read from `phase426_siblings.json` and asserted disjoint, with the 2
  unscreened rows excluded from both, not silently pooled.
- **GATE Q** — the apo baseline reproduces each pair's stored site RMSD, as in 425a and 425b.
- **GATE S** — every sample carries one chain of exactly the record's residue count.
- **The bar**: a **paired-by-nothing** comparison is not available here (the strata are different
  proteins), so the test is a two-sample comparison of `frac` distributions with a stated
  minimum detectable effect computed **before** running, and the per-chain matched random control
  carried in every row as in 425b. Twenty-one against twenty-nine is a small design; if the MDE
  exceeds the effect 425b measured, the run is not worth buying and that should be settled first.
- **Every number** carries the crypticity composition of its stratum, since 36 of 52 are preformed.

## 10. Predictions, stated before anything runs

- **Y1** — the clean stratum's median `frac` will be **lower** than the contaminated stratum's, by
  more than 0.10. *(If 425b is substantially recall.)*
- **Y2** — both strata will beat their matched random controls. *(Co-folding models do predict folds.)*
- **Y3** — the minimum detectable effect at 21-vs-29 will come out **larger than 0.10**, which would
  mean the design cannot establish Y1 either way and the honest result is "underpowered".
- **Y4** — the preformed chains will show higher `frac` than the cryptic ones in both strata, because
  there is less to move.

I expect Y2 and Y3 to hold. Y3 holding would make this a measurement of the measurement, not of Boltz —
which is why section 9 puts the MDE calculation before the GPU spend.

## 11. Limits

The sibling screen is UniProt-exact and does not see homologs (section 4). The cutoff is Boltz-2's
alone; a different model needs its own screen. `formula_weight ≥ 150` is a crude proxy for "a real
ligand" and will keep some fragments and drop some small real ones. The crypticity counts come from
this project's own voxel implementation, which section 5 shows disagrees with the authors' on the
deciding chain. Nothing here was run on a GPU; every runtime and memory figure is 425b's measurement
extrapolated, and the memory extrapolation is explicitly refused.

## 12. Recommendation

**Do not build a post-cutoff cryptic population.** The measurements say the intersection of
post-cutoff, sibling-clean and cryptic is **2 chains** inside CryptoBench and plausibly **~4** after a
full RCSB rebuild plus homology screening. The curation cost is a reimplementation of CryptoBench; the
yield does not justify it.

**Do run section 7** — Boltz-2's B1 arm on all 52 post-cutoff pairs, clean against contaminated — but
compute the minimum detectable effect first and abandon it if the design cannot carry the comparison.
It costs ~5.6 GPU-hours, needs no curation, and is the only available test of the one threat that
decides what Phase 425b means.

And treat section 0 as the standing lesson: in this project, contamination is screened at the protein
level or not at all.

---

## 13. The power calculation — section 9's precondition, computed (`mde426.py`, `out/phase426_mde.json`)

Section 10's **Y3 predicted the minimum detectable effect would exceed 0.10. It holds, by a factor of
four.**

| test statistic | MDE (α .05 two-sided, power .80) |
|---|---|
| **two-sample t on chain-level best `frac`** (the pre-registered outcome) | **0.4219** (t-based 0.4295) |
| same, across the SD's own 95% CI | 0.2528 … 1.2123 |
| two-sample t on chain-level median `frac` | 0.4345 |
| Welch, clean SD 0.10 against contaminated SD 0.53 | 0.2802 |
| two-proportion on `frac > 0.25` | 0.3440 (0.50 → 0.16) |
| Mann-Whitney, probability of superiority | θ = 0.7317 |

Against Y1's 0.10, every one of them is out of reach. The required sample sizes:

```
to detect 0.10  ->  434 chains PER stratum        (have 21 / 29)
to detect 0.20  ->  109                           
to detect 0.26  ->   65                           
to detect 0.30  ->   49                           
```

### More diffusion samples cannot rescue it

The variance components from 425b's ten runs are the sharpest number here:

```
B1: sd_between 0.5354  sd_within 0.1041  ICC 0.9636  design effect 4.85 (of a possible 5.00)
B2: sd_between 0.5643  sd_within 0.0756  ICC 0.9824  design effect 4.93
```

**Essentially all of the variance is between chains, none between diffusion samples of one chain.**
21 chains × 5 samples = 105 values with an **effective n of 21.6**; 29 × 5 = 145 values with an
effective n of 29.9. Raising `--diffusion_samples` buys nothing statistically. Every marginal GPU-hour
must buy *chains*.

### Even the scenario the run exists to detect is only 64% powered

The most favourable reading available: if recall explains 425b entirely, the clean stratum should behave
like the ENM — Phase 383a's clean 12 gave mean `frac_best` **0.0952, SD 0.0959** — while the
contaminated stratum behaves like 425b's B1, mean **0.3267**, SD 0.5256. True difference **0.2316**,
Welch SE 0.0998, **power 0.641**. A 36% chance of missing the effect the whole run is for.

And that figure is optimistic twice over: it *assumes* the clean stratum's SD would be the ENM's 0.096,
which is an assumption rather than a measurement, and the SD driving the contaminated arm rests on five
chains (95% CI 0.315 to 1.510, so the MDE itself is uncertain by a factor of five).

The rank test is worse, not better: under that scenario the true probability of superiority is
**θ = 0.6676** against a detectable **0.7317**. Dropping the one fold failure (`3pbf_A`, `frac` −0.43 at
pLDDT 94.6) leaves SD 0.4362 and MDE 0.3502 — and would be conditioning on the outcome, which this
project does not do, and which no input-side filter could achieve anyway since pLDDT does not flag it.

### The reframe this calculation forces

**A contamination contrast does not need cryptic chains.** Section 5 rejected the 21 partly because
only 2 are cryptic — but crypticity is irrelevant to the question *"is Boltz-2 recalling the holo
structure?"*. Dropping the crypticity filter removes the hardest and most implementation-dependent step
in the whole build (section 5's two implementations disagree on the deciding chain) and multiplies the
yield:

```
34,276 post-cutoff X-ray protein entries  x  0.91% CryptoBench pairing yield  =  ~313 pairs
   -> ~125 sibling-clean / ~188 contaminated
   49 per stratum (detects 0.30): reachable       109 per stratum (detects 0.20): reachable
```

That 313 is a **lower bound**, because CryptoBench's 0.91% already included its own pRMSD ≥ 2 cryptic
filter, which a pairing-only rebuild would not apply.

So the build worth doing, if any, is **not** the one this phase was asked to scope. It is a
*pairing-only* rebuild — apo/holo pairing by UniProt, 4.5 Å site extraction, the sibling screen, and no
crypticity criterion at all — sized to ~50 per stratum, which answers the contamination question and
nothing else.

### Revised recommendation

**Do not buy the 52-chain run.** Section 7 proposed it and section 13 retracts it: at 21 against 29 it
cannot carry the comparison, and ~5.6 GPU-hours would buy a result that is uninterpretable either way.
A null from it would mean "underpowered", not "recall is not the explanation" — which is precisely the
failure mode this project has spent twenty phases learning to avoid.

If the contamination question is worth answering, the pairing-only rebuild above is the way, and it
should be scoped on its own terms. If it is not worth that, then **Phase 425b stands as a measurement
whose dominant confound is unresolved and, on the data available, unresolvable** — which is a complete
and honest end state, and the one I would record.
