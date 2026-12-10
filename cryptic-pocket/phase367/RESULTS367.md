# Phase 367 — Voxel crypticity: is the training set starved of cryptic sites?

Phase 366 found the cryptic deficit (0.658 vs 0.908 overall) was universal across five
architectures, monotone in apo pocket volume, not a label artifact, and not fixed by fusion. It
named one suspected root cause that could not be checked without new data — **the training split
might contain almost no cryptic sites** — and one blocker: with 16 cryptic test chains the minimum
detectable effect was ~0.19 AUC, so no improvement could be measured even if achieved.

This phase settles both. The answer to the first is **no**, and the second is **solved**.

## 1. The benchmark's voxel method cannot be reproduced as published

Crypticity in the external benchmark is defined (`phase276/preprint.md:300`) as: at most 30
*consensus-pocket voxels* within 4 Å of the site residues in apo, at least 30 within 4 Å of the
ligand in holo; pre-formed at apo ≥ 60.

"Consensus-pocket voxel" is **never defined**. The term appears twice in the preprint, Methods
defers to "the accompanying records", and the GitHub repository (`pmfran4252-afk/cryptic-site-benchmark`)
ships **no code at all** — only `.gitignore`, `LICENSE`, `README.md`, `paper/PREPRINT.md` and three
JSON data files. The grid spacing, probe radius, burial criterion and detector are all unknown, and
they determine the absolute counts the 30/60 thresholds are expressed in.

So this phase does not reproduce their labels. It builds an independent implementation and
calibrates it against the counts they *do* publish.

## 2. The 2,401-pair benchmark is a disjoint cohort, not a superset

`phase276/cryptic_benchmark.json` holds 2,401 screened apo/holo pairs with `apo_voxels`,
`holo_voxels`, `site_residues` and labels already computed — 99 cryptic, 1,635 pre-formed, 667
neither, across 2,401 distinct UniProt accessions (one pair per protein).

Joining it to CryptoBench by accession (`phase366/join366.py`) **failed its pre-registered gate**,
and the reason matters: not disagreement but **zero overlap**. None of the 128 labelled test chains
appear in it; coverage of CryptoBench is 30/885 train (3.4%) and 15/222 test (6.8%); none of the 99
cryptic pairs sits on a CryptoBench test chain.

- It therefore **cannot** label CryptoBench's training split — 3.4% coverage is far too sparse.
- But its **99 cryptic proteins are an independent evaluation cohort**, 5.8× the 17 cryptic test
  chains, with site residues supplied. That is the external cryptic set Phase 366 §7 asked for,
  already on disk. Using it needs inference on 99 new apo structures, not retraining.

## 3. An independent implementation, validated against the published counts

`vox.py` implements LIGSITE-family pocket detection (Hendlich 1997): a 1 Å grid, 1.7 Å atom radius
plus 1.4 Å probe, and a grid point counted as pocket when it is free of protein and enclosed by
protein along ≥ 5 of 7 direction pairs within 10 Å (the protein-solvent-protein criterion),
vectorised by shifted-grid ray casting. `apo_vox` counts pocket voxels within 4 Å of the site
residues on the apo structure; `holo_vox` counts them within 4 Å of the ligand on the holo
structure **with the ligand stripped**, since otherwise the ligand fills the cavity it is meant to
reveal. 2,213 structures were downloaded from RCSB; compute is ~0.25 s per chain.

Validated on the 125 test chains whose counts the benchmark publishes (`validate367.py`), against
a gate fixed beforehand (Spearman ≥ 0.70 on both counts and ≥ 80% label agreement):

| quantity | Spearman vs published | median ratio mine/theirs |
|---|---|---|
| `apo_vox` | **+0.867** (Pearson +0.882) | 0.947 |
| `holo_vox` | **+0.701** (Pearson +0.674) | 0.729 |

**Gate passed.** `apo_vox` — the quantity the label is actually built on — agrees closely, and
**my `apo_vox` alone separates their cryptic from their pre-formed chains at AUC 0.959**.

Calibrating their thresholds onto this scale against the published *counts* rather than the labels
(`calib367.py`, which uses all 125 continuous values instead of a 2-class subset): their
`apo ≤ 30` maps to **mine ≤ 72** (sensitivity 0.875, specificity 0.963), their `apo ≥ 60` to
mine ≥ 73.

### Two limitations, stated plainly

- **The holo cut is not calibratable from this data.** Every labelled chain satisfies their
  `holo ≥ 30` by construction — both classes require it — so the validation set contains no
  negative examples for that criterion and balanced accuracy for any cut is exactly 0.500. Worse,
  my `holo_vox` under-reads badly on precisely the cryptic chains (`7o1i_A`: theirs 754, mine 3), so
  imposing `holo ≥ 22` drops cryptic sensitivity from 0.875 to 0.500. Every conclusion below is
  therefore reported across holo cuts 1–40 and holds over all of them.
- **The three-class rule collapses.** Because the labelled chains contain no "neither" examples,
  the two apo cuts calibrate to adjacent values (72/73). This implementation reproduces the
  cryptic/pre-formed boundary, not the benchmark's "neither" class.

`p367_crypticity.json` carries per-chain `apo_vox`/`holo_vox` for all 1,107 chains, and records
that **`apo_vox` should be preferred to the three-class label**.

## 4. The training set is NOT starved of cryptic sites — hypothesis refuted

873 of 885 train chains and 217 of 222 test chains computed (the remainder are 17 chains whose
ligand could not be resolved in the holo entry, and one obsolete PDB entry).

| holo cut | train n | train cryptic | train % | test n | test cryptic | test % |
|---|---|---|---|---|---|---|
| 1 (best-validated) | 873 | 214 | **24.5%** | 217 | 55 | **25.3%** |
| 10 | 873 | 159 | 18.2% | 217 | 42 | 19.4% |
| 22 | 873 | 120 | 13.7% | 217 | 25 | 11.5% |
| 30 | 873 | 99 | 11.3% | 217 | 22 | 10.1% |
| 40 | 873 | 85 | 9.7% | 217 | 18 | 8.3% |

**The two splits match at every cut.** The apo pocket-volume distributions are statistically
indistinguishable (train median 154, test median 153; Mann–Whitney **p = 0.829**). My rule
over-counts cryptic in absolute terms relative to the published 9.4% — rescaling test's 25.3% to
the published 9.4% implies a true training fraction near 9%, against test's 9.4%.

The suspected root cause is **false**. The model meets cryptic sites in training at the same rate
it meets them at test, and still scores 0.658 on them. This is the second Phase 366 hypothesis to
fail its test, after the label-coverage one, and it rules out the cheapest fix: **oversampling or
reweighting cryptic training chains cannot close this gap, because they are not under-represented.**
There are 214 cryptic training chains available — the data is there, and the model already sees it.

## 5. The measurement bottleneck is solved

`apo_vox` is continuous and defined for every chain, so the cryptic contrast no longer needs a
16-vs-111 split. Regressing per-chain AUC (8-seed ensemble) on `apo_vox` over the 178 scored test
chains, all five prediction sets, pre-registered order, 4,000-sample chain bootstrap:

| set | n | Spearman | 95% CI | p |
|---|---|---|---|---|
| 284w1 | 178 | +0.478 | [+0.343, +0.586] | 1.5e-11 |
| 284w2 | 178 | +0.472 | [+0.339, +0.589] | 2.8e-11 |
| 286 | 178 | +0.499 | [+0.377, +0.610] | 1.3e-12 |
| 287base | 178 | +0.505 | [+0.379, +0.617] | 6.8e-13 |
| 287gattn | 178 | +0.493 | [+0.357, +0.608] | 2.8e-12 |

And the dose-response, by `apo_vox` quintile (284w1):

| apo_vox | n | mean per-chain AUC |
|---|---|---|
| 4–50 | 36 | **0.6450** |
| 50–103 | 35 | 0.8664 |
| 103–189 | 36 | 0.9182 |
| 189–289 | 34 | 0.9383 |
| 289–672 | 37 | 0.9602 |

Monotone across all five bins, a 0.315 AUC spread, **36 chains per bin instead of 16 in total**,
at p ≈ 1e-11 rather than an MDE of 0.19. The deficit is confirmed as real, large, and identical
across five architecturally distinct models (CIs fully overlapping).

## 6. So can the cryptic cases be fixed?

What this phase establishes, against what it does not:

- **Not a data-balance problem.** Training and test crypticity match. Reweighting is out.
- **Not a labelling problem.** Phase 366 ruled that out; this phase adds that the effect is
  monotone in a *geometric* quantity measured independently of the labels.
- **It scales smoothly with how much pocket is visible in the apo structure.** At apo_vox ≤ 50 the
  models score 0.645; the same models score 0.960 where the pocket is already open. That is the
  signature of missing information, not of a trainable deficiency — and it is the same in all five
  architectures, including the one with global attention.
- **What is now possible:** a measurement instrument good enough to detect improvement
  (36 chains/bin, p≈1e-11), 214 identified cryptic training chains, and 99 independent cryptic
  proteins for external validation.

The honest reading is that closing this gap requires information the apo structure does not carry —
conformational ensembles or dynamics, not a better fit to the same static input. That is a research
programme, not a tuning run. What changed here is that it is now **testable**: any such attempt can
be scored against a continuous, validated crypticity axis instead of a 16-chain subset.

> **Correction (added after §6 was written).** The paragraph above over-reads the 16-chain figure,
> and the evidence against it was already in this repository. The 99 cryptic proteins of §2 are
> **not** unscored: 98 of them are the `csb_cryptic` cohort of Phases 321–324, and the model scores
> **pooled ROC-AUC 0.873 and per-protein ROC-AUC 0.856** there (paper weights, structure-averaged;
> released weights 0.867 / 0.848), against 0.763 pooled on CryptoBench's 16 strict cryptic chains.
>
> The two cohorts are **indistinguishable in crypticity severity** by the benchmark's own published
> voxel counts — apo_voxels median 3.0 (csb98) against 0.0 (CryptoBench-16), Mann–Whitney p = 0.231,
> with 45% and 65% at exactly zero. So equal measured crypticity, a 0.11 pooled ROC gap. Restricting
> csb98 to its 16 chains with no training homolog still gives 0.797 pooled / 0.760 per-protein.
>
> The §5 dose-response stands — it is measured within CryptoBench and is strong there. What does not
> stand is the inference that cryptic sites are intrinsically a ~0.65 problem: the *level* on cryptic
> sites is cohort-dependent, and on 98 independent, equally cryptic proteins it is 0.856. Given the
> ~0.19 MDE on 16 chains, the 0.658 is not separable from 0.856, so the CryptoBench strict figure
> should be read as one small, possibly idiosyncratic sample rather than the ceiling on cryptic
> performance.
>
> What is genuinely missing is **per-chain** AUCs for csb98 — Phases 321–324 stored only aggregates,
> so these 98 chains cannot yet be placed on the §5 crypticity axis and 0.856 carries no interval.
> That needs inference re-run over the cohort, which is now possible locally: the weights and full
> pipeline are in the Kaggle dataset `blackpearls1/cryptic-pocket-weights` and the credentials work.

## 7. Bugs found and fixed

- **Multi-chain binding sites were silently dropped.** CryptoBench's `apo_chain` can name several
  chains (`'A-B'`) while the selection tokens are per-chain (`A_67`, `B_12`); the original selector
  compared the whole field against single-chain tokens and matched nothing, losing **121 of 885
  train chains (13.7%)**. The test split is single-chain, so validation never hit it — it would have
  silently biased the training fraction. Fixed in `vox.py:atoms_of_pairs`; verified
  behaviour-preserving on single-chain input (10/10 chains recomputed identically).
- `python3 -I` strips the script's own directory from `sys.path`, so `import vox` failed. The
  script's own directory is now added back explicitly — not the data directory.

## Files

`vox.py` (geometry), `run367.py` (driver), `validate367.py` (gate), `calib367.py` (threshold
calibration), `fraction367.py` (the training fraction), `dose367.py` (continuous dose-response),
`../phase366/join366.py` (the accession join). Results: `p367_fraction.json`, `p367_dose.json`,
`p367_crypticity.json` (per-chain labels for all 1,107 chains), `../phase366/p366_join.json`.
Structures are cached outside the repository and are not committed.
