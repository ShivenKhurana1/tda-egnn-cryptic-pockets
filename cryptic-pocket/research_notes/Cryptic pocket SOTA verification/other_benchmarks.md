# Binding-site and cryptic-site prediction benchmarks other than CryptoBench (state of the art as of Dec 2026)

Scope note: CryptoBench itself is covered by another researcher. CryptoBench numbers appear
here only where a paper reports them *alongside* one of my assigned benchmarks, or where a
2026 method's only quantitative evaluation is on CryptoBench and that fact is itself the
finding (i.e. the assigned benchmark was *not* used).

A recurring, load-bearing caveat for everything below: **there is no maintained, protocol-controlled
leaderboard for any cryptic-pocket benchmark.** Numbers below are drawn from individual papers
with differing subsets, preprocessing and metric conventions, and in several cases I was able to
show directly that two papers report *different values for the same baseline method on the same
named benchmark*. Those cases are flagged explicitly.

---

## Q1. The PocketMiner test set (35 proteins): what is the highest reported ROC-AUC as of Dec 2026, and by which method?

### Takeaway
PocketMiner's own published ROC-AUC of 0.87 on its 35-protein held-out set still appears to be
the highest *verified, peer-reviewed* number on that exact set as of Dec 2026. The only higher
figure I found anywhere is a 0.93 attributed to a method called "ESP" in a 2023 ICLR submission,
which I could **not** verify from its primary source and which used different training data. The
deeper finding is that the 35-protein set has largely been **abandoned** as an evaluation target
in 2026 — new work benchmarks on CryptoBench, CryptoBank, or PLINDER-apo instead — so "highest
reported ROC-AUC on this set" is a question with very few data points, not an active leaderboard race.

### Cited Findings
- PocketMiner's original paper reports **ROC AUC 0.87** for discriminating cryptic-pocket-forming
  residues on its held-out test set; the model was trained/evaluated against labels derived from
  ~2,400 simulations across 35 proteins — [Nat Commun 2023, 10.1038/s41467-023-36699-3](https://www.nature.com/articles/s41467-023-36699-3)
- An independent 2026 reproduction re-ran PocketMiner's released checkpoint on the same 35-protein
  split and obtained **pooled ROC-AUC 0.868, 95% CI [0.778, 0.936]**, matching the published 0.87
  — "The Limited Contribution of Structural Information Relative to Language-Model Signal in
  Data-Limited Cryptic Pocket Prediction", [chemRxiv 10.26434/chemrxiv.15011675/v1](https://chemrxiv.org/doi/pdf/10.26434/chemrxiv.15011675/v1).
  **Provenance verified** via Crossref: DOI `10.26434/chemrxiv.15011675/v1`, publisher ACS,
  record created **2026-11-04** — [Crossref API](https://api.crossref.org/works?query.bibliographic=Limited+Contribution+of+Structural+Information+Language-Model+Signal+Cryptic+Pocket+Prediction).
  **Caveat: these two numbers (0.868, CI, and the "no test protein carries both label classes"
  remark below) are from search-engine extraction of the PDF, not from my own read of it** — the
  chemRxiv PDF is behind a Cloudflare challenge and I could not fetch it directly.
- The same 2026 preprint reportedly notes that **none of the 35 test proteins carries both classes
  of labelled residue**, which it frames as a caveat on how pooled ROC-AUC on this set should be
  interpreted — [chemRxiv 10.26434/chemrxiv.15011675/v1](https://chemrxiv.org/doi/pdf/10.26434/chemrxiv.15011675/v1) (search-snippet level, see caveat above)
- The highest value attributed to any method on this set is **ROC-AUC 0.93 for "ESP" vs 0.87 for
  PocketMiner**, from an ICLR 2023 *submission* — [OpenReview SFCHv2G33F](https://openreview.net/pdf?id=SFCHv2G33F).
  **Unverified**: both the forum page and the direct PDF link returned only OpenReview's
  browser-verification screen, so I could not read the title, method description, venue outcome, or
  the sentence containing the comparison. The 2026 chemRxiv preprint is reported to cite the same
  ~0.93-vs-0.87 comparison while warning that **ESP was trained on different data, so it is not a
  like-for-like comparison**.
- A separate 2026 benchmarking paper quotes PocketMiner's test-set performance as ROC-AUC 0.87 but
  is framed around speed-vs-simulation-accuracy rather than beating it — "How Well Can AI and
  Physics-Based Simulations Predict the Probability a Cryptic Pocket Is Open?" (preprint title:
  "AI-Based Methods for Cryptic Pocket Detection Are Fast and Qualitative Compared to
  Quantitatively Predictive Simulations"), [bioRxiv 10.64898/2026.01.21.700870](https://www.biorxiv.org/content/10.64898/2026.01.21.700870v1.full) /
  published [J Chem Theory Comput 2026, 10.1021/acs.jctc.6c00135](https://doi.org/10.1021/acs.jctc.6c00135)
- Evidence that the 35-protein set is no longer a standard target: UniPocket (ACM-BCB 2026)
  evaluates on CryptoBench and its own RCSB split and **explicitly does not use the PocketMiner
  test set, COACH420, HOLO4K or CryptoSite** — [PMC13477581](https://pmc.ncbi.nlm.nih.gov/articles/PMC13477581/)
- On the *broader* CryptoBench test fold, PocketMiner's raw output scores far below 0.87:
  **residue-level ROC-AUC 0.499 (95% CI 0.483–0.515), AP 0.091** on the 193-protein CryptoBench
  subset used by UniPocket — [PMC13477581](https://pmc.ncbi.nlm.nih.gov/articles/PMC13477581/)

### Inferences
- The 0.87 figure should be treated as a *within-paper, within-split* number rather than a
  benchmark high-water mark: it is reproducible (0.868) but has essentially no competitive field
  measured against it, and the label structure of the split (no protein carrying both classes)
  makes pooled ROC-AUC on it fragile.
- A model that leads on CryptoBench would very likely *not* be directly comparable to "0.87" at
  all, because the two evaluations use different label definitions (simulation-derived pocket-opening
  labels vs apo-holo ligand-contact labels). PocketMiner's collapse from 0.87 to ~0.50 when moved to
  CryptoBench is direct evidence that these two numbers are not on the same scale.

### Gaps
- Whether ESP (0.93) was ever published, and on exactly which 35-protein subset and with what
  preprocessing, is unresolved — OpenReview blocked both fetch routes.
- I could not read the chemRxiv preprint's own tables; its reproduction value and CI are therefore
  second-hand. A direct read of that PDF is the single highest-value follow-up for this question.

---

## Q2. AE-PocketMiner (HIGH PRIORITY): what metrics does it report on the PocketMiner test set?

### Takeaway
AE-PocketMiner is confirmed to exist as a real, indexed preprint with a verified DOI, PMID and
PMCID, and it claims to outperform prior cryptic-pocket methods — but **its quantitative results
remain unretrievable.** Its full text is not open-access anywhere I could reach, and neither its
abstract nor its GitHub repository contains a single numeric metric. I am reporting this as a
hard gap rather than estimating.

### Cited Findings
- **Bibliographic record verified.** Title: "AE-PocketMiner Uses Attention to Simultaneously Predict
  Cryptic Pockets and Their Allosteric Coupling". Posted **2026-05-23**, bioRxiv, category biophysics,
  version 1, license `cc_no`, `published: NA` (i.e. not yet journal-published as of the API record).
  DOI **10.64898/2026.05.21.726899**; PMID **42239053**; PMCID **PMC13228627** —
  [bioRxiv details API](https://api.biorxiv.org/details/biorxiv/10.64898/2026.05.21.726899),
  [PubMed 42239053](https://pubmed.ncbi.nlm.nih.gov/42239053/)
- **Full abstract contains no metrics.** Verbatim claim language: "We show that AE-PocketMiner
  outperforms past methods for identifying cryptic pockets and recapitulates known allosteric
  interactions. Moreover, we experimentally confirm newly predicted cryptic pockets and mutations
  that allosterically control pocket opening." No ROC-AUC, AUC, PR-AUC, success rate, or named
  baseline or benchmark appears anywhere in the abstract — [bioRxiv details API](https://api.biorxiv.org/details/biorxiv/10.64898/2026.05.21.726899) / [PubMed efetch](https://pubmed.ncbi.nlm.nih.gov/42239053/)
- Method description: a graph neural network with an attention mechanism predicting cryptic pocket
  locations *and* their allosteric coupling from a single input structure — [PubMed 42239053](https://pubmed.ncbi.nlm.nih.gov/42239053/)
- **The official repository contains no benchmark results.** `bowman-lab/ae-pocketminer` has no
  ROC-AUC/AUC tables and no test-set scores for AE-PocketMiner or PocketMiner; it defers entirely to
  the preprint for "architecture, training data, and benchmarking". The README states the
  PocketMiner web server "currently serves the PocketMiner model" with an AE-PocketMiner version
  "coming soon"; both checkpoints ship in `models/`, and to run plain PocketMiner locally you set
  `nn_path` to the PocketMiner model and `use_attention` to `False` —
  [github.com/bowman-lab/ae-pocketminer](https://github.com/bowman-lab/ae-pocketminer)
- Citation count is **3** as of this search, and Semantic Scholar's open-access PDF status is
  "GREEN" pointing only back at the DOI (i.e. no hosted full text) — [Semantic Scholar API](https://api.semanticscholar.org/graph/v1/paper/DOI:10.64898/2026.05.21.726899)
- **Retrieval routes attempted and their exact failures** (recording these so the attempt is not
  repeated blindly):
  - `biorxiv.org/content/10.64898/2026.05.21.726899v1` → HTTP **403**
  - `biorxiv.org/content/...v1.full` → HTTP **403**
  - Europe PMC `PMC13228627/fullTextXML` → HTTP **500** (`Internal Server Error`)
  - NCBI `efetch db=pmc` → returns front matter only, with the embedded comment
    "The publisher of this article does not allow downloading of the full text in XML form."
  - `pmc.ncbi.nlm.nih.gov/articles/PMC13228627/` → renders abstract only; body replaced by
    "The full text is available from the preprint server"
  - PMC OA service (`oa.fcgi?id=PMC13228627`) → HTTP **404** (not in the OA subset)
  - Europe PMC search record → `isOpenAccess: N`
  - Folding@home blog post announcing the work (`old.foldingathome.org/2026/05/28/ai-for-cryptic-pockets/`)
    → HTTP **522** (origin unreachable)
- A third-party fork exists (`lkndl/ae-pocketminer`) but was not inspected for result tables.

### Inferences
- The preprint's `cc_no` license plus the publisher's explicit no-XML-download flag is the
  mechanical reason the text is sealed: AE-PocketMiner is indexed but not redistributable, so no
  aggregator (Europe PMC, PMC OA, Semantic Scholar) holds its body text. This is a licensing
  condition, not a transient outage, so repeated automated fetching will keep failing.
- The claim "outperforms past methods" is, on the evidence available, **unquantified in every
  public surface**. It cannot currently be used as a comparator for a CryptoBench-leading model.
  Treat any specific AE-PocketMiner number encountered elsewhere as unsourced until the PDF is read.

### Gaps
- **AE-PocketMiner's reported metrics on the PocketMiner 35-protein test set are unknown.** So is
  the identity of its benchmarks and baselines. Even whether it evaluates on the 35-protein set at
  all is unknown.
- One earlier search summary asserted AE-PocketMiner reports "better recovery of cryptic-pocket
  residues than PocketMiner **on CryptoBank**", plus case studies on CB1, Ebola VP35 and a new
  δ-secretase pocket supported by thiol labelling. I am recording this as **unverified
  search-engine synthesis, not a finding** — none of it appears in the abstract I retrieved, and I
  could not confirm it against the paper. Do not propagate it as fact.
- Resolution requires a human-accessible fetch of the PDF at
  `https://doi.org/10.64898/2026.05.21.726899`, or institutional access.

---

## Q3. COACH420 and HOLO4K: current best DCC / DCA / success-rate numbers, and which methods hold them?

### Takeaway
There is **no single answer**, because COACH420/HOLO4K results split into at least three mutually
incompatible protocol families that disagree on the ranked metric, the top-n convention, *and even
the number of structures in COACH420* (293 vs 420 vs "mlig" variants). Within the EquiPocket-lineage
protocol, **VN-EGNN** holds the best published COACH420 numbers (DCC 0.605 / DCA 0.750) and the best
COACH420/HOLO4K DCC, while **P2Rank remains unbeaten on HOLO4K DCA**. A March-2026 method,
**GDEGAN**, is listed as SOTA by a third-party leaderboard, but its own paper publishes only
*relative* improvements, and the leaderboard's absolute numbers are internally inconsistent with
the published literature. P2Rank, 8 years on, is still the method to beat on the harder benchmark.

### Cited Findings — Protocol family A: EquiPocket/VN-EGNN lineage (DCC and DCA both at 4 Å; top-M where M = number of known binding sites, ranked by self-confidence)
From VN-EGNN, *J Cheminform* 2025 vol. 18 art. 11, published online 15 Dec 2025, DOI 10.1186/s13321-025-01127-9
— [PMC12837241](https://pmc.ncbi.nlm.nih.gov/articles/PMC12837241/). Parenthesised values are
standard deviations across training re-runs. Baselines are taken from EquiPocket except where the
paper marks otherwise.

| Method | COACH420 DCC | COACH420 DCA | HOLO4K DCC | HOLO4K DCA |
|---|---|---|---|---|
| Fpocket | 0.228 | 0.444 | 0.192 | 0.457 |
| P2Rank | 0.464 | 0.728 | 0.474 | **0.787** |
| DeepSite | 0.564 | – | 0.456 | – |
| Kalasanty | 0.335 | 0.636 | 0.244 | 0.515 |
| DeepSurf | 0.386 | 0.658 | 0.289 | 0.635 |
| DeepPocket | 0.399 | 0.645 | 0.456 | 0.734 |
| SchNet | 0.168 (0.019) | 0.444 (0.020) | 0.192 (0.005) | 0.501 (0.004) |
| EGNN | 0.156 (0.017) | 0.361 (0.020) | 0.127 (0.005) | 0.406 (0.004) |
| EquiPocket | 0.423 (0.014) | 0.656 (0.007) | 0.337 (0.006) | 0.662 (0.007) |
| **VN-EGNN** | **0.605 (0.009)** | **0.750 (0.008)** | **0.532 (0.021)** | 0.659 (0.026) |

- DCC = distance between predicted and known binding-site **centers**; DCA = distance from predicted
  center to the **nearest ligand atom**; **threshold 4 Å for both** — [PMC12837241](https://pmc.ncbi.nlm.nih.gov/articles/PMC12837241/)
- The paper footnotes HOLO4K as **a strong domain shift from training data for all methods except
  P2Rank** (more chains and more binding sites per entry than scPDB/COACH420/PDBbind2020); for
  HOLO4K each chain was processed separately and predicted centers then merged — [PMC12837241](https://pmc.ncbi.nlm.nih.gov/articles/PMC12837241/)
- This paper **does not define a COACH420 "mlig" subset or any HOLO4K variant** — [PMC12837241](https://pmc.ncbi.nlm.nih.gov/articles/PMC12837241/)
- PUResNet and RecurPocket are **not** reported in this table — [PMC12837241](https://pmc.ncbi.nlm.nih.gov/articles/PMC12837241/)

### Cited Findings — Protocol family B: SwinSite lineage (DCC and DCA at ≤4 Å; Top-1 / Top-3 / Top-(n+2) with k=2)
From SwinSite, *J Chem Inf Model* 2026 Feb 20; 66(5):2551–2559, DOI 10.1021/acs.jcim.5c02734,
accepted 2026-02-06 — [PMC12977039](https://pmc.ncbi.nlm.nih.gov/articles/PMC12977039/).
All values are percentages. Bold = highest in the paper's own tables.

Top-1 / Top-3:

| Method | C420 DCC@1 | C420 DCC@3 | C420 DCA@1 | C420 DCA@3 | H4K DCC@1 | H4K DCC@3 | H4K DCA@1 | H4K DCA@3 |
|---|---|---|---|---|---|---|---|---|
| FPocket | 22.60 | 31.51 | 36.64 | 52.74 | 22.30 | 34.30 | 35.40 | 55.84 |
| P2Rank | 50.00 | 53.08 | **73.63** | 80.82 | **45.72** | **58.34** | **66.71** | **86.17** |
| DeepPocket | 44.18 | 53.77 | 65.75 | **81.51** | 37.23 | 53.46 | 60.77 | 82.63 |
| Kalasanty | 38.01 | 38.70 | 61.99 | 63.01 | 31.75 | 35.84 | 52.33 | 58.63 |
| PUResNet | **51.03** | 52.74 | 67.12 | 69.18 | 42.27 | 45.55 | 61.03 | 65.87 |
| SwinSite-CNN | 49.32 | 49.66 | 66.78 | 67.47 | 37.55 | 39.61 | 57.20 | 60.16 |
| SwinSite | 49.66 | **55.14** | 70.89 | 76.37 | 45.26 | 55.64 | 65.58 | 79.04 |

Top-(n+2):

| Method | COACH420 DCC | COACH420 DCA | HOLO4K DCC | HOLO4K DCA |
|---|---|---|---|---|
| FPocket | 34.07 | 57.04 | 41.05 | 63.85 |
| P2Rank | 57.41 | 87.78 | **66.82** | **93.03** |
| DeepPocket | 58.15 | **88.15** | 64.00 | 91.28 |
| Kalasanty | 41.85 | 68.15 | 43.54 | 67.58 |
| PUResNet | 57.04 | 74.81 | 57.87 | 79.55 |
| SwinSite-CNN | 53.70 | 72.96 | 49.67 | 73.09 |
| SwinSite | **59.63** | 82.59 | 66.02 | 88.55 |

- This paper describes **COACH420 as 293 proteins** with mixed ligands and **HOLO4K as 4,735 holo
  protein–ligand complexes**, and **does not state the exact number of cases used in the baseline
  comparison** — [PMC12977039](https://pmc.ncbi.nlm.nih.gov/articles/PMC12977039/)
- Under this protocol **P2Rank wins every single HOLO4K cell** (DCC and DCA, all three top-n
  conventions) and wins COACH420 DCA Top-1 — [PMC12977039](https://pmc.ncbi.nlm.nih.gov/articles/PMC12977039/)

### Cited Findings — Protocol family C: GDEGAN and the third-party leaderboard
- GDEGAN ("Gaussian Dynamic Equivariant Graph Attention Network for Ligand Binding Site
  Prediction"), arXiv:2603.19817v1, **submitted 20 March 2026**, cs.LG. It replaces dot-product
  attention with adaptive Gaussian-style kernels (local-variance adaptive bandwidth, learnable
  per-head temperatures, recomputed per layer) — [arXiv:2603.19817](https://arxiv.org/abs/2603.19817)
- **GDEGAN's own abstract reports only relative numbers**: "relative improvements of 37–66% in DCC"
  and 7–19% in DCA across COACH420, HOLO4k and PDBBind2020, plus 19.5× faster inference. **No
  absolute DCC or DCA success rates, no thresholds and no top-n convention are given on the abstract
  page** — [arXiv:2603.19817](https://arxiv.org/abs/2603.19817)
- GDEGAN is **not** an IJCAI 2026 main-track paper. IJCAI 2026 proceedings paper 0938 is a
  doctoral-style survey ("Equivariant Graph Neural Networks for Protein Interaction Modeling and
  Structure-Aware Molecular Design") that *cites* GDEGAN as an arXiv preprint —
  [ijcai.org/proceedings/2026/938](https://ijcai.org/proceedings/2026/938)
- A third-party leaderboard names GDEGAN state of the art on both sets:
  **COACH420 DCA 0.707, DCC 0.58, failure rate 3.2, 1.90 M params (2026.03)** and
  **HOLO4K DCA 78.8, DCC 56, failure rate 3.2 (2026.03)** —
  [SOTA2 COACH420](https://www.sota2.com/research/sota/ligand-binding-site-prediction-on-coach420),
  [SOTA2 HOLO4K](https://www.sota2.com/research/sota/ligand-binding-site-prediction-on-holo4k)
- **This leaderboard is not reliable and should not be cited as authority.** Documented problems:
  (a) it **defines none** of DCC, DCA, failure rate or top-n, and gives **no distance thresholds**;
  (b) **VN-EGNN is absent from the COACH420 table altogether**, yet its published COACH420 DCA of
  **0.750** exceeds the leaderboard's "SOTA" GDEGAN value of 0.707; (c) it lists
  **P2Rank COACH420 DCA 0.628 / DCC 0.366**, whereas the VN-EGNN paper lists the same baseline at
  **0.728 / 0.464**; (d) HOLO4K rows are mis-linked — GotenNet is attributed to GDEGAN's paper ID
  and eleven further rows share a single other ID — [SOTA2 COACH420](https://www.sota2.com/research/sota/ligand-binding-site-prediction-on-coach420), [SOTA2 HOLO4K](https://www.sota2.com/research/sota/ligand-binding-site-prediction-on-holo4k)
- The same COACH420 page carries a **second table under a fourth convention** (dated 2026.06,
  Top-n / Top-(n+2), no DCA): P2Rank **72 / 78.3**; LOGOS (8B, sequence-only) 66.5 / 74.8;
  LOGOS (3B) 65 / 70.6; MetaPocket 2.0 63.4 / 74.6; LOGOS (1B) 59.2 / 66.5; Fpocket 56.4 / 68.9;
  DeepSite 56.4 / 63.4; SiteHound 53 / 69.3 — [SOTA2 COACH420](https://www.sota2.com/research/sota/ligand-binding-site-prediction-on-coach420).
  The P2Rank 72.0 value matches the DCA≤4 Å Top-n figure P2Rank's authors report for COACH420
  (with 68.6 on HOLO4K), as cited by a vendor documentation page —
  [ivybiosciences.com P2Rank translatability](https://www.ivybiosciences.com/docs/p2rank/translatability)
  (secondary source; not independently confirmed against the P2Rank paper)
- A fifth convention appears in a 2026 project that reports **COACH420(mlig) / HOLO4K(mlig) DCA4
  top-n of 71.0 / 78.2**, and states the COACH420 gain over P2Rank is inconclusive while HOLO4K is
  non-inferior — [github.com/zoidpuff/burrow](https://github.com/zoidpuff/burrow) (unreviewed
  project page; numbers not independently verified)

### Cited Findings — 2026 methods that deliberately avoid these benchmarks
- Poké, *ACS Omega* 2026, 11(43):66283–66294, published 23 Oct 2026, DOI 10.1021/acsomega.6c04816 —
  **does not use HOLO4K at all**. It uses Astex (85 structures, minus 1KE5 and 1W1P as training
  overlap), **COACH420 described as 420 structures**, MOAD930 (930), and a fold-disjoint held-out
  set of 199 drawn from the 1,350-structure MOAD930+COACH420 corpus — [PMC13736924](https://pmc.ncbi.nlm.nih.gov/articles/PMC13736924/)
- Poké uses **DCA and DCC both at <4 Å**, but with **no fixed top-N**: predictions are pooled
  dataset-wide, sorted by score, and N swept from 1 to the total pocket count, with **AUCPR as the
  primary metric**. Reported: **per-receptor DCA recall 0.82 on the held-out set and 0.87 on Astex**.
  The AUCPR values for Poké, fpocket v4.0, P2Rank v2.5.1 and Kalasanty appear **only in figures**
  and are not in the text — [PMC13736924](https://pmc.ncbi.nlm.nih.gov/articles/PMC13736924/)
- Poké's text is internally inconsistent about DCA: Results calls it "close to the top performers
  for the DCA measure" while the Figure 4 caption claims it outperforms all others on all four
  datasets for volume overlap; the paper resolves this only for volume overlap, not DCA — [PMC13736924](https://pmc.ncbi.nlm.nih.gov/articles/PMC13736924/)

### Inferences
- **The COACH420 structure count differs between papers published two months apart** — 293 in
  SwinSite (Feb 2026) vs 420 in Poké (Oct 2026) — which is near-conclusive evidence that
  cross-paper COACH420 numbers are not comparable without checking the subset. Any claim of the
  form "method X beats method Y on COACH420" across papers is unsafe by default.
- Best defensible answers to "current best DCC/DCA" as of Dec 2026, stated per protocol:
  - **COACH420, DCC, top-M (4 Å):** VN-EGNN **0.605** (family A).
  - **COACH420, DCA, top-M (4 Å):** VN-EGNN **0.750** (family A).
  - **COACH420, DCC Top-(n+2):** SwinSite **59.63%** (family B).
  - **COACH420, DCA Top-(n+2):** DeepPocket **88.15%** (family B).
  - **HOLO4K, DCC, top-M (4 Å):** VN-EGNN **0.532** (family A).
  - **HOLO4K, DCA:** **P2Rank** in both families — 0.787 top-M (A) and 93.03% Top-(n+2) (B).
  - GDEGAN may exceed these but **publishes no absolute value**, so it cannot be ranked.
- Strongest general pocket finders in 2026, read off these tables: **P2Rank** (still the HOLO4K DCA
  champion and the only method without the HOLO4K domain shift), **VN-EGNN** (best COACH420/HOLO4K
  DCC under family A), **SwinSite** (best COACH420 DCC Top-3 and Top-(n+2)), **DeepPocket** (best
  COACH420 DCA Top-3/Top-(n+2)), **PUResNet** (best COACH420 DCC Top-1), with **GDEGAN** and
  **GotenNet** as unquantified 2026 entrants. Notably, **PUResNet and DeepPocket are still winning
  individual cells in 2026** — the field has not been displaced wholesale by the equivariant GNNs.
- These are **general pocket benchmarks with holo structures and pre-organised pockets**. They do not
  measure cryptic-site ability, so a CryptoBench-leading model's standing here is largely
  independent. Nothing in the 2026 record links leadership on COACH420/HOLO4K to leadership on any
  cryptic benchmark; I found **no method reporting both**.

### Gaps
- **GDEGAN's absolute DCC/DCA values, thresholds and top-n convention could not be obtained.** The
  arXiv abstract page gives only relative improvements and the IJCAI PDF (`proceedings/2026/0938.pdf`)
  returned an unparseable compressed byte stream. Reading `arxiv.org/pdf/2603.19817` directly is the
  follow-up. Until then its SOTA claim is unquantified, and the only absolute figures circulating
  (0.707 / 78.8) come from a leaderboard I showed to be internally inconsistent.
- GotenNet's COACH420 (DCA 0.624 / DCC 0.464) and HOLO4K (DCA 69.1 / DCC 45.4) values appear only on
  the unreliable leaderboard; I did not locate its primary paper.
- Poké's AUCPR values are figure-only and could not be read.
- P2Rank's own-paper COACH420/HOLO4K numbers (72.0 / 68.6, DCA≤4 Å Top-n) are cited here only from a
  vendor documentation page, not from the P2Rank paper itself.

---

## Q4. Other cryptic-pocket-specific evaluation sets in current use (CryptoSite, apo-holo pair sets, 2026-introduced benchmarks)

### Takeaway
2026 saw a burst of **new** cryptic-pocket evaluation resources — CryptoBank (Sci Adv), a
thermodynamic VP35/TEM benchmark, PLINDER-apo plus a >200-protein MD cryptic set, and a
governance-first framework (Gen2) — while **CryptoSite has effectively faded to a citation**. The
notable shift is that the field is moving from "can you localise the site?" to "can you predict
*how often it is open?*", a question on which **no method currently succeeds in absolute terms**.

### Cited Findings — CryptoBank (new 2026 resource)
- *Science Advances* 2026 Apr 22; 12(17):eady6364, DOI 10.1126/sciadv.ady6364. **Carries a later
  correction notice** (Sci Adv 2026 Sep 25; 12(39):eaem2435) — [PMC13267282](https://pmc.ncbi.nlm.nih.gov/articles/PMC13267282/)
- Built from **>6 million structural alignments** of apo/holo PDB pairs. Of **56,279 binding sites,
  5,151 are classified cryptic**, corresponding to **574,314 apo-holo-ligand combinations** with
  crypticity score ≥0.5. Cryptic sites fall in **3,643 distinct 95%-identity clusters, 18.4% of all
  clusters** — [PMC13267282](https://pmc.ncbi.nlm.nih.gov/articles/PMC13267282/)
- Crypticity scoring model trained on **199 apo-holo pairs (71 cryptic, 128 noncryptic)**, reaching
  **"a final accuracy of 89%"** under fivefold CV and an independent test set — [PMC13267282](https://pmc.ncbi.nlm.nih.gov/articles/PMC13267282/)
- Prediction task: **binary per-residue** classification, positives = residues within **5 Å** of a
  cryptic ligand atom, trained on cryptic segments only. Split **6,345 train / 793 val / 793 test**
  sequences (7,931 total from 3,643 cryptic clusters), split with **MMseqs2 at 20% identity** so the
  test set stays under 20% identity to the others — [PMC13267282](https://pmc.ncbi.nlm.nih.gov/articles/PMC13267282/)
- Reported performance (Prot-T5-XL-UniRef50, cryptic-only): **train ROC AUC 0.97 / PR AUC 0.79;
  validation 0.92 / 0.65; test 0.70 / 0.11**, against a positive-class ratio of 0.05 (random PR AUC
  0.05). The paper states: "For a sequence identity of more than 20%, a PR AUC of more than 0.65 can
  be expected" — [PMC13267282](https://pmc.ncbi.nlm.nih.gov/articles/PMC13267282/)
- **CryptoBank reports no numbers for any baseline.** It cites CryptoSite, PocketMiner and one other
  model and asserts its PLM "can be considered among the state-of-the-art models", but gives no
  figures for them, nor for P2Rank or fpocket, and does **not** evaluate on the PocketMiner
  35-protein set or the CryptoSite set — [PMC13267282](https://pmc.ncbi.nlm.nih.gov/articles/PMC13267282/)

### Cited Findings — the thermodynamic (pocket-opening-probability) benchmark
- "How Well Can AI and Physics-Based Simulations Predict the Probability a Cryptic Pocket Is Open?",
  [J Chem Theory Comput 2026, 10.1021/acs.jctc.6c00135](https://doi.org/10.1021/acs.jctc.6c00135)
  (preprint [10.64898/2026.01.21.700870](https://www.biorxiv.org/content/10.64898/2026.01.21.700870v1.full), 2026-01-23)
- Benchmarks **AlphaFlow, BioEmu, PocketMiner, CryptoBank and physics-based MD** against
  **experimentally characterised opening probabilities** for two systems: **Ebola VP35 and TEM
  β-lactamase**, chosen because both the open probability and the effect of point mutations are
  experimentally known — [bioRxiv 10.64898/2026.01.21.700870](https://www.biorxiv.org/content/10.64898/2026.01.21.700870v1.full)
- Findings, verbatim in substance: multiple methods predict the **direction** of a mutation's effect
  well, but **"none can reliably predict the absolute probability of pocket opening."** MD is close
  for the two wild types; all methods struggle for pockets open **<1%** of the time. BioEmu and
  PocketMiner capture some between-variant trends above 1% but show **systematic errors** —
  [bioRxiv 10.64898/2026.01.21.700870](https://www.biorxiv.org/content/10.64898/2026.01.21.700870v1.full)

### Cited Findings — PLINDER-apo, MD cryptic trajectory sets, and other 2026 sets
- SIMORGH evaluates on **the PLINDER apo benchmark, MD trajectories spanning >200 cryptic-pocket
  proteins, and "established community benchmarks"**, claiming it "consistently outperforms existing
  static and dynamics-aware methods under the challenging ligand-free setting" — [bioRxiv 10.64898/2026.10.02.756215](https://doi.org/10.64898/2026.10.02.756215) (2026-10-08).
  **No numeric result appears in the abstract.** Served via Galaxy Europe (usegalaxy.eu)
- Gen2 is a **governance-first benchmark-construction framework** for binding-hypothesis triage in
  cryptic pocket discovery. It deliberately reports **no pooled performance**: under its frozen
  evidential rules HIF-2α stayed "policy-closed", TP53 Y220C "calibration-only", CK2 was retained as
  falsification material, and KRAS G12D and PTP1B were "non-row-ready". Its stated principal result
  is that it **blocks premature pooled scoring** — [Research Square 10.21203/rs.3.rs-9336311/v1](https://doi.org/10.21203/rs.3.rs-9336311/v1) (2026-04-09)
- **CryptoSite's current status: citation only.** In UniPocket (ACM-BCB 2026) "CryptoSite appears
  only as prior work in the related-work section" and is explicitly **not** used for evaluation —
  [PMC13477581](https://pmc.ncbi.nlm.nih.gov/articles/PMC13477581/). CryptoBank likewise cites it
  without numbers — [PMC13267282](https://pmc.ncbi.nlm.nih.gov/articles/PMC13267282/)
- Context for the UniPocket CryptoBench subset (relevant because it illustrates how aggressively
  these test folds get trimmed): UniPocket retained **193 of the 222 official CryptoBench test
  proteins**, because only 975 of 1,107 structures had usable ESM-2 embeddings; all baselines were
  re-evaluated on that same 193-protein subset. UniPocket reports **CRY ROC-AUC 0.822 (0.793–0.849)
  / AP 0.414** vs PocketMiner raw 0.499 / 0.091, and a DBbSCAN-post-processed **top-1 pocket hit rate
  of 99.5% (192/193) vs P2Rank 59.1% and fpocket 42.0%** — [PMC13477581](https://pmc.ncbi.nlm.nih.gov/articles/PMC13477581/)
- 2026 also produced several reviews that could serve as orientation but not as sources of
  comparable numbers: "Decrypting cryptic pockets with physics-based simulations and artificial
  intelligence", [Curr Opin Struct Biol, 10.1016/j.sbi.2025.103215](https://pmc.ncbi.nlm.nih.gov/articles/PMC12959236/) (2026-01-27);
  "Cryptic pockets in proteins: Harnessing conformational dynamics for rational drug design",
  [Acta Pharm Sin B, 10.1016/j.apsb.2026.02.007](https://pmc.ncbi.nlm.nih.gov/articles/PMC13366311/);
  "Uncovering hidden druggable sites: computational approaches to allosteric and cryptic pocket
  discovery—from molecular dynamics to AI", [J Comput Aided Mol Des, 10.1007/s10822-026-00949-5](https://doi.org/10.1007/s10822-026-00949-5) (2026-10-01)

### Inferences
- CryptoBank's **test ROC-AUC of 0.70 with PR-AUC 0.11** is the single most sobering number in this
  set of notes: on a strict <20%-identity split, a strong PLM on a purpose-built 5,151-site cryptic
  resource lands far below the 0.87-0.92 figures quoted on easier splits. It establishes that
  cryptic-site numbers are dominated by how homology is controlled, not by architecture.
- The emergence of the VP35/TEM thermodynamic benchmark means a model can now lead on *localisation*
  (CryptoBench, CryptoBank) while being demonstrably unable to answer the *occupancy* question. These
  are separate capabilities, and a CryptoBench-leading model has no established standing on the
  second.
- Because CryptoSite has no 2026 numbers and the PocketMiner 35-set has almost none, the practical
  2026 comparator set for a cryptic-pocket model is: **CryptoBench, CryptoBank, PLINDER-apo**, plus
  the VP35/TEM thermodynamic test.

### Gaps
- No 2026 state-of-the-art number on the **CryptoSite** benchmark was found at all.
- CryptoBank's supplementary fig. S9 (holo-fine-tuned results, >48,000 train / >90,000 val / 645
  test sequences) was inaccessible, so the non-cryptic-fine-tuned performance is unknown.
- SIMORGH's actual metric values on PLINDER-apo and its MD cryptic set are unknown: full text is a
  bioRxiv preprint (403 to automated fetch) and the abstract carries no numbers.
- I did not confirm whether CryptoBank's Sept 2026 correction notice affects any of the quoted
  performance values.

---

## Q5. Has any 2026 method claimed SOTA simultaneously across multiple cryptic-pocket benchmarks?

### Takeaway
Yes, but weakly and in only two or three cases, and **none of them involves my assigned benchmarks**
(the PocketMiner 35-set, COACH420 or HOLO4K). The multi-benchmark claims cluster on
CryptoBench + CryptoBank or CryptoBench + a proprietary set, and the two strongest-sounding ones
self-describe as pilots or publish no numbers.

### Cited Findings
- **Strongest multi-benchmark claim with numbers:** a detector reading cryptic pockets from a
  structural world-model latent of a single apo structure, **evaluated on both CryptoBench and
  CryptoBank**, reports **top-1 accuracy as high as 0.848 and top-5 accuracy exceeding 0.93**, and
  recovers an allosteric site on held-out WRN helicase structures. Against the co-folding engine
  OpenDDE, on **190 targets held out of both training sets, it recovers 119 sites OpenDDE misses
  against 2 in the other direction**, and at top-5 co-folding's recovered sites are a subset of its
  own — "Ability of a Structural World Model to Detect Cryptic Pockets from Apo Structure",
  [bioRxiv 10.64898/2026.09.21.752781](https://doi.org/10.64898/2026.09.21.752781) (2026-09-22)
- **Claimed broadly but unquantified:** SIMORGH claims it "consistently outperforms existing static
  and dynamics-aware methods" across PLINDER-apo, >200-protein MD cryptic trajectories and
  "established community benchmarks", with no figures in the abstract — [bioRxiv 10.64898/2026.10.02.756215](https://doi.org/10.64898/2026.10.02.756215)
- **Dual-task rather than multi-benchmark:** UniPocket claims joint ligand- and cryptic-pocket SOTA,
  but only on CryptoBench (193-protein subset) plus its own RCSB Dataset A (564 test proteins); it
  does not touch COACH420, HOLO4K, the PocketMiner set, or CryptoSite — [PMC13477581](https://pmc.ncbi.nlm.nih.gov/articles/PMC13477581/)
- **No cross-family claim exists.** Across every 2026 paper I examined, I found **no method reporting
  results on both a cryptic benchmark (CryptoBench / CryptoBank / PocketMiner set) and a general
  pocket benchmark (COACH420 / HOLO4K)**. The two literatures cite different baselines and do not
  overlap.

### Inferences
- "Simultaneous SOTA across multiple cryptic benchmarks" in 2026 means, in practice, CryptoBench +
  CryptoBank — which share apo-holo-ligand-contact label semantics and therefore test closely
  related abilities. It is not evidence of breadth in the way a COACH420+CryptoBench result would be.
- For the commissioning question — would a CryptoBench leader also lead elsewhere? — the honest
  answer the literature supports is **unknown and currently untestable**, because no 2026 method
  spans both benchmark families, and the one method whose cross-benchmark behaviour *is* documented
  (PocketMiner: 0.87 on its own set, ~0.50 on CryptoBench) transferred badly.

### Gaps
- The structural-world-model paper's full text (and therefore which of 0.848/0.93 belongs to
  CryptoBench vs CryptoBank, and what the top-1/top-5 criterion is) is behind bioRxiv's 403.
- OpenDDE is referenced as the co-folding comparator but I did not locate its primary description.

---

## Q6. 2026 methods combining conformational sampling / MD with learned scoring, and their cryptic-pocket results

### Takeaway
This is the most active 2026 category and the most direct comparator class for an ensemble-based
approach. Four distinct efforts exist (Kryptix-1, SIMORGH, COVIB, dynamic-consensus MD), plus a
pose-prediction analogue (Mavchen 1). **Kryptix-1 is the only one reporting a head-to-head
cryptic-pocket success rate** — 80% vs 20% static baseline — but it does so on a **10-protein
sample** and self-labels as a pilot.

### Cited Findings
- **Kryptix-1** — "Conformational Ensemble Sampling Substantially Improves Cryptic Pocket Detection
  Relative to Static-Structure and Prior Computational Approaches",
  [bioRxiv 10.64898/2026.09.16.752177](https://doi.org/10.64898/2026.09.16.752177) (2026-09-24).
  Combines conformational ensemble generation with a consensus pocket-scoring algorithm. On
  **a 10-protein sample from CryptoBench**, using **residue-overlap Jaccard index ≥ 0.5**, it
  **succeeds on 80% of benchmark proteins vs 20% for a matched static-structure baseline and
  approximately 40–45% for the best-performing methods reported in an independent comparative
  evaluation using the same metric.** Described in-abstract as an in-house pipeline developed at
  Covenant Biosciences, with "an explicit accounting of where Kryptix-1's advantage is smaller or
  reverses", and the authors state "this is a small pilot evaluation, not a fully powered validation
  study"
- **SIMORGH** — ensemble-aware SE(3)-equivariant two-stage architecture (per-conformation equivariant
  encoder + lightweight ensemble-level aggregation producing residue-level predictions), scaling
  near-linearly in protein and ensemble size; evaluated on PLINDER-apo, >200-protein MD cryptic
  trajectories and community benchmarks; **no numbers in abstract** —
  [bioRxiv 10.64898/2026.10.02.756215](https://doi.org/10.64898/2026.10.02.756215) (2026-10-08)
- **COVIB (MD-free co-vibrational modes)** — "Efficient detection of cryptic pockets on challenging
  drug targets using MD-free co-vibrational modes", [bioRxiv 10.64898/2026.10.07.757394](https://doi.org/10.64898/2026.10.07.757394)
  (2026-10-08). Described as "orders of magnitude faster" than unbiased or biased MD. Applied to
  **KRAS and the STAT5B N-terminal domain** using experimental and AI-modelled structures, with
  sites prioritised and validated by a photoaffinity-tagged fragment library via MS-based peptide
  mapping and NMR. **Case studies only — no benchmark metric is reported**
- **Dynamic consensus pocket detection across MD ensembles** —
  [bioRxiv 10.64898/2026.06.27.734992](https://doi.org/10.64898/2026.06.27.734992) (2026-07-02).
  Repurposes geometry-, energy- and ML/DL-based static pocket tools onto MD-derived ensembles using
  inter-tool concordance, HDBSCAN spatial clustering, volumetric IoU and temporal persistence
  scoring, on **GLUT1** (dynamic transporter model) and **aldose reductase** (cryptic-pocket
  reference). Finding: **energy-based methods show stronger sensitivity to transient cryptic regions;
  geometry-based approaches depend more strongly on pre-formed cavities.** No benchmark success rates
- **Mavchen 1** (ensemble pose prediction, not pocket detection) —
  [bioRxiv 10.64898/2026.07.26.740840](https://doi.org/10.64898/2026.07.26.740840) (2026-07-29).
  Category-stratified benchmark over **29 protein-ligand systems** (cryptic-pocket, induced-fit,
  water-mediated, autoimmune classes) vs AlphaFold2 as matched static baseline. Best-available-pose:
  **lower RMSD than AlphaFold on 21/29 targets (72.4%), mean RMSD 3.39 Å vs 5.60 Å, paired Wilcoxon
  W = 93.0, p = 0.0060.** Autonomous ensemble-aware scoring: **cross-validated mean AUC 0.92, mean
  AUPR 0.36**. Reported candidly: under fully autonomous ground-truth-blind selection, **AlphaFold's
  top-ranked poses match or modestly exceed Mavchen-1's at the strict combined RMSD-and-validity
  threshold (17.2% vs 20.7%)** — note the abstract's own phrasing puts the larger number second
- Independent context on whether ensembles help: the VP35/TEM study finds **MD "is very close for the
  two wild-type proteins"** on absolute opening probability while AI ensemble generators
  (AlphaFlow, BioEmu) show systematic errors — i.e. physics-based sampling is still the accuracy
  reference for thermodynamics — [bioRxiv 10.64898/2026.01.21.700870](https://www.biorxiv.org/content/10.64898/2026.01.21.700870v1.full)
- Related 2026 enhanced-sampling work: "Enhanced Sampling and Ligandability Assessment to Expand the
  Repertoire of Potentially Druggable Cryptic Pockets", [JACS 2026, 10.1021/jacs.6c05778](https://doi.org/10.1021/jacs.6c05778)
  (preprint [10.21203/rs.3.rs-8854093/v1](https://doi.org/10.21203/rs.3.rs-8854093/v1)); and
  "Accelerated Sampling of Protein Dynamics Using BioEmu-Augmented Molecular Simulation",
  [J Chem Inf Model 2026, 10.1021/acs.jcim.6c01000](https://doi.org/10.1021/acs.jcim.6c01000) — neither inspected for benchmark tables

### Inferences
- Kryptix-1's "approximately 40–45% for the best-performing methods reported in an independent
  comparative evaluation" is a **literature-quoted figure on a 10-protein subsample**, not a
  re-run of those methods. Its 80% is therefore not a controlled head-to-head against named
  competitors, and the 4× margin over the static baseline is the only internally controlled contrast.
- Across this whole category, **not one 2026 ensemble method reports a number on COACH420, HOLO4K or
  the PocketMiner 35-protein set.** Ensemble-based cryptic methods and the general pocket-finder
  leaderboards are disjoint literatures.

### Gaps
- No full-text access to Kryptix-1, SIMORGH, COVIB or Mavchen 1 (all bioRxiv, 403 to automated
  fetch), so per-protein breakdowns, the identity of Kryptix-1's "independent comparative
  evaluation", and SIMORGH's actual numbers are unavailable.

---

## Q7. Is there a published leaderboard or systematic comparison paper covering several of these benchmarks at once?

### Takeaway
There is **no credible leaderboard** for any of these benchmarks. The two leaderboard-shaped
artifacts for COACH420/HOLO4K are demonstrably unreliable, and no leaderboard exists for the
PocketMiner set or CryptoSite. The best systematic comparison available is an August 2026 paper that
is explicitly *about* the measurement problem — and it found two outright bugs in the standard
evaluation apparatus.

### Cited Findings
- **The closest thing to a systematic comparison:** "Cryptic binding sites are detected but not
  ranked: coverage, conversion, and the limits of detector consensus",
  [bioRxiv 10.64898/2026.08.11.743381](https://doi.org/10.64898/2026.08.11.743381) (2026-08-17).
  It retains per-candidate overlaps for **five candidate-generation methods evaluated in six
  configurations on the CryptoBench test fold**, and separates *proposing* a candidate at the true
  site from *ranking* it highly enough to be seen. Reported verbatim in substance:
  - **Coverage spanned 14.5 points; conversion of coverage into top-five recovery spanned 36.7 points**
  - **Two rankers over an identical candidate set differed by 10.6 recovery points at equal coverage**, isolating ranking exactly
  - **Union coverage saturated at 92.2%, reaching 98.6% on sites of at least eight residues**, with residual failures concentrated on small sites
  - Injecting synthetic competitors drawn from each target's own wrong-answer score distribution (holding true site, candidate pool and ranker fixed) **reduced top-five recovery by 16.8 points on training folds and 17.0 on the held-out test fold**
  - **Pooling detectors gains nothing at a budget of five, and 11.8 points at twenty**
  - On the repaired full fold, **Lacuna 1.5.0 under its default ranker** shows a find-vs-rank gap of **18.0 points across all 222 structures against 15.1 on the 179 analysed**
- **Two evaluation-apparatus defects documented in that same paper** — highly relevant to trusting any
  cryptic benchmark number: (a) matching an interface site's **hyphen-joined chain set against
  single-chain residue labels by string equality silently removed all 38 interface structures of the
  fold from every method's row at once**; (b) **scoring residue overlap without the chain credited a
  top-five candidate sharing no residue with the annotated site, its center 36.4 Å away**. Both are
  reported as fixed, and as not moving the paper's own numbers because its cohort is single-chain,
  where the two metrics are provably identical — [bioRxiv 10.64898/2026.08.11.743381](https://doi.org/10.64898/2026.08.11.743381)
- **The COACH420 / HOLO4K leaderboards that exist are not trustworthy** — see Q3 for the four
  documented defects (no metric definitions, no thresholds, VN-EGNN missing while a lower score is
  called SOTA, P2Rank baseline disagreeing with the published value by 0.10, mis-linked papers) —
  [SOTA2 COACH420](https://www.sota2.com/research/sota/ligand-binding-site-prediction-on-coach420),
  [SOTA2 HOLO4K](https://www.sota2.com/research/sota/ligand-binding-site-prediction-on-holo4k)
- **Gen2** is a systematic *benchmark-construction* framework rather than a comparison: it screens
  candidate slices against frozen evidential rules and admits/parks/excludes them before any pooled
  evaluation, and its stated result is the prevention of invalid pooled claims — [Research Square 10.21203/rs.3.rs-9336311/v1](https://doi.org/10.21203/rs.3.rs-9336311/v1)
- The VP35/TEM paper is a **cross-method comparison on a single evaluation axis** (opening
  probability) covering AlphaFlow, BioEmu, PocketMiner, CryptoBank and MD — the only 2026 paper I
  found that benchmarks that many named cryptic-pocket methods against experimental ground truth —
  [J Chem Theory Comput 2026, 10.1021/acs.jctc.6c00135](https://doi.org/10.1021/acs.jctc.6c00135)
- Several 2026 reviews survey the area narratively but supply no controlled comparison, e.g.
  [Curr Opin Struct Biol 10.1016/j.sbi.2025.103215](https://pmc.ncbi.nlm.nih.gov/articles/PMC12959236/)
  and [J Comput Aided Mol Des 10.1007/s10822-026-00949-5](https://doi.org/10.1007/s10822-026-00949-5)

### Inferences
- The find-vs-rank decomposition is the most consequential methodological result in this area for
  2026: if union coverage saturates at 92.2% while top-5 recovery varies by 36.7 points, then
  **differences between cryptic-pocket methods on top-n metrics are mostly differences in ranking,
  not in detection.** A model claiming to lead on CryptoBench should be expected to say which of the
  two it improves.
- The two documented apparatus bugs mean published cryptic-pocket numbers computed without
  chain-aware matching are suspect — particularly any involving interface sites, which one bug
  silently dropped entirely.
- Practical consequence for the commissioning question: because no leaderboard controls protocol, the
  only defensible way to claim a CryptoBench leader also leads elsewhere is to **re-run competitors
  in-house under one protocol**. The published record cannot support the claim.

### Gaps
- Full text of the find-vs-rank paper is behind bioRxiv's 403, so the identities of the five
  candidate-generation methods and six configurations are unknown to me; only "Lacuna 1.5.0" is
  named in the abstract.
- I did not establish what Lacuna is, or whether it is a published tool.
- No MLSB (NeurIPS/ICLR 2026 Machine Learning for Structural Biology) workshop proceedings were
  located within my search budget; that venue remains unchecked and is a plausible home for
  additional 2026 COACH420/HOLO4K or cryptic-pocket results.

---

## Cross-cutting warnings for the report writer

- **Do not compare DCC across papers without checking the subset.** COACH420 is 293 structures in
  SwinSite (Feb 2026) and 420 in Poké (Oct 2026); "mlig" variants exist in some sources and not
  others; HOLO4K is handled per-chain-then-merged in VN-EGNN but not described that way elsewhere.
- **Do not compare DCC to DCA.** DCC = predicted center to known site/ligand center; DCA = predicted
  center to nearest ligand atom. Both are 4 Å in every source I verified, but DCA is systematically
  the more permissive and runs ~0.15–0.30 higher.
- **Top-n convention changes the number more than the method does.** Four conventions appear in my
  sources: top-M (M = number of known sites), Top-1, Top-3, and Top-(n+2). P2Rank's COACH420 DCA
  spans 0.628 to 87.78% depending only on convention and source.
- **Two numbers in these notes are search-snippet-level, not primary-verified**: the chemRxiv
  reproduction (ROC-AUC 0.868, CI, and the single-label-class remark) and the ESP 0.93. Both are
  flagged inline. Nothing else here is second-hand.
- **AE-PocketMiner's numbers do not exist in any retrievable public source.** If the final report
  needs them, a human must open the PDF. Do not substitute a remembered or inferred value.
- Several 2026 entries in this space (Kryptix-1, Mavchen 1, Gen2, the find-vs-rank paper and its
  "Lacuna" tool, the structural-world-model detector) are unreviewed preprints describing in-house or
  commercial pipelines, in some cases with self-declared pilot-scale evaluation. They are recorded
  here because they are the only 2026 work reporting ensemble-based cryptic-pocket success rates, not
  because their status is comparable to the peer-reviewed entries.
