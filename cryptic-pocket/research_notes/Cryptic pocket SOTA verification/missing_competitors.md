# Methods reporting results on CryptoBench — competitors missing from the known comparator set

Scope: literature and public code releases up to 2026-12-08. Known comparator set treated as
already-covered: CryptoBench pLM-NN baseline (Bioinformatics 2025), Seq2Pocket, P2Rank (apo/holo),
PocketMiner (Nat Commun 2023), UniPocket (ACM-BCB 2026), Algebraic Counting Field (arXiv:2610.00988),
Lacuna.

**Provenance warning applied throughout:** numbers marked "read from primary page" were retrieved
directly from the source document/repo page. Numbers marked "search-snippet only" were surfaced by a
search tool's summarisation layer and I could NOT open the primary source (bioRxiv returned HTTP 403
on every full-text and abstract URL I tried, which blocked direct verification of four preprints).
Those are flagged and must be re-verified before use.

## What methods report ROC-AUC / AUPRC / MCC on the CryptoBench test split? Enumerate every one.

### Takeaway
The comparator set is **not complete**. I found at least eight additional entries that report
CryptoBench results, of which three are substantive residue-level competitors: **PAM**
(TabICL/TabPFN-style in-context tabular model), **Crypsis** (physics + ESM-2 hybrid), and
**"Hidden in protein sequences" (Škrhák et al., ACM-BCB 2025)** — the fine-tuned ESM-2 3B model,
which is a *distinct paper* from both the CryptoBench baseline and UniPocket and is the model most
recent papers actually treat as the published SOTA. Two more (ENSEMBITS, cryptic-site-benchmark)
report CryptoBench ROC-AUC without claiming to be predictors.

### Cited Findings

**1. PAM — in-context tabular model (TabICLv2 + fine-tuned ESM-2 3B PCs). NOT in comparator set.**
This is the single most important omission: it reports the highest pooled ROC-AUC I could find
anywhere, and it reports all four of ROC-AUC / AUPRC / MCC / F1 under *both* pooled and per-protein
conventions, on clearly-stated subsets.
- Method: zero-shot in-context tabular scoring of each residue from 117 features — 53 structural
  features from the apo structure + 64 principal components of a fine-tuned ESM-2 3B's embeddings;
  decision threshold set on training folds and frozen before test — [GitHub: Peter650-bot/tabicl_protein_cryptic_sites](https://github.com/Peter650-bot/tabicl_protein_cryptic_sites)
- Subsets stated: **CB-full = 231 test records (222 structures), 76,753 residues, 4,053 cryptic**;
  **CB-P2RANK-apo = 184 single-chain structures**, 55,567 residues, 3,157 cryptic; **multi-chain
  subset = 47 structures**, 21,186 residues, 896 cryptic — [source](https://github.com/Peter650-bot/tabicl_protein_cryptic_sites)
- CB-full (231 records), **per protein**: PAM ROC-AUC **0.872**, AUPRC **0.486**, MCC **0.398**,
  weighted F1 **0.926**; Škrhák et al. fine-tuned ESM-2 0.839 / 0.446 / 0.381 / 0.924 — [source](https://github.com/Peter650-bot/tabicl_protein_cryptic_sites)
- CB-full (231 records), **pooled**: PAM ROC-AUC **0.903**, AUPRC **0.424**, MCC **0.437**, F1
  **0.936**; Škrhák et al. fine-tuned ESM-2 0.882 / 0.397 / 0.418 / 0.934 — [source](https://github.com/Peter650-bot/tabicl_protein_cryptic_sites)
- CB-P2RANK-apo (184), **per protein**: PAM 0.874 / 0.520 / 0.426 / 0.930; fine-tuned ESM-2
  0.848 / 0.480 / 0.408 / 0.930 — [source](https://github.com/Peter650-bot/tabicl_protein_cryptic_sites)
- CB-P2RANK-apo (184), **pooled**: PAM **0.906** / 0.488 / 0.483 / 0.939; fine-tuned ESM-2
  0.893 / 0.475 / 0.472 / 0.939 — [source](https://github.com/Peter650-bot/tabicl_protein_cryptic_sites)
- Multi-chain subset (47), per protein: PAM 0.866 / 0.353 / 0.288 / 0.906; fine-tuned ESM-2
  0.805 / 0.310 / 0.274 / 0.901. Pooled: PAM 0.895 / 0.249 / 0.314 / 0.928; fine-tuned ESM-2
  0.844 / 0.197 / 0.285 / 0.922 — [source](https://github.com/Peter650-bot/tabicl_protein_cryptic_sites)
- Re-scored in CryptoBench's own published units: CB-full 262 chains — PAM 0.864 / 0.469 / 0.379 /
  0.924 vs pLM-NN 0.86 / 0.36 / 0.39 / 0.92; CB-PM 162 structures — PAM 0.877 / **0.528** / 0.430 /
  0.930 vs pLM-NN 0.88 / 0.43 / 0.44 / 0.93 and PocketMiner 0.76 / 0.19 / 0.22 / 0.78;
  CB-P2RANK-apo 183 structures — PAM 0.876 / 0.523 / 0.428 / 0.930 vs pLM-NN 0.88 / 0.42 / 0.43 /
  0.93 and P2Rank 0.81 / 0.21 / 0.27 / 0.81 — [source](https://github.com/Peter650-bot/tabicl_protein_cryptic_sites)
- Publication status: **no venue or date stated on the page**; data archived on Zenodo DOI
  10.5281/zenodo.23882678; the page refers to "the paper" without a link — [source](https://github.com/Peter650-bot/tabicl_protein_cryptic_sites)
- (read from primary page)

**2. Crypsis — elastic-network motions + C++ buried-pocket grid + ESM-2. NOT in comparator set.**
- Evaluation unit: ROC AUC and AUPRC computed per residue with 95% bootstrap CIs over proteins;
  a separate per-protein *median* AUC also given. Test set **222 apo structures (74,046 residues)**;
  positive = residue lines the pocket of any holo record of its apo structure, on any chain. Random
  AUPRC baseline ≈ 0.054 — [GitHub: juvenalyosa/crypsis](https://github.com/juvenalyosa/crypsis)
- Crypsis 0.3 hybrid (ESM-2 650M): ROC AUC **0.892** [0.874–0.907], AUPRC **0.396** [0.351–0.442],
  median per-protein AUC **0.928**, true site ranked 1st 52%, in top 3 62% — [source](https://github.com/juvenalyosa/crypsis)
- Crypsis 0.3 hybrid (ESM-2 150M): 0.888 [0.872–0.904] / 0.380 [0.337–0.426] / 0.922 / 47% / 60%
- Crypsis 0.3 physics-only: 0.867 [0.848–0.883] / 0.322 [0.282–0.364] / 0.898 / 43% / 55%
- Crypsis 0.2.1 hybrid: 0.888 [0.870–0.905] / 0.394 [0.350–0.439] / 0.932 / 48% / 62%
- Crypsis 0.1 hybrid: 0.881 [0.863–0.897] / 0.376 [0.333–0.419] / 0.919 / 46% / 61%
- Crypsis 0.1 physics: 0.848 [0.828–0.866] / 0.288 [0.251–0.329] / 0.892 / 40% / 50%
- Author's own re-runs of comparators (221 structures, earlier label rule): **P2Rank 2.5.1 ROC AUC
  0.788 [0.769–0.805], AUPRC 0.191 [0.163–0.226], median per-protein AUC 0.832; PocketMiner ROC AUC
  0.762 [0.738–0.783], AUPRC 0.173 [0.149–0.202], median per-protein AUC 0.820** — [source](https://github.com/juvenalyosa/crypsis)
- Author's 184-single-chain cross-comparison: Seq2Pocket as published 0.894 / 0.475; Crypsis 0.3
  hybrid post-hoc 0.890 [0.868–0.908] / 0.419 [0.368–0.471]; fine-tuned ESM-2 3B (Škrhák 2025)
  0.871 / 0.382; CryptoBench pLM-NN baseline (all, chain-by-chain) 0.86 / 0.36 — [source](https://github.com/juvenalyosa/crypsis)
- **MCC and F1 are not reported anywhere** for Crypsis — [source](https://github.com/juvenalyosa/crypsis)
- Publication status: manuscript "in preparation", no preprint/arXiv/venue/date; footer © 2026 — [source](https://github.com/juvenalyosa/crypsis)
- (read from primary page)

**3. "Hidden in protein sequences: Predicting cryptic binding sites" — Škrhák, Gamouh, Hoksza,
16th ACM-BCB, 2025. Fine-tuned ESM-2 3B, multi-task with protein-flexibility prediction.
NOT in comparator set (distinct from both the CryptoBench baseline and UniPocket).**
- Treated by at least two independent third parties as "the strongest published model on
  CryptoBench" — [PAM repo](https://github.com/Peter650-bot/tabicl_protein_cryptic_sites); Crypsis cites it as "ACM-BCB 2025 proceedings" — [Crypsis](https://github.com/juvenalyosa/crypsis)
- Numbers: see the PAM and Crypsis tables above (0.871 AUC / 0.382 AUPRC on 184 single-chain as
  published; 0.882 pooled / 0.839 per-protein ROC-AUC on CB-full when rerun from the released
  checkpoint by the PAM authors)
- Code: [GitHub: skrhakv/cryptic-finetuning](https://github.com/skrhakv/cryptic-finetuning); ResearchGate record for the paper —
  [ResearchGate](https://www.researchgate.net/publication/398544990_Hidden_in_protein_sequences_Predicting_cryptic_binding_sites)
- (venue/authorship read from search result + confirmed by two primary repo pages; I did not open
  the ACM proceedings page itself)

**4. ENSEMBITS — protein-dynamics tokenizer (Kaiwen Shi, Carlos Oliver), arXiv:2605.13789,
v1 13 May 2026, v3 26 Nov 2026. NOT in comparator set.** Explicitly a *representation probe*, not a
proposed predictor — the paper says so.
- Benchmark construction: all 1,276 chains of the CryptoBench release, excluding 5 chains with
  <16 residues; modified polymer residues and residues lacking complete N/Cα/C backbone dropped;
  per-residue labels = union of apo pocket residues across all holo partners. **Test set = 222 apo
  entries (261 chains)** — [arXiv:2605.13789 PDF, Appendix I](https://arxiv.org/abs/2605.13789)
- Probe: 3-layer MLP (dim→256→256→2), class-weighted cross-entropy, 5 seeds. The paper states the
  probe "deviates from the upstream pLM-NN protocol of CryptoBench in several ways (training folds,
  epoch selection criterion, regularisation, batch size, standardisation)" — [source](https://arxiv.org/abs/2605.13789)
- Table 28, **per-entry (per-protein) AUROC / AP** on 222 apo test entries:
  aa 0.594±0.001 / 0.112±0.000; 3Di 0.559±0.000 / 0.091±0.001; AminoAseed 0.621±0.001 / 0.138±0.002;
  ESM3struct 0.596±0.001 / 0.127±0.001; ProToken 0.542±0.000 / 0.098±0.001;
  **ENSEMBITS λ=10 0.644±0.002 / 0.165±0.002**; **ESM2-3B (descriptive only) 0.828±0.001 /
  0.409±0.002** — [source](https://arxiv.org/abs/2605.13789)
- Retrained-on-own-corpus variants: AminoAseed 0.619 / 0.131; ESM3-struct 0.619 / 0.136 — [source](https://arxiv.org/abs/2605.13789)
- No MCC or F1 — [source](https://arxiv.org/abs/2605.13789)
- (read from primary PDF, text extracted locally)

**5. cryptic-site-benchmark (pmfran4252-afk) — relabels the CryptoBench test split. NOT in
comparator set.** Own benchmark of 99 cryptic proteins from 2,401 screened apo/holo pairs, plus a
relabelling of CryptoBench's test split under its crypticity rule.
- **CryptoBench test split treated as 180 proteins**: 17 cryptic, 111 pre-formed, 52 neither. (Page
  also refers to 16 cryptic sites in the pocket-distance analysis — an internal inconsistency) — [GitHub](https://github.com/pmfran4252-afk/cryptic-site-benchmark)
- **Pooled ROC-AUC on the CryptoBench test split: ESM-2-based model 0.831; interpretable
  cavity-feature model 0.801** — [source](https://github.com/pmfran4252-afk/cryptic-site-benchmark)
- **Cryptic-only subset ROC-AUC: ESM-2 model 0.539; cavity-feature model 0.514** — i.e. near-chance
  on the genuinely cryptic residues — [source](https://github.com/pmfran4252-afk/cryptic-site-benchmark)
- Cavity method on cryptic sites within 8 Å of the largest pocket (8 of 16): 0.675; remaining
  cryptic sites 0.520 — [source](https://github.com/pmfran4252-afk/cryptic-site-benchmark)
- AUPRC, MCC, F1 not shown on the page (per-protein AUC and top-k tables said to be in `results/`).
  P2Rank 2.5 run as distributed, figures only in `results/` — [source](https://github.com/pmfran4252-afk/cryptic-site-benchmark)
- Publication status: preprint "in preparation", no date/venue/URL; CC BY 4.0 — [source](https://github.com/pmfran4252-afk/cryptic-site-benchmark)
- (read from primary page)

**6. UniPocket's internal comparators (ablations/derived baselines) — worth listing because they are
CryptoBench residue-level numbers from a peer-reviewed-venue paper that are not otherwise tabulated.**
On a **193-protein subset** (retained from the official 222-protein test set; 29 dropped for missing
embeddings or degenerate labels), all **macro-averaged across proteins**:
- PocketMiner (raw) ROC-AUC 0.499 (0.483–0.515), AP 0.091 (0.080–0.102), EF@1% 0.954, EF@5% 0.945
- PM-emb 0.664 (0.643–0.686) / 0.189 (0.169–0.210) / 3.625 / 2.896
- PM-emb+geo 0.732 (0.703–0.758) / 0.276 (0.244–0.305) / 5.504 / 4.235
- Geo-only 0.718 (0.688–0.747) / 0.262 (0.233–0.291) / 5.027 / 4.033
- UniPocket CRY head 0.816 (0.789–0.841) / 0.410 (0.376–0.446) / 8.043 / 6.294;
  UniPocket CRY-only **0.822** (0.793–0.849) / **0.414** (0.378–0.451) / 7.870 / 6.403
- P2Rank: text gives ROC-AUC 0.618 on this test set, but Table 2 lists P2Rank only under the LIG
  task (AP 0.223, EF@1% 6.443) — the paper does not clearly report P2Rank's cryptic-task numbers
- UniPocket reports **no MCC and no F1**, and calls its metric "Average Precision", not AUPRC
- The paper notes PocketMiner's higher CryptoBench-reported performance uses pocket-level
  granularity and is not comparable to these per-residue numbers
- — [UniPocket, PMC13477581](https://pmc.ncbi.nlm.nih.gov/articles/PMC13477581/); [DOI 10.1145/3807503.3819482](https://doi.org/10.1145/3807503.3819482) (read from primary page)

**7. Reference values from the CryptoBench repo's own results table** (for subset bookkeeping):
pLM-NN on CB-full 0.86 AUC / 0.36 AUPRC / 0.93 ACC / 0.05 FPR / 0.48 TPR / 0.39 MCC / 0.92 F1;
pLM-NN on CB-PM 0.88/0.43/0.93/0.04/0.52/0.44/0.93; PocketMiner on CB-PM
0.76/0.19/0.82/0.16/0.51/0.22/0.78; pLM-NN on CB-P2RANK-apo 0.88/0.42/0.93/0.04/0.51/0.43/0.93;
P2Rank on CB-P2RANK-apo 0.81/0.21/0.85/0.14/0.62/0.27/0.81; P2Rank on CB-P2RANK-holo
0.89/0.34/0.85/0.15/0.84/0.38/0.81 — [GitHub: skrhakv/CryptoBench](https://github.com/skrhakv/CryptoBench/) (read from primary page).
**There is no leaderboard in the CryptoBench repository** — only this table from the original paper.

### Inferences
- The "test split size" is reported inconsistently across the literature: 222 structures / 231
  records / 262 chains / 261 chains / 193 proteins / 184 single-chain / 180 proteins. Any SOTA table
  must state which. PAM's repo is the only source I found that reconciles several of these
  conventions explicitly.
- Both PAM and Crypsis beat the ACM-BCB 2025 fine-tuned ESM-2 3B on ROC-AUC, and PAM beats
  Seq2Pocket on pooled ROC-AUC on the matched 184-structure subset (0.906 vs 0.894) while losing
  slightly on AUPRC when Seq2Pocket's 0.475 is compared to PAM's pooled 0.488 — actually PAM is
  higher on both there. This needs direct re-verification because the two numbers come from
  different pages.

### Gaps
- PAM's and Crypsis's publication status is genuinely unknown — both say "manuscript in preparation"
  / give no venue. They may not be citable as peer-reviewed comparators.
- I could not retrieve AUPRC/MCC/F1 for the cryptic-site-benchmark repo's models.
- Seq2Pocket's own paper (Bioinformatics 42(10), btag778, 2026-10-01, DOI 10.1093/bioinformatics/btag778)
  was not opened directly; its 0.894/0.475 figures come from the Crypsis page and search snippets.

## Are there 2026 methods (especially June–December 2026) claiming SOTA on CryptoBench?

### Takeaway
Yes — four, all from Aug–Nov 2026, none in the comparator set: **Kryptix-1**, the **Structural World
Model detector**, the **"detected but not ranked"** coverage/conversion analysis, and **ENSEMBITS v3**.
Crypsis and PAM also appear to be 2026 releases. None of the four preprints could be opened directly
(bioRxiv 403), so their numbers are search-snippet-only.

### Cited Findings
- **Exhaustive Europe PMC enumeration of all records mentioning CryptoBench (15 hits):**
  Seq2Pocket (Bioinformatics, 2026-10-01, 10.1093/bioinformatics/btag778); EmmaEmb (Patterns,
  2026-08-12, 10.1016/j.patter.2026.101635); "The influence of ligands on AlphaFold3 prediction of
  cryptic pockets" (Communications Biology, 2026-07-07, 10.1038/s42003-026-10596-z); "Predicting and
  Decoding Allosteric Binding Sites Using Protein Language Models and Structure-Based Machine
  Learning" (JCTC, 2026-05-06, 10.1021/acs.jctc.6c00427); "Decrypting cryptic pockets with
  physics-based simulations and artificial intelligence" (Curr Opin Struct Biol review, 2026-01-27,
  10.1016/j.sbi.2025.103215); UniPocket (ACM-BCB, 2026-07-28); "Antibacterial Drug Discovery…"
  (CSBJ review, 2026-03-24); CrypTothML (IJMS, 2025-05-14, 10.3390/ijms26104710); CryptoBench
  (Bioinformatics, 2024-12-01); **Kryptix-1** (bioRxiv, 2026-09-24, 10.64898/2026.09.16.752177);
  **"Ability of a Structural World Model to Detect Cryptic Pockets from Apo Structure"** (bioRxiv,
  2026-09-22, 10.64898/2026.09.21.752781); **Lacuna** (bioRxiv, 2026-08-18,
  10.64898/2026.08.14.744956); **"Cryptic binding sites are detected but not ranked: coverage,
  conversion, and the limits of detector consensus"** (bioRxiv, 2026-08-17,
  10.64898/2026.08.11.743381); Seq2Pocket preprint (bioRxiv, 2026-01-31); CryptoBench preprint
  (bioRxiv, 2024-08-21) — [Europe PMC REST query for "CryptoBench"](https://www.ebi.ac.uk/europepmc/webservices/rest/search?query=%22CryptoBench%22&format=json&pageSize=100&resultType=core&sort=P_PDATE_D%20desc) (read from primary API)
- **Kryptix-1** (Varghese, Tiwary, Oswal; Covenant Biosciences; bioRxiv Sept 2026): conformational
  ensemble generation + consensus pocket scoring. Tested on a **10-protein sample from CryptoBench**.
  At **Jaccard index ≥ 0.5, success on 80% of benchmark proteins vs 20% for a matched
  static-structure baseline and ~40–45% for the best prior methods in an independent comparison**.
  Authors describe it as a small pilot, not a fully powered validation — [bioRxiv 10.64898/2026.09.16.752177](https://www.biorxiv.org/content/10.64898/2026.09.16.752177v1); summary via [ScholarBro](https://scholarbro.com/p/317991-kryptix-1-conformational-ensemble-sampling-substantially-improves-cry) (**search-snippet only — bioRxiv 403**)
- **Structural World Model detector** (Shihabi, Taraman, Vaughan; bioRxiv 2026-09-22, v2 2026-09-24;
  original title "A World Model of Molecular Organization Detects Cryptic Pockets from Apo
  Structure", retitled "Ability of a Structural World Model to Detect Cryptic Pockets from Apo
  Structure" on 2026-09-26): reads cryptic pockets from a learned world-model latent of a single apo
  structure, no conformational sampling or external pocket finder. **Top-1 accuracy "as high as
  0.848" and top-5 "exceeding 0.93" on CryptoBench and CryptoBank.** No ROC-AUC, AUPRC, DCC or DCA.
  Comparator = the co-folding engine **OpenDDE**: on 190 held-out targets it recovered 119 sites
  OpenDDE missed vs 2 in the other direction. Authors state the world model "does not inherently
  enhance subsequent docking" — [bioRxiv 10.64898/2026.09.21.752781](https://www.biorxiv.org/content/10.64898/2026.09.21.752781v1); [tracker summary](https://github.com/delalamo/SKM/issues/898) (**mixed: GitHub tracker page read from primary; bioRxiv itself 403**)
- **"Cryptic binding sites are detected but not ranked"** (C. W. Moore; bioRxiv 2026-08-17, v1 and
  v2): argues top-n recovery conflates *coverage* (proposing a candidate at the true site) with
  *conversion* (ranking it into the top 5). **Coverage varies 8 points across tools while conversion
  varies 59%→96%** (v2 reports spans of 14.5 points coverage and 36.7 conversion). **Union of four
  detectors reaches 92.1% coverage; only 7.9% of cryptic sites are invisible to all four** (v2:
  92.2%). **fpocket proposes a qualifying candidate for 74.2% of targets — the highest coverage
  tested — but surfaces one in its top 5 for only 43.8%.** v2 says detector consensus is worth
  nothing at top-5 and 11.8 points at top-20 — [bioRxiv v2](https://www.biorxiv.org/content/10.64898/2026.08.11.743381v2); [summary](https://mail.scholarbro.com/p/429-cryptic-binding-sites-are-detected-but-not-ranked-coverage-conversio) (**search-snippet only — bioRxiv 403**)
- **ENSEMBITS v3 revised 26 Nov 2026** — the most recent arXiv activity I found touching CryptoBench
  — [arXiv:2605.13789](https://arxiv.org/abs/2605.13789) (read from primary)
- **Third-party reproduction, not a new method:** [RXRXwanttobe/cryptic-pocket-benchmark](https://github.com/RXRXwanttobe/cryptic-pocket-benchmark) compares
  P2Rank 2.5.1 default vs Lacuna 1.2.0 learned vs Lacuna 1.2.0 learned+PLM on **100 targets drawn
  from the CryptoBench test fold** and filtered for structure quality, duplicate identity and close
  homology to documented development sets. Top-1/Top-3/Top-5 out of 100: P2Rank 44/61/61; Lacuna
  learned 42/54/62; Lacuna learned+PLM 51/65/69. Recovery = at least one top-k pocket with residue
  IoU ≥ 0.25. PLM vs learned at top-5 +7 points (paired bootstrap 95% CI +2 to +12, Holm-adjusted
  exact McNemar p = 0.03125); PLM vs P2Rank at top-5 +8 points (95% CI −2 to +18, adjusted
  p = 0.16864 — "remains uncertain"). Repo states this is **not** development-blind external
  validation. No venue, MIT licence, 2 commits (read from primary page)
- **Checked and excluded:** [OriDynamics (arXiv:2611.11958, 9 Nov 2026)](https://arxiv.org/abs/2611.11958) — abstract does not mention
  CryptoBench or cryptic pockets (full 29-page text not checked); [Aaryesh-AD/ensemble-pocket-finder](https://github.com/Aaryesh-AD/ensemble-pocket-finder)
  (BioEMU ensembles + graph attention network, May 2026) — does not mention CryptoBench, cites only
  CryptoSite, reports no numerical results, self-described "proof-of-concept" from a Georgia Tech
  course project (both read from primary pages)

### Inferences
- The June–December 2026 window is dominated by *ensemble/world-model* and *evaluation-methodology*
  work rather than new residue-level scorers. The two strongest new residue-level competitors (PAM,
  Crypsis) exist only as code repositories with manuscripts in preparation, which is why they are
  invisible to a literature-only search.
- Because bioRxiv blocked all direct fetches, the Kryptix-1, world-model, "detected but not ranked"
  and Lacuna numbers in these notes are second-hand and should be re-verified by a route that can
  reach bioRxiv (e.g. an authenticated or browser-based fetch).

### Gaps
- Four bioRxiv preprints (Kryptix-1, Structural World Model, "detected but not ranked", Lacuna) could
  not be opened: every bioRxiv URL form I tried (`/vN`, `/vN.full`, `/vN.full.pdf`, ResearchGate
  mirror) returned HTTP 403.
- "The influence of ligands on AlphaFold3 prediction of cryptic pockets" (Comm Biol 2026-07-07),
  "Predicting and Decoding Allosteric Binding Sites…" (JCTC 2026-05-06), CrypTothML (IJMS 2025),
  EmmaEmb (Patterns 2026), and "AI-Based Methods for Cryptic Pocket Detection Are Fast and
  Qualitative Compared to Quantitatively Predictive Simulations" (bioRxiv 10.64898/2026.01.21.700870)
  appear in CryptoBench-mentioning searches but I could not confirm whether any reports CryptoBench
  *metrics* as opposed to merely citing the dataset. Europe PMC's abstracts for these do not mention
  CryptoBench.
- No Papers With Code / formal leaderboard entry for CryptoBench exists as far as I could determine.

## Highest reported pooled residue-level ROC-AUC on the CryptoBench test split

### Takeaway
**PAM, at pooled ROC-AUC 0.903 on CB-full (231 records / 222 structures)** and **0.906 on the
CB-P2RANK-apo 184-single-chain subset** — higher than Seq2Pocket (0.894, 184 single-chain) and
Crypsis (0.892, 222 structures). Caveat: PAM is an unpublished repository.

### Cited Findings
- PAM pooled ROC-AUC **0.903** on CB-full (231 test records, 222 structures, 76,753 residues);
  **0.906** on CB-P2RANK-apo (184 single-chain); 0.895 on the 47-structure multi-chain subset — [PAM repo](https://github.com/Peter650-bot/tabicl_protein_cryptic_sites)
- Next best on a *stated full* split: Crypsis 0.3 hybrid ESM-2 650M, **0.892** [0.874–0.907] on 222
  apo structures (74,046 residues) — [Crypsis](https://github.com/juvenalyosa/crypsis)
- Seq2Pocket as published, **0.894**, but on the **184 single-chain subset only** — [Crypsis cross-comparison table](https://github.com/juvenalyosa/crypsis)
- Škrhák et al. fine-tuned ESM-2 3B: 0.882 pooled on CB-full when rerun from the released checkpoint — [PAM repo](https://github.com/Peter650-bot/tabicl_protein_cryptic_sites)
- CryptoBench's own highest published AUC is **0.89, held by P2Rank on CB-P2RANK-holo** — i.e. using
  *holo* structures, which is not an apo-only prediction setting — [CryptoBench repo](https://github.com/skrhakv/CryptoBench/)
- ESM2-3B last-hidden-layer embeddings, per-entry AUROC 0.828 on the 222-entry test set, reported
  "descriptive only" inside ENSEMBITS — [arXiv:2605.13789](https://arxiv.org/abs/2605.13789)

### Inferences
- Nothing I found exceeds ~0.91 pooled on any CryptoBench test subset. The pooled-vs-per-protein gap
  is consistently ~0.03 ROC-AUC in PAM's tables (pooled higher), so a pooled number should never be
  compared against a per-protein one.
- The claim "SOTA on CryptoBench" is currently ambiguous: on pooled ROC-AUC it is PAM; on AUPRC it
  depends on the subset and convention; on pocket-level top-1 it is UniPocket (99.5%).

### Gaps
- PAM's 0.903/0.906 are from a repository page with no peer-reviewed backing and no stated date; the
  Zenodo DOI (10.5281/zenodo.23882678) was not resolved.
- I could not verify Seq2Pocket's 0.894 against its own Bioinformatics paper.

## Highest reported per-protein macro ROC-AUC and AUPRC on CryptoBench

### Takeaway
**Per-protein (macro-mean) ROC-AUC: PAM, 0.874** on CB-P2RANK-apo (184) and **0.872** on CB-full
(231). **Per-protein AUPRC: PAM, 0.520** on CB-P2RANK-apo and **0.486** on CB-full; PAM also reports
**0.528** on CB-PM (162 structures). A higher-looking number exists — Crypsis's **0.928** — but it is
a *median* per-protein AUC, not a macro mean, so it is not comparable.

### Cited Findings
- PAM per-protein: CB-full 0.872 ROC-AUC / 0.486 AUPRC / 0.398 MCC / 0.926 F1; CB-P2RANK-apo
  **0.874 / 0.520** / 0.426 / 0.930; multi-chain 47 0.866 / 0.353 / 0.288 / 0.906 — [PAM repo](https://github.com/Peter650-bot/tabicl_protein_cryptic_sites)
- PAM in CryptoBench's published units: CB-PM 162 structures **AUPRC 0.528** (vs pLM-NN 0.43,
  PocketMiner 0.19) — the highest AUPRC figure of any kind I found on any CryptoBench subset — [PAM repo](https://github.com/Peter650-bot/tabicl_protein_cryptic_sites)
- Škrhák et al. fine-tuned ESM-2 3B per-protein: CB-full 0.839 / 0.446; CB-P2RANK-apo 0.848 / 0.480;
  multi-chain 0.805 / 0.310 — [PAM repo](https://github.com/Peter650-bot/tabicl_protein_cryptic_sites)
- Crypsis **median** per-protein AUC: 0.928 (0.3 hybrid 650M), 0.932 (0.2.1 hybrid), vs P2Rank 0.832
  and PocketMiner 0.820 — [Crypsis](https://github.com/juvenalyosa/crypsis)
- UniPocket, explicitly macro-averaged across 193 proteins: best ROC-AUC 0.822 (CRY-only), best AP
  0.414 — the highest *peer-reviewed-venue* macro numbers I found — [UniPocket PMC](https://pmc.ncbi.nlm.nih.gov/articles/PMC13477581/)
- ENSEMBITS per-entry best: 0.644 AUROC / 0.165 AP for its own tokens; 0.828 / 0.409 for ESM2-3B
  embeddings on 222 apo test entries — [arXiv:2605.13789](https://arxiv.org/abs/2605.13789)

### Inferences
- UniPocket's 0.822 macro ROC-AUC is well below PAM's 0.872–0.874 and below the ESM2-3B probe's
  0.828 per-entry AUROC in ENSEMBITS, suggesting UniPocket is not the macro-level SOTA even among
  published work — though UniPocket's 193-protein subset and ENSEMBITS's 222-entry subset differ.

### Gaps
- No source reports a per-protein *macro-mean* AUC for Crypsis (only median), so Crypsis cannot be
  placed in the per-protein ranking.
- Per-protein numbers for the cryptic-site-benchmark repo's models are said to be in `results/` but
  were not visible.

## Do any methods report pocket-level metrics (DCC, DCA, Jaccard, success@k) on CryptoBench?

### Takeaway
Yes — six sources report pocket-level metrics, and **Jaccard and IoU-based success@k are the
dominant currencies, not DCC/DCA**. I found **no source reporting DCC or DCA on CryptoBench**.

### Cited Findings
- **UniPocket:** with DBSCAN clustering, **99.5% top-1 hit rate (192/193)**; reports P2Rank at 59.1%
  and fpocket at 42.0%. Reported in the Limitations section — [UniPocket PMC](https://pmc.ncbi.nlm.nih.gov/articles/PMC13477581/)
- **Crypsis:** true site ranked 1st 52%, in top 3 62% (0.3 hybrid 650M), on 222 apo structures — [Crypsis](https://github.com/juvenalyosa/crypsis)
- **Kryptix-1:** **Jaccard index ≥ 0.5 success on 80%** of a 10-protein CryptoBench sample vs 20%
  static baseline, ~40–45% best prior methods — [bioRxiv 10.64898/2026.09.16.752177](https://www.biorxiv.org/content/10.64898/2026.09.16.752177v1) (**search-snippet only**)
- **Structural World Model:** top-1 up to 0.848, top-5 > 0.93 on CryptoBench + CryptoBank, using a
  pocket-level overlap rule — [bioRxiv 10.64898/2026.09.21.752781](https://www.biorxiv.org/content/10.64898/2026.09.21.752781v1) (**search-snippet only**)
- **RXRXwanttobe reproduction:** top-1/3/5 out of 100 filtered CryptoBench test targets at residue
  IoU ≥ 0.25 — P2Rank 44/61/61, Lacuna learned 42/54/62, Lacuna learned+PLM 51/65/69 — [GitHub](https://github.com/RXRXwanttobe/cryptic-pocket-benchmark)
- **"Detected but not ranked":** decomposes success@k into coverage and conversion across four
  detectors; fpocket coverage 74.2% vs top-5 43.8%; four-detector union coverage 92.1% — [bioRxiv v2](https://www.biorxiv.org/content/10.64898/2026.08.11.743381v2) (**search-snippet only**)
- **Lacuna:** zero-dependency default recovers the cryptic site in the top 5 for **59.9%** of
  structures on the CryptoBench designated test fold (a separate figure of **57.8%** is quoted on
  PyPI for lacuna-pockets 1.5.0). The Lacuna release notes also state that **an evaluation-harness
  defect silently reduced the test fold from 222 structures to 180** — a material warning for anyone
  comparing against Lacuna numbers — [Lacuna v1.4.0 release notes](https://github.com/mooreneural/lacuna/releases/tag/v1.4.0); [lacuna-pockets PyPI](https://pypi.org/project/lacuna-pockets/1.5.0/) (**search-snippet only**)

### Inferences
- UniPocket's 99.5% top-1 and Kryptix-1's 80% Jaccard≥0.5 are not comparable: different clustering,
  different overlap thresholds, and Kryptix-1 uses only 10 proteins.
- The absence of DCC/DCA on CryptoBench is itself a finding — CryptoBench's annotations are
  per-residue, so the community has converged on residue-IoU/Jaccard rather than pocket-centre
  distance metrics.

### Gaps
- No DCC or DCA values on CryptoBench were found in any source.

## Papers citing CryptoBench and beating its baseline outside the cryptic-pocket niche

### Takeaway
Yes: **ENSEMBITS** (a general protein-dynamics tokenizer, cs.LG) and the **cryptic-site-benchmark**
repo's ESM-2 model both report CryptoBench ROC-AUC without being cryptic-pocket methods per se, and
**PAM** is a general tabular-foundation-model application. The ESM2-3B "descriptive" probe inside
ENSEMBITS (0.828 per-entry AUROC) is itself above several dedicated predictors.

### Cited Findings
- ENSEMBITS is a general structure/dynamics tokenizer paper (cs.LG, cs.AI, q-bio.BM) that uses
  CryptoBench purely as a representation probe and explicitly disclaims being a predictor; its
  ESM2-3B reference probe reaches 0.828 per-entry AUROC / 0.409 AP on 222 apo test entries — [arXiv:2605.13789](https://arxiv.org/abs/2605.13789)
- PAM applies a general-purpose in-context tabular foundation model (TabICLv2) zero-shot, and beats
  the published fine-tuned ESM-2 3B on every subset and convention it reports — [PAM repo](https://github.com/Peter650-bot/tabicl_protein_cryptic_sites)
- The cryptic-site-benchmark repo's generic ESM-2 model reaches pooled ROC-AUC 0.831 on the
  CryptoBench test split (180 proteins) but only 0.539 on the genuinely cryptic subset, and the repo
  argues cavity detection is *anti-correlated* with cryptic binding sites — [GitHub](https://github.com/pmfran4252-afk/cryptic-site-benchmark)
- A Lacuna release note observes that "CryptoBench's table pools every residue into one curve" while
  its paper does not say so — a methodological criticism of the baseline's own reporting — [Lacuna v1.4.0](https://github.com/mooreneural/lacuna/releases/tag/v1.4.0) (**search-snippet only**)

### Inferences
- The premise's "Algebraic Counting Field (arXiv:2610.00988)" needs a correction: a search result
  states it was evaluated on **halvings of the CryptoBench *training* fold** (ROC-AUC 0.799
  [0.766, 0.830], PR-AUC 0.376 [0.339, 0.411], vs P2Rank 0.793 / 0.358) plus an external set of 57
  apo-holo units (+0.044 mean paired ROC-AUC over P2Rank), **not the designated test split** — [arXiv:2610.00988](https://arxiv.org/html/2610.00988) (**search-snippet only; worth verifying, as it would make this entry non-comparable
  to the rest of the table**)
- Seq2Pocket should be updated in the comparator set from "bioRxiv 2026" to its peer-reviewed form:
  **Bioinformatics 42(10), btag778, 2026-10-01, DOI 10.1093/bioinformatics/btag778** — [Europe PMC](https://www.ebi.ac.uk/europepmc/webservices/rest/search?query=%22CryptoBench%22&format=json&pageSize=100&resultType=core&sort=P_PDATE_D%20desc)

### Gaps
- Whether EmmaEmb (Patterns 2026), the AlphaFold3-ligands paper (Comm Biol 2026), the allosteric-site
  JCTC 2026 paper, or CrypTothML (IJMS 2025) report CryptoBench metrics is unresolved — their Europe
  PMC abstracts do not mention CryptoBench, and I did not open their full texts.
- I did not search Google Scholar's citation list for the CryptoBench or PocketMiner papers directly
  (no accessible interface), so the enumeration rests on Europe PMC plus targeted web search; a
  Scholar citation sweep could surface further non-indexed preprints.
