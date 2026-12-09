# Verification of claimed cryptic-pocket benchmark numbers against original sources

Verification performed 2026-12-08. Every number below was read from the source named in its citation,
except where explicitly marked UNVERIFIABLE. bioRxiv (www.biorxiv.org) returned HTTP 403 to every
automated fetch attempted, so bioRxiv-hosted full texts were reached only where a journal or PMC
mirror existed.

## Q1. Is each claimed number accurate as transcribed?

### Takeaway
Six of the eight items check out as transcribed (CryptoBench, UniPocket, Algebraic Counting Field,
PocketMiner's 0.87, Seq2Pocket's metric values, and all eight cryptic-site-benchmark values). One is
materially mis-attributed (ProMoSite: 0.91/0.84 are on the full PocketMiner test set, not a 19-pair
subset). One is wholly unverifiable (AE-PocketMiner). Two carry caveats about *where* the number
comes from rather than *what* it is (Seq2Pocket's version, PocketMiner's "35").

### Cited Findings

**1. Seq2Pocket — metric values CORRECT; version read is the journal article, not bioRxiv v2**
- Seq2Pocket on the CryptoBench test set: ROC-AUC **0.894**, PR-AUC **0.475**, MCC **0.460** — matches the claim exactly — [Seq2Pocket, Bioinformatics 42(10) btag778, PMC13712190](https://pmc.ncbi.nlm.nih.gov/articles/PMC13712190/)
- Without the smoothing step: MCC **0.473** (ROC-AUC and PR-AUC unchanged at 0.894 / 0.475); the paper states smoothing "modestly" lowers residue-level MCC while improving pocket-level metrics — matches the claim — [same](https://pmc.ncbi.nlm.nih.gov/articles/PMC13712190/)
- CryptoBench baseline row in Seq2Pocket's table: ROC-AUC **0.871**, PR-AUC **0.382**, MCC **0.395** — matches the claimed values — [same](https://pmc.ncbi.nlm.nih.gov/articles/PMC13712190/)
- Test set: **184 structures, 55,572 residues, 3,158 binding residues = 5.68% positive, 213 pockets**; binding sites spanning multiple chains were excluded; apo structures only — matches the claim exactly — [same](https://pmc.ncbi.nlm.nih.gov/articles/PMC13712190/)
- Pocket-level (Table 3) for completeness: Seq2Pocket DCC_top-N 70.4%, DCC_top-(N+2) 75.6%, DCC_MAX 76.5%, RRO 51.8%; without smoothing 68.1 / 73.7 / 73.7 / 50.4; baseline 61.9 / 73.0 / 75.4 / 41.6 — [same](https://pmc.ncbi.nlm.nih.gov/articles/PMC13712190/)
- **Version caveat:** the claim cites bioRxiv v2 at `10.64898/2026.01.28.702257`. That DOI is real (bioRxiv/openRxiv, **posted 2026-01-31**, group-title "Bioinformatics") but the site refused all fetches — [Crossref record](https://api.crossref.org/works/10.64898/2026.01.28.702257). The preprint has since been **superseded by a peer-reviewed journal version**: *Bioinformatics* 42(10):btag778, published **2026-10-16** (received 2026-05-11, revised 2026-09-10, accepted 2026-10-05), PMID 42886502 / PMC13712190. All numbers above were read from that journal version. They are identical to the claimed values, which suggests the preprint and journal numbers agree, but I could not confirm the preprint v2 table directly — [Europe PMC](https://www.ebi.ac.uk/europepmc/webservices/rest/search?query=Seq2Pocket&format=json)
- **Attribution caveat on the baseline row:** the claim describes 0.871/0.382/0.395 as "Seq2Pocket's *re-evaluation* of the CryptoBench baseline." The paper labels that row "CryptoBench baseline (Škrhák et al. 2025)," i.e. presented as the prior work's numbers rather than explicitly as a re-run. They cannot literally be CryptoBench's published numbers, which are 0.86/0.36/0.39 on 222 structures (see item 2), so the row must have been recomputed on Seq2Pocket's 184-chain subset — but the paper does not say so in the table label I was able to read — [Seq2Pocket](https://pmc.ncbi.nlm.nih.gov/articles/PMC13712190/); [CryptoBench Table 5](https://pmc.ncbi.nlm.nih.gov/articles/PMC11725321/)

**2. CryptoBench — all four baseline rows CORRECT**
- Table 5, read in both the journal article and the repository README:

| Method | Dataset | ROC-AUC | PR-AUC | MCC | Claim |
|---|---|---|---|---|---|
| pLM-NN | CB-full | 0.86 | 0.36 | 0.39 | CORRECT |
| P2RANK | CB-P2RANK-apo | 0.81 | 0.21 | 0.27 | CORRECT |
| P2RANK | CB-P2RANK-holo | 0.89 | 0.34 | 0.38 | CORRECT |
| PocketMiner | CB-PM | 0.76 | 0.19 | 0.22 | CORRECT |
| pLM-NN | CB-PM | 0.88 | 0.43 | 0.44 | (not claimed) |
| pLM-NN | CB-P2RANK-apo | 0.88 | 0.42 | 0.43 | (not claimed) |

  — [CryptoBench, PMC11725321](https://pmc.ncbi.nlm.nih.gov/articles/PMC11725321/); [skrhakv/CryptoBench README](https://github.com/skrhakv/CryptoBench/)
- The **60 unscorable structures** claim is CORRECT and decomposes as **22 structures with prediction errors + 38 multi-chain structures**; the paper calls this more than a quarter of the test set (60/222 ≈ 27%) — [CryptoBench](https://pmc.ncbi.nlm.nih.gov/articles/PMC11725321/)
- Citation-year note: the paper is *Bioinformatics*, DOI 10.1093/bioinformatics/btae745, **published online 2024-12-18** (2025 issue), so "Bioinformatics 2025" is an issue-year citation, not an error of substance — [Crossref](https://api.crossref.org/works/10.1093/bioinformatics/btae745)

**3. UniPocket — CORRECT, and the AUC is genuinely macro-averaged**
- UniPocket (CRY head, full multitask model): ROC-AUC **0.816**, AP **0.410**, EF@5% 6.294, on the CryptoBench cryptic test set — matches the claim — [UniPocket, PMC13477581](https://pmc.ncbi.nlm.nih.gov/articles/PMC13477581/)
- Test set: "the held-out test split retains **193** of the official 222 test proteins" — matches the claim — [same](https://pmc.ncbi.nlm.nih.gov/articles/PMC13477581/)
- **Macro-averaging confirmed by direct quote:** "All metrics are computed at the residue level and macro-averaged across proteins." So ROC-AUC is per-protein then averaged, *not* pooled over residues — [same](https://pmc.ncbi.nlm.nih.gov/articles/PMC13477581/)
- Terminology note: the paper reports **average precision (AP)**, never the strings "AUPRC" or "PR-AUC". 0.410 is an AP value. (AP and PR-AUC are usually interchangeable but computed differently in some libraries.) — [same](https://pmc.ncbi.nlm.nih.gov/articles/PMC13477581/)
- Full baseline table for context: PocketMiner (raw) 0.499 / 0.091 / 0.945; PM-emb 0.664 / 0.189 / 2.896; PM-emb+geo 0.732 / 0.276 / 4.235; Geo-only 0.718 / 0.262 / 4.033; UniPocket (CRY-only ablation) **0.822 / 0.414 / 6.403** — [same](https://pmc.ncbi.nlm.nih.gov/articles/PMC13477581/)
- Internal inconsistency worth flagging: the significance-testing section cites P2Rank at 0.618 on the cryptic test set, but the same 0.618 appears in Table 2 only under the LIG task — [same](https://pmc.ncbi.nlm.nih.gov/articles/PMC13477581/)
- Venue/date: ACM BCB '26 (Proceedings of the 17th ACM Int. Conf. on Bioinformatics, Computational Biology and Health Informatics), DOI 10.1145/3807503.3819482, published 2026-06-30 / final edited form 2026-07-28; PMID 42605276. The ACM Digital Library page itself returned HTTP 403; metrics were read from the PMC author manuscript — [Crossref](https://api.crossref.org/works/10.1145/3807503.3819482)

**4. Algebraic Counting Field (ACF) — all eight numbers CORRECT**
- Verbatim from the paper's Results: "The counting field reached ROC-AUC **0.799** [0.766, 0.830], PR-AUC **0.376** [0.339, 0.411], MCC **0.304** [0.270, 0.338], and F1 **0.333** [0.301, 0.365] on the official fold. **P2Rank** reached **0.793, 0.358, 0.285, and 0.302**, respectively." Table 2 labels the baseline "P2Rank 2.5.1" — [arXiv:2610.00988v1](https://arxiv.org/pdf/2610.00988)
- Units scored: **192** single-chain units drawn from 190 PDB entries; 38 multi-chain cases plus 1 chain unavailable in legacy PDB format were excluded. Table 1 frozen partitions: training fold 770 units / 234,838 residues; fit half 386 / 118,716; selection half 384 / 116,122; official test subset 192 — [same](https://arxiv.org/pdf/2610.00988)
- Macro-averaging: "Metrics are computed **per unit and averaged across units**." MCC/F1 use method-specific calls (ACF: top 9% of residues; P2Rank: native pockets) — [same](https://arxiv.org/pdf/2610.00988)
- PSB acceptance CORRECT: "Accepted for publication in Pacific Symposium on Biocomputing (PSB) 2027" appears on the paper's first page — [same](https://arxiv.org/pdf/2610.00988)
- Version: arXiv:2610.00988**v1**, DOI 10.48550/arXiv.2610.00988, PDF XMP date **2026-10-02**, CC BY 4.0. No v2 found — [same](https://arxiv.org/pdf/2610.00988)
- Valuable cross-reference: on the *same* 192 units, ACF reports reconstructed baselines **pLM-NN ROC-AUC 0.8235** and **PocketMiner ROC-AUC 0.7523**, plus "rigid geometry" 0.665 / 0.276 / 0.239 / 0.287. ACF is below pLM-NN (difference −0.0243 [−0.0465, −0.0033], lower on 111/192 chains) and the ACF−P2Rank difference is unresolved (+0.0058 [−0.0168, +0.0276], p = 0.598) — [same](https://arxiv.org/pdf/2610.00988)
- External sets, for context: Set A, 57 apo–holo units, ACF mean ROC-AUC 0.8411, +0.0443 over P2Rank (adjusted 95% CI [+0.0102, +0.0792]), ahead on 42/57; Sets B+C, 45 cryo-EM units, expanded ACF 0.7980 vs deployed 0.7917, P2Rank 0.7523, PocketMiner 0.7136, pLM-NN 0.8672 — [same](https://arxiv.org/pdf/2610.00988)

**5. PocketMiner — 0.87 CORRECT; the "35 proteins" needs a caveat**
- ROC-AUC **0.87** on the held-out test set, confirmed — [PocketMiner, Nat Commun 2023, PMC9977097](https://pmc.ncbi.nlm.nih.gov/articles/PMC9977097/)
- Test set composition: **24 apo structures that form ligand-binding cryptic pockets + 4 hyper-rigid proteins + 7 extensively screened proteins = 35**. The paper never states the total "35" for the test set; 35 is the sum of the three groups — [same](https://pmc.ncbi.nlm.nih.gov/articles/PMC9977097/)
- **Trap:** the number "35 proteins" that *does* appear in the Discussion refers to the **training set**, not the test set. Secondary sources also describe PocketMiner as tested on "39 cryptic pocket examples from the PDB," a third figure — [PocketMiner](https://pmc.ncbi.nlm.nih.gov/articles/PMC9977097/); [Folding@home summary](https://foldingathome.org/news/ai-for-cryptic-pockets)
- Verdict: 0.87 is CORRECT; "test set of 35 proteins" is defensible as a sum but is not a figure the paper itself prints, and should be written as "24 + 4 + 7 = 35".

**6. ProMoSite — INCORRECT as transcribed (right numbers, wrong test set)**
- The paper is "Sequence-based drug-target binding site pre-training enables cryptic pocket detection and improves binding affinity and kinetics prediction," *J Cheminform* 2026 May 20;18:93, doi 10.1186/s13321-026-01227-0 (received 2025-02-04, accepted 2026-05-09; bioRxiv preprint 2026-05-18) — [PMC13371367](https://pmc.ncbi.nlm.nih.gov/articles/PMC13371367/)
- Cryptic-site result: ROC-AUC **0.91 ± 0.01**, PR-AUC **0.84 ± 0.01**, on the **full PocketMiner test set**, described as "38 protein–ligand binding pairs or rigid proteins." The paper states: "For comparison with baselines that predict residue-level probabilities, we use the **full** PocketMiner test set." — [same](https://pmc.ncbi.nlm.nih.gov/articles/PMC13371367/)
- The 19-pair subset is a *different* analysis: "This subset comprises **19** protein–ligand pairs," filtered by NeuralPLexer and used for the DCA success-rate comparison (Fig. 3b), where ProMoSite reaches 78.9% at 4.0 Å. **No AUC or PR-AUC is reported for the 19-pair subset.** — [same](https://pmc.ncbi.nlm.nih.gov/articles/PMC13371367/)
- Other reported values, for context: COACH420 (Mlig) ROC-AUC 0.933 ± 0.001 / PR-AUC 0.530 ± 0.003 on 291 proteins and 359 ligands; HOLO4K (Mlig) 0.926 ± 0.001 / 0.516 ± 0.009 on 3,413 proteins and 4,288 ligands; MISBD non-covalent-interaction test set 4,778 pairs (numeric AUCs only in Fig. 2e) — [same](https://pmc.ncbi.nlm.nih.gov/articles/PMC13371367/)
- Verdict: the values 0.91 / 0.84 are CORRECT but the **test-set attribution is wrong** — they belong to the full ~38-item PocketMiner test set, not a 19-pair filtered subset. Note also that 0.84 PR-AUC reflects that test set's unusually high positive rate, so it is not comparable to CryptoBench PR-AUCs of 0.36–0.48.

**7. AE-PocketMiner — UNVERIFIABLE (high-priority gap remains open)**
- The preprint exists and is correctly identified: "AE-PocketMiner Uses Attention to Simultaneously Predict Cryptic Pockets and Their Allosteric Coupling," bioRxiv **v1 posted 2026-05-23**, DOI 10.64898/2026.05.21.726899, group-title "Biophysics," funded by NIH NIGMS R35GM152085 and NSF MCB 2218156; PMID 42239053 — [Crossref](https://api.crossref.org/works/10.64898/2026.05.21.726899); [Europe PMC PPR1237662](https://www.ebi.ac.uk/europepmc/webservices/rest/search?query=%22AE-PocketMiner%22&format=json)
- Abstract read in full. It contains **no quantitative metrics at all** — only "outperforms past methods for identifying cryptic pockets and recapitulates known allosteric interactions" — [PMC13228627](https://pmc.ncbi.nlm.nih.gov/articles/PMC13228627/)
- PMC13228627 holds the abstract only: "the full text is not available in PMC"; Europe PMC has no full text (`inEPMC: N`); no journal version exists as of 2026-12-08. Every bioRxiv URL (`v1.full`, `v1.full-text`, `v1.full.pdf`) and `europepmc.org/article/PPR/PPR1237662` returned **HTTP 403 Forbidden** — [PMC13228627](https://pmc.ncbi.nlm.nih.gov/articles/PMC13228627/)
- **Low-confidence, NOT directly read by me:** a search-engine extract of the bioRxiv full text surfaced a fragment reading "ROC curve (PocketMiner: 0.53; AE-PocketMiner: 0.64)" with residues "labeled cryptic using the CryptoBank mean site score," and a main-text Table 1 figure of **recall 76.0% for AE-PocketMiner vs 56.7% for PocketMiner**. The paper's own text says the ROC-AUC and PR-AUC comparison lives in **Figure S2** and only asserts the direction of the effect. The fragment does not state these are AUC values and the surrounding text was truncated — treat as unconfirmed — [search extract of biorxiv.org/content/10.64898/2026.05.21.726899v1.full](https://www.biorxiv.org/content/10.64898/2026.05.21.726899v1.full)
- Verdict: **UNVERIFIABLE.** Reason: bioRxiv blocks automated retrieval and no mirror carries the results section. The headline AUC comparison is in a supplementary figure, so even a successful main-PDF fetch may not settle it — the supplement PDF would be needed. Recommended next step: a human opens the bioRxiv page and copies Table 1 and Figure S2.
- Also worth noting: the method's evaluation appears to be on **CryptoBank**, not CryptoBench or the PocketMiner holdout, which would make it non-comparable to every other item in this list. Code at [bowman-lab/ae-pocketminer](https://github.com/bowman-lab/ae-pocketminer).

**8. cryptic-site-benchmark — all eight values CORRECT and exactly reproducible**
- Source files: `results/topk_cryptic.json` (three models) and `results/topk_p2rank.json`, each containing **17** proteins (UniProt accessions). The claimed 16-protein means reproduce exactly when **P09889 is excluded**; I verified this independently for all four models and all three metrics, so the exclusion is confirmed by arithmetic rather than assumed — [topk_cryptic.json](https://raw.githubusercontent.com/pmfran4252-afk/cryptic-site-benchmark/main/results/topk_cryptic.json); [topk_p2rank.json](https://raw.githubusercontent.com/pmfran4252-afk/cryptic-site-benchmark/main/results/topk_p2rank.json)

| Model | Claimed AUC | Recomputed (16, excl. P09889) | Claimed P@20 | Recomputed | Claimed R@20 | Recomputed |
|---|---|---|---|---|---|---|
| ESM-free ("this work") | 0.643 | 0.6429 | 0.184 | 0.1844 | 0.295 | 0.2950 |
| P2Rank | 0.608 | 0.6075 | 0.084 | 0.0844 | 0.127 | 0.1275 |
| ESM-based (CryptoBench-style) | 0.528 | 0.5280 | 0.134 | 0.1344 | 0.197 | 0.1975 |
| Interpretable cavity-feature | 0.503 | 0.5032 | 0.100 | 0.1000 | 0.151 | 0.1515 |

- Means over all **17** proteins instead would be: ESM-free 0.632, P2Rank 0.616, ESM-based 0.539, cavity 0.514. So the 16-vs-17 choice moves the headline ESM-free-over-P2Rank gap from +0.016 to +0.035 — the reported ranking depends on dropping P09889, a protein on which P2Rank scores 0.754 and the ESM-free model only 0.465 — [derived from the two JSON files above](https://github.com/pmfran4252-afk/cryptic-site-benchmark/tree/main/results)
- **The "P2Rank 2.5" version label is NOT verifiable from the data file:** `topk_p2rank.json` contains no method name or version string; the repository README does not state a P2Rank version either. The value 0.608 is correct for whatever produced that file — [topk_p2rank.json](https://raw.githubusercontent.com/pmfran4252-afk/cryptic-site-benchmark/main/results/topk_p2rank.json)
- Repository contents per README: a 2,401-pair screened benchmark (99 cryptic, 1,635 pre-formed) plus the CryptoBench test split relabelled (**17 cryptic, 111 pre-formed, 52 neither**), per-protein pocket distances, and `results/` tables. Feature code and trained models are **not** included — [README](https://github.com/pmfran4252-afk/cryptic-site-benchmark)
- **How "strictly cryptic" is defined:** the README's crypticity rule is **"cryptic" = at most 30 apo pocket voxels within 4 Å of the site residues AND at least 30 holo voxels within 4 Å of the ligand**; **"pre-formed" = apo ≥ 60 and holo ≥ 30**. Pairs meeting neither rule fall in a "neither" buffer class. The README frames this as the core argument: cryptic sites are ~2.5% of apo/holo pairs, common cohorts over-select already-open pockets, and pooled metrics therefore mostly measure performance on pre-formed sites — [README](https://github.com/pmfran4252-afk/cryptic-site-benchmark)
- **The README never defines a 16-protein "strictly cryptic" subset.** It states 17 cryptic proteins for the relabelled CryptoBench test split (consistent with the 17 rows in the JSONs) and separately mentions "8 of 16 CryptoBench cryptic sites" lying within 8 Å of the largest pocket. The 16-vs-17 discrepancy is not reconciled anywhere on the page — [README](https://github.com/pmfran4252-afk/cryptic-site-benchmark)
- README prose figures (labels not given, likely pooled AUC): ESM-2 model 0.831 pooled / 0.539 cryptic; cavity-feature model 0.801 pooled / 0.514 cryptic; cavity-based method 0.675 on cryptic sites near a pocket, 0.520 on the rest. Note 0.539 and 0.514 are the **17-protein** cryptic means, not the 16-protein ones used in the claims — [README](https://github.com/pmfran4252-afk/cryptic-site-benchmark)

### Inferences
- Seq2Pocket's "CryptoBench baseline" row (0.871/0.382/0.395) must be a recomputation on Seq2Pocket's own 184-chain, single-chain-only subset, because CryptoBench's published CB-full values are 0.86/0.36/0.39 on 222 structures. The claim's framing as a "re-evaluation" is therefore substantively right even though the table label credits the original study.
- The 16-protein subset in cryptic-site-benchmark is the 17-protein cryptic set minus P09889. Because dropping that single protein widens the paper's headline margin, this exclusion should be stated explicitly in any write-up that quotes 0.643 vs 0.608.
- ProMoSite's PR-AUC of 0.84 is far above every CryptoBench PR-AUC (0.19–0.48) almost certainly because the PocketMiner test set's positive rate is much higher than CryptoBench's 5.68%, not because the method is twice as good.

### Gaps
- AE-PocketMiner's ROC-AUC / AUPRC values and its margin over PocketMiner. bioRxiv 403s all automated fetches; PMC and Europe PMC carry abstract only; no journal version; the key comparison is in supplementary Figure S2.
- Seq2Pocket bioRxiv **v2** table values specifically (journal version read instead; values match the claims).
- UniPocket's text as published by ACM (dl.acm.org returned 403); read from the PMC author manuscript, which may differ in pagination from the ACM version of record.

## Q2. Do the sources share a label definition and positive rate?

### Takeaway
No. Three distinct label regimes are in play, and only Seq2Pocket, UniPocket and ACF share one (CryptoBench's union-of-pockets labels). PocketMiner/ProMoSite and the cryptic-site-benchmark use incompatible definitions, so their numbers must never be placed in the same column as CryptoBench-derived numbers.

### Cited Findings
- **CryptoBench (shared by items 1, 2, 3, 4):** labels are built by **merging all available cryptic pockets for a structure** — a residue is positive if it belongs to *any* cryptic pocket across *all* holo partners. Labels are binary and only observed residues are scored. This is the union-of-pockets definition — [CryptoBench](https://pmc.ncbi.nlm.nih.gov/articles/PMC11725321/)
- CryptoBench does **not** report a test-set positive rate. Its whole-dataset Table 2 averages (16.60 binding vs 290.34 observed residues per protein, ≈5.7%) mix whole-protein and observed-residue denominators and cover the full dataset, so they are not a clean test-set rate. The paper only says binding residues are "on average less than 5% of all residues" — [CryptoBench](https://pmc.ncbi.nlm.nih.gov/articles/PMC11725321/)
- **Seq2Pocket** gives the only hard positive rate on a CryptoBench-derived test set: **3,158 / 55,572 = 5.68%** over 184 structures, after excluding multi-chain binding sites — [Seq2Pocket](https://pmc.ncbi.nlm.nih.gov/articles/PMC13712190/)
- **UniPocket** uses "CryptoBench's binary per-residue labels **without modification**" and does not report a cryptic positive rate. Its separate ligand task uses a different rule: "A residue is labeled positive if any heavy atom falls within 5.0 Å of any ligand heavy atom" — [UniPocket](https://pmc.ncbi.nlm.nih.gov/articles/PMC13477581/)
- **ACF** uses the official CryptoBench apo split with MMseqs2 10%-identity-disjoint partitions, SHA-256-verified coordinates, and a runtime guard rejecting non-solvent heteroatoms so ligand coordinates cannot leak into receptor-only predictions. It does not print a positive rate; the residue column for the 192-unit test subset is given as "—" in Table 1 — [ACF](https://arxiv.org/pdf/2610.00988)
- **PocketMiner** labels residues by participation in simulated cryptic-pocket opening (a different, simulation-derived definition), on a test set of 24 cryptic-pocket apo structures + 4 hyper-rigid + 7 extensively screened proteins. **ProMoSite** inherits this test set — [PocketMiner](https://pmc.ncbi.nlm.nih.gov/articles/PMC9977097/); [ProMoSite](https://pmc.ncbi.nlm.nih.gov/articles/PMC13371367/)
- **cryptic-site-benchmark** uses a **voxel-counting** definition entirely its own (apo ≤ 30 voxels within 4 Å of site residues, holo ≥ 30 voxels within 4 Å of ligand), which is a *pair-level crypticity screen* layered on top of CryptoBench, not a residue-label rule — [README](https://github.com/pmfran4252-afk/cryptic-site-benchmark)
- **Averaging also differs**, which matters as much as labels: UniPocket and ACF are explicitly **macro-averaged per protein/unit** — [UniPocket](https://pmc.ncbi.nlm.nih.gov/articles/PMC13477581/); [ACF](https://arxiv.org/pdf/2610.00988) — whereas Seq2Pocket's 0.894 is described in the claim as **pooled** residue-level, and the CryptoBench baseline table does not state its averaging scheme. A pooled AUC and a macro AUC on the same predictions routinely differ by several points.

### Inferences
- The single sharpest non-comparability in this set is Seq2Pocket's pooled 0.894 against UniPocket's macro 0.816 and ACF's macro 0.799. Those are not three measurements of the same quantity, and the ~0.08–0.10 spread is plausibly an averaging artefact rather than a capability difference. ACF's own reconstruction of pLM-NN at macro 0.8235 on 192 units is the better anchor for what a CryptoBench-style pLM baseline scores under macro-averaging.
- ProMoSite's and PocketMiner's numbers cannot be compared to any CryptoBench number at all: different labels, different structures, different positive rate.

### Gaps
- No source states the CryptoBench test-set positive rate under the official (multi-chain-inclusive) 222-structure definition; only Seq2Pocket's 184-structure subset figure of 5.68% is available.
- Seq2Pocket's averaging scheme (pooled vs macro) was not something I could confirm in the text I read; the claim asserts "pooled" but I did not find a sentence stating it.

## Q3. How many chains / proteins / residues did each source score?

### Takeaway
Five different test-set sizes are derived from the same CryptoBench test split — 222, 193, 192, 184, and ~162 — plus two unrelated sets (PocketMiner's 35 and the 16/17-protein cryptic subset). Any table that lists these side by side without the denominators is misleading.

### Cited Findings
- **CryptoBench CB-full: 222 apo structures.** CB-PM = 222 − 60 unscorable ≈ **162** (paper does not print the figure; 60 = 22 prediction errors + 38 multi-chain). CB-P2RANK-apo (single-chain apo subset) and CB-P2RANK-holo (one holo per apo, chosen by largest pocket RMSD) sizes are **not stated**. No chain counts are given for any subset. Whole dataset: 1,107 structures with predefined CV splits — [CryptoBench](https://pmc.ncbi.nlm.nih.gov/articles/PMC11725321/)
- **UniPocket: 193 proteins** — "the held-out test split retains 193 of the official 222 test proteins"; 975 of the 1,107 structures had embeddings and were retained overall — [UniPocket](https://pmc.ncbi.nlm.nih.gov/articles/PMC13477581/)
- **ACF: 192 single-chain units from 190 PDB entries** (unit = PDB entry–chain pair); 38 multi-chain cases + 1 chain not retrievable in legacy PDB format excluded. Residue count for the test subset is not reported. Training fold 770 units / 234,838 residues; fit half 386 / 118,716; selection half 384 / 116,122 — [ACF](https://arxiv.org/pdf/2610.00988)
- **Seq2Pocket: 184 structures, 55,572 residues, 3,158 positives (5.68%), 213 pockets**, multi-chain binding sites excluded, apo only — [Seq2Pocket](https://pmc.ncbi.nlm.nih.gov/articles/PMC13712190/)
- **PocketMiner: 35 proteins** = 24 apo with ligand-binding cryptic pockets + 4 hyper-rigid + 7 extensively screened (total not printed in the paper) — [PocketMiner](https://pmc.ncbi.nlm.nih.gov/articles/PMC9977097/)
- **ProMoSite:** full PocketMiner test set described as **"38 protein–ligand binding pairs or rigid proteins"** (the paper does not split pairs from rigid proteins); the NeuralPLexer-filtered DCA subset is **19 pairs**. Other sets: COACH420 291 proteins / 359 ligands; HOLO4K 3,413 proteins / 4,288 ligands; MISBD 4,778 pairs — [ProMoSite](https://pmc.ncbi.nlm.nih.gov/articles/PMC13371367/)
- **cryptic-site-benchmark: 17 proteins** in the results JSONs; the claimed figures are means over **16** of them (P09889 excluded). Relabelled CryptoBench test split: 17 cryptic / 111 pre-formed / 52 neither = 180 classified. Screened benchmark: 2,401 pairs (99 cryptic, 1,635 pre-formed) — [README](https://github.com/pmfran4252-afk/cryptic-site-benchmark); [topk_cryptic.json](https://raw.githubusercontent.com/pmfran4252-afk/cryptic-site-benchmark/main/results/topk_cryptic.json)
- **ACF external sets** (different universes again): Set A 57 apo–holo units / 905 positive residues, one unit per UniRef50 cluster, no cluster shared with either CryptoBench partition; Sets B+C 45 scorable single-particle cryo-EM apo–holo units (1 prespecified unit excluded before scoring; P2Rank abstained on 1 Set A unit) — [ACF](https://arxiv.org/pdf/2610.00988)

### Inferences
- 222 − 193 = 29 and 222 − 192 = 30: UniPocket and ACF drop almost exactly the same number of test proteins (both citing multi-chain/retrieval problems), so their denominators are close enough that their macro numbers are roughly comparable to each other. Seq2Pocket's 184 is a further 8–9 structures smaller.
- Because CryptoBench never publishes per-subset counts for CB-PM, CB-P2RANK-apo and CB-P2RANK-holo, the 0.81 / 0.89 / 0.76 rows in its Table 5 cannot be checked for comparability against each other, let alone against downstream papers. CB-PM ≈ 162 is subtraction, not a published number.

### Gaps
- Exact sizes of CB-PM, CB-P2RANK-apo and CB-P2RANK-holo (not published; only CB-PM is derivable by subtraction).
- Residue counts for the ACF 192-unit test subset and the UniPocket 193-protein test set (neither paper reports them).
- Whether ProMoSite's "38" counts 38 structures or 38 pairs, and how it relates to PocketMiner's 24 + 4 + 7 = 35.
