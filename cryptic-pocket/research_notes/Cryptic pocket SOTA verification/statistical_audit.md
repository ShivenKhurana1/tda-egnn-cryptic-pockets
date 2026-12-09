# Methodological standards for claiming state-of-the-art across non-identical test sets (protein binding-site prediction)

All numerical estimates below were computed by the researcher from the figures supplied in the
assignment (182 chains / 54,992 residues / 5.70% positive; 184 chains / 55,572 residues / 5.68%
positive; AUC 0.914 vs 0.894; 16-protein subset with per-protein AUC 0.658 / 0.643 / 0.608 and
paired p = 0.82 / 0.43). The formulas are standard and cited; the arithmetic is reproducible and is
labelled as **own calculation** throughout so the report-writer can distinguish it from literature.

---

## Q1. What is the accepted standard for claiming state-of-the-art in computational biology, and is a near-identical-but-not-identical split acceptable?

### Takeaway
The field's written guidelines are unambiguous that comparisons should be on the *same* data with
*transparent* handling of method failures, and the dominant explicit critique is of the
"self-assessment trap" — developer-run comparisons that systematically favour the new method.
In practice, however, published binding-site papers (CryptoBench itself included) routinely compare
across method-defined subsets with no confidence intervals and no significance tests, so the gap
between the stated norm and the enforced norm is large. Reporting on a non-identical split is
*common* but is only *defensible* when the mismatch is disclosed, quantified, and the headline claim
is hedged accordingly.

### Cited Findings
- Mangul et al. name the core failure mode directly: "An unsystematic assessment practice can lead to biases in published results," which the paper calls the self-assessment trap — [Systematic benchmarking of omics computational tools, Nat Commun 2019](https://pmc.ncbi.nlm.nih.gov/articles/PMC6437167)
- The same paper warns against single-winner framing: "A benchmarking study can rarely identify a single winner according to all evaluation metrics," and that "selecting the best tool a priori is risky"; it recommends reporting multiple Pareto-efficient methods — [Nat Commun 2019](https://pmc.ncbi.nlm.nih.gov/articles/PMC6437167)
- It recommends documenting method failures rather than silently dropping them: "We suggest documenting such cases in log files" — [Nat Commun 2019](https://pmc.ncbi.nlm.nih.gov/articles/PMC6437167)
- Weber et al.'s benchmarking guidelines flag as a named pitfall extensive parameter tuning for the authors' own method while competing methods are run at defaults, and flag subjectivity in dataset and metric choice as a validity threat — [Essential guidelines for computational method benchmarking, Genome Biology 2019 (arXiv preprint)](https://arxiv.org/pdf/1812.00661)
- "Neutral" benchmarking studies, performed independently of method development, are argued to be especially valuable because developer-run comparisons carry a perceived bias — [arXiv:1812.00661](https://arxiv.org/pdf/1812.00661)
- A Nature Reviews Genetics review of omics benchmarking catalogues common oversights and notes that meaningful benchmark data generation and proper performance evaluation remain challenging — [Nat Rev Genet 2023](https://www.nature.com/articles/s41576-023-00679-6.pdf)
- **CryptoBench's own paper sets a low bar and admits it.** Its test set is 222 apo structures; PocketMiner could not be evaluated on 60 of the 222 (22 prediction errors, 38 multi-chain structures), "more than a quarter of the entire test set." The authors therefore report on method-defined subsets (CB-full, CB-PM, CB-P2RANK-apo, CB-P2RANK-holo). Reported AUCs: pLM-NN 0.86 (CB-full) / 0.88 (CB-PM) / 0.88 (CB-P2RANK-apo); PocketMiner 0.76 (CB-PM); P2Rank 0.81 (CB-P2RANK-apo) / 0.89 (CB-P2RANK-holo). **No confidence intervals, no variance estimates and no significance tests are reported for these numbers.** The authors also state "we did not control for possible data leakage" and note that three PocketMiner training apo structures have >95% sequence similarity to CryptoBench test structures — [CryptoBench, Bioinformatics 2024 (btae745)](https://pmc.ncbi.nlm.nih.gov/articles/PMC11725321/)
- CryptoBench emphasises AUC and AUPRC precisely because threshold-dependent metrics were not comparable across methods (thresholds 0.95 for pLM-NN, 0.7 for PocketMiner, P2Rank's built-in binary output) — [CryptoBench](https://pmc.ncbi.nlm.nih.gov/articles/PMC11725321/)
- The largest neutral binding-site benchmark to date ran every method itself ("All methods were executed with default parameters"), reported failures by name ("VN-EGNN failed with an error for PDB: 6BCU chain: A"), tabulated coverage gaps (IF-SitePred returned pockets for only 74.8% of chains), stated plainly that "Not all methods predict pockets on all the chains," quantified train/test overlap against its own dataset (e.g. sc-PDB FULL at 9.7%), reported 95% confidence intervals as error bars, and reported both significant and non-significant effects (e.g. "+5.2% for VN-EGNN" significant at p ≤ 0.05; "PUResNet (0.0%)... did not have a significant effect (p > 0.05)") — [Utgés & Barton, LIGYSIS benchmark, J Cheminform 2024](https://pmc.ncbi.nlm.nih.gov/articles/PMC11552181)
- Utgés & Barton also urge authors to release "not only the source code of their methods, but also of their benchmark," and argue "the definition of success rate must be standardised" — [J Cheminform 2024](https://pmc.ncbi.nlm.nih.gov/articles/PMC11552181)
- CASP-adjacent precedent for the statistics: a CASP4 comparative-modelling assessment used a parametric paired t-test and the nonparametric Wilcoxon signed-rank test on paired per-target scores, and explicitly raised concerns about reliability given the small number of test sequences — [Martí-Renom et al., Structure 2002](https://sgt.cnag.cat/services/BBibTeX/pdfs/20020306_Marti-Renom_etal_Structure2002.pdf)
- CAMEO's own handling of non-identical coverage is to construct a **"Common Subset"** comparison alongside an all-targets comparison, and the CASP13 CAMEO presentation notes the common subset carries a disadvantage for the best server because hard targets drop out — [CAMEO at CASP13, Haas (Prediction Center)](https://predictioncenter.org/casp13/doc/presentations/CAMEO_CASP13_Haas.pdf)
- CAMEO is a continuous, blind, fully automated weekly evaluation; blindness (targets from PDB entries released ~4 days later) is its primary fairness mechanism — [CAMEO](https://cameo3d.org/about); [CAMEO/CASP12, Proteins 2018](https://pubmed.ncbi.nlm.nih.gov/29178137/)

### Inferences
- The operative field standard, read off CAMEO and Utgés & Barton rather than off any single style guide, is a **three-part protocol**: (i) report the all-targets number for each method on whatever it can run, (ii) report a **common-subset / intersection** number where every compared method has a prediction, and (iii) attach uncertainty to both. The situation described has (i) only.
- Because only one competitor (lacuna) was executed locally on byte-identical inputs, the model sits on the wrong side of the self-assessment-trap critique with respect to Seq2Pocket and the 192-unit / 193-protein methods: the new method was run under the authors' own pipeline while the comparators are transcribed numbers produced under someone else's pipeline. By Weber et al.'s logic this is structurally the same defect as tuning your own method and running competitors at defaults — the asymmetry is in the evaluation harness rather than the hyperparameters.
- The fact that the four comparators report on 182 / 184 / 192 / 193 units strongly suggests four *different* unit definitions (chains vs. "units" vs. proteins), not merely four samples of the same population. A difference in what counts as one evaluated entity, or in which residues are labelled positive, is a far larger threat to the 0.020 gap than the 2-chain sample difference, and it cannot be bounded statistically at all.
- CryptoBench's published numbers (0.86–0.89 AUC band) being broadly lower than both 0.914 and 0.894 implies the two methods under comparison are being scored under protocols that already differ from the benchmark's original one. Whatever that protocol change is, it must be identical across the two for a 0.020 gap to mean anything.

### Gaps
- I found no explicit written rule in the bioinformatics literature stating a numerical threshold (e.g. "test sets must be ≥95% identical") for when a non-identical split invalidates a SOTA claim. The guidance is qualitative.
- I could not find published Seq2Pocket details (its reported protocol, whether its 184 chains are the CryptoBench test split, how it treats multi-chain entries). The assignment's constraint on not identifying the commissioner, plus the 15-call budget, meant I prioritised the statistics. **The single highest-value missing fact for this audit is the identity of the 2–4 non-overlapping chains and whether the residue-labelling rule is identical.**
- No source describes significance testing *within* CAMEO's common-subset comparisons; the common-subset device is documented, the inference procedure applied to it is not.

---

## Q2 & Q3. Standard error of ROC-AUC at N≈55,000 / 5.7% positive, and is a 0.020 gap a real difference?

### Takeaway
Treating residues as independent, the Hanley–McNeil SE is **0.0035**, the 95% CI is about
**±0.007**, and the 0.020 gap is nominally overwhelming (z ≈ 3.9, p ≈ 1e-4). That calculation is
**wrong for this data** because residues are clustered within chains; the effective sample size is
closer to 182 than to 54,992. Once a realistic clustering correction (design effect ≥5) is applied,
or once the metric is computed per protein, **the 0.020 gap is no longer statistically significant**
in an unpaired analysis (z ≈ 1.2–1.7, p ≈ 0.08–0.22). The 2-chain difference itself contributes only
about ±0.002–0.007 and is the *least* important of the problems.

### Cited Findings
- **Hanley–McNeil (1982) variance formula.** Var(θ̂) = [θ(1−θ) + (N_a−1)(Q1−θ²) + (N_n−1)(Q2−θ²)] / (N_a·N_n), where θ is the AUC, N_a the number of positives, N_n the number of negatives; Q1 is the probability two randomly chosen positives both rank above a random negative and Q2 the converse. Under the exponential assumption Hanley and McNeil adopt, Q1 = θ/(2−θ) and Q2 = 2θ²/(1+θ) — [Hanley & McNeil, Radiology 1982;143:29–36 (PDF)](https://math.ucdavis.edu/~saito/data/roc/hanley-mcneil-auc.pdf); formula and Q-definitions corroborated by [Stata roctab manual](https://www.stata.com/manuals/rroctab.pdf) and [arXiv:1804.05882](https://arxiv.org/pdf/1804.05882)
- Hanley–McNeil's closed form rests on an exponential-distribution assumption; the formula reduces to the Hanley–McNeil expression when scores are continuous enough that there are no ties — [arXiv:1804.05882](https://arxiv.org/pdf/1804.05882)
- Stata's `roctab` offers `hanley` for the Hanley–McNeil SE but **defaults to DeLong**, i.e. the software consensus is that the nonparametric DeLong variance is preferred over the Hanley–McNeil exponential approximation — [Stata roctab](https://www.stata.com/manuals/rroctab.pdf)
- **DeLong et al. (1988)**, *Biometrics* 44(3):837–845, is the standard nonparametric method for comparing AUCs; it uses generalized U-statistic theory to estimate the **covariance matrix** of correlated areas, and that covariance term is what makes a paired comparison valid. When curves come from tests run on the same individuals, the analysis of differences must account for the correlation — [DeLong et al. 1988](https://insight.jci.org/references/scholar/76/B30); [pROC roc.test docs](https://search.r-project.org/CRAN/refmans/pROC/html/roc.test.html)
- R's `pROC::roc.test` implements DeLong (1988) via the Sun & Xu (2014) algorithm, plus bootstrap and Venkatraman alternatives; `delong` and `bootstrap` test the AUC, `venkatraman` tests the curves — [pROC](https://search.r-project.org/CRAN/refmans/pROC/html/roc.test.html)
- A documented limitation: Demler, Pencina & D'Agostino (2012) argue the DeLong test is inappropriately applied to **nested** models and becomes conservative for small and moderate effect sizes — reported in [pROC/DeLong search results](https://search.r-project.org/CRAN/refmans/pROC/html/roc.test.html)
- Clustered data is an active methodological concern for exactly this class of metric: "Beyond Point Estimates: Reliable Evaluation of Prediction Performance Metrics under Clustered Data" (Hong, Lim & Bae, arXiv:2606.03656, stat.ME, June 2026) builds an inferential framework for performance metrics under clustering and cites cluster-robust inference work including Cameron et al. (2011), MacKinnon's wild cluster bootstrap (2017) and Abadie et al. (2023) — [arXiv:2606.03656](https://arxiv.org/pdf/2606.03656) **(metadata and outline only; the PDF body did not decode on fetch, so I cannot quote its numerical results — see Gaps)**
- Utgés & Barton's residue-level AUC and AP are reported as **means across chains** (i.e. macro), with per-chain variation shown in supplementary figures, and their precision-recall chance baseline is set at the "proportion of observed binding residues = 0.1" — [J Cheminform 2024](https://pmc.ncbi.nlm.nih.gov/articles/PMC11552181)

### Own calculation — Hanley–McNeil worked estimate for this exact dataset
Positives/negatives derived as N × prevalence:

| | N | N_a (pos) | N_n (neg) | AUC | HM SE | 95% CI | CI width |
|---|---|---|---|---|---|---|---|
| Model | 54,992 | 3,135 | 51,857 | 0.914 | **0.00348** | 0.9072 – 0.9208 | 0.0136 |
| Seq2Pocket | 55,572 | 3,156 | 52,416 | 0.894 | **0.00379** | 0.8866 – 0.9014 | 0.0148 |

Note the SE is driven almost entirely by the **3,135 positives**, not the 55,000 residues: at 5.7%
prevalence the binding residues are the limiting resource. A useful sanity rule of thumb that falls
out of this: at AUC ≈ 0.90, SE ≈ 0.0035 requires ~3,000 positives; halving the positive count
multiplies the SE by ~1.4.

**Unpaired difference (independent-residue assumption):**
SE_diff = √(0.00348² + 0.00379²) = **0.00514**; difference 0.020 → z = **3.89**, two-sided
p ≈ **1.0 × 10⁻⁴**; 95% CI for the difference **(+0.0099, +0.0301)**. Minimum detectable effect at
80% power = 2.802 × SE_diff = **0.0144**.

**The same difference under a cluster design effect (DE), SE scaling as √DE** — this is the critical
table, because residues within one chain are not independent observations:

| Design effect | SE per method | SE_diff | z | p | 95% CI for gap | MDE at 80% power |
|---|---|---|---|---|---|---|
| 1 (naive) | 0.0035 | 0.0051 | 3.89 | 0.0001 | +0.010 … +0.030 | 0.014 |
| 2 | 0.0049 | 0.0073 | 2.75 | 0.006 | +0.006 … +0.034 | 0.020 |
| 3 | 0.0060 | 0.0089 | 2.24 | 0.025 | +0.003 … +0.038 | 0.025 |
| **5** | 0.0078 | 0.0115 | **1.74** | **0.082** | −0.003 … +0.043 | 0.032 |
| **10** | 0.0110 | 0.0163 | **1.23** | **0.22** | −0.012 … +0.052 | 0.046 |
| 20 | 0.0156 | 0.0230 | 0.87 | 0.39 | −0.025 … +0.065 | 0.065 |
| 50 | 0.0246 | 0.0364 | 0.55 | 0.58 | −0.051 … +0.091 | 0.102 |

**Macro (per-protein) unpaired comparison, n = 182 vs 184**, as a function of the between-protein SD
of per-chain AUC (which the model's own 16-protein subset implies is large — see Q4, where the
back-calculated SD of the *difference* is ≈0.25):

| Between-protein SD of AUC | SE_diff | z for 0.020 gap | p | MDE at 80% power |
|---|---|---|---|---|
| 0.10 | 0.0105 | 1.91 | 0.056 | 0.029 |
| **0.15** | 0.0157 | **1.28** | **0.20** | 0.044 |
| 0.20 | 0.0209 | 0.96 | 0.34 | 0.059 |
| 0.25 | 0.0261 | 0.77 | 0.44 | 0.073 |

**How much can the 2-chain difference alone move the pooled micro AUC?** Mean chain length =
54,992/182 ≈ 302 residues, so 2 chains ≈ 604 residues ≈ **1.10%** of the pooled residues. The pooled
AUC shift is bounded roughly by 0.0110 × (local AUC deviation of the swapped chains):

| If swapped chains' local AUC differs from the pool by | Max pooled shift |
|---|---|
| 0.20 | 0.0022 |
| 0.30 | 0.0033 |
| 0.45 | 0.0049 |
| 0.60 | 0.0066 |

**If the comparison is in fact nearly paired** (180 of 182 chains shared), correlation between the
two AUC estimates shrinks SE_diff. At DE = 10:

| Correlation r | SE_diff | z | p | MDE at 80% power |
|---|---|---|---|---|
| 0.0 | 0.0163 | 1.23 | 0.22 | 0.046 |
| 0.5 | 0.0115 | 1.74 | 0.083 | 0.032 |
| 0.7 | 0.0089 | 2.23 | 0.025 | 0.025 |
| 0.8 | 0.0073 | 2.73 | 0.006 | 0.021 |
| 0.9 | 0.0052 | 3.83 | 0.0001 | 0.015 |

### Inferences
- **The headline answer: a 0.020 gap is right at the edge, and which side of the edge it lands on is decided entirely by (a) the clustering correction and (b) whether the comparison can be made paired.** It is *not* within the noise induced by the 2-chain difference (that is worth ≤0.007, most plausibly ~0.003). It *is* plausibly within the noise induced by between-protein variability once residues are correctly treated as clustered.
- A design effect of 5–20 is the realistic range for residue-level binding-site prediction: predictions are driven by chain-level features (fold, surface geometry, pLM embedding of the whole sequence), so residues within a chain share most of their error. At DE = 10 the honest 95% CI for the gap is roughly **−0.012 to +0.052** — i.e. the data are consistent with Seq2Pocket being slightly better.
- The two corrections point the same way and reinforce each other: the cluster-corrected micro analysis (DE 5–10 → p 0.08–0.22) and the macro analysis at a plausible SD of 0.15 (p = 0.20) agree that **0.020 is a point estimate, not a demonstrated difference**, under unpaired inference.
- Conversely, if the 180 shared chains were re-scored and a **DeLong paired test** run on the intersection, the correlation between two good methods' per-residue scores would plausibly be r ≥ 0.7, which pushes the same 0.020 gap to z ≈ 2.2–3.8. **This is the single action that could convert the claim from indefensible to defensible**, and it requires only re-running both methods' score files on the common chains — no retraining.
- Practical recommendation: abandon the Hanley–McNeil closed form for the headline number. Use a **cluster (chain-level) bootstrap** — resample chains with replacement, recompute the pooled AUC each time, take the 2.5/97.5 percentiles. This automatically absorbs the design effect without having to guess it, and is what the clustered-data literature points to.
- Hanley–McNeil's exponential-Q approximation is additionally slightly off for a 5.7%-prevalence residue problem with many tied scores; DeLong/bootstrap is the better default even before clustering is considered. The numbers above should be read as the *most generous* SE available, which strengthens rather than weakens the conclusion.

### Gaps
- I could not read the body of arXiv:2606.03656 (clustered-data performance metrics), so I have **no literature-sourced value for the design effect** in residue-level protein prediction. The DE = 5–20 range above is my reasoned range, not a cited figure. The intra-chain correlation of residue-level prediction errors should be measured directly from the model's own score files (compute per-chain AUC, then DE ≈ 1 + (m̄ − 1)·ICC with m̄ ≈ 302) rather than assumed — at m̄ = 302, even an ICC of 0.03 gives DE ≈ 10.
- I found no paper that reports an empirical design effect or ICC for residue-level binding-site prediction specifically.
- I did not find a published Hanley–McNeil or DeLong CI for any CryptoBench result, because CryptoBench reports none.

---

## Q4. Statistical power of n = 16 proteins for a paired AUC comparison

### Takeaway
n = 16 is severely underpowered: at 80% power it can only detect a standardized paired effect of
**dz ≈ 0.75**, which given the back-calculated between-protein SD of the paired difference (≈0.25
AUC units) corresponds to a required true difference of about **0.19 AUC units**. The observed
differences are 0.015 and 0.050. "Not significant" here means **"underpowered by roughly an order of
magnitude in effect size,"** not "no difference."

### Cited Findings
- Paired per-target t-tests and Wilcoxon signed-rank tests are the established CASP-era procedure for this comparison, and the same literature already flags small target counts as a reliability concern — [Martí-Renom et al., Structure 2002](https://sgt.cnag.cat/services/BBibTeX/pdfs/20020306_Marti-Renom_etal_Structure2002.pdf)
- CAMEO's common-subset comparison is noted to disadvantage the best server because hard targets drop out of the intersection — directly relevant to a 16-protein "strictly cryptic" subset, which is both small *and* selected for difficulty — [CAMEO at CASP13](https://predictioncenter.org/casp13/doc/presentations/CAMEO_CASP13_Haas.pdf)
- CASP model-quality assessments report that statistical analyses were performed with in-house R scripts and compare correlations via Fisher's transformation; later CASPs rank by "Z-score analysis, statistical tests, and head-to-head comparisons" — [CASP8 model quality, PMC4589151](https://pmc.ncbi.nlm.nih.gov/articles/PMC4589151); [CASP forum, FM category discussion](https://www.predictioncenter.org/forcasp/viewtopic.php?p=7865)

### Own calculation — power at n = 16
Minimum detectable effect, paired t-test, α = 0.05 two-sided, 80% power:
dz = (t₀.₉₇₅,₁₅ + t₀.₈₀,₁₅)/√16 = (2.1314 + 0.8662)/4 = **0.749**. Confirmed by Monte Carlo
(40,000 simulations per point, noncentral-t exact): simulated dz for 80% power = **0.750**.

Power curve at n = 16:

| True dz | Power |
|---|---|
| 0.10 | 0.068 |
| 0.20 | 0.116 |
| 0.30 | 0.203 |
| 0.50 | 0.460 |
| 0.75 | 0.797 |
| 1.00 | 0.962 |

Sample size required at 80% power: dz = 0.1 → **n ≈ 787**; dz = 0.2 → **n ≈ 199**;
dz = 0.3 → **n ≈ 90**; dz = 0.5 → **n ≈ 34**.

**Back-calculating the actual effect sizes from the reported p-values** (assuming a paired t-test on
df = 15; if the reported p came from Wilcoxon the implied SDs will differ somewhat, see Gaps):

| Comparison | Observed Δ | Implied \|t\| | Implied SD of paired diff | Observed dz | 95% CI for Δ | MDE at 80% power |
|---|---|---|---|---|---|---|
| 0.658 vs 0.643, p = 0.82 | 0.015 | 0.232 | **0.259** | **0.058** | **(−0.123, +0.153)** | **0.194** |
| 0.658 vs 0.608, p = 0.43 | 0.050 | 0.811 | **0.247** | **0.203** | **(−0.081, +0.181)** | **0.185** |

Also: the Wilcoxon signed-rank test at n = 16 has a smallest attainable two-sided p of
2/2¹⁶ = **3.05 × 10⁻⁵**, so it is not the test that is limiting — the noise is.

### Inferences
- The observed dz values (0.058 and 0.203) are **4–13× smaller** than the dz = 0.75 the design can
  detect. The post-hoc power to detect the observed 0.015 difference is roughly **0.06** — barely
  above the 0.05 false-positive rate, i.e. the test was almost incapable of returning a significant
  result whatever the truth.
- The 95% CIs are the right way to report this and they are brutally wide: the paired difference
  against the nearest competitor on the cryptic subset is consistent with anything from
  **−0.12 (clearly worse)** to **+0.15 (clearly better)**. On the hard subset, the method's ranking
  is genuinely unknown.
- To detect a 0.050 difference at the observed SD of ~0.25 (dz = 0.20) at 80% power would require
  about **200 strictly cryptic proteins** — more than ten times the available subset. **This is a
  hard structural limit of the benchmark, not a fixable analysis choice**, and should be stated as
  such rather than presented as a tie.
- The back-calculated SD of ~0.25 for the *paired difference* is itself an important finding: two
  methods' per-protein AUCs on strictly cryptic sites disagree enormously protein-by-protein. That
  is inconsistent with a narrative of one method being uniformly better and consistent with both
  methods being near-random on this subset (0.658 and 0.643 are close to the 0.5 chance line).
- The same SD figure feeds back into Q2: if the per-protein *difference* has SD ≈0.25, the
  per-protein AUC itself plausibly has SD ≥0.15–0.20, which is exactly the regime in which the
  macro-level 0.020 gap at n = 182 is non-significant (z ≈ 0.96–1.28).

### Gaps
- The reported p-values' underlying test is not stated in the assignment. If they are Wilcoxon
  p-values, the implied SDs above are approximations. The direction of the conclusion is unaffected —
  the Wilcoxon is typically slightly *less* powerful than the t-test for near-normal data, so the
  underpowering conclusion holds either way.
- I have no citation for a published power analysis of paired AUC comparison at small n in protein
  prediction specifically; the power numbers above are standard paired t-test theory applied by me.

---

## Q5. Pooled (micro) vs macro averaging in imbalanced residue-level prediction

### Takeaway
Micro-averaging over residues makes long chains and easy chains dominate the headline number and
lets a method look better by being good at big proteins; macro-averaging over chains is the fairer
unit of analysis and is what the neutral binding-site benchmark actually uses. Reporting both
mitigates the concern **only if the uncertainty is attached to each** and only if a divergence
between them is interpreted rather than averaged away — reporting both without CIs mainly gives the
reader two point estimates to cherry-pick from.

### Cited Findings
- Utgés & Barton report residue-level AUC and AP as **means across chains** (macro), with per-chain variation in supplementary figures — i.e. the current neutral benchmark in this exact subfield chose macro, not micro — [J Cheminform 2024](https://pmc.ncbi.nlm.nih.gov/articles/PMC11552181)
- They state "The usefulness of residue-level metrics as F1 score or MCC is limited," and propose "top-N+2 recall as the universal benchmark metric" for pocket prediction, arguing "Recall is a more informative measure of the performance" — [J Cheminform 2024](https://pmc.ncbi.nlm.nih.gov/articles/PMC11552181)
- They set the precision-recall chance baseline at the "proportion of observed binding residues = 0.1" while the ROC chance line is 0.5 — making explicit that ROC-AUC flatters an imbalanced residue problem relative to the PR view — [J Cheminform 2024](https://pmc.ncbi.nlm.nih.gov/articles/PMC11552181)
- They also found that methods often emit multiple predictions for one site, and that "the detrimental effect of redundant binding site prediction" is real, with "significant improvement in recall and precision through stronger scoring schemes" — a site-level failure mode that per-residue AUC cannot see at all — [J Cheminform 2024](https://pmc.ncbi.nlm.nih.gov/articles/PMC11552181)
- Scikit-learn's documentation states the general rule: when the larger class performs better the micro-average exceeds the macro-average, and "if there is a class which occurs less frequently but is equally important... macro-average is the preferred metric" — [sklearn-evaluation, Micro and Macro Averaging](https://sklearn-evaluation.readthedocs.io/en/stable/classification/micro_macro.html)
- Macro-averaging is not a complete fix: in imbalanced protein per-residue tasks, "existing popular measures proposed for imbalanced learning like the geometric mean or F-score can still result in suboptimal models," and segment-level measures such as SOV — "the average overlap between the observed and the predicted segments" — are recommended over per-residue averages — [ProteinUnet2, BMC Bioinformatics 2022](https://link.springer.com/article/10.1186/s12859-022-04623-z)
- The UniSite preprint argues "traditional evaluation metrics inadequately reflect the actual performance of binding site detection" and proposes IoU-based average precision instead — [UniSite, arXiv:2506.03237](https://arxiv.org/html/2506.03237v3)
- CryptoBench itself uses residue-level labels and a "weighted average" F1, and in its first evaluation round treated each chain of a multi-chain structure "as an individual entity" — but **never states whether its AUC is pooled across proteins or averaged per protein** — [CryptoBench](https://pmc.ncbi.nlm.nih.gov/articles/PMC11725321/)

### Inferences
- The micro/macro choice is not cosmetic here: it changes the effective n from 54,992 to 182, which is a **√302 ≈ 17×** change in the nominal standard error. A pooled AUC quoted with a pooled standard error is therefore the single largest source of false precision in the claim. Micro-averaging with an independence-assuming SE double-counts the same information.
- Because CryptoBench does not specify its own aggregation, "pooled CryptoBench per-residue metrics" is not a well-defined benchmark quantity. Any comparator number transcribed from a publication may have been computed the other way, and a micro-vs-macro mismatch between the model's 0.914 and Seq2Pocket's 0.894 could by itself account for more than 0.020. **This must be verified before the gap is interpreted at all.**
- Reporting both micro and macro is necessary but not sufficient. The informative version is: micro with a **chain-level bootstrap CI**, macro with a **per-protein CI**, plus the per-protein win/loss/tie count against each competitor. If micro favours the model and macro does not, that is a finding (the model is better on large or easy chains) and should be reported as one, not resolved in the model's favour.
- Given the subfield's own neutral benchmark has moved toward site-level metrics (top-N+2 recall, IoU-AP, SOV-style overlap) and explicitly devalues residue-level F1/MCC, a SOTA claim resting solely on a pooled residue-level ROC-AUC is **leaning on the metric the field is actively moving away from**. ROC-AUC at 5.7% prevalence is also the most imbalance-flattering of the available choices; AUPRC would be the more discriminating headline and is what CryptoBench pairs with AUC.

### Gaps
- I found no paper that directly quantifies the micro-vs-macro AUC discrepancy on a binding-site dataset, so I cannot cite an empirical magnitude for how far apart the two aggregations typically land. This is computable from the model's own per-chain score files and should be.

---

## Q6. Published guidance and critique on benchmark-comparison hygiene

### Takeaway
There is a substantial and directly applicable critique literature: Mangul et al. on the
self-assessment trap, Weber et al.'s benchmarking guidelines, Kapoor & Narayanan on leakage-driven
irreproducibility (with a case study where fixing leakage erased a complex model's entire apparent
advantage), and — closest to home — CryptoBench's own admission that it did not control for leakage
and that PocketMiner training structures exceed 95% sequence identity with CryptoBench test
structures.

### Cited Findings
- Kapoor & Narayanan find leakage affecting **at least 294 papers across 17 disciplines**, presented explicitly as "a lower bound of reproducibility issues in ML-based science" rather than a systematic meta-review. Their civil-war case study found that once leakage errors are corrected, "ML models no longer perform substantively better than decades-old LR models." Their remedy is "model info sheets" — per-paper evidence that each of eight leakage types is absent — [Leakage and the reproducibility crisis in ML-based science, Patterns 2023 (DOI 10.1016/j.patter.2023.100804)](https://pmc.ncbi.nlm.nih.gov/articles/PMC10499856); [arXiv:2207.07048](https://ar5iv.labs.arxiv.org/html/2207.07048); [project site](https://reproducible.cs.princeton.edu/)
- A Nature news feature on the same work attributes the problem to "a combination of hype around AI and inadequate checks and bal[ances]" — [Nature news d41586-022-02035-w](https://media.nature.com/original/magazine-assets/d41586-022-02035-w/d41586-022-02035-w.pdf)
- **CryptoBench-specific leakage risk is documented by its own authors:** "we did not control for possible data leakage," and three PocketMiner training apo structures have >95% sequence similarity to CryptoBench test structures — [CryptoBench](https://pmc.ncbi.nlm.nih.gov/articles/PMC11725321/)
- CryptoBench is constructed from apo–holo pairs grouped by UniProt ID and clustered by sequence identity, with predefined cross-validation splits over 1,107 structures (885 train / 222 test); it contains 1,361 cryptic and 1,445 non-cryptic pockets, and a pocket is cryptic at apo–holo binding-residue RMSD ≥ 2 Å. Its predecessor CryptoSite had only 93 cryptic pockets — [CryptoBench](https://pmc.ncbi.nlm.nih.gov/articles/PMC11725321/); [bioRxiv preprint](https://www.biorxiv.org/content/10.1101/2024.08.20.608828.full.pdf); [Crossref btae745](https://api.crossref.org/works/10.1093%2FBIOINFORMATICS%2FBTAE745)
- Weber et al.'s guidelines table pairs each design principle with its pitfalls, naming asymmetric parameter tuning, subjective dataset/metric choice, and overly narrow scope as threats to validity; remedies include neutral studies, transparent parameter reporting, and containerized reproducible pipelines — [arXiv:1812.00661](https://arxiv.org/pdf/1812.00661)
- Several reviews note benchmarks frequently lack reliable ground truth, making benchmarking "impossible or limited" in some domains — [arXiv:1812.00661](https://arxiv.org/pdf/1812.00661); [Nat Rev Genet 2023](https://www.nature.com/articles/s41576-023-00679-6.pdf)
- Mangul et al. propose a train/test discipline against gold-standard overfitting: "test data are reserved for evaluating the performance of new algorithms," and note parameter optimization "is often best understood by the method developers" — the structural reason developer-run comparisons tilt — [Nat Commun 2019](https://pmc.ncbi.nlm.nih.gov/articles/PMC6437167)
- Dataset-construction bias is documented in this subfield: older benchmarks such as sc-PDB and PDBbind contain 1:1 complexes or use asymmetric units, which Utgés & Barton argue LIGYSIS improves on — [J Cheminform 2024](https://pmc.ncbi.nlm.nih.gov/articles/PMC11552181)
- A 2026 preprint used 1,276 chains from the CryptoBench release, indicating the chain count extractable from CryptoBench varies substantially with preprocessing choices — [ENSEMBITS, arXiv:2605.13789](https://arxiv.org/pdf/2605.13789)
- A 2026 benchmark paper asks directly whether protein-ligand models "learn binding sites or just binding likelihood" — [arXiv:2605.24045](https://arxiv.org/pdf/2605.24045)

### Inferences
- The CryptoBench leakage admission cuts both ways and should be stated explicitly. Any method **trained** on CryptoBench's train split (as the benchmark's own pLM-NN was) is compared against off-the-shelf methods whose training data overlap the test set in unknown and unaudited ways. A 0.020 edge over a transcribed competitor number is well inside the magnitude that leakage differentials can produce — Kapoor & Narayanan's civil-war case is precisely the pattern where fixing leakage removed the entire apparent advantage of the more complex model.
- That 1,276 chains were extracted from CryptoBench by one 2026 paper while this comparison uses 182/184/192/193 test units confirms that **unit definition is a live, unstandardized preprocessing choice**, not a rounding difference. The 182-vs-184 discrepancy is almost certainly a preprocessing artifact (multi-chain handling, minimum-length filters, missing-residue policy) rather than a random sample difference — which means it is a *systematic*, not a random, perturbation, and the variance arguments in Q2 do not cover it.
- The strongest hygiene lever available and not yet used is obvious from Utgés & Barton's practice: **run all comparators locally on byte-identical inputs**, as was done for only one (lacuna). One local comparator out of four is not enough to support a field-wide superiority claim.

### Gaps
- I could not retrieve the full text of Weber et al. (the Genome Biology HTML redirected to a Springer authorization endpoint and the arXiv PDF did not decode), so my Weber et al. points come from search-result summaries of that paper rather than from verified quotations. Every Weber-attributed claim above should be treated as paraphrase pending direct verification.
- I found no published critique specifically of SOTA claims in *cryptic* pocket prediction; the critique literature covers general binding-site prediction and general bioinformatics benchmarking.
- I found no bioinformatics-specific registry or reporting checklist analogous to CONSORT/TRIPOD that is actually enforced for benchmark comparisons in this subfield.

---

## Q7. Verdict on the claim, and best practice for "leads overall, ties on the hard subset"

### Takeaway
**The claim "best on pooled CryptoBench per-residue metrics" is not defensible as stated.** Three
independent defects each suffice to sink it: (1) the comparison is unpaired across non-identical
sets, (2) the pooled metric's uncertainty, once residue clustering is accounted for, is of the same
order as the 0.020 gap, and (3) three of four comparator numbers are transcribed rather than
reproduced. The defensible phrasing reports the number, the uncertainty, and the tie on the hard
subset in the same breath.

### Cited Findings
- "A benchmarking study can rarely identify a single winner according to all evaluation metrics"; "selecting the best tool a priori is risky"; report Pareto-efficient methods and leave the choice to informed users — [Mangul et al., Nat Commun 2019](https://pmc.ncbi.nlm.nih.gov/articles/PMC6437167)
- Non-significant results should be reported as such, alongside significant ones, with the effect size — the practice Utgés & Barton follow, e.g. "PUResNet (0.0%)... did not have a significant effect (p > 0.05)" — [J Cheminform 2024](https://pmc.ncbi.nlm.nih.gov/articles/PMC11552181)
- Blind, continuous, independent evaluation (CAMEO) plus a documented **common subset** is the field's structural answer to non-identical coverage — [CAMEO](https://cameo3d.org/about); [CAMEO at CASP13](https://predictioncenter.org/casp13/doc/presentations/CAMEO_CASP13_Haas.pdf)
- Paired per-target tests (t-test and Wilcoxon signed-rank) on the common targets are the established head-to-head procedure — [Martí-Renom et al., Structure 2002](https://sgt.cnag.cat/services/BBibTeX/pdfs/20020306_Marti-Renom_etal_Structure2002.pdf)
- Release the benchmark code, not just the method code — [Utgés & Barton](https://pmc.ncbi.nlm.nih.gov/articles/PMC11552181)
- Attach leakage evidence to the claim, via a model info sheet covering each leakage type — [Kapoor & Narayanan, Patterns 2023](https://pmc.ncbi.nlm.nih.gov/articles/PMC10499856)

### Inferences — direct verdict
**Not defensible as stated.** Specifically:
1. **The word "best" asserts an ordering the data cannot establish.** Under an unpaired comparison with any realistic clustering correction (DE ≥ 5), the 95% CI for the 0.914 − 0.894 gap includes zero (DE = 5: −0.003 to +0.043; DE = 10: −0.012 to +0.052). The naive p = 1e-4 is an artifact of treating 54,992 correlated residues as 54,992 independent observations.
2. **"Pooled ... per-residue metrics" names the most fragile available statistic** — micro-averaged, imbalance-flattering, undefined in the source benchmark, and the one the subfield's neutral benchmark has moved away from.
3. **"On CryptoBench" implies a common test set that does not exist here.** Four comparators on 182/184/192/193 differently-defined units is four benchmarks, not one.
4. **Three of four comparator numbers were not reproduced.** This is the self-assessment-trap configuration.
5. **The hard-subset result is a non-result, not a tie.** With MDE ≈ 0.19 AUC units at n = 16, the subset cannot distinguish the three methods, and all three sit near 0.6 — close enough to chance that "leads on cryptic sites" is unsupported in either direction.

**Strongest defensible phrasing** (pick per venue; all require the stated computations to be done first):
- Tightest, honest, and still a strong result: *"On the 180 CryptoBench test chains shared with Seq2Pocket's evaluation, our method attains pooled per-residue ROC-AUC 0.914 (95% CI x–y, chain-level bootstrap) versus 0.894 for Seq2Pocket, a paired difference of +0.020 (DeLong paired test, p = z). On the 16 strictly cryptic proteins, per-protein AUCs are statistically indistinguishable across all three methods (0.658 vs 0.643 vs 0.608; paired p = 0.82 and 0.43), a subset too small to detect differences below ~0.19 AUC units at 80% power."*
- If the shared-chain re-scoring is not done: *"Our method reports the highest pooled per-residue ROC-AUC among published CryptoBench evaluations (0.914 vs 0.894 for the nearest competitor). These numbers derive from overlapping but non-identical chain sets (182 vs 184 chains) and were not computed under a common harness; the margin is comparable to the uncertainty induced by between-protein variability, so we do not claim a statistically established improvement."*
- What must *not* be written: "state-of-the-art," "outperforms," "best on CryptoBench," or any claim about cryptic-site performance based on the 16-protein subset.

**Best practice for "leads overall, ties on the hard subset" — report both, in that order, and interpret the tie rather than bury it.** Concretely:
1. Lead with the headline number *plus* its chain-level bootstrap CI, on the **intersection** of all compared chain sets, with every comparator re-run locally where the code exists.
2. Report the hard-subset result immediately after, as an explicit **negative/inconclusive** result with the paired CI (−0.123 to +0.153) and the MDE, and name the sample size as the limiting factor.
3. Pre-register (or at minimum pre-declare) which metric is primary. Choosing the pooled micro ROC-AUC *after* seeing that macro and subset analyses do not favour you is the selective-reporting failure the benchmarking literature targets.
4. Provide a per-protein win/loss/tie table and the per-protein AUC scatter against each competitor. With a paired-difference SD of ~0.25, this is far more informative than any single aggregate.
5. Add the leakage disclosure CryptoBench's own authors made, and state the train/test sequence-identity audit for your model and for each comparator where determinable.
6. Frame the contribution as the honest one it probably is: competitive-or-leading on the overall benchmark, **and the open problem is that no method, including this one, demonstrably works on strictly cryptic sites** — all three are near 0.6 on a benchmark where 0.5 is chance. That is a more publishable and more durable claim than a contested 0.020.

### Gaps
- Whether the 0.020 gap survives a proper paired DeLong test on the shared chains is **unknown and determinable**. It is the decisive missing number and requires no new experiments — only re-scoring both methods on the intersection. Everything in the "tightest phrasing" above is contingent on it.
- I could not establish whether Seq2Pocket's 0.894 was computed micro or macro, nor whether its residue-labelling rule matches. Until that is confirmed, the two numbers may not be on the same scale at all, and no statistical correction can fix a scale mismatch.
