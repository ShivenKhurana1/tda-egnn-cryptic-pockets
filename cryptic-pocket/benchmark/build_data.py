"""Assembles benchmark_data.json: our model's numbers computed here (cryptic_head2head.json, ours_macro_pooled.json) plus competitor numbers
transcribed from the cited sources. Every external number carries its source; nothing is estimated.

Every row carries two mandatory fields beyond its metrics: `unit` (the denominator -- how many chains,
structures, proteins or units the metric was computed over) and `avg` (pooled / macro-mean / median).
Phase 365 established why both are mandatory: PAM's own tables show the pooled-minus-macro gap is
consistently ~0.03 ROC-AUC with pooled higher, which is larger than any margin in this table, so a
convention mismatch alone could manufacture an entire apparent lead.

Paired p-values come from phase365/, which scored competitors' published per-residue predictions
against ours on the same residues. Unpaired comparison of these rows is NOT valid: the measured
design effect on this benchmark is 7.66-14.28 (phase365/p365_de.json), giving an unpaired minimum
detectable effect of 0.043-0.058 ROC-AUC -- far larger than every margin here. Only rows with a
`paired` field have been compared with a test that this benchmark can actually support."""
import json
h = json.load(open("cryptic_head2head.json")); m = json.load(open("ours_final.json"))   # final model (stack3, Phase 322e run, structure-averaged inference: apo chain + ligand-free PDB siblings + AlphaFold DB model), official labels
ma = json.load(open("ours_final_apo.json"))   # the same run scored on the apo structure only
P365 = {k: json.load(open("../phase365/p365_%s.json" % k)) for k in ("de", "pam_ci", "s2p")}
rows = {r["model"]: r for r in h["rows"]}
def A(name, key, color, role):
    r = rows[name]; return dict(model=key, color=color, role=role, auc=r["auc"], ci=r["auc_ci"], p20=r["precision@20"], r20=r["recall@20"], hit10=r["success@10"], hit20=r["success@20"])
cryptic = [
  A("this work (TDA-EGNN, final model)", "TDA-EGNN (this work)", "c1", "ours"),
  A("this work (ESM-free)", "Benchmark authors’ ESM-free model", "c2", "preprint; uses every deposited X-ray structure of the protein (ours now averages over the ligand-free ones)"),
  A("P2Rank 2.5", "P2Rank 2.5", "c3", "published tool; the version label cannot be verified from the data file, which carries no method or version string"),
  A("ESM-based", "ESM-based model (CryptoBench-style)", "c4", "benchmark authors’ reimplementation"),
  A("interpretable (cavity)", "Cavity-feature model", "c5", "benchmark authors’ model"),
]
PAIRED_S2P = "paired p=%.4f (Phase 365, CI %+.4f to %+.4f)" % (
  P365["s2p"]["p"], P365["s2p"]["stack3_margin"] - 1.96 * P365["s2p"]["se_paired"],
  P365["s2p"]["stack3_margin"] + 1.96 * P365["s2p"]["se_paired"])
PAIRED_PAM = "paired p=%.3f (Phase 365, CI %+.4f to %+.4f) — not significant" % (
  P365["pam_ci"]["headline"]["p"],
  P365["pam_ci"]["headline"]["margin"] - 1.96 * P365["pam_ci"]["se_paired"],
  P365["pam_ci"]["headline"]["margin"] + 1.96 * P365["pam_ci"]["se_paired"])
D = dict(
 caption=dict(
   denominators="Every row states its denominator (`unit`) and averaging convention (`avg`). Rows with different denominators or conventions are not directly comparable; PAM's pooled-minus-macro gap is ~0.03 ROC-AUC, pooled higher.",
   uncertainty="The measured design effect for pooled residue-level AUC on this benchmark is %.2f–%.2f (ICC %.3f–%.3f), so the unpaired minimum detectable effect is 0.043–0.058 ROC-AUC. No margin in this table is establishable without a paired test on shared residues." % (
     P365["de"]["de_range"][0], P365["de"]["de_range"][1],
     min(r["implied_icc"] for r in P365["de"]["runs"]), max(r["implied_icc"] for r in P365["de"]["runs"])),
   unpublished="PAM and Crypsis are included deliberately although both state 'manuscript in preparation' with no venue. They are the strongest counter-evidence to an unqualified state-of-the-art claim and are not omitted for being unpublished; their status is marked in each row.",
   labels="Three distinct label regimes appear below. Only the CryptoBench rows (including Seq2Pocket, UniPocket, ACF, PAM and Crypsis) share CryptoBench's union-of-pockets labels. PocketMiner and ProMoSite use a simulation-derived definition and the cryptic-site-benchmark a relabelling; those numbers must never be read in the same column as a CryptoBench number."),
 cryptic=dict(n=h["common"].__len__(), proteins=h["common"], models=cryptic, preformed_ours=h["preformed_ours"],
   exclusion="This 16-protein subset is the source repository's 17 cryptic proteins minus P09889 (1ute_A). The repository's README never defines a 16-protein subset: it states 17 cryptic proteins and separately mentions '8 of 16'. The exclusion arises automatically from intersecting the models that scored every protein, and is uniform across methods, but it is not neutral — dropping P09889 widens the ESM-free-over-P2Rank gap from +0.016 to +0.035, because P2Rank scores 0.754 on it against the ESM-free model's 0.465. Any quotation of 0.643 vs 0.608 must state this.",
   relabelling="On this benchmark's own relabelling of the CryptoBench test split, pooled ROC-AUC is 0.831 (ESM-2) and 0.801 (cavity features) but falls to 0.539 and 0.514 on the genuinely cryptic residues — near chance. No method here, ours included, demonstrably beats chance on strictly cryptic sites.",
   paired_vs_p2rank={k: h["paired"]["P2Rank 2.5"][v] for k, v in (("p20", "precision@20"), ("r20", "recall@20"), ("auc", "auc"))},
   paired_vs_authors={k: h["paired"]["this work (ESM-free)"][v] for k, v in (("p20", "precision@20"), ("auc", "auc"))}),
 pooled=[
  dict(m="TDA-EGNN, final model, 8-seed ensemble, structure-averaged (this work)", set="182 chains · 54,992 residues · 5.70% positive", unit=182, avg="pooled", auc=round(m["pooled"]["roc"], 3), pr=round(m["pooled"]["pr"], 3), mcc=round(m["pooled"]["mcc"], 3), ours=True, note="ESM2-3B input plus ESM2-650M, ProtT5 and SaProt branches; at prediction time the structure inputs are also run through each ligand-free X-ray sibling of the protein (Phase 321, 126 of 182 chains have one) and its AlphaFold DB model (Phase 322, 176 of 182) and the probabilities averaged; CryptoBench's released union-of-pockets labels; threshold tuned on validation. Labels independently confirmed: PAM's and the released checkpoint's per-residue label vectors agree with ours on all 54,981 jointly covered residues, 3,135 positives on every side (Phase 365)."),
  dict(m="TDA-EGNN, final model, 8-seed ensemble, apo structure only (this work)", set="same 182 chains", unit=182, avg="pooled", auc=round(ma["pooled"]["roc"], 3), pr=round(ma["pooled"]["pr"], 3), mcc=round(ma["pooled"]["mcc"], 3), ours=True, note="the same run scored on the single apo structure; the paired gain from the full structure set is +0.013 AUPRC (95% CI +0.007 to +0.019) and +0.006 AUC (CI +0.002 to +0.010); the X-ray siblings alone give +0.006 AUPRC, the AlphaFold model on top of them a further +0.007 (CI +0.003 to +0.011)"),
  dict(m="TDA-EGNN, final model, single model (this work)", set="same 182 chains", unit=182, avg="pooled", auc=round(m["mean_single"]["pooled"]["roc"], 3), pr=round(m["mean_single"]["pooled"]["pr"], 3), mcc=round(m["mean_single"]["pooled"]["mcc"], 3), ours=True, note="mean of the 8 single seeds, structure-averaged, same labels"),
  dict(m="PAM (TabICLv2 + fine-tuned ESM2-3B PCs)", set="CB-P2RANK-apo · 184 single-chain structures · 55,567 residues · 5.68% positive", unit=184, avg="pooled", auc=.906, pr=.488, mcc=.483, status="repository; manuscript in preparation, no venue stated", paired=PAIRED_PAM, note="zero-shot in-context tabular scoring of 53 structural features plus 64 principal components of a cross-fitted fine-tuned ESM2-3B; threshold frozen on training folds. The highest pooled ROC-AUC located for any CryptoBench evaluation other than ours. Its published numbers were reproduced exactly from its released per-residue predictions (pooled AUC 0.90301 against its stated 0.903007 on CB-records) and it scores 0.9064 on our own 182 chains, giving a +0.0077 margin that a paired chain bootstrap cannot separate from zero. Also reports 0.903 pooled on CB-full (231 records / 222 structures / 76,753 residues) and 0.895 on the 47-structure multi-chain subset.", src="pam"),
  dict(m="Škrhák et al. fine-tuned ESM2-3B (ACM-BCB 2025), as re-scored by PAM", set="CB-P2RANK-apo · 184 structures", unit=184, avg="pooled", auc=.893, pr=.475, mcc=.472, paired=PAIRED_S2P, note="peer-reviewed, and distinct from both the CryptoBench pLM-NN baseline and UniPocket. Its released checkpoint's AUC and AUPRC coincide with the Seq2Pocket row below to three decimals; Phase 365 matched its per-residue predictions to our chains and found zero label disagreements, so the two rows are one model scored twice. The MCC differs (0.472 here against Seq2Pocket's independently verified 0.460) and only the threshold-dependent metric differs, which points to a preprint-to-journal revision; unresolved without the preprint PDF. PAM also reports it at 0.882 pooled on CB-full.", src="pam"),
  dict(m="Seq2Pocket (Bioinformatics 42(10):btag778, 2026-10-16)", set="184 chains · 55,572 residues · 5.68% positive", unit=184, avg="pooled", auc=.894, pr=.475, mcc=.460, paired=PAIRED_S2P, note="single fine-tuned ESM2-3B model; MCC 0.473 without its smoothing step; same label definition and near-identical positive rate as ours. Cites the peer-reviewed version of record, not the superseded bioRxiv preprint. On our own 182 chains its released predictions score 0.89448 AUC / 0.47744 AUPRC, and our +0.0196 margin over it IS significant under a paired chain bootstrap — the one established win in this table. See the row above on its identity.", src="seq2pocket"),
  dict(m="Crypsis 0.3 hybrid (elastic-network motions + buried-pocket grid + ESM2-650M)", set="222 structures", unit=222, avg="pooled", auc=.892, pr=.396, mcc=None, status="repository; manuscript in preparation, no preprint or venue", note="ROC-AUC 0.892 (95% CI 0.874–0.907), AUPRC 0.396 (0.351–0.442). Its headline 0.928 is a MEDIAN per-protein AUC and must never be ranked against a macro mean. MCC and F1 are not reported anywhere for Crypsis. Publishes no per-residue predictions, so no paired test against it is possible — its +0.022 nominal margin is untestable rather than unproven.", src="crypsis"),
  dict(m="CryptoBench baseline, recomputed on Seq2Pocket’s 184-chain single-chain subset", set="same 184 chains", unit=184, avg="pooled", auc=.871, pr=.382, mcc=.395, note="Seq2Pocket's table credits these to the prior work without stating that they are a recomputation, but they cannot be CryptoBench's published values, which are 0.86/0.36/0.39 on 222 structures — so the row must have been rescored on Seq2Pocket's own subset", src="seq2pocket"),
  dict(m="CryptoBench model, as published (CB-full)", set="CryptoBench full test split · 222 structures", unit=222, avg="pooled", auc=.86, pr=.36, mcc=.39, note="ESM2-3B + neural network", src="cryptobench"),
  dict(m="P2Rank on apo structures (CB-P2RANK-apo)", set="single-chain apo subset", unit=184, avg="pooled", auc=.81, pr=.21, mcc=.27, note="general pocket tool, not cryptic-specific", src="cryptobench"),
  dict(m="PocketMiner (CB-PM)", set="subset; 60 structures could not be scored", unit=162, avg="pooled", auc=.76, pr=.19, mcc=.22, note="structure-based cryptic-site model. Transfers badly in the other direction too: 0.87 on its own test set against 0.499 reported on a CryptoBench-derived evaluation.", src="cryptobench"),
  dict(m="P2Rank on holo structures (CB-P2RANK-holo)", set="ligand-bound structures", unit=184, avg="pooled", auc=.89, pr=.34, mcc=.38, note="uses the bound structure, so not an apo prediction; shown for reference", src="cryptobench"),
 ],
 macro=[
  dict(m="TDA-EGNN, final model (this work)", set="%d proteins" % m["n_macro"], unit=m["n_macro"], avg="macro-mean", auc=m["macro"]["roc"], pr=m["macro"]["pr"], mcc=m["macro"]["mcc"], f1=m["macro"]["f1"], ours=True, note="structure-averaged; official labels; threshold tuned on validation"),
  dict(m="PAM (TabICLv2 + fine-tuned ESM2-3B PCs)", set="CB-P2RANK-apo · 184 structures", unit=184, avg="macro-mean", auc=.874, pr=.520, mcc=.426, f1=None, status="repository; manuscript in preparation", note="the per-protein convention of the same run as the pooled PAM row; our macro margins over it are +0.005 ROC-AUC and +0.015 AUPRC, both well inside what this benchmark can resolve. PAM's weighted F1 of 0.930 spans both classes and is not comparable to our positive-class F1.", src="pam"),
  dict(m="UniPocket (ACM-BCB 2026)", set="193 proteins", unit=193, avg="macro-mean", auc=.816, pr=.410, mcc=None, f1=None, note="AUC re-confirmed as macro-averaged; the 0.410 is an average precision, macro-averaged across the 193 proteins — the paper never writes 'AUPRC'", src="unipocket"),
  dict(m="Algebraic Counting Field (arXiv, Oct 2026)", set="192 units — EVALUATION SPLIT UNVERIFIED", unit=192, avg="macro-mean", auc=.799, pr=.376, mcc=.304, f1=.333, flag="unverified split", note="accepted at Pacific Symposium on Biocomputing 2027 and explicitly macro-averaged, both primary-verified. But two independent readings of the paper disagree, unresolved, over whether these values come from the designated CryptoBench test split or from halvings of the training fold. Its own Table 1 contains both partitions and the residue count for the 192-unit test subset is printed as a dash, which makes the confusion plausible in either direction. Do not rank this row until a human confirms the partition.", src="acf"),
  dict(m="P2Rank 2.5, same protocol as above", set="192 units", unit=192, avg="macro-mean", auc=.793, pr=.358, mcc=.285, f1=.302, flag="unverified split", note="reported in the same paper, so it carries the same split caveat", src="acf"),
  dict(m="CryptoBench pLM-NN, reconstructed by ACF on its 192 units", set="192 units", unit=192, avg="macro-mean", auc=.8235, pr=None, mcc=None, f1=None, note="the best available anchor for what a CryptoBench-style pLM baseline scores under macro-averaging, and a better comparison for the macro rows than any transcribed pooled figure. ACF reconstructs PocketMiner at 0.7523 on the same units.", src="acf"),
  dict(m="ENSEMBITS descriptive ESM2-3B probe (arXiv:2605.13789 v3)", set="222 apo test entries", unit=222, avg="macro-mean", auc=.828, pr=.409, mcc=None, f1=None, note="NOT a predictor — the paper explicitly disclaims being one, and states the probe deviates from CryptoBench's pLM-NN protocol in training folds, epoch selection, regularisation, batch size and standardisation. Included because a plain embedding probe at 0.828 already exceeds several dedicated predictors, which bounds how much of this table's spread is method rather than representation. Its own best tokenizer manages 0.644/0.165.", src="ensembits"),
 ],
 pocketminer=[
  dict(m="PocketMiner", set="its own test set, 24 + 4 + 7 = 35 proteins", unit=35, avg="pooled", auc="0.87", pr="-", note="value as reported in its paper. The paper never prints the total 35: it is the sum of 24 apo structures forming ligand-binding cryptic pockets, 4 hyper-rigid proteins and 7 extensively screened proteins. The '35 proteins' that does appear in its Discussion refers to the TRAINING set."),
  dict(m="TDA-EGNN, final model (this work)", set="same set, 34 usable proteins, pooled", unit=34, avg="pooled", auc="0.953", pr="0.936", ours=True, note="0.975 on the 6 proteins with no relative in training data (Phase 322e, structure-averaged inference)"),
  dict(m="ProMoSite", set="full PocketMiner test set — '38 protein–ligand binding pairs or rigid proteins'", unit=38, avg="pooled", auc="0.91", pr="0.84", note="CORRECTED: these values are on the FULL PocketMiner test set, not a 19-pair subset, so ProMoSite is a valid comparator on this tier. The paper states 'For comparison with baselines that predict residue-level probabilities, we use the full PocketMiner test set.' The 19-pair NeuralPLexer-filtered subset is a separate DCA success-rate analysis (78.9% at 4.0 Å) for which no AUC or PR-AUC is reported at all. Its PR-AUC of 0.84 sits far above every CryptoBench PR-AUC (0.19–0.49) almost certainly because this test set's positive rate is much higher than CryptoBench's 5.68%.", src="promosite"),
  dict(m="AE-PocketMiner (bioRxiv, May 2026)", set="PocketMiner test set", unit=None, avg="unknown", auc="not retrieved", pr="not retrieved", note="reported to beat PocketMiner; its abstract contains no metric of any kind and the full text is licensed cc_no, so seven independent retrieval routes all failed. A human with the PDF is required; retrying will not help.", src="aepm"),
 ],
 sources=dict(
  cryptobench=("CryptoBench, Bioinformatics 2025 (Table 5; GitHub README)", "https://github.com/skrhakv/CryptoBench/"),
  seq2pocket=("Seq2Pocket, Bioinformatics 42(10):btag778, published 2026-10-16", "https://doi.org/10.1093/bioinformatics/btag778"),
  pam=("PAM / PocketICL repository and Zenodo archive (per-residue predictions, CC BY 4.0)", "https://doi.org/10.5281/zenodo.23882678"),
  crypsis=("Crypsis repository", "https://github.com/juvenalyosa/crypsis"),
  crypticity=("A benchmark selected for crypticity (preprint + results/ tables)", "https://github.com/pmfran4252-afk/cryptic-site-benchmark"),
  unipocket=("UniPocket, ACM-BCB 2026", "https://doi.org/10.1145/3807503.3819482"),
  acf=("Algebraic Counting Field, arXiv:2610.00988", "https://arxiv.org/abs/2610.00988"),
  ensembits=("ENSEMBITS, arXiv:2605.13789 v3 (Table 28)", "https://arxiv.org/abs/2605.13789"),
  promosite=("ProMoSite, J Cheminform 2026;18:93, doi 10.1186/s13321-026-01227-0", "https://pmc.ncbi.nlm.nih.gov/articles/PMC13371367/"),
  aepm=("AE-PocketMiner, bioRxiv 2026 (full text not retrievable, cc_no)", "https://www.biorxiv.org/content/10.64898/2026.05.21.726899v1"),
  pocketminer=("PocketMiner, Nat. Commun. 2023", "https://doi.org/10.1038/s41467-023-36699-3")))
# template.html renders only m/set/auc/pr/mcc/f1/note/ours/src, so fold the structured fields
# (unit, avg, status, paired, flag) into the two strings it does render. Nothing is lost in the HTML.
for tier in ("pooled", "macro", "pocketminer"):
    for r in D[tier]:
        conv = r.get("avg")
        if conv and conv not in r["set"]:
            r["set"] = "%s · %s" % (r["set"], conv)
        pre = []
        if r.get("flag"): pre.append("[%s]" % r["flag"].upper())
        if r.get("status"): pre.append("Publication status: %s." % r["status"])
        if r.get("paired"): pre.append("Against this work: %s." % r["paired"])
        if pre:
            r["note"] = " ".join(pre) + " " + r.get("note", "")

json.dump(D, open("benchmark_data.json", "w"), indent=1)
import csv
with open("benchmark_table.csv", "w", newline="") as f:
    w = csv.writer(f); w.writerow(["tier", "method", "test_set", "units", "averaging", "auc", "auprc_or_pr", "mcc", "paired_test", "status", "source"])
    for r in D["pooled"]: w.writerow(["pooled residue-level, CryptoBench", r["m"], r["set"], r["unit"], r["avg"], r["auc"], r["pr"], r["mcc"], r.get("paired", ""), r.get("status", ""), r.get("src", "this work")])
    for r in D["macro"]: w.writerow(["per-protein macro, CryptoBench", r["m"], r["set"], r["unit"], r["avg"], round(r["auc"], 4), r["pr"] if r["pr"] is None else round(r["pr"], 3), r["mcc"] if r["mcc"] is None else round(r["mcc"], 3), r.get("flag", ""), r.get("status", ""), r.get("src", "this work")])
    for r in D["pocketminer"]: w.writerow(["PocketMiner test set (different label regime)", r["m"], r["set"], r["unit"], r["avg"], r["auc"], r["pr"], "", "", "", r.get("src", "this work")])
    for r in cryptic: w.writerow(["strictly cryptic (16 matched proteins, P09889 excluded), per-protein AUC", r["model"], "16 proteins", 16, "macro-mean", r["auc"], "P@20=%s R@20=%s" % (r["p20"], r["r20"]), "", "", "", "crypticity" if r["color"] != "c1" else "this work"])
T = open("template.html").read(); assert T.count("/*DATA*/") == 1
open("index.html", "w").write(T.replace("/*DATA*/", json.dumps(D)))
print("ok", D["cryptic"]["n"], "| pooled", len(D["pooled"]), "macro", len(D["macro"]), "pm", len(D["pocketminer"]))
