"""Phase 322 analysis (pre-registered in build_nb322b.py and the README before any Phase 322b output).
PRIMARY: pooled held-out PR-AUC of the 8-seed ensemble on the CV chains that have NO Phase 321a PDB sibling but have a Phase 322a AlphaFold
model ("primary set"), mean probability over apo + AlphaFold model vs apo-only, paired 95% chain bootstrap (2000) excluding zero.
GUARD: on all CV chains with an AlphaFold model, the deployed combination extended with the model (mean over apo + PDB siblings + AlphaFold)
vs the deployed combination (mean over apo + PDB siblings) must not have its CI entirely below zero.
Secondary: the cryptic-enriched part of the primary set; all 760 chains (deployed + AlphaFold vs deployed); pLDDT strata (mean over mapped
residues >= 90 vs < 90); site motion (apo -> model site CA RMSD > 2 A vs <= 2 A); AlphaFold-only prediction vs apo; a balanced combiner
(mean of apo, PDB-sibling mean, AlphaFold) vs deployed; per-seed pooled PR on the primary set (t and Wilcoxon); ensemble per-protein AUC/AP/P@20.
usage: python3 analyze322.py <phase322b_cv_preds.pt> <phase322a_summary.json> <out_prefix>"""
import sys, json
from pathlib import Path
import numpy as np, torch
from scipy.stats import ttest_rel, wilcoxon
from sklearn.metrics import roc_auc_score, average_precision_score
P = torch.load(sys.argv[1], map_location="cpu", weights_only=False); A = P["preds"]["stack3"]; ST = json.load(open(sys.argv[2]))["stats"]; OUT = sys.argv[3]
C = json.load(open(Path(__file__).resolve().parents[1] / "phase300" / "crypticity_counts.json"))
SEEDS = sorted(A); K = sorted(A[SEEDS[0]]); Y = {k: A[SEEDS[0]][k]["y"] for k in K}; kk = lambda k: f"{k[0]}_{k[1]}"
print(f"seeds {SEEDS}; early-stopping epochs median {np.median(P['epochs']['stack3']):.0f}")
def comb(v, how):
    apo = v["p"][None]; ps = v["ps"].astype(np.float32); pa = v["pa"].astype(np.float32)
    if how == "apo": return v["p"]
    if how == "apo_af": return np.concatenate([apo, pa]).mean(0) if len(pa) else v["p"]
    if how == "dep": return np.concatenate([apo, ps]).mean(0)
    if how == "dep_af": return np.concatenate([apo, ps, pa]).mean(0)
    if how == "af_only": return pa.mean(0) if len(pa) else v["p"]
    if how == "balanced":
        parts = [v["p"]] + ([ps.mean(0)] if len(ps) else []) + ([pa.mean(0)] if len(pa) else []); return np.mean(parts, 0)
    raise ValueError(how)
HOWS = ("apo", "apo_af", "dep", "dep_af", "af_only", "balanced")
E = {h: {k: np.mean([comb(A[s][k], h) for s in SEEDS], 0) for k in K} for h in HOWS}
ENR = [k for k in K if kk(k) in C and C[kk(k)]["apo"] <= 414]
AFC = [k for k in K if len(A[SEEDS[0]][k]["pa"])]; NOSIB = [k for k in K if not len(A[SEEDS[0]][k]["ps"])]
PRI = [k for k in AFC if k in NOSIB]; PRI_ENR = [k for k in PRI if k in ENR]
print(f"CV {len(K)} chains; cryptic-enriched {len(ENR)}; with an AlphaFold model {len(AFC)}; without a PDB sibling {len(NOSIB)}; "
      f"primary set (model, no PDB sibling) {len(PRI)}, of which cryptic-enriched {len(PRI_ENR)}")
def pooled(Pd, ks): return average_precision_score(np.concatenate([Y[k] for k in ks]), np.concatenate([Pd[k] for k in ks]))
rng = np.random.default_rng(0)
def boot(PA, PB, ks, n=2000):
    b = [pooled(PA, s) - pooled(PB, s) for s in ([ks[j] for j in rng.integers(0, len(ks), len(ks))] for _ in range(n))]
    return dict(n=len(ks), base=pooled(PB, ks), new=pooled(PA, ks), diff=pooled(PA, ks) - pooled(PB, ks), ci=[float(np.percentile(b, 2.5)), float(np.percentile(b, 97.5))])
def show(tag, r, a="apo", b="new"):
    print(f"  pooled PR {tag:28s} n={r['n']:3d}: {r['base']:.4f} -> {r['new']:.4f}, {r['diff']:+.4f} (95% CI {r['ci'][0]:+.4f} to {r['ci'][1]:+.4f})")
S = {}
S["primary"] = r = boot(E["apo_af"], E["apo"], PRI); print("[PRIMARY apo + AlphaFold vs apo, chains with no PDB sibling]"); show("primary", r)
S["guard"] = g = boot(E["dep_af"], E["dep"], AFC); print("[GUARD deployed + AlphaFold vs deployed, all chains with a model]"); show("guard", g)
verdict = "CONFIRMED" if r["ci"][0] > 0 and g["ci"][1] >= 0 else ("confirmed on the primary set but FAILS the guard" if r["ci"][0] > 0 else "not confirmed")
print(f"PRIMARY -> {verdict}"); S["verdict"] = verdict
PL = {k: ST[kk(k)]["sibs"][0]["plddt_mean"] for k in AFC}; MV = {k: ST[kk(k)]["sibs"][0]["rmsd_site"] for k in AFC}
print("[secondary]")
for tag, ks, a, b in (("primary_enr", PRI_ENR, "apo_af", "apo"), ("all_dep_af_vs_dep", K, "dep_af", "dep"), ("afc_apo_af_vs_apo", AFC, "apo_af", "apo"),
                      ("pri_plddt>=90", [k for k in PRI if PL[k] >= 90], "apo_af", "apo"), ("pri_plddt<90", [k for k in PRI if PL[k] < 90], "apo_af", "apo"),
                      ("pri_site_moved>2A", [k for k in PRI if MV[k] > 2], "apo_af", "apo"), ("pri_site_still", [k for k in PRI if not MV[k] > 2], "apo_af", "apo"),
                      ("pri_af_only_vs_apo", PRI, "af_only", "apo"), ("afc_balanced_vs_dep", AFC, "balanced", "dep"), ("afc_dep_af_vs_apo", AFC, "dep_af", "apo")):
    if len(ks) < 10: print(f"  {tag}: only {len(ks)} chains, skipped"); continue
    S[f"pooled_{tag}"] = rr = boot(E[a], E[b], ks); show(f"{tag} [{a} vs {b}]", rr)
x = np.array([pooled({k: comb(A[s][k], "apo_af") for k in K}, PRI) for s in SEEDS]); y = np.array([pooled({k: A[s][k]["p"] for k in K}, PRI) for s in SEEDS])
S["per_seed_primary"] = v = dict(base=y.mean(), new=x.mean(), delta=float((x - y).mean()), up=int((x > y).sum()), t_p=float(ttest_rel(x, y).pvalue),
                                 w_p=float(wilcoxon(x - y).pvalue) if np.any(x != y) else 1.0)
print(f"per-seed pooled PR on the primary set: {v['base']:.4f} -> {v['new']:.4f}, {v['delta']:+.4f} {v['up']}/{len(SEEDS)}  t p={v['t_p']:.3g}  W p={v['w_p']:.3g}")
p20 = lambda y_, p_: y_[np.argsort(-p_)[:20]].mean()
for tag, ks, a, b in (("primary", PRI, "apo_af", "apo"), ("afc_dep", AFC, "dep_af", "dep"), ("all_dep", K, "dep_af", "dep")):
    ks = [k for k in ks if 0 < Y[k].sum() < len(Y[k])]
    for met, fn in (("auc", roc_auc_score), ("ap", average_precision_score), ("p20", p20)):
        aa = np.array([fn(Y[k], E[a][k]) for k in ks]); bb = np.array([fn(Y[k], E[b][k]) for k in ks]); d = aa - bb
        bd = [d[rng.integers(0, len(d), len(d))].mean() for _ in range(2000)]
        S[f"ens_{tag}_{met}"] = rr = dict(n=len(ks), base=float(bb.mean()), new=float(aa.mean()), diff=float(d.mean()),
                                          ci=[float(np.percentile(bd, 2.5)), float(np.percentile(bd, 97.5))], up=int((d > 0).sum()), down=int((d < 0).sum()))
        print(f"  ensemble per-protein {met.upper():3s} {tag:10s} [{a} vs {b}] n={rr['n']:3d}: {rr['base']:.4f} -> {rr['new']:.4f}, {rr['diff']:+.4f} "
              f"(CI {rr['ci'][0]:+.4f} to {rr['ci'][1]:+.4f}), up {rr['up']} / down {rr['down']}")
json.dump(S, open(OUT + "_summary.json", "w"), indent=1, default=float)
