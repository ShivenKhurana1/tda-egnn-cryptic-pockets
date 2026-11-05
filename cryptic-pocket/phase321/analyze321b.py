"""Phase 321b analysis (pre-registered in build_nb321b.py). PRIMARY: pooled held-out PR-AUC of the 8-seed ensemble on the cryptic-enriched
CV chains (Phase 300, apo <= 414) that have >= 1 Phase 321a sibling, sibling-averaged (mean probability over apo + siblings) vs apo-only,
paired 95% chain bootstrap (2000) excluding zero. GUARD: the same on all covered CV chains must not have its CI entirely below zero.
Secondary: all 760 chains; per-seed pooled PR on the primary set; ensemble per-protein AUC/AP/P@20; alternative combiners; gain split by
site motion (max sibling site CA RMSD > 2 A vs <= 2 A); fp16 rounding control.
usage: python3 analyze321b.py <phase321b_cv_preds.pt> <phase321a_summary.json> <out_prefix>"""
import sys, json
from pathlib import Path
import numpy as np, torch
from scipy.stats import ttest_rel, wilcoxon
from sklearn.metrics import roc_auc_score, average_precision_score
P = torch.load(sys.argv[1], map_location="cpu", weights_only=False); A = P["preds"]["stack3"]; ST = json.load(open(sys.argv[2]))["stats"]; OUT = sys.argv[3]
C = json.load(open(Path(__file__).resolve().parents[1] / "phase300" / "crypticity_counts.json"))
SEEDS = sorted(A); K = sorted(A[SEEDS[0]]); Y = {k: A[SEEDS[0]][k]["y"] for k in K}; kk = lambda k: f"{k[0]}_{k[1]}"
print(f"seeds {SEEDS}; early-stopping epochs median {np.median(P['epochs']['stack3']):.0f}")
lg = lambda p: np.log(np.clip(p, 1e-6, 1 - 1e-6) / (1 - np.clip(p, 1e-6, 1 - 1e-6)))
def comb(v, how):
    ps = v["ps"].astype(np.float32)
    if not len(ps): return v["p"]
    allp = np.concatenate([v["p"][None], ps])
    return {"mean": allp.mean(0), "logit": 1 / (1 + np.exp(-lg(allp).mean(0))), "sibonly": ps.mean(0), "max": allp.max(0)}[how]
ens = lambda fn: {k: np.mean([fn(A[s][k]) for s in SEEDS], 0) for k in K}
EB = ens(lambda v: v["p"]); E16 = ens(lambda v: v["p_apo16"]); EC = {h: ens(lambda v, h=h: comb(v, h)) for h in ("mean", "logit", "sibonly", "max")}
ENR = [k for k in K if kk(k) in C and C[kk(k)]["apo"] <= 414]; COV = [k for k in K if len(A[SEEDS[0]][k]["ps"])]
PRI = [k for k in ENR if k in COV]; REST = [k for k in K if k not in ENR]
print(f"CV {len(K)} chains; cryptic-enriched {len(ENR)}; with >= 1 sibling {len(COV)}; primary set (enriched and covered) {len(PRI)}")
def pooled(Pd, ks): return average_precision_score(np.concatenate([Y[k] for k in ks]), np.concatenate([Pd[k] for k in ks]))
rng = np.random.default_rng(0)
def boot(PA, PB, ks, n=2000):
    b = [pooled(PA, s) - pooled(PB, s) for s in ([ks[j] for j in rng.integers(0, len(ks), len(ks))] for _ in range(n))]
    return dict(n=len(ks), base=pooled(PB, ks), new=pooled(PA, ks), diff=pooled(PA, ks) - pooled(PB, ks), ci=[float(np.percentile(b, 2.5)), float(np.percentile(b, 97.5))])
S = {}
for tag, ks in (("primary_enr_cov", PRI), ("guard_cov", COV), ("all", K), ("enr", ENR), ("rest_cov", [k for k in REST if k in COV])):
    S[f"pooled_{tag}"] = r = boot(EC["mean"], EB, ks)
    print(f"ensemble pooled PR {tag:16s} n={r['n']:3d}: apo {r['base']:.4f}, sibling-averaged {r['new']:.4f}, {r['diff']:+.4f} (95% CI {r['ci'][0]:+.4f} to {r['ci'][1]:+.4f})")
pri, grd = S["pooled_primary_enr_cov"], S["pooled_guard_cov"]
verdict = "CONFIRMED" if pri["ci"][0] > 0 and grd["ci"][1] >= 0 else ("confirmed on cryptic chains but FAILS the guard" if pri["ci"][0] > 0 else "not confirmed")
print(f"PRIMARY -> {verdict}"); S["verdict"] = verdict
r = boot(E16, EB, K); S["fp16_control"] = r
print(f"fp16 control, all chains: apo {r['base']:.4f} vs apo rounded through fp16 {r['new']:.4f}, {r['diff']:+.5f} (CI {r['ci'][0]:+.5f} to {r['ci'][1]:+.5f}); max |dp| {max(np.abs(E16[k] - EB[k]).max() for k in K):.2e}")
for h in ("logit", "sibonly", "max"):
    r = boot(EC[h], EB, PRI); S[f"combiner_{h}"] = r
    print(f"  combiner {h:8s} on primary set: {r['base']:.4f} -> {r['new']:.4f}, {r['diff']:+.4f} (CI {r['ci'][0]:+.4f} to {r['ci'][1]:+.4f})")
x = np.array([pooled({k: comb(A[s][k], "mean") for k in K}, PRI) for s in SEEDS]); y = np.array([pooled({k: A[s][k]["p"] for k in K}, PRI) for s in SEEDS])
S["per_seed_primary"] = v = dict(base=y.mean(), new=x.mean(), delta=float((x - y).mean()), up=int((x > y).sum()), t_p=float(ttest_rel(x, y).pvalue),
                                 w_p=float(wilcoxon(x - y).pvalue) if np.any(x != y) else 1.0)
print(f"per-seed pooled PR on primary set: {v['base']:.4f} -> {v['new']:.4f}, {v['delta']:+.4f} {v['up']}/{len(SEEDS)}  t p={v['t_p']:.3g}  W p={v['w_p']:.3g}")
p20 = lambda y_, p_: y_[np.argsort(-p_)[:20]].mean()
MOVE = {k: max(s["rmsd_site"] for s in ST[kk(k)]["sibs"]) for k in COV}
sets = (("enr_cov", PRI), ("cov", COV), ("all", K), ("cov_site_moved", [k for k in COV if MOVE[k] > 2]), ("cov_site_still", [k for k in COV if MOVE[k] <= 2]))
for tag, ks in sets:
    ks = [k for k in ks if 0 < Y[k].sum() < len(Y[k])]
    for met, fn in (("auc", roc_auc_score), ("ap", average_precision_score), ("p20", p20)):
        a = np.array([fn(Y[k], EC["mean"][k]) for k in ks]); b = np.array([fn(Y[k], EB[k]) for k in ks]); d = a - b
        bd = [d[rng.integers(0, len(d), len(d))].mean() for _ in range(2000)]
        S[f"ens_{tag}_{met}"] = r = dict(n=len(ks), base=float(b.mean()), new=float(a.mean()), diff=float(d.mean()),
                                         ci=[float(np.percentile(bd, 2.5)), float(np.percentile(bd, 97.5))], up=int((d > 0).sum()), down=int((d < 0).sum()))
        print(f"  ensemble per-protein {met.upper():3s} {tag:14s} n={r['n']:3d}: {r['base']:.4f} -> {r['new']:.4f}, {r['diff']:+.4f} (CI {r['ci'][0]:+.4f} to {r['ci'][1]:+.4f}), up {r['up']} / down {r['down']}")
json.dump(S, open(OUT + "_summary.json", "w"), indent=1, default=float)
