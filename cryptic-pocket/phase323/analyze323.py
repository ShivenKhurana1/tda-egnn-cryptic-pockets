"""Phase 323 test confirmation (pre-registered in the README and explore323_cv.py before any test number). PRIMARY: pooled PR-AUC on all
182 CryptoBench test chains (official union labels), 8-seed ensemble, the CV-chosen per-structure weights (family B, w_apo w_sib w_model from
explore323_cv.py) vs the deployed equal mean over apo + PDB siblings + AlphaFold model (Phase 322e), paired 95% chain bootstrap (2000) excluding zero.
Secondary: pooled ROC; MCC at the threshold that maximises the apo ensemble's MCC on the 60 val chains (same threshold for both arms); the
test chains with no PDB sibling (apo + model vs apo); deployed + model vs apo-only (total gain over Phase 310); per-protein AUC/AP/P@20 on
the chains with a model and on all chains; the strictly cryptic proteins (Phase 276 rule, main-site labels): per-protein metrics and the
head-to-head P@20 / hit@20 protocol of benchmark/cryptic_head2head.py.
GUARD: ensemble per-protein AP on all test proteins, CI not entirely below zero. Secondaries as in analyze322c.py.
usage: python3 analyze323.py <phase322e_all_preds.pt> <out_prefix> <w_apo> <w_sib> <w_model>"""
import sys, json
from pathlib import Path
import numpy as np, torch
from sklearn.metrics import roc_auc_score, average_precision_score, matthews_corrcoef
CP = Path(__file__).resolve().parents[1]
S = torch.load(sys.argv[1], map_location="cpu", weights_only=False)["stack3"]["seeds"]; OUT = sys.argv[2]; W = tuple(map(float, sys.argv[3:6]))
SEEDS = sorted(S); K = sorted(S[SEEDS[0]]["test"]); T0 = S[SEEDS[0]]["test"]
Y = {k: T0[k]["y"].astype(int) for k in K}; YM = {k: T0[k]["y_main"].astype(int) for k in K}
def comb(v, how):
    if how == "apo": return v["p"]
    ps = v["ps"].astype(np.float32); pa = v["pa"].astype(np.float32)
    if how == "eq": return np.concatenate([v["p"][None], ps, pa]).mean(0)
    if how == "w":
        wa, ws, wm = W; den = wa + ws * len(ps) + wm * len(pa)
        return v["p"] if den == 0 or not (len(ps) or len(pa)) else (wa * v["p"] + ws * ps.sum(0) + wm * pa.sum(0)) / den
    if how == "w_nosib":  # the same weights on chains with no sibling (apo + model only)
        wa, ws, wm = W; return v["p"] if not len(pa) or wa + wm == 0 else (wa * v["p"] + wm * pa.sum(0)) / (wa + wm * len(pa))
    raise ValueError(how)
E = {h: {k: np.mean([comb(S[s]["test"][k], h) for s in SEEDS], 0) for k in K} for h in ("apo", "eq", "w", "w_nosib")}
EA, EB, ES = E["apo"], E["eq"], E["w"]  # apo-only, deployed equal mean (Phase 322e headline), CV-chosen weights
print(f"weights w_apo {W[0]}, w_sib {W[1]}, w_model {W[2]}")
COV = [k for k in K if len(T0[k]["ps"])]; AFC = [k for k in K if len(T0[k]["pa"])]; NOSIB_AF = [k for k in AFC if k not in COV]
print(f"seeds {SEEDS}; test chains {len(K)}, with >= 1 PDB sibling {len(COV)}, with an AlphaFold model {len(AFC)}, model but no sibling {len(NOSIB_AF)}")
cat = lambda D, ks: np.concatenate([D[k] for k in ks])
def pooled(Pd, ks): return average_precision_score(cat(Y, ks), cat(Pd, ks))
rng = np.random.default_rng(0)
def boot(PA, PB, ks, fn=pooled, n=2000):
    b = [fn(PA, s) - fn(PB, s) for s in ([ks[j] for j in rng.integers(0, len(ks), len(ks))] for _ in range(n))]
    return dict(n=len(ks), base=fn(PB, ks), new=fn(PA, ks), diff=fn(PA, ks) - fn(PB, ks), ci=[float(np.percentile(b, 2.5)), float(np.percentile(b, 97.5))])
R = {}
R["pooled_pr_all"] = r = boot(ES, EB, K); verdict = "CONFIRMED" if r["ci"][0] > 0 else "not confirmed"
print(f"PRIMARY pooled PR, 182 test chains: equal mean {r['base']:.4f}, reweighted {r['new']:.4f}, {r['diff']:+.4f} (95% CI {r['ci'][0]:+.4f} to {r['ci'][1]:+.4f}) -> {verdict}"); R["verdict"] = verdict
ROC = lambda Pd, ks: roc_auc_score(cat(Y, ks), cat(Pd, ks))
R["pooled_roc_all"] = r = boot(ES, EB, K, ROC); print(f"pooled ROC: equal mean {r['base']:.4f}, reweighted {r['new']:.4f}, {r['diff']:+.4f} (CI {r['ci'][0]:+.4f} to {r['ci'][1]:+.4f})")
R["pooled_pr_afc"] = r = boot(ES, EB, AFC); print(f"pooled PR on the {len(AFC)} chains with a model: equal mean {r['base']:.4f}, reweighted {r['new']:.4f}, {r['diff']:+.4f} (CI {r['ci'][0]:+.4f} to {r['ci'][1]:+.4f})")
R["pooled_pr_nosib"] = r = boot(E["w_nosib"], EB, NOSIB_AF); print(f"pooled PR on the {len(NOSIB_AF)} chains with a model but no PDB sibling: equal mean {r['base']:.4f}, reweighted {r['new']:.4f}, {r['diff']:+.4f} (CI {r['ci'][0]:+.4f} to {r['ci'][1]:+.4f})")
R["pooled_pr_total"] = r = boot(ES, EA, K); print(f"total over apo-only, 182 chains: apo {r['base']:.4f}, reweighted {r['new']:.4f}, {r['diff']:+.4f} (CI {r['ci'][0]:+.4f} to {r['ci'][1]:+.4f})")
R["pooled_roc_total"] = r = boot(ES, EA, K, ROC); print(f"total pooled ROC over apo-only: {r['base']:.4f} -> {r['new']:.4f}, {r['diff']:+.4f} (CI {r['ci'][0]:+.4f} to {r['ci'][1]:+.4f})")
R["pooled_pr_eq_vs_apo"] = r = boot(EB, EA, K); print(f"check, Phase 322e step reproduced here (equal mean vs apo): {r['base']:.4f} -> {r['new']:.4f}, {r['diff']:+.4f}")
V = sorted(S[SEEDS[0]]["val"]); vy = np.concatenate([S[SEEDS[0]]["val"][k]["y"] for k in V]); vp = np.concatenate([np.mean([S[s]["val"][k]["p"] for s in SEEDS], 0) for k in V])
ths = np.linspace(0.05, 0.95, 91); thr = float(ths[np.argmax([matthews_corrcoef(vy, vp >= t) for t in ths])])
R["mcc"] = r = boot(ES, EB, K, lambda Pd, ks: matthews_corrcoef(cat(Y, ks), cat(Pd, ks) >= thr), n=500); r["threshold"] = thr
print(f"MCC at val-chosen threshold {thr:.2f}: equal mean {r['base']:.4f}, reweighted {r['new']:.4f}, {r['diff']:+.4f} (CI {r['ci'][0]:+.4f} to {r['ci'][1]:+.4f})")
R["mcc_total"] = r = boot(ES, EA, K, lambda Pd, ks: matthews_corrcoef(cat(Y, ks), cat(Pd, ks) >= thr), n=500)
print(f"MCC total over apo-only: {r['base']:.4f} -> {r['new']:.4f}, {r['diff']:+.4f} (CI {r['ci'][0]:+.4f} to {r['ci'][1]:+.4f})")
p20 = lambda y_, p_: y_[np.argsort(-p_)[:20]].mean()
def perprot(ks, Yd, tag):
    ks = [k for k in ks if 0 < Yd[k].sum() < len(Yd[k])]
    for met, fn in (("auc", roc_auc_score), ("ap", average_precision_score), ("p20", p20)):
        a = np.array([fn(Yd[k], ES[k]) for k in ks]); b = np.array([fn(Yd[k], EB[k]) for k in ks]); d = a - b
        bd = [d[rng.integers(0, len(d), len(d))].mean() for _ in range(2000)]
        R[f"pp_{tag}_{met}"] = r = dict(n=len(ks), base=float(b.mean()), new=float(a.mean()), diff=float(d.mean()), ci=[float(np.percentile(bd, 2.5)), float(np.percentile(bd, 97.5))], up=int((d > 0).sum()), down=int((d < 0).sum()))
        print(f"  per-protein {met.upper():3s} {tag:8s} n={r['n']:3d}: {r['base']:.4f} -> {r['new']:.4f}, {r['diff']:+.4f} (CI {r['ci'][0]:+.4f} to {r['ci'][1]:+.4f}), up {r['up']} / down {r['down']}")
perprot(AFC, Y, "model"); perprot(K, Y, "all"); g = R["pp_all_ap"]; R["guard"] = "passes" if g["ci"][1] >= 0 else "FAILS"; print(f"GUARD per-protein AP on all test proteins: CI {g['ci'][0]:+.4f} to {g['ci'][1]:+.4f} -> {R['guard']}")
L = json.load(open(CP / "phase276" / "phase276a_crypticity_labels.json"))
uni = {tuple(k.rsplit("_", 1)): v["uniprot"] for k, v in L.items()}; lab = {tuple(k.rsplit("_", 1)): v["label"] for k, v in L.items()}
STRICT = [k for k in K if lab.get(k) == "cryptic" and 0 < YM[k].sum() < len(YM[k])]
print(f"strictly cryptic test proteins {len(STRICT)}, with >= 1 sibling {sum(k in COV for k in STRICT)}, with a model {sum(k in AFC for k in STRICT)}"); perprot(STRICT, YM, "strict")
theirs = json.load(open(CP / "benchmark" / "topk_cryptic.json")); p2 = {r["gid"]: r for r in json.load(open(CP / "benchmark" / "topk_p2rank.json"))}
ours = {uni[k]: k for k in STRICT}; common = sorted(set(ours) & set.intersection(*[set(r["gid"] for r in rows) for rows in theirs.values()]) & set(p2))
def tk(y, p): idx = np.argsort(-p); h = int(y[idx[:20]].sum()); return {"precision@20": h / 20, "success@20": float(h > 0), "success@10": float(y[idx[:10]].sum() > 0)}
R["strict"] = dict(n=len(common), rows={})
for name, Pd in (("this work, apo", EA), ("this work, equal mean (322e)", EB), ("this work, reweighted", ES)):
    v = [tk(YM[ours[g]], Pd[ours[g]]) for g in common]; R["strict"]["rows"][name] = {m: float(np.mean([x[m] for x in v])) for m in v[0]}
for name, rows in list(theirs.items()) + [("P2Rank 2.5", list(p2.values()))]:
    d = {r["gid"]: r for r in rows}; R["strict"]["rows"][name] = {m: float(np.mean([d[g][m] for g in common])) for m in ("precision@20", "success@20", "success@10")}
print(f"strict-cryptic head-to-head, main-site labels, {len(common)} proteins")
for name, r in R["strict"]["rows"].items(): print(f"  {name:28s} P@20 {r['precision@20']:.3f}  hit@10 {r['success@10']:.2f}  hit@20 {r['success@20']:.2f}")
json.dump(R, open(OUT + "_summary.json", "w"), indent=1, default=float)
