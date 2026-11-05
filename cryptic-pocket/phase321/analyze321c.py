"""Phase 321c analysis (pre-registered in build_nb321c.py). PRIMARY: pooled PR-AUC on all 182 CryptoBench test chains (official union labels),
8-seed ensemble, sibling-averaged (mean probability over apo + siblings) vs apo-only, paired 95% chain bootstrap (2000) excluding zero.
Secondary: pooled ROC; MCC at the threshold that maximises the apo ensemble's MCC on the 60 val chains (same threshold for both arms);
per-protein AUC/AP/P@20 on the covered test chains; the 16 strictly cryptic proteins (Phase 276 rule, main-site labels): per-protein AUC
and the head-to-head P@20 / hit@20 protocol of benchmark/cryptic_head2head.py.
usage: python3 analyze321c.py <phase321c_test_preds.pt> <out_prefix>"""
import sys, json
from pathlib import Path
import numpy as np, torch
from sklearn.metrics import roc_auc_score, average_precision_score, matthews_corrcoef
CP = Path(__file__).resolve().parents[1]
S = torch.load(sys.argv[1], map_location="cpu", weights_only=False)["stack3"]["seeds"]; OUT = sys.argv[2]
SEEDS = sorted(S); K = sorted(S[SEEDS[0]]["test"]); T0 = S[SEEDS[0]]["test"]
Y = {k: T0[k]["y"].astype(int) for k in K}; YM = {k: T0[k]["y_main"].astype(int) for k in K}
def comb(v): return np.concatenate([v["p"][None], v["ps"].astype(np.float32)]).mean(0) if len(v["ps"]) else v["p"]
EB = {k: np.mean([S[s]["test"][k]["p"] for s in SEEDS], 0) for k in K}; ES = {k: np.mean([comb(S[s]["test"][k]) for s in SEEDS], 0) for k in K}
COV = [k for k in K if len(T0[k]["ps"])]
print(f"seeds {SEEDS}; test chains {len(K)}, with >= 1 sibling {len(COV)}")
cat = lambda D, ks: np.concatenate([D[k] for k in ks])
def pooled(Pd, ks): return average_precision_score(cat(Y, ks), cat(Pd, ks))
rng = np.random.default_rng(0)
def boot(PA, PB, ks, fn=pooled, n=2000):
    b = [fn(PA, s) - fn(PB, s) for s in ([ks[j] for j in rng.integers(0, len(ks), len(ks))] for _ in range(n))]
    return dict(n=len(ks), apo=fn(PB, ks), sib=fn(PA, ks), diff=fn(PA, ks) - fn(PB, ks), ci=[float(np.percentile(b, 2.5)), float(np.percentile(b, 97.5))])
R = {}
R["pooled_pr_all"] = r = boot(ES, EB, K); verdict = "CONFIRMED" if r["ci"][0] > 0 else "not confirmed"
print(f"PRIMARY pooled PR, 182 test chains: apo {r['apo']:.4f}, sibling-averaged {r['sib']:.4f}, {r['diff']:+.4f} (95% CI {r['ci'][0]:+.4f} to {r['ci'][1]:+.4f}) -> {verdict}"); R["verdict"] = verdict
R["pooled_roc_all"] = r = boot(ES, EB, K, lambda Pd, ks: roc_auc_score(cat(Y, ks), cat(Pd, ks)))
print(f"pooled ROC: apo {r['apo']:.4f}, sib {r['sib']:.4f}, {r['diff']:+.4f} (CI {r['ci'][0]:+.4f} to {r['ci'][1]:+.4f})")
R["pooled_pr_cov"] = r = boot(ES, EB, COV); print(f"pooled PR on the {len(COV)} covered chains: apo {r['apo']:.4f}, sib {r['sib']:.4f}, {r['diff']:+.4f} (CI {r['ci'][0]:+.4f} to {r['ci'][1]:+.4f})")
V = sorted(S[SEEDS[0]]["val"]); vy = np.concatenate([S[SEEDS[0]]["val"][k]["y"] for k in V]); vp = np.concatenate([np.mean([S[s]["val"][k]["p"] for s in SEEDS], 0) for k in V])
ths = np.linspace(0.05, 0.95, 91); thr = float(ths[np.argmax([matthews_corrcoef(vy, vp >= t) for t in ths])])
R["mcc"] = r = boot(ES, EB, K, lambda Pd, ks: matthews_corrcoef(cat(Y, ks), cat(Pd, ks) >= thr), n=500); r["threshold"] = thr
print(f"MCC at val-chosen threshold {thr:.2f}: apo {r['apo']:.4f}, sib {r['sib']:.4f}, {r['diff']:+.4f} (CI {r['ci'][0]:+.4f} to {r['ci'][1]:+.4f})")
p20 = lambda y_, p_: y_[np.argsort(-p_)[:20]].mean()
def perprot(ks, Yd, tag):
    ks = [k for k in ks if 0 < Yd[k].sum() < len(Yd[k])]
    for met, fn in (("auc", roc_auc_score), ("ap", average_precision_score), ("p20", p20)):
        a = np.array([fn(Yd[k], ES[k]) for k in ks]); b = np.array([fn(Yd[k], EB[k]) for k in ks]); d = a - b
        bd = [d[rng.integers(0, len(d), len(d))].mean() for _ in range(2000)]
        R[f"pp_{tag}_{met}"] = r = dict(n=len(ks), apo=float(b.mean()), sib=float(a.mean()), diff=float(d.mean()), ci=[float(np.percentile(bd, 2.5)), float(np.percentile(bd, 97.5))], up=int((d > 0).sum()), down=int((d < 0).sum()))
        print(f"  per-protein {met.upper():3s} {tag:8s} n={r['n']:3d}: {r['apo']:.4f} -> {r['sib']:.4f}, {r['diff']:+.4f} (CI {r['ci'][0]:+.4f} to {r['ci'][1]:+.4f}), up {r['up']} / down {r['down']}")
perprot(COV, Y, "covered"); perprot(K, Y, "all")
L = json.load(open(CP / "phase276" / "phase276a_crypticity_labels.json"))
uni = {tuple(k.rsplit("_", 1)): v["uniprot"] for k, v in L.items()}; lab = {tuple(k.rsplit("_", 1)): v["label"] for k, v in L.items()}
STRICT = [k for k in K if lab.get(k) == "cryptic" and 0 < YM[k].sum() < len(YM[k])]
print(f"strictly cryptic test proteins {len(STRICT)}, with >= 1 sibling {sum(k in COV for k in STRICT)}"); perprot(STRICT, YM, "strict")
theirs = json.load(open(CP / "benchmark" / "topk_cryptic.json")); p2 = {r["gid"]: r for r in json.load(open(CP / "benchmark" / "topk_p2rank.json"))}
ours = {uni[k]: k for k in STRICT}; common = sorted(set(ours) & set.intersection(*[set(r["gid"] for r in rows) for rows in theirs.values()]) & set(p2))
def tk(y, p): idx = np.argsort(-p); h = int(y[idx[:20]].sum()); return {"precision@20": h / 20, "success@20": float(h > 0), "success@10": float(y[idx[:10]].sum() > 0)}
R["strict"] = dict(n=len(common), rows={})
for name, Pd in (("this work, apo", EB), ("this work, sibling-averaged", ES)):
    v = [tk(YM[ours[g]], Pd[ours[g]]) for g in common]; R["strict"]["rows"][name] = {m: float(np.mean([x[m] for x in v])) for m in v[0]}
for name, rows in list(theirs.items()) + [("P2Rank 2.5", list(p2.values()))]:
    d = {r["gid"]: r for r in rows}; R["strict"]["rows"][name] = {m: float(np.mean([d[g][m] for g in common])) for m in ("precision@20", "success@20", "success@10")}
print(f"strict-cryptic head-to-head, main-site labels, {len(common)} proteins")
for name, r in R["strict"]["rows"].items(): print(f"  {name:28s} P@20 {r['precision@20']:.3f}  hit@10 {r['success@10']:.2f}  hit@20 {r['success@20']:.2f}")
json.dump(R, open(OUT + "_summary.json", "w"), indent=1, default=float)
