"""Phase 370: what is different about CryptoBench's 16 strict cryptic chains?

Phase 369 established the gap: csb98 scores 0.849 per protein [0.814, 0.881] while CryptoBench's
16 strict cryptic chains score 0.636, difference +0.213 with CI [+0.062, +0.368]. Both cohorts are
cryptic by the same published voxel rule and indistinguishable in severity. This compares them on
every covariate available on both sides, with no selection among the results.

usage: python3 -I cmp370.py
"""
import json, os, sys, collections
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np
import torch
from scipy.stats import mannwhitneyu, rankdata, spearmanr

CP = "/Users/shivenkhurana/bioproj/cryptic-pocket"
J = json.load(open(CP + "/phase369/p369_csb98.json"))
CSB = {k: v for k, v in J["chains"].items() if v.get("auc") is not None}
B = {"%s_%s" % (r["apo"].lower(), r["apo_chain"]): r
     for r in json.load(open(CP + "/phase276/cryptic_benchmark.json")) if r["label"] == "cryptic"}
L = json.load(open(CP + "/phase276/phase276a_crypticity_labels.json"))
D = json.load(open(CP + "/cryptobench_dataset.json"))
CB16 = {k for k, v in L.items() if v.get("label") == "cryptic"}

# per-chain CryptoBench predictions (8-seed ensemble of the 284w1 arm)
d = torch.load(CP + "/phase284/results/phase284w1_full_preds.pt", map_location="cpu",
               weights_only=False)
acc = {}
for s in d["seeds"]:
    for kt, e in d["seeds"][s]["test"].items():
        key = "%s_%s" % (kt[0], kt[1])
        pr = np.asarray(e["p"], float).ravel()
        if key not in acc:
            acc[key] = [np.zeros_like(pr), np.asarray(e["y"], float).ravel(), 0]
        acc[key][0] += pr; acc[key][2] += 1


def auc_of(y, p):
    y = np.asarray(y, float); p = np.asarray(p, float)
    n1 = y.sum(); n0 = len(y) - n1
    if n1 == 0 or n0 == 0:
        return None
    return float((rankdata(p)[y == 1].sum() - n1 * (n1 + 1) / 2) / (n1 * n0))


def topk_prec(y, p, k):
    y = np.asarray(y); p = np.asarray(p)
    idx = np.argsort(-p)[:k]
    return float(y[idx].sum() / min(k, len(y)))


def best_rank(y, p):
    """rank of the highest-scoring labelled residue, as a fraction of the chain (0 = top)"""
    y = np.asarray(y); p = np.asarray(p)
    r = (-p).argsort().argsort()
    return float(r[y == 1].min() / len(y))


rows = {"csb98": [], "cb16": []}
for k, v in CSB.items():
    y, p = v["y"], v["p"]
    rows["csb98"].append(dict(key=k, auc=v["auc"], n_res=v["n_res"], n_pos=v["n_pos"],
                              rate=v["n_pos"] / v["n_res"], n_struct=v.get("n_structures"),
                              top10=topk_prec(y, p, 10), top20=topk_prec(y, p, 20),
                              best=best_rank(y, p)))
for k in sorted(CB16):
    if k not in acc:
        continue
    ps, yv, n = acc[k]
    p = ps / n
    a = auc_of(yv, p)
    if a is None:
        continue
    rows["cb16"].append(dict(key=k, auc=a, n_res=len(yv), n_pos=int(yv.sum()),
                             rate=float(yv.sum() / len(yv)),
                             top10=topk_prec(yv, p, 10), top20=topk_prec(yv, p, 20),
                             best=best_rank(yv, p)))

print("cohort sizes: csb98 %d, cb16 %d\n" % (len(rows["csb98"]), len(rows["cb16"])))
FIELDS = ["auc", "n_res", "n_pos", "rate", "top10", "top20", "best"]
print("%-8s %22s %22s %10s %9s" % ("field", "csb98 (median [IQR])", "cb16 (median [IQR])",
                                   "MW p", "verdict"))
out = {}
for f in FIELDS:
    a = np.array([r[f] for r in rows["csb98"]], float)
    b = np.array([r[f] for r in rows["cb16"]], float)
    pv = mannwhitneyu(a, b, alternative="two-sided").pvalue
    sa = "%.3f [%.3f-%.3f]" % (np.median(a), *np.percentile(a, [25, 75]))
    sb = "%.3f [%.3f-%.3f]" % (np.median(b), *np.percentile(b, [25, 75]))
    print("%-8s %22s %22s %10.4f %9s" % (f, sa, sb, pv, "DIFFERS" if pv < 0.05 else "-"))
    out[f] = dict(csb98_median=float(np.median(a)), cb16_median=float(np.median(b)), mw_p=float(pv))

# how many annotated binding sites does each CryptoBench chain have?
nsites = {}
for k in CB16:
    pdb = k.split("_")[0]
    ch = k.split("_", 1)[1]
    ents = [e for e in D.get(pdb, []) if e.get("apo_chain") == ch]
    ligs = {(e.get("ligand"), e.get("ligand_chain"), e.get("ligand_index")) for e in ents}
    nsites[k] = len(ligs)
print("\nCryptoBench strict cryptic chains: annotated ligand sites per chain")
print("  distribution:", dict(collections.Counter(nsites.values())))
print("  mean %.2f, median %.1f" % (np.mean(list(nsites.values())), np.median(list(nsites.values()))))
print("  (the csb benchmark annotates exactly one site per chain by construction)")
multi = [k for k, n in nsites.items() if n > 1]
if multi:
    am = np.array([r["auc"] for r in rows["cb16"] if r["key"] in multi])
    ao = np.array([r["auc"] for r in rows["cb16"] if r["key"] not in multi])
    print("  cb16 with >1 site (n=%d): mean AUC %.4f | single site (n=%d): mean AUC %.4f"
          % (len(am), am.mean() if len(am) else float("nan"), len(ao),
             ao.mean() if len(ao) else float("nan")))
    out["cb16_multisite"] = dict(n_multi=len(am), n_single=len(ao),
                                 auc_multi=float(am.mean()) if len(am) else None,
                                 auc_single=float(ao.mean()) if len(ao) else None)
out["nsites"] = nsites
json.dump(out, open(CP + "/phase370/p370_cmp.json", "w"), indent=1, default=float)
print("\nwrote p370_cmp.json")
