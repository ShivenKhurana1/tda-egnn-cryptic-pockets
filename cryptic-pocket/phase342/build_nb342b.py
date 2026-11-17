#!/usr/bin/env python3
"""Phase 342b: does retrieved evidence from the PDB convert into pocket selection. Reads Phase 342a's per-residue votes, rebuilds
Phase 338's union pools with residue indices (checked against Phase 338's stored pools), adds retrieval features, and runs the
Phase 338 harness unchanged: 5-fold CV by chain on the 760 CV chains, adopt bar +0.02, Phase 327 guard, one report on test other
and strict afterwards. Both arms, strict (PRIMARY) and deploy (secondary, homology-contaminated by construction).
Also the pre-registered residue-level secondary: per-protein AUC of the retrieval prior alone and of the model multiplied by it.
usage: build_nb342b.py <output_root>"""
import json
import sys
from pathlib import Path

ROOT_OUT = Path(sys.argv[1]).resolve()
DS = "blackpearls1/phase342-retrieval-input"
C = []
md = lambda s: C.append({"cell_type": "markdown", "metadata": {}, "source": s.strip("\n")})
code = lambda s: C.append({"cell_type": "code", "execution_count": None, "metadata": {}, "outputs": [], "source": s.strip("\n")})

md("""
# Phase 342b: does retrieved evidence convert

Phase 338's harness with retrieval features added. Pre-registered in prereg342.md: primary is the strict arm's top-3 pocket
success on CV against a +0.02 bar with the Phase 327 guard, reported once on the held-out groups either way.
""")

code("""
import json, os, pickle, shutil, subprocess, sys, time
from pathlib import Path
import numpy as np
IN = next((p.parent for p in Path("/kaggle/input").rglob("chains342.json")), None)
RET = next((p.parent for p in Path("/kaggle/input").rglob("phase342a_retrieval.npz")), None)
assert IN is not None and RET is not None, [str(p) for p in Path("/kaggle/input").rglob("*")][:20]
print("input at", IN, "retrieval at", RET)
W = Path("/kaggle/temp/cp"); OUT = Path("/kaggle/working")
shutil.copytree(IN / "code", W, dirs_exist_ok=True)
print(sorted(os.listdir(W)), sorted(os.listdir(RET)))
t0 = time.time()
r = subprocess.run([sys.executable, str(W / "phase342" / "pools342.py"), str(IN / "p327_records.pkl"),
                    str(IN / "chains342.json"), str(IN / "p338_feats.pkl"), "/kaggle/temp/pools.pkl", "4"],
                   text=True, capture_output=True)
print(r.stdout[-2000:], r.stderr[-2000:]); assert r.returncode == 0
print("pools rebuilt", time.time() - t0)
""")

code("""
T = pickle.load(open("/kaggle/temp/pools.pkl", "rb"))
R = {r["key"]: r for r in pickle.load(open(IN / "p327_records.pkl", "rb"))}
M = json.load(open(IN / "chains342.json"))
Z = np.load(RET / "phase342a_retrieval.npz")
ARMS = ("strict", "deploy")
V = {a: {} for a in ARMS}
for k in Z.files:
    arm, key, what = k.split("|")
    V[arm].setdefault(key, {})[what] = Z[k]
for a in ARMS:
    cov = np.array([float((V[a][t["key"]]["cov"] > 0).mean()) for t in T])
    vote = np.array([float((V[a][t["key"]]["vote"] > 0).mean()) for t in T])
    print(f"{a:7s} chains with any aligned evidence {np.mean(cov > 0):.3f}; median residue coverage {np.median(cov):.3f}; "
          f"median share of residues with a transferred site {np.median(vote):.3f}")
""")

code("""
# pre-registered residue-level secondary: the prior alone, and the model multiplied by it
from sklearn.metrics import roc_auc_score
rng = np.random.default_rng(0)
def ci(v):
    v = np.asarray(v, float)
    return [float(np.percentile([v[rng.integers(0, len(v), len(v))].mean() for _ in range(5000)], q)) for q in (2.5, 97.5)]
resid = {}
for a in ARMS:
    for g in ("cv", "test other", "strict"):
        rows = []
        for t in T:
            if t["group"] != g: continue
            r = R[t["key"]]; y = r["y"].astype(bool)
            if not (0 < y.sum() < len(y)): continue
            v, c = V[a][t["key"]]["vote"], V[a][t["key"]]["cov"]
            prior = np.divide(v, np.maximum(c, 1e-9))
            rows.append((roc_auc_score(y, r["p"]), roc_auc_score(y, prior) if prior.max() > prior.min() else np.nan,
                         roc_auc_score(y, r["p"] * (1.0 + prior))))
        A = np.array(rows, float)
        ok = ~np.isnan(A[:, 1])
        resid[f"{a}|{g}"] = dict(n=len(A), n_prior=int(ok.sum()), model=float(A[:, 0].mean()),
                                 prior=float(np.nanmean(A[:, 1])), combined=float(A[:, 2].mean()),
                                 diff=float((A[:, 2] - A[:, 0]).mean()), diff_ci=ci(A[:, 2] - A[:, 0]))
        d = resid[f"{a}|{g}"]
        print(f"{a:7s} {g:10s} n {d['n']:4d} model AUC {d['model']:.3f} | prior alone {d['prior']:.3f} (n {d['n_prior']}) | "
              f"model x prior {d['combined']:.3f} ({d['diff']:+.3f} [{d['diff_ci'][0]:+.3f}, {d['diff_ci'][1]:+.3f}])")
""")

code("""
# pocket-level features from the per-residue prior
def addfeat(arm):
    for t in T:
        v, c = V[arm][t["key"]]["vote"], V[arm][t["key"]]["cov"]
        prior = np.divide(v, np.maximum(c, 1e-9)); n = len(v)
        for p in t["pockets"]:
            g = np.array(p["idx"], int)
            g = g[g < n]
            if len(g) == 0:
                p["f"].update(r_mean=0.0, r_max=0.0, r_sum=0.0, r_cov=0.0); continue
            p["f"].update(r_mean=float(prior[g].mean()), r_max=float(prior[g].max()),
                          r_sum=float(np.log1p(v[g].sum())), r_cov=float((c[g] > 0).mean()))
RF = ["r_mean", "r_max", "r_sum", "r_cov"]
""")

code("""
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import KFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
sys.path.insert(0, str(W / "phase327")); sys.argv = [sys.argv[0], str(IN / "p327_records.pkl")]
from pockets327 import pockets, judge, G as G327

GROUPS = ("cv", "test other", "strict")
G = {g: [t for t in T if t["group"] == g] for g in GROUPS}
P = ["lsum", "mean", "max", "lsize", "rank", "rel"]
FA = P + ["vox", "vox_atom", "depth", "nbr", "hyd", "aro", "chg", "pol", "gly"]
MODELS = {"logistic": lambda: make_pipeline(StandardScaler(), LogisticRegression(C=1.0, max_iter=2000)),
          "gbm": lambda: HistGradientBoostingClassifier(max_depth=3, max_iter=200, learning_rate=0.05, random_state=0)}
BASE = {}
for g in GROUPS:
    for r in G327[g]: BASE[r["key"]] = judge(r, pockets(r["p"], r["cen"], "grow", 30, 12.0))
succ = lambda H, k: np.array([any(h[:k]) for h in H], float)
def xy(ts, cols):
    return (np.array([[p["f"][c] for c in cols] for t in ts for p in t["pockets"]], float),
            np.array([p["hit"] for t in ts for p in t["pockets"]], int))
def order(ts, cols, m):
    H, O = [], []
    for t in ts:
        ps = t["pockets"]
        if not ps: H.append([]); O.append([]); continue
        s = m.predict_proba(np.array([[p["f"][c] for c in cols] for p in ps], float))[:, 1]
        o = [ps[i] for i in np.argsort(-s, kind="stable")]
        H.append([p["hit"] for p in o]); O.append(o)
    return H, O
def guard(O, ts):
    size = float(np.mean([np.mean([p["n"] for p in o[:3]]) if o else 0.0 for o in O]))
    n = sum(sum(p["n"] for p in o[:3]) for o in O); ns = sum(sum(p["n_site"] for p in o[:3]) for o in O)
    p20 = float(sum(t["p20"] for t in ts) / (20 * len(ts)))
    return size, float(ns / max(n, 1)), p20
cv = G["cv"]
base_cv = succ([[j["dcc"] <= 8 for j in BASE[t["key"]]] for t in cv], 3).mean()
print(f"baseline CV success@3 {base_cv:.3f}; adopt bar {base_cv + 0.02:.3f}")
""")

code("""
out = dict(residue=resid, base_cv=float(base_cv), arms={})
for arm in ARMS:
    addfeat(arm)
    FS = {"A": FA, "A+R": FA + RF, "R": RF}
    res = {}
    print(f"\\n==== arm {arm} ====")
    for fs, cols in FS.items():
        for mn, mk in MODELS.items():
            H = [None] * len(cv); O = [None] * len(cv)
            for tr, te in KFold(5, shuffle=True, random_state=0).split(np.arange(len(cv))):
                m = mk().fit(*xy([cv[i] for i in tr], cols))
                h, o = order([cv[i] for i in te], cols, m)
                for i, a, b in zip(te, h, o): H[i], O[i] = a, b
            s1, s3 = succ(H, 1).mean(), succ(H, 3).mean()
            size, prec, p20 = guard(O, cv); ok = bool(size <= 25 and prec >= 0.8 * p20)
            res[f"{fs}|{mn}"] = dict(success1=float(s1), success3=float(s3), size=size, prec=prec, ok=ok)
            print(f"  {fs:4s} {mn:8s} CV @1 {s1:.3f} @3 {s3:.3f} ({s3 - base_cv:+.3f}) size {size:5.1f} prec {prec:.3f} "
                  f"guard {'ok ' if ok else 'out'}{'  MEETS BAR' if s3 >= base_cv + 0.02 and ok else ''}")
    best = max([k for k in res if k.startswith("A+R")], key=lambda k: res[k]["success3"])
    adopted = bool(res[best]["success3"] >= base_cv + 0.02 and res[best]["ok"])
    fs, mn = best.split("|"); m = MODELS[mn]().fit(*xy(cv, FS[fs]))
    rep = {}
    print(f"  best A+R arm {best}: {'ADOPTED' if adopted else 'NOT ADOPTED'}; reported on the held-out groups either way:")
    for g in ("test other", "strict"):
        H, O = order(G[g], FS[fs], m); b = [[j["dcc"] <= 8 for j in BASE[t["key"]]] for t in G[g]]
        for k in (1, 3):
            d = succ(H, k) - succ(b, k); bs = [d[rng.integers(0, len(d), len(d))].mean() for _ in range(2000)]
            lo, hi = np.percentile(bs, [2.5, 97.5])
            print(f"    {g:10s} @{k}: {succ(H, k).mean():.3f} vs {succ(b, k).mean():.3f} ({d.mean():+.3f} [{lo:+.3f}, {hi:+.3f}])")
            rep[f"{g}|{k}"] = [float(succ(H, k).mean()), float(succ(b, k).mean()), float(d.mean()), float(lo), float(hi)]
    out["arms"][arm] = dict(cv=res, best=best, adopted=adopted, report=rep)
json.dump(out, open(OUT / "phase342b_result.json", "w"), indent=1)
print("\\nwrote phase342b_result.json")
""")

nb = dict(cells=C, metadata=dict(kernelspec=dict(display_name="Python 3", language="python", name="python3"),
                                 language_info=dict(name="python", version="3.11.0")), nbformat=4, nbformat_minor=5)
d = ROOT_OUT / "342b"; d.mkdir(parents=True, exist_ok=True)
(d / "phase342b_convert.ipynb").write_text(json.dumps(nb, indent=1) + "\n")
(d / "kernel-metadata.json").write_text(json.dumps(dict(
    id="blackpearls1/phase342b-convert", title="Phase342b Convert", code_file="phase342b_convert.ipynb",
    language="python", kernel_type="notebook", is_private=True, enable_gpu=False, enable_tpu=False, enable_internet=True,
    dataset_sources=[DS], competition_sources=[], kernel_sources=["blackpearls1/phase342a-retrieval"]), indent=2) + "\n")
print("wrote", d)
