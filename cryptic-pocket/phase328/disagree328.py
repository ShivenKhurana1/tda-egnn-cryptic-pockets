#!/usr/bin/env python3
"""Phase 328: free flexibility signal from the saved predictions, no retraining. For each residue the deployed ensemble averages the
8-seed probabilities over S structures (apo chain, ligand-free PDB siblings, AlphaFold model). The spread of those S per-structure
probabilities is a proxy for how much the region changes between conformations. Pre-registered before any output:
  328a residue level: candidates base (deployed mean), max over structures, base + lam * std over structures (lam 0.25, 0.5, 1, 2),
       base + lam * std over seeds (lam 0.5, 1). Selection on CV per-protein AUC, guarded by CV pooled PR AUC not lower than base.
       Reported once on test other and strict with a paired protein bootstrap vs base.
  328b pocket level: logistic re-ranker over the top-5 Phase 327 pockets of every chain (features: summed and mean probability, max
       probability, size, Phase 327 rank, mean structure spread; variant B adds mean apo P2Rank probability). Label: centre within 8 A
       of the site. Selection by 5-fold CV over CV chains (success@1, @3 vs the summed-probability order); then fitted on all CV chains
       and reported once on test other and strict.
  Descriptive: AUC of structure spread for site vs non-site among each chain's 30 most probable residues, per group.
usage: disagree328.py <records.pkl> <phase322e_all_preds.pt> <phase322b_cv_preds.pt>"""
import pickle, sys
from pathlib import Path
import numpy as np, torch
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score, average_precision_score
from sklearn.model_selection import KFold
from sklearn.preprocessing import StandardScaler
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "phase327"))
sys.argv, ARGS = sys.argv[:2], sys.argv
from pockets327 import pockets, judge  # noqa: E402
R = pickle.load(open(ARGS[1], "rb"))
E = torch.load(ARGS[2], map_location="cpu", weights_only=False)["stack3"]["seeds"]
V = torch.load(ARGS[3], map_location="cpu", weights_only=False)["preds"]["stack3"]
GROUPS = ("cv", "test other", "strict")


def mats(v):  # per-seed structure stack -> (S, n)
    return np.concatenate([v["p"][None]] + [np.asarray(v[f], np.float32) for f in ("ps", "pa") if f in v and len(v[f])])


bad = 0
for r in R:
    pdb, ch = r["key"].split("_")
    if r["group"] == "cv": vs = [V[s][(pdb, ch)] for s in range(8)]
    elif r["source"] == "benchmark set": vs = [E[s]["csb_cryptic"][(pdb, ch)] for s in E]
    else: vs = [E[s]["test"][(pdb, ch)] for s in E]
    M = np.stack([mats(v) for v in vs])          # (8, S, n)
    r["St"] = M.mean(0); r["Sd"] = M.mean(1); r["S"] = M.shape[1]
    bad += np.abs(r["St"].mean(0) - r["p"]).max() > 1e-4
print("records", len(R), "| deployed mean mismatches", bad, "| structures per chain median", int(np.median([r["S"] for r in R])),
      "| single-structure chains", sum(r["S"] == 1 for r in R))
G = {g: [r for r in R if r["group"] == g] for g in GROUPS}
CANDS = {"base": lambda r: r["p"], "max": lambda r: r["St"].max(0)}
for lam in (0.25, 0.5, 1, 2): CANDS[f"base+{lam}*std_struct"] = (lambda l: lambda r: r["p"] + l * r["St"].std(0))(lam)
for lam in (0.5, 1): CANDS[f"base+{lam}*std_seed"] = (lambda l: lambda r: r["p"] + l * r["Sd"].std(0))(lam)


def metrics(rs, f):
    pp = [roc_auc_score(r["y"], f(r)) for r in rs]
    return np.mean(pp), average_precision_score(np.concatenate([r["y"] for r in rs]), np.concatenate([f(r) for r in rs])), np.array(pp)


print("\nDescriptive: structure spread, site vs non-site among the top-30 residues (AUC)")
for g in GROUPS:
    a = [roc_auc_score(r["y"][t], r["St"].std(0)[t]) for r in G[g] if r["S"] > 1 for t in [np.argsort(-r["p"])[:30]] if 0 < r["y"][t].sum() < 30]
    print(f"  {g:10s} mean per-chain AUC {np.mean(a):.3f} (n={len(a)})")
print("\n328a residue level (per-protein AUC | pooled PR AUC)")
res = {}
for name, f in CANDS.items():
    res[name] = {g: metrics(G[g], f) for g in GROUPS}
    print(f"  {name:22s} " + "  ".join(f"{g} {res[name][g][0]:.4f} | {res[name][g][1]:.4f}" for g in GROUPS))
ok = [n for n in CANDS if res[n]["cv"][1] >= res["base"]["cv"][1]]
best = max(ok, key=lambda n: res[n]["cv"][0]); print(f"  SELECTED on CV: {best}")
rng = np.random.default_rng(0)
for g in ("test other", "strict"):
    d = res[best][g][2] - res["base"][g][2]; bs = [d[rng.integers(0, len(d), len(d))].mean() for _ in range(2000)]
    print(f"  {g:10s} {best} minus base per-protein AUC {d.mean():+.4f} [{np.percentile(bs, 2.5):+.4f}, {np.percentile(bs, 97.5):+.4f}]")

print("\n328b pocket re-ranker")
def pocket_rows(r):
    pk = pockets(r["p"], r["cen"], "grow", 30, 12.0)[:5]; J = judge(r, pk); sd = r["St"].std(0); out = []
    for k, (q, j) in enumerate(zip(pk, J)):
        g = q["idx"]
        out.append(dict(x=[np.log(q["score"]), r["p"][g].mean(), r["p"][g].max(), np.log(len(g)), k, sd[g].mean(), r["p2r"][g].mean()], hit=j["dcc"] <= 8))
    return out
PR = {id(r): pocket_rows(r) for r in R}
def succ(rs, order_fn):
    s1 = s3 = 0
    for r in rs:
        rows = PR[id(r)]
        if not rows: continue
        o = order_fn(rows); h = [rows[i]["hit"] for i in o]; s1 += h[0]; s3 += any(h[:3])
    return s1 / len(rs), s3 / len(rs)
ident = lambda rows: list(range(len(rows)))
def fit(rs, cols):
    X = np.array([[row["x"][c] for c in cols] for r in rs for row in PR[id(r)]]); y = np.array([row["hit"] for r in rs for row in PR[id(r)]])
    sc = StandardScaler().fit(X); m = LogisticRegression(C=1.0, max_iter=1000).fit(sc.transform(X), y)
    return lambda rows: list(np.argsort(-m.predict_proba(sc.transform(np.array([[row["x"][c] for c in cols] for row in rows])))[:, 1], kind="stable"))
VAR = {"A no P2Rank": [0, 1, 2, 3, 4, 5], "A without spread": [0, 1, 2, 3, 4], "B with P2Rank": [0, 1, 2, 3, 4, 5, 6]}
cv = G["cv"]; print(f"  summed-probability order, CV: success@1 {succ(cv, ident)[0]:.3f} @3 {succ(cv, ident)[1]:.3f}")
for name, cols in VAR.items():
    s = np.zeros(2); idx = np.arange(len(cv))
    for tr, te in KFold(5, shuffle=True, random_state=0).split(idx):
        o = fit([cv[i] for i in tr], cols); s += np.array(succ([cv[i] for i in te], o)) * len(te)
    print(f"  {name:17s} 5-fold CV: success@1 {s[0] / len(cv):.3f} @3 {s[1] / len(cv):.3f}")
for name, cols in VAR.items():
    o = fit(cv, cols)
    print(f"  {name:17s} fitted on CV -> " + "  ".join(f"{g}: @1 {succ(G[g], o)[0]:.3f} (base {succ(G[g], ident)[0]:.3f}) @3 {succ(G[g], o)[1]:.3f} (base {succ(G[g], ident)[1]:.3f})" for g in ("test other", "strict")))
