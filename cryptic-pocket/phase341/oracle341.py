"""Phase 341: the ligand-complementarity oracle, as prereg341.md fixes it. Phase 338's harness unchanged (same union pools, same
grid, same 5-fold CV by chain, same baseline, same +0.02 bar, same Phase 327 guard, same single report on the held-out groups),
with one thing added: features that pair each candidate pocket's chemistry against the chemistry of the ligand that actually
defined the site. That ligand is an oracle, so a gain here is an upper bound for a ligand-conditioned model and a null closes the
cheap form of the route.

Arm A reproduces Phase 338's protein-only result and is the proof that the harness is the same instrument. Arm A+LIG adds raw
ligand descriptors, which are constant within a chain and therefore cannot move a within-chain ranking; if it moves, the harness
is leaking chain identity and the phase is void.

usage: python3 oracle341.py <p338_feats.pkl> <p327_records.pkl> <phase341_ligands.json> [out.json]
"""
import json
import pickle
import sys
from math import log
from pathlib import Path

import numpy as np
from scipy.stats import wilcoxon
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import KFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

CP = Path(__file__).resolve().parents[1]
SPLIT = "--split" in sys.argv[1:]
# Phase 384: optional override of which model of the PRIMARY feature set is refit for the held-out report.
# Default (no flag) keeps Phase 341's own selection, so the published path is unchanged.
_ARM = next((a.split("=", 1)[1] for a in sys.argv[1:] if a.startswith("--arm=")), None)
_ARGV = [a for a in sys.argv if a != "--split" and not a.startswith("--arm=")]
FEATS, REC, LIG = _ARGV[1], _ARGV[2], _ARGV[3]
OUT = _ARGV[4] if len(_ARGV) > 4 else None
sys.path.insert(0, str(CP / "phase327"))
sys.argv = [sys.argv[0], REC]                 # pockets327.py reads a records path from sys.argv[1] at import
from pockets327 import pockets, judge, G as G327          # noqa: E402

T = pickle.load(open(FEATS, "rb"))
LJ = json.load(open(LIG)); CHAIN_LIG, CHEM = LJ["chain_ligand"], LJ["chemistry"]

# Phase 384: optional homology split of the held-out report. Flags come from phase374/phase376 through
# homflags.py, never from a stored `clean` field; `source` decides which flag set a chain belongs to,
# exactly as phase374/recheck374.py resolves it.
LEAK = None
if SPLIT:
    sys.path.insert(0, str(CP / "phase377"))
    from homflags import load_flags, describe          # noqa: E402
    _H = load_flags(); describe(_H)
    _CBT = _H["cbtest_leak"]; _CSB = {k.upper(): v for k, v in _H["csb_leak"].items()}
    _SRC = {r["key"]: r["source"] for r in json.load(open(CP / "phase327" / "p327b.json"))}

    def LEAK(key):
        if _SRC[key] == "CryptoBench test":
            assert key in _CBT, key
            return bool(_CBT[key])
        assert key.upper() in _CSB, key
        return bool(_CSB[key.upper()])

# ---- the one change: pocket chemistry paired against ligand chemistry -------------------------------------------------------
LX = ["fit", "absfit", "packHA", "sizeHA", "hydlp", "polhb", "chgq", "aroar", "depthHA", "voxtpsa"]
LIGCOLS = ["l_heavy", "l_logp", "l_tpsa", "l_hb", "l_narom", "l_charge"]


def add(t):
    c = CHEM.get(CHAIN_LIG.get(t["key"]))
    if not c:
        return False
    ha = max(c["heavy"], 1)
    for p in t["pockets"]:
        f = p["f"]
        fit = log(max(f["vox"], 1.0) / (20.0 * ha))
        f.update(fit=fit, absfit=abs(fit), packHA=log(max(f["nbr"], 1) / ha), sizeHA=f["lsize"] - log(ha),
                 hydlp=f["hyd"] * c["logp"], polhb=f["pol"] * (c["hbd"] + c["hba"]) / ha, chgq=f["chg"] * c["charge"],
                 aroar=f["aro"] * c["narom"], depthHA=f["depth"] * log(ha), voxtpsa=f["vox_atom"] * c["tpsa"] / ha,
                 l_heavy=float(ha), l_logp=c["logp"], l_tpsa=c["tpsa"], l_hb=float(c["hbd"] + c["hba"]),
                 l_narom=float(c["narom"]), l_charge=float(c["charge"]))
    return True


T = [t for t in T if add(t)]
GROUPS = ("cv", "test other", "strict")
G = {g: [t for t in T if t["group"] == g] for g in GROUPS}
print(f"chains with ligand chemistry: {len(T)} of 1040  {{{', '.join(f'{g} {len(G[g])}' for g in GROUPS)}}}")

P = ["lsum", "mean", "max", "lsize", "rank", "rel"]
FA = P + ["vox", "vox_atom", "depth", "nbr", "hyd", "aro", "chg", "pol", "gly"]
FS = {"A": FA, "A+LX": FA + LX, "LX": LX, "A+LIG": FA + LIGCOLS}
MODELS = {"logistic": lambda: make_pipeline(StandardScaler(), LogisticRegression(C=1.0, max_iter=2000)),
          "gbm": lambda: HistGradientBoostingClassifier(max_depth=3, max_iter=200, learning_rate=0.05, random_state=0)}

BASE = {}
for g in GROUPS:
    for r in G327[g]:
        BASE[r["key"]] = judge(r, pockets(r["p"], r["cen"], "grow", 30, 12.0))
succ = lambda H, k: np.array([any(h[:k]) for h in H], float)


def xy(ts, cols):
    X = np.array([[p["f"][c] for c in cols] for t in ts for p in t["pockets"]], float)
    y = np.array([p["hit"] for t in ts for p in t["pockets"]], int)
    return X, y


def order(ts, cols, m):
    H, O = [], []
    for t in ts:
        ps = t["pockets"]
        if not ps:
            H.append([]); O.append([]); continue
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
bh = [[j["dcc"] <= 8 for j in BASE[t["key"]]] for t in cv]
base_cv = succ(bh, 3).mean()
print(f"baseline (Phase 327 K30 summed order) CV success@3 {base_cv:.3f}; adopt bar {base_cv + 0.02:.3f}")

res = {}
print("\nCV selection (5-fold, folds by chain, seed 0):")
for fs, cols in FS.items():
    for mn, mk in MODELS.items():
        H = [None] * len(cv); O = [None] * len(cv)
        for tr, te in KFold(5, shuffle=True, random_state=0).split(np.arange(len(cv))):
            m = mk().fit(*xy([cv[i] for i in tr], cols))
            h, o = order([cv[i] for i in te], cols, m)
            for i, a, b in zip(te, h, o):
                H[i], O[i] = a, b
        s1, s3 = succ(H, 1).mean(), succ(H, 3).mean()
        size, prec, p20 = guard(O, cv)
        ok = bool(size <= 25 and prec >= 0.8 * p20)
        res[(fs, mn)] = dict(success1=float(s1), success3=float(s3), size=size, prec=prec, ok=ok)
        print(f"  features {fs:6s} {mn:8s} CV success@1 {s1:.3f} @3 {s3:.3f} ({s3 - base_cv:+.3f}) size {size:5.1f} "
              f"precision {prec:.3f} guard {'ok ' if ok else 'out'}{'  MEETS BAR' if s3 >= base_cv + 0.02 and ok else ''}")

# harness checks fixed in the prereg
for mn in MODELS:
    d = res[("A+LIG", mn)]["success3"] - res[("A", mn)]["success3"]
    print(f"  harness check, {mn}: A+LIG minus A = {d:+.4f} (must be about zero; ligand descriptors are constant within a chain)")

PRIMARY = ("A+LX", )
elig = [c for c, v in res.items() if c[0] in PRIMARY and v["success3"] >= base_cv + 0.02 and v["ok"]]
best = max([c for c in res if c[0] in PRIMARY], key=lambda c: res[c]["success3"])
adopted = bool(res[best]["success3"] >= base_cv + 0.02 and res[best]["ok"])
print(f"\nPRIMARY arm best {best} CV {res[best]['success3']:.3f} against bar {base_cv + 0.02:.3f}: "
      f"{'ADOPTED' if adopted else 'NOT ADOPTED'}")

fs, mn = best
if _ARM:
    assert _ARM in MODELS, _ARM
    mn = _ARM
    print(f"  --arm override: reporting the held-out groups with ({fs}, {mn}) instead of the selected arm")
m = MODELS[mn]().fit(*xy(cv, FS[fs]))
rng = np.random.default_rng(0); rep = {}
print("reported once on the held-out groups either way:")
for g in ("test other", "strict"):
    H, O = order(G[g], FS[fs], m); b = [[j["dcc"] <= 8 for j in BASE[t["key"]]] for t in G[g]]
    for k in (1, 3):
        d = succ(H, k) - succ(b, k); bs = [d[rng.integers(0, len(d), len(d))].mean() for _ in range(2000)]
        lo, hi = np.percentile(bs, [2.5, 97.5])
        print(f"  {g:10s} success@{k}: oracle {succ(H, k).mean():.3f} vs baseline {succ(b, k).mean():.3f}, "
              f"{d.mean():+.3f} [{lo:+.3f}, {hi:+.3f}]")
        rep[f"{g}|{k}"] = [float(succ(H, k).mean()), float(succ(b, k).mean()), float(d.mean()), float(lo), float(hi)]
    if SPLIT:
        kk = [t["key"] for t in G[g]]
        for nm, ii in (("clean", [i for i, key in enumerate(kk) if not LEAK(key)]),
                       ("leaked", [i for i, key in enumerate(kk) if LEAK(key)])):
            if not ii:
                continue
            Hs, bss = [H[i] for i in ii], [b[i] for i in ii]
            for k in (1, 3):
                d = succ(Hs, k) - succ(bss, k); bs = [d[rng.integers(0, len(d), len(d))].mean() for _ in range(2000)]
                lo, hi = np.percentile(bs, [2.5, 97.5])
                print(f"    {g:10s} {nm:6s} n {len(ii):3d} success@{k}: oracle {succ(Hs, k).mean():.3f} vs baseline "
                      f"{succ(bss, k).mean():.3f}, {d.mean():+.3f} [{lo:+.3f}, {hi:+.3f}]")
                rep[f"{g}|{nm}|{k}"] = [float(succ(Hs, k).mean()), float(succ(bss, k).mean()), float(d.mean()),
                                        float(lo), float(hi), len(ii)]

# ---- secondary, model-free: the hit pocket against the chain's best non-hit pocket --------------------------------------
print("\nSECONDARY, model-free (hit pocket vs the chain's best-scoring non-hit pocket, paired over chains):")
sec = {}
for g in ("cv", "strict"):
    pairs = {c: [] for c in LX}
    for t in G[g]:
        ps = sorted(t["pockets"], key=lambda p: -p["f"]["lsum"])
        hit = next((p for p in ps if p["hit"]), None)
        dec = next((p for p in ps if not p["hit"]), None)
        if hit is None or dec is None:
            continue
        for c in LX:
            pairs[c].append((hit["f"][c], dec["f"][c]))
    out = {}
    for c in LX:
        a = np.array([x for x, _ in pairs[c]]); b = np.array([y for _, y in pairs[c]])
        if len(a) < 10 or np.allclose(a, b):
            continue
        st = wilcoxon(a, b)
        out[c] = dict(n=len(a), mean_hit=float(a.mean()), mean_decoy=float(b.mean()), p=float(st.pvalue))
    order_p = sorted(out, key=lambda c: out[c]["p"])
    for i, c in enumerate(order_p):                                     # Holm over the features tested
        out[c]["holm"] = float(min(1.0, out[c]["p"] * (len(order_p) - i)))
    for c in order_p:
        v = out[c]
        print(f"  {g:7s} {c:9s} n {v['n']:4d} hit {v['mean_hit']:+.3f} decoy {v['mean_decoy']:+.3f} "
              f"p {v['p']:.3g} Holm {v['holm']:.3g}{'  SEPARATES' if v['holm'] < 0.05 else ''}")
    sec[g] = out

if not elig:
    print("\nKILL CRITERION (prereg341.md): the oracle does not clear the bar. Complementarity computed from residue-class"
          " composition and pocket volume does not separate the true site from the decoys, so the cheap form of ligand"
          " conditioning is dead; an atomistic or learned interaction model would be starting without evidence.")
if OUT:
    json.dump(dict(base_cv=float(base_cv), cv={f"{a}|{b}": v for (a, b), v in res.items()}, adopted=adopted,
                   arm=list(best), report=rep, secondary=sec, n_chains={g: len(G[g]) for g in GROUPS}),
              open(OUT, "w"), indent=1)
    print("wrote", OUT)
