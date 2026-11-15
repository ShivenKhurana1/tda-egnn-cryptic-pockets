"""Phase 338: the trained pocket scorer over the Phase 337 union pool, as prereg338.md fixes it. Phase 331b's grid, instrument, bar
and tie-break, with the pool as the only changed variable and two added feature columns. Selected on the 760 CV chains by 5-fold CV,
folds by chain at seed 0, then reported once on test other and the strict 114. The Phase 327 guard is applied with the baseline
measured first.
usage: python3 rank338.py <p338_feats.pkl> <p327_records.pkl> [out.json]
"""
import json, pickle, sys
from pathlib import Path
import numpy as np
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import KFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

CP = Path(__file__).resolve().parents[1]
FEATS, REC = sys.argv[1], sys.argv[2]
OUT = sys.argv[3] if len(sys.argv) > 3 else None
sys.path.insert(0, str(CP / "phase327"))
sys.argv = [sys.argv[0], REC]                 # pockets327.py reads a records path from sys.argv[1] at import
from pockets327 import pockets, judge, G as G327          # noqa: E402

T = pickle.load(open(FEATS, "rb"))
GROUPS = ("cv", "test other", "strict")
G = {g: [t for t in T if t["group"] == g] for g in GROUPS}
assert [len(G[g]) for g in GROUPS] == [760, 166, 114], {g: len(G[g]) for g in GROUPS}

P = ["lsum", "mean", "max", "lsize", "rank", "rel"]
FA = P + ["vox", "vox_atom", "depth", "nbr", "hyd", "aro", "chg", "pol", "gly"]
FS = {"P": P, "A": FA, "B": FA + ["p2r_mean", "p2r_max"], "C": FA + ["p2r_mean", "p2r_max", "src", "p2rank"]}
MODELS = {"logistic": lambda: make_pipeline(StandardScaler(), LogisticRegression(C=1.0, max_iter=2000)),
          "gbm": lambda: HistGradientBoostingClassifier(max_depth=3, max_iter=200, learning_rate=0.05, random_state=0)}

# Baseline: the shipped Phase 327 configuration, measured on this instrument rather than quoted.
BASE = {}
for g in GROUPS:
    for r in G327[g]: BASE[r["key"]] = judge(r, pockets(r["p"], r["cen"], "grow", 30, 12.0))
succ = lambda H, k: np.array([any(h[:k]) for h in H], float)


def xy(ts, cols):
    X = np.array([[p["f"][c] for c in cols] for t in ts for p in t["pockets"]], float)
    y = np.array([p["hit"] for t in ts for p in t["pockets"]], int)
    return X, y


def order(ts, cols, m):
    """Per chain, the pockets' hit flags in the scorer's order, plus the ordered pockets for the guard."""
    H, O = [], []
    for t in ts:
        ps = t["pockets"]
        if not ps: H.append([]); O.append([]); continue
        s = m.predict_proba(np.array([[p["f"][c] for c in cols] for p in ps], float))[:, 1]
        o = [ps[i] for i in np.argsort(-s, kind="stable")]
        H.append([p["hit"] for p in o]); O.append(o)
    return H, O


def guard(O, ts):
    """Phase 327's guard quantities over the top 3: mean pocket size, pooled site precision, and the top-20 list's precision."""
    size = float(np.mean([np.mean([p["n"] for p in o[:3]]) if o else 0.0 for o in O]))
    n = sum(sum(p["n"] for p in o[:3]) for o in O); ns = sum(sum(p["n_site"] for p in o[:3]) for o in O)
    p20 = float(sum(t["p20"] for t in ts) / (20 * len(ts)))
    return size, float(ns / max(n, 1)), p20


def guard_base(ts):
    rows = [BASE[t["key"]] for t in ts]
    size = float(np.mean([np.mean([j["n"] for j in js[:3]]) if js else 0.0 for js in rows]))
    n = sum(sum(j["n"] for j in js[:3]) for js in rows); ns = sum(sum(j["n_site"] for j in js[:3]) for js in rows)
    p20 = float(sum(t["p20"] for t in ts) / (20 * len(ts)))
    return size, float(ns / max(n, 1)), p20


cv = G["cv"]
bh = [[j["dcc"] <= 8 for j in BASE[t["key"]]] for t in cv]
base_cv = succ(bh, 3).mean(); bsize, bprec, bp20 = guard_base(cv)
print(f"baseline (Phase 327 K30 summed order) CV success@3 {base_cv:.3f}; adopt bar {base_cv + 0.02:.3f}")
print(f"  baseline guard: size {bsize:.1f} precision {bprec:.3f}, floor 0.8 x top-20 {0.8 * bp20:.3f} -> "
      f"{'passes' if bsize <= 25 and bprec >= 0.8 * bp20 else 'FAILS, so the guard is void'}")
ex = np.mean([any(p["hit"] for p in t["pockets"]) for t in cv])
print(f"  pool existence on CV {ex:.3f}, strict {np.mean([any(p['hit'] for p in t['pockets']) for t in G['strict']]):.3f}")

res = {}
print("\nCV selection (5-fold, folds by chain, seed 0):")
for fs, cols in FS.items():
    for mn, mk in MODELS.items():
        H = [None] * len(cv); O = [None] * len(cv)
        for tr, te in KFold(5, shuffle=True, random_state=0).split(np.arange(len(cv))):
            m = mk().fit(*xy([cv[i] for i in tr], cols))
            h, o = order([cv[i] for i in te], cols, m)
            for i, a, b in zip(te, h, o): H[i], O[i] = a, b
        s1, s3 = succ(H, 1).mean(), succ(H, 3).mean()
        size, prec, p20 = guard(O, cv)
        ok = bool(size <= 25 and prec >= 0.8 * p20)
        res[(fs, mn)] = dict(success1=float(s1), success3=float(s3), size=size, prec=prec, ok=ok)
        print(f"  features {fs} {mn:8s} CV success@1 {s1:.3f} @3 {s3:.3f} ({s3 - base_cv:+.3f}) size {size:5.1f} "
              f"precision {prec:.3f} guard {'ok ' if ok else 'out'}{'  MEETS BAR' if s3 >= base_cv + 0.02 and ok else ''}")

elig = [c for c, v in res.items() if v["success3"] >= base_cv + 0.02 and v["ok"]]
top = max(v["success3"] for v in res.values())
pick = sorted([c for c in res if res[c]["success3"] >= top - 0.005], key=lambda c: (len(FS[c[0]]), -res[c]["success3"]))[0]
print(f"\nbest CV {top:.3f}; tie-break pick {pick}; arms meeting bar and guard: {elig if elig else 'none'}")
out = dict(base_cv=float(base_cv), base_guard=[bsize, bprec, bp20], cv={f"{a}|{b}": v for (a, b), v in res.items()},
           pick=list(pick), eligible=[list(c) for c in elig])

# Phase 331b's discipline: the tie-break pick is the configuration, it is adopted only if it clears the bar with the guard, and it is
# reported once on the held-out groups either way, so the strict number is on the record whichever way the decision goes.
best = pick
adopted = bool(res[best]["success3"] >= base_cv + 0.02 and res[best]["ok"])
fs, mn = best; m = MODELS[mn]().fit(*xy(cv, FS[fs]))
print(f"{'ADOPTED' if adopted else 'NOT ADOPTED (below the bar or failing the guard)'} {best}; "
      f"reported once on the held-out groups:")
rng = np.random.default_rng(0); rep = {}
for g in ("test other", "strict"):
    H, O = order(G[g], FS[fs], m); b = [[j["dcc"] <= 8 for j in BASE[t["key"]]] for t in G[g]]
    for k in (1, 3):
        d = succ(H, k) - succ(b, k); bs = [d[rng.integers(0, len(d), len(d))].mean() for _ in range(2000)]
        lo, hi = np.percentile(bs, [2.5, 97.5])
        print(f"  {g:10s} success@{k}: scorer {succ(H, k).mean():.3f} vs baseline {succ(b, k).mean():.3f}, "
              f"{d.mean():+.3f} [{lo:+.3f}, {hi:+.3f}]")
        rep[f"{g}|{k}"] = [float(succ(H, k).mean()), float(succ(b, k).mean()), float(d.mean()), float(lo), float(hi)]
    sz, pr, p2 = guard(O, G[g]); print(f"             guard: size {sz:.1f} precision {pr:.3f} floor {0.8 * p2:.3f}")
s3 = rep["strict|3"][0]
print(f"  project goal 0.80 on strict: {'REACHED' if s3 >= 0.80 else f'not reached, {s3:.3f}'}")
out["adopted"] = adopted; out["report"] = dict(arm=list(best), report=rep)
if adopted: pickle.dump(dict(pick=best, model=m, cols=FS[fs]), open(Path(__file__).with_name("scorer338.pkl"), "wb"))
if not elig:
    print("KILL CRITERION (prereg338.md): no configuration clears the bar with the guard. Selection is irreducible with these inputs,"
          " the union pool's existence is not convertible by a trained scorer either, and the correct next action is to write up.")
if OUT:
    json.dump(out, open(OUT, "w"), indent=1); print("wrote", OUT)
