#!/usr/bin/env python3
"""Phase 350 stage 0 gates and the six arms, as prereg350.md fixes them. Selected on CV, reported once on strict. No training.

The pool is rebuilt here with the same rule open350.py used, so `judge` can supply the site counts the Phase 327 guard needs,
and the rebuild is asserted against the saved openability rows pocket by pocket before anything is scored.

usage: rank350.py <p327_records.pkl> <p350_open.pkl> [out.json]
"""
import json, pickle, sys
from pathlib import Path
import numpy as np
from scipy.stats import spearmanr

CP = Path(__file__).resolve().parents[1]
_src = (CP / "phase327/pockets327.py").read_text().splitlines()
_keep = [l for l in _src if not l.startswith("R = pickle.load(") and not l.startswith("G = {g:")]
assert len(_src) - len(_keep) == 2, len(_src) - len(_keep)
_ns = {}
exec(compile("\n".join(_keep), "pockets327.py", "exec"), _ns)    # noqa: S102
pockets, judge, p2rank_pockets = _ns["pockets"], _ns["judge"], _ns["p2rank_pockets"]

REC, OPEN = sys.argv[1], sys.argv[2]
OUT = sys.argv[3] if len(sys.argv) > 3 else None
R = pickle.load(open(REC, "rb"))
O = pickle.load(open(OPEN, "rb"))["out"]
IDX = {i: d for i, d in O.items()}
G = {g: [i for i, r in enumerate(R) if r["group"] == g] for g in ("cv", "strict")}
assert len(G["cv"]) == 760 and len(G["strict"]) == 114, (len(G["cv"]), len(G["strict"]))

nz = lambda v: (v - v.min()) / (v.max() - v.min()) if len(v) > 1 and v.max() > v.min() else np.zeros(len(v))
ARMS = ("base", "omax", "oslope", "hinge", "pxo", "pxoh")


def merge(cand):
    out = []
    for q in sorted(cand, key=lambda z: -z["score"]):
        a = set(q["idx"].tolist())
        if any(len(a & set(k["idx"].tolist())) / len(a | set(k["idx"].tolist())) >= 0.5 for k in out): continue
        out.append(q)
    return out


def pool(r):
    grown = pockets(r["p"], r["cen"], "grow", 100, 12.0)[:10]
    p2 = p2rank_pockets(r, False)
    for q in grown: q["src"] = 0
    for q in p2:
        q["src"] = 1
        q["score"] = float(r["p"][q["idx"]].sum())
    return merge(grown + p2)


def chain(i):
    """The rebuilt pool, its judgements, and the saved openability rows, checked against each other."""
    r = R[i]; pk = pool(r); J = judge(r, pk); rows = IDX[i]["rows"]
    assert len(pk) == len(rows), (r["key"], len(pk), len(rows))
    for q, j, w in zip(pk, J, rows):
        assert len(q["idx"]) == w["size"], (r["key"], len(q["idx"]), w["size"])
        assert abs(q["score"] - w["psum"]) < 1e-5, (r["key"], q["score"], w["psum"])
        assert abs(j["dcc"] - w["dcc"]) < 1e-4, (r["key"], j["dcc"], w["dcc"])
    return r, pk, J, rows, IDX[i].get("degenerate")


def arm_scores(rows, arm, degenerate):
    """Score every candidate under one arm. A chain with no openability falls back to the reference ordering."""
    psum = np.array([w["psum"] for w in rows], float)
    if arm == "base" or degenerate: return psum
    om = np.array([w["open_max"] for w in rows], float)
    if arm == "omax": return om
    if arm == "oslope": return np.array([w["open_slope"] for w in rows], float)
    # a pocket spanning a dynamic boundary has LOW internal correlation, so hinge ranks ascending
    if arm == "hinge": return -np.array([w["hinge"] for w in rows], float)
    if arm == "hinge_desc": return np.array([w["hinge"] for w in rows], float)
    if arm == "pxo": return nz(psum) + nz(om)
    if arm == "pxoh": return nz(psum) + nz(om) + nz(-np.array([w["hinge"] for w in rows], float))
    raise KeyError(arm)


def guard(top3, chains):
    size = np.mean([np.mean([j["n"] for j in js]) if js else 0.0 for js in top3])
    n = sum(sum(j["n"] for j in js) for js in top3); ns = sum(sum(j["n_site"] for j in js) for js in top3)
    p20 = sum(r["y"][np.argsort(-r["p"])[:20]].sum() for r in chains) / (20 * len(chains))
    return float(size), float(ns / max(n, 1)), float(p20)


def run(g, arm):
    chains, top3, hit3, hit1 = [], [], [], []
    for i in G[g]:
        r, pk, J, rows, deg = chain(i)
        s = arm_scores(rows, arm, deg)
        order = np.argsort(-s, kind="stable")
        js = [J[k] for k in order[:3]]
        chains.append(r); top3.append(js)
        hit3.append(float(any(j["dcc"] <= 8.0 for j in js)))
        hit1.append(float(js[0]["dcc"] <= 8.0 if js else 0.0))
    size, prec, p20 = guard(top3, chains)
    return dict(success3=float(np.mean(hit3)), success1=float(np.mean(hit1)), size=size, prec=prec, p20=p20,
                ok=bool(size <= 25 and prec >= 0.8 * p20)), np.array(hit3)


# ---------------------------------------------------------------- stage 0 gates
deg = [IDX[i].get("degenerate") for i in G["cv"] + G["strict"]]
ndeg = sum(x is not None for x in deg)
dist, rho = [], []
for i in G["cv"] + G["strict"]:
    if IDX[i].get("degenerate"): continue
    rows = IDX[i]["rows"]
    om = np.array([w["open_max"] for w in rows], float)
    ps = np.array([w["psum"] for w in rows], float)
    dist.append(len(np.unique(om)))
    if len(om) > 2: rho.append(abs(spearmanr(om, ps).statistic))
dist = np.array(dist); rho = np.array([x for x in rho if np.isfinite(x)])
share3 = float((dist >= 3).mean()); med_rho = float(np.median(rho))
g0a = json.load(open(CP / "phase350/phase350_gate0a.json"))
print(f"chains cv+strict 874, degenerate {ndeg} (openability undefined, falls back to the reference ordering)")
print(f"GATE 0a (from phase350_gate0a.json) median rho {g0a['median_rho']:+.3f} <= -0.30: {g0a['verdict']}")
print(f"GATE 0b share of chains with >= 3 distinct open_max {share3:.3f} >= 0.80: "
      f"{'PASS' if share3 >= 0.80 else 'FAIL'}   (median distinct values {np.median(dist):.0f})")
print(f"GATE 0c median within-chain |rho(open_max, psum)| {med_rho:.3f} < 0.70: "
      f"{'PASS' if med_rho < 0.70 else 'FAIL'}")
gates = dict(g0a=g0a["verdict"], g0b="PASS" if share3 >= 0.80 else "FAIL", g0c="PASS" if med_rho < 0.70 else "FAIL",
             share3=share3, med_rho=med_rho, n_degenerate=ndeg)
res = dict(gates=gates)
if gates["g0b"] == "FAIL" or gates["g0c"] == "FAIL":
    print("\nStage 0 stopped the phase before any arm was scored, as pre-registered.")
    if OUT: json.dump(res, open(OUT, "w"), indent=1); print("wrote", OUT)
    sys.exit(0)

# ---------------------------------------------------------------- arms
REF = {"cv": 0.695, "strict": 0.693}
print("\nreference, the shipped Phase 327 configuration: cv 0.695, strict 0.693")
brows = [judge(R[i], pockets(R[i]["p"], R[i]["cen"], "grow", 30, 12.0)) for i in G["cv"]]
bs3 = float(np.mean([any(j["dcc"] <= 8.0 for j in js[:3]) for js in brows]))
bsize, bprec, bp20 = guard([js[:3] for js in brows], [R[i] for i in G["cv"]])
print(f"base   cv success@3 {bs3:.3f} size {bsize:.1f} precision {bprec:.3f} (guard needs <= 25 and >= {0.8 * bp20:.3f}) "
      f"{'passes' if bsize <= 25 and bprec >= 0.8 * bp20 else 'FAILS, so the guard is void'}")
res["base_cv"] = dict(success3=bs3, size=bsize, prec=bprec, p20=bp20)

print("\nCV selection (bar is +0.020 over 0.695):")
H = {}
for a in ARMS:
    m, h = run("cv", a); H[a] = h; res[a] = {"cv": m}
    d = m["success3"] - REF["cv"]
    print(f"  {a:7s} success@3 {m['success3']:.3f} ({d:+.3f}) @1 {m['success1']:.3f} size {m['size']:5.1f} "
          f"precision {m['prec']:.3f} guard {'ok ' if m['ok'] else 'out'} {'MEETS BAR' if d >= 0.02 and m['ok'] else ''}")
m, _ = run("cv", "hinge_desc")
print(f"  (diagnostic, not eligible: hinge descending success@3 {m['success3']:.3f})")
res["hinge_desc_cv"] = m

OPEN_ARMS = [a for a in ARMS if a != "base"]
cand = [a for a in OPEN_ARMS if res[a]["cv"]["success3"] - REF["cv"] >= 0.02 and res[a]["cv"]["ok"]]
print(f"\narms clearing the bar with the guard: {cand if cand else 'none'}")
if cand:
    best = max(cand, key=lambda a: res[a]["cv"]["success3"])
    m, a_ = run("strict", best); res[best]["strict"] = m
    srows = [judge(R[i], pockets(R[i]["p"], R[i]["cen"], "grow", 30, 12.0)) for i in G["strict"]]
    b_ = np.array([float(any(j["dcc"] <= 8.0 for j in js[:3])) for js in srows])
    rng = np.random.default_rng(0); d = a_ - b_
    bs = [d[rng.integers(0, len(d), len(d))].mean() for _ in range(2000)]
    lo, hi = np.percentile(bs, [2.5, 97.5])
    print(f"SELECTED {best}; reported once on strict: success@3 {m['success3']:.3f} vs base {b_.mean():.3f}, "
          f"paired {d.mean():+.3f} [{lo:+.3f}, {hi:+.3f}]")
    print(f"  goal is 0.80 on strict: {'REACHED' if m['success3'] >= 0.80 else 'not reached'}")
    res["selected"] = dict(arm=best, strict_success3=m["success3"], strict_base=float(b_.mean()),
                           paired=[float(d.mean()), float(lo), float(hi)])
else:
    print("KILL CRITERION (prereg350.md): no arm clears the bar, the mechanics route closes, and all three physical"
          " descriptions of the problem are closed: chemistry (Phase 341 ligand oracle, +0.000), endpoint conformation"
          " (Phase 312 holo oracle, +0.04 on detection) and the elastic cost of opening (this phase).")
if OUT:
    json.dump(res, open(OUT, "w"), indent=1); print("wrote", OUT)
