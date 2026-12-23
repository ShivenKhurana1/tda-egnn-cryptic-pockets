#!/usr/bin/env python3
"""Phase 399 V3/V4: what the CV figure is once the leaked chains are removed, and whether leakage
drove the geometry selection. No model is run; Phase 327's pocket code verbatim, on both CV runs.

usage: score399.py <p327_records.pkl> <phase399_cv_homology.json> <322b_cv.pt> <397c_cv.pt> <out.json>
"""
import json, pickle, sys
from pathlib import Path
import numpy as np
import torch

CP = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(CP / "phase327"))

ADOPTED = ("grow", 30, 12.0, 3)
DEPTH = 3
METHODS, DS, KS, MINS = ("link", "grow"), (4.0, 6.0, 8.0, 10.0, 12.0, 14.0, 16.0), (20, 30, 40, 60), (2, 3, 4)
BAR = 0.02
RESEED_NET_CV = 0.010526315789473684          # Phase 397c V1
PUB3 = 0.6947368421052632                     # full 760, run P
PUB1 = 0.5223684210526316
PUB3_Q = 0.6842105263157895                   # full 760, run Q (Phase 397c)
NBOOT, BSEED = 10000, 0

R = pickle.load(open(sys.argv[1], "rb"))
from pockets327 import pockets, judge                                     # noqa: E402

HOM = json.load(open(sys.argv[2]))
CVROWS = [r for r in R if r["group"] == "cv"]
print("cv scaffold rows:", len(CVROWS))


def load_cv(p):
    d = torch.load(p, map_location="cpu", weights_only=False)
    assert "preds" in d and "stack3" in d["preds"], (p, list(d))
    return d["preds"]["stack3"]


def _cv_dep(v):
    return np.concatenate([v["p"][None], v["ps"].astype(np.float32), v["pa"].astype(np.float32)]).mean(0)


def _key(E0, r):
    pdb, ch = r["key"].rsplit("_", 1)
    if (pdb, ch) in E0: return (pdb, ch)
    cand = [kk for kk in E0 if kk[0].lower() == pdb.lower() and kk[1] == ch]
    return cand[0] if cand else None


def rows_of(E, sds):
    out = []
    for r in CVROWS:
        k = _key(E[min(E)], r)
        if k is None: continue
        p = np.mean([_cv_dep(E[s][k]) for s in sds], 0)
        if len(p) != len(r["y"]): continue
        out.append(dict(r, p=np.asarray(p, np.float64)))
    return out


EP, EQ = load_cv(sys.argv[3]), load_cv(sys.argv[4])
assert sorted(EP) == list(range(8)) and sorted(EQ) == list(range(8, 16)), "a CV run does not carry the seeds it claims"
RP, RQ = rows_of(EP, range(8)), rows_of(EQ, range(8, 16))
print("rows: P %d | Q %d" % (len(RP), len(RQ)))

# ---- GATE A: the scaffold-plus-dump shortcut is exact (Phase 397 GATE S, re-proved here) ----------
dpc = max(float(np.abs(a["p"] - b["p"]).max()) for a, b in zip(RP, CVROWS))
print("reconstructed cv p vs the pickle's own: %d chains, max |dp| %g" % (len(RP), dpc))
assert dpc == 0, "the shortcut is not exact"
print("GATE A PASSED")


def judged(rows, cell):
    m, K, d, ms = cell
    return [judge(r, pockets(r["p"], r["cen"], m, K, d, ms)) for r in rows]


def at_depth(JS, k=DEPTH):
    hit = np.array([any(j["dcc"] <= 8.0 for j in J[:k]) for J in JS])
    one = np.array([any(j["dcc"] <= 8.0 for j in J[:1]) for J in JS])
    shown_n = sum(sum(j["n"] for j in J[:k]) for J in JS)
    shown_site = sum(sum(j["n_site"] for j in J[:k]) for J in JS)
    return dict(s3=float(hit.mean()), s1=float(one.mean()),
                size=float(np.mean([np.mean([j["n"] for j in J[:k]]) if J else 0.0 for J in JS])),
                precision=shown_site / max(shown_n, 1),
                reach=float(np.mean([any(j["dcc"] <= 8.0 for j in J) for J in JS])), _hit=hit)


def p20(rows): return sum(r["y"][np.argsort(-r["p"])[:20]].sum() for r in rows) / (20 * len(rows))


# ---- GATE B: the full 760 reproduces the two published constants --------------------------------
fullP, fullQ = at_depth(judged(RP, ADOPTED)), at_depth(judged(RQ, ADOPTED))
print("\nfull 760  run P  success@3 %.13f (published %.13f) | success@1 %.13f (%.13f)"
      % (fullP["s3"], PUB3, fullP["s1"], PUB1))
print("full 760  run Q  success@3 %.13f (Phase 397c %.13f)" % (fullQ["s3"], PUB3_Q))
assert abs(fullP["s3"] - PUB3) < 1e-9 and abs(fullP["s1"] - PUB1) < 1e-9 and abs(fullQ["s3"] - PUB3_Q) < 1e-9
print("GATE B PASSED -- this code path is the published one")

# ---- the clean subset ----------------------------------------------------------------------------
FOLDL, POOLL = HOM["fold_leak"], HOM["pool_leak"]
for r in RP + RQ:
    assert r["key"] in FOLDL, "no flag for CV chain %s" % r["key"]
MASKS = {
    "clean_both": np.array([not FOLDL[r["key"]] and not POOLL[r["key"]] for r in RP]),
    "clean_fold": np.array([not FOLDL[r["key"]] for r in RP]),
    "clean_pool": np.array([not POOLL[r["key"]] for r in RP]),
}
print("\nsubsets:", {k: int(v.sum()) for k, v in MASKS.items()}, "of", len(RP))


def boot(hit, mask=None, n=NBOOT):
    h = hit[mask] if mask is not None else hit
    rs = np.random.RandomState(BSEED)
    idx = rs.randint(0, len(h), size=(n, len(h)))
    d = h[idx].mean(1)
    return float(h.mean()), float(np.percentile(d, 2.5)), float(np.percentile(d, 97.5))


def paired(hit, mask, n=NBOOT):
    """clean-minus-full, paired by resampling the clean chains and the full set on the same draw."""
    rs = np.random.RandomState(BSEED)
    idx = rs.randint(0, len(hit), size=(n, len(hit)))
    full = hit[idx].mean(1)
    m = mask.astype(float)
    num = (hit[idx] * m[idx]).sum(1); den = m[idx].sum(1)
    cl = np.where(den > 0, num / np.maximum(den, 1), np.nan)
    d = cl - full
    return float(np.nanmean(d)), float(np.nanpercentile(d, 2.5)), float(np.nanpercentile(d, 97.5))


V3 = {}
for run, rows, m in (("P", RP, None), ("Q", RQ, None)):
    JS = judged(rows, ADOPTED); met = at_depth(JS)
    hit3 = met["_hit"]
    hit1 = np.array([any(j["dcc"] <= 8.0 for j in J[:1]) for J in JS])
    e = {"full_s3": met["s3"], "full_s1": met["s1"]}
    for name, mask in MASKS.items():
        a, lo, hi = boot(hit3, mask)
        d, dlo, dhi = paired(hit3, mask)
        e[name] = dict(n=int(mask.sum()), s3=a, ci=[lo, hi], s1=float(hit1[mask].mean()),
                       delta_vs_full=d, delta_ci=[dlo, dhi])
    V3[run] = e

print("\nV3 -- the adopted cell on the clean CV subset")
for run in ("P", "Q"):
    e = V3[run]
    print("  run %s  full 760 s3 %.4f s1 %.4f" % (run, e["full_s3"], e["full_s1"]))
    for name in MASKS:
        x = e[name]
        print("    %-11s n %3d  s3 %.4f [%.4f, %.4f]  s1 %.4f  clean-full %+.4f [%+.4f, %+.4f]"
              % (name, x["n"], x["s3"], x["ci"][0], x["ci"][1], x["s1"],
                 x["delta_vs_full"], x["delta_ci"][0], x["delta_ci"][1]))

# ---- V4: the 168-cell grid on the clean subset, both runs ----------------------------------------
CELLS = [(m, K, d, ms) for m in METHODS for d in DS for K in KS for ms in MINS]
assert len(CELLS) == 168, len(CELLS)
SUB = {"P": [r for r, k in zip(RP, MASKS["clean_both"]) if k], "Q": [r for r, k in zip(RQ, MASKS["clean_both"]) if k]}
THR = {run: 0.8 * p20(rows) for run, rows in SUB.items()}
print("\nV4 -- guard thresholds on the clean subset: " + "  ".join("%s %.4f" % (r, t) for r, t in THR.items()))
base = {run: at_depth(judged(SUB[run], ADOPTED)) for run in ("P", "Q")}
print("  adopted cell on the clean subset: " + "  ".join("%s s3 %.4f reach %.4f" % (r, base[r]["s3"], base[r]["reach"]) for r in ("P", "Q")))

stage1 = {}
for cell in CELLS:
    name = "%s_K%d_d%g_m%d" % (cell[0], cell[1], cell[2], cell[3])
    e = {}
    for run in ("P", "Q"):
        m = at_depth(judged(SUB[run], cell))
        e[run] = dict(s3=m["s3"], s1=m["s1"], size=m["size"], precision=m["precision"], reach=m["reach"],
                      d3=m["s3"] - base[run]["s3"], guard=bool(m["size"] <= 25.0 and m["precision"] >= THR[run]))
    e["mean_d3"] = 0.5 * (e["P"]["d3"] + e["Q"]["d3"])
    e["sign_replicates"] = bool(e["P"]["d3"] > 0 and e["Q"]["d3"] > 0)
    e["guard_both"] = bool(e["P"]["guard"] and e["Q"]["guard"])
    e["passes"] = bool(e["sign_replicates"] and e["guard_both"] and e["mean_d3"] >= BAR and e["mean_d3"] > RESEED_NET_CV)
    stage1[name] = e

n_guard = sum(1 for e in stage1.values() if e["guard_both"])
surv = sorted((n for n, e in stage1.items() if e["passes"]), key=lambda n: -stage1[n]["mean_d3"])
pos_adm = sorted(((n, e["mean_d3"]) for n, e in stage1.items() if e["guard_both"] and e["mean_d3"] > 0), key=lambda x: -x[1])
top = sorted(((n, e["mean_d3"]) for n, e in stage1.items()), key=lambda x: -x[1])[:8]
print("  cells passing the guard on both runs: %d/168" % n_guard)
print("  survivors (sign + guard + bar + reseed net): %d %s" % (len(surv), surv or "none"))
print("  guard-passing cells with a positive mean delta: %d %s" % (len(pos_adm), pos_adm[:6]))
print("  top cells by mean delta, guard ignored:")
for n, d in top:
    e = stage1[n]
    print("    %-18s %+.4f  (P %+.4f, Q %+.4f)  guard_both %s  size %.1f/%.1f  prec %.4f/%.4f"
          % (n, d, e["P"]["d3"], e["Q"]["d3"], e["guard_both"], e["P"]["size"], e["Q"]["size"],
             e["P"]["precision"], e["Q"]["precision"]))

# compare against Phase 398's full-760 answer
P398 = json.load(open(CP / "phase398/out/phase398_sweep.json"))
s398 = P398["stage1"]
# Phase 398 stores these as "pass" and "guard", not "passes"/"guard_both". Assert rather than .get():
# a missing key would silently compare against None and read as a difference on every passing cell.
assert set(stage1) == set(s398), "the grid does not line up with Phase 398's"
for _n, _e in s398.items():
    assert "pass" in _e and "guard" in _e, "Phase 398's stage1 schema changed: %s" % sorted(_e)
changed = [n for n in stage1 if bool(s398[n]["pass"]) != stage1[n]["passes"]]
gchanged = [n for n in stage1 if bool(s398[n]["guard"]) != stage1[n]["guard_both"]]
print("\n  cells whose PASS decision differs from Phase 398's full-760 answer: %d %s" % (len(changed), changed[:10]))
print("  cells whose guard decision differs: %d %s" % (len(gchanged), gchanged[:10]))

json.dump(dict(v3=V3, subsets={k: int(v.sum()) for k, v in MASKS.items()},
               adopted=list(ADOPTED), bar=BAR, reseed_net_cv=RESEED_NET_CV,
               thr_clean=THR, base_clean={r: {k: v for k, v in base[r].items() if k != "_hit"} for r in base},
               stage1_clean=stage1, survivors=surv, n_guard_both=n_guard,
               positive_admissible=pos_adm, decision_changes=changed, guard_changes=gchanged,
               gates=dict(gateA_shortcut_exact=True, gateB_reproduces_published=True)),
          open(sys.argv[5], "w"), indent=1)
print("\nsaved ->", sys.argv[5])
