#!/usr/bin/env python3
"""Phase 433 E4 -- POST-HOC, added after E1-E3 were read and NOT pre-registered in prereg433.md.

E3 found an enormous monotone dose-response: on the CV pool, success@3 runs 0.353 in the most
closed-site quintile to 0.913 in the most open. E4 asks the obvious follow-up: does a DETECTOR
that out-reaches ours (real fpocket, Phase 423/428) convert specifically in the quintile where
we fail, or does its extra reach land where we already succeed?

Lifted by text so nothing can drift:
  measure                     phase416/sweep416.py
  the coordinate join         phase423/score423.py
  fp_pockets                  phase423/score423.py
  reorder, dedupe             phase428/rerank428.py
  pockets, judge, G           phase327/pockets327.py (imported)

usage: strat433.py <records.pkl> <fpocket.json> <out.json>
"""
import json, sys
from math import comb
from pathlib import Path
import numpy as np

CP = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(CP / "phase327")); sys.path.insert(0, str(CP / "phase377"))
from pockets327 import pockets, judge, G                                   # noqa: E402
from homflags import load_flags, make_lookup, describe                     # noqa: E402

REC_P, FP_P, OUT_P = (Path(a) for a in sys.argv[1:4])
CUT = 8.0
ADOPTED = ("grow", 30, 12.0, 3)
TRUNC9 = 9
TC = 414
RSEED = 4330
fails = []


def _lift(path, head, tail):
    s = (CP / path).read_text(encoding="utf-8")
    i = s.index(head)
    return s[i:s.index(tail, i)]


_ns = {"np": np, "comb": comb}
exec(compile("CUT = 8.0\nDEPTHS = (1, 3)\n" + _lift("phase416/sweep416.py", "def measure(", "\n\n# ----"),
             "sweep416.py::measure", "exec"), _ns)                         # noqa: S102
measure = _ns["measure"]

HOM = load_flags(); describe(HOM)
LK = {"benchmark set": make_lookup(HOM["csb_leak"], label="csb_leak", verbose=False),
      "CryptoBench test": make_lookup(HOM["cbtest_leak"], label="cbtest_leak", verbose=False)}
_clean = lambda r: not LK[r["source"]](r["key"])                           # noqa: E731
POP = {"cv": G["cv"], "clean37": [r for r in G["strict"] if _clean(r)]}
assert len(POP["clean37"]) == 37

FP = json.loads(FP_P.read_text())
CH = FP["chains"]

JOIN = _lift("phase423/score423.py", "from scipy.spatial import cKDTree",
             "# ---------------------------------------------------------------- GATE A2")
assert "MATCH_TOL = 0.2" in JOIN and "cKDTree(b).query" in JOIN, "join span changed"
_jn = {"np": np, "CH": CH, "POP": POP, "fails": fails, "print": print}
exec(compile(JOIN, "score423.py::join", "exec"), _jn)                      # noqa: S102
MAP = _jn["MAP"]

FPP = _lift("phase423/score423.py", "def fp_pockets(", "\n\nARMS = {}")
assert 'key=lambda z: z["rank"]' in FPP, "fp_pockets span changed"
_fp = {"np": np, "CH": CH, "MAP": MAP}
exec(compile(FPP, "score423.py::fp_pockets", "exec"), _fp)                 # noqa: S102
fp_pockets = _fp["fp_pockets"]

RD = _lift("phase428/rerank428.py", "def wsum(", "\n\nARMS, MEMB = {}")
assert "rng.shuffle(out)" in RD and "def dedupe(" in RD, "reorder/dedupe span changed"
_rd = {"np": np}
exec(compile(RD, "rerank428.py::reorder", "exec"), _rd)                    # noqa: S102
reorder, dedupe = _rd["reorder"], _rd["dedupe"]
print("lifted measure, the coordinate join, fp_pockets, reorder and dedupe", flush=True)

# ---- GATE E: the adopted configuration still reproduces the two published figures
for nm, (hit, n) in (("cv", (528, 760)), ("clean37", (23, 37))):
    m = measure([judge(r, pockets(r["p"], r["cen"], *ADOPTED)) for r in POP[nm]])
    if abs(m["s3"] - hit / n) > 1e-12:
        fails.append("GATE E: %s %.13f vs %d/%d" % (nm, m["s3"], hit, n))
print("GATE E %s -- the adopted configuration reproduces 528/760 and 23/37 from integer counts"
      % ("PASSED" if not fails else "FAILED"), flush=True)

CRY = json.load(open(CP / "phase300" / "crypticity_counts.json"))
rows = [(r, float(CRY[r["key"]]["apo"])) for r in POP["cv"] if r["key"] in CRY]
vals = np.array([a for _, a in rows])
edges = [0.0] + [float(np.percentile(vals, p)) for p in (20, 40, 60, 80)] + [float(vals.max()) + 1]


def arms_for(r, rng):
    """Four pools for one chain: adopted, F0 (fpocket raw), F1 (fpocket reranked),
    F4 (union of both, truncated to 9) and R4 (F4's count-matched random control)."""
    own = pockets(r["p"], r["cen"], *ADOPTED)
    fpk = fp_pockets(r, "chain", 1, False)
    out = {"adopted": own}
    if fpk is None:
        return out
    out["F0"] = fpk
    out["F1"] = reorder(r, fpk)
    cand = [dict(idx=np.asarray(q["idx"], int)) for q in fpk] + \
           [dict(idx=np.asarray(q["idx"], int)) for q in own]
    out["F4"] = dedupe(reorder(r, cand, trunc=TRUNC9))
    out["R4"] = dedupe(reorder(r, cand, trunc=TRUNC9, rng=rng))
    return out


print("E4 stratified by apo voxel quintile on the CV pool (POST-HOC)", flush=True)
print("  %-22s %4s | %-15s | %-15s | %-15s | %-15s"
      % ("bin (apo voxels)", "n", "adopted s3/reach", "F0 s3/reach", "F1 s3/reach", "F4 s3/reach(R4)"),
      flush=True)
E4 = {"edges": edges, "bins": []}
for i in range(5):
    lo, hi = edges[i], edges[i + 1]
    sel = [r for r, a in rows if (a >= lo if i == 0 else a > lo) and a <= hi]
    rng = np.random.default_rng(RSEED + i)
    J = {k: [] for k in ("adopted", "F0", "F1", "F4", "R4")}
    drop = 0
    for r in sel:
        A = arms_for(r, rng)
        if "F0" not in A:
            drop += 1
            continue
        for k in J:
            J[k].append(judge(r, A[k]))
    M = {k: measure(v) for k, v in J.items()}
    E4["bins"].append(dict(lo=lo, hi=hi, n=len(sel), n_scored=len(J["adopted"]), dropped=drop,
                           **{k: dict(s3=M[k]["s3"], reach=M[k]["reach"],
                                      n_pockets=M[k]["n_pockets"], size3=M[k]["size3"],
                                      prec3=M[k]["prec3"]) for k in M}))
    print("  (%8.0f, %8.0f] %4d | %.4f / %.4f | %.4f / %.4f | %.4f / %.4f | %.4f / %.4f (%.4f)"
          % (lo, hi, len(J["adopted"]),
             M["adopted"]["s3"], M["adopted"]["reach"], M["F0"]["s3"], M["F0"]["reach"],
             M["F1"]["s3"], M["F1"]["reach"], M["F4"]["s3"], M["F4"]["reach"], M["R4"]["s3"]),
          flush=True)

b = E4["bins"]
E4["closed_bin_best_arm"] = max(("adopted", "F0", "F1", "F4"), key=lambda k: b[0][k]["s3"])
E4["closed_bin_gain_over_adopted"] = {k: b[0][k]["s3"] - b[0]["adopted"]["s3"]
                                      for k in ("F0", "F1", "F4")}
E4["closed_bin_reach_gain"] = {k: b[0][k]["reach"] - b[0]["adopted"]["reach"]
                               for k in ("F0", "F1", "F4")}
E4["open_bin_gain_over_adopted"] = {k: b[-1][k]["s3"] - b[-1]["adopted"]["s3"]
                                    for k in ("F0", "F1", "F4")}
print("\n  most-closed bin: best arm %s | s3 gain over adopted %s | reach gain %s"
      % (E4["closed_bin_best_arm"],
         {k: round(v, 4) for k, v in E4["closed_bin_gain_over_adopted"].items()},
         {k: round(v, 4) for k, v in E4["closed_bin_reach_gain"].items()}), flush=True)
print("  most-open bin:   s3 gain over adopted %s"
      % {k: round(v, 4) for k, v in E4["open_bin_gain_over_adopted"].items()}, flush=True)
print("GATES %s" % ("ALL PASSED" if not fails else "FAILED :: " + "; ".join(fails[:3])), flush=True)

OUT_P.write_text(json.dumps(dict(
    label="POST-HOC: not pre-registered in prereg433.md; no adoption decision rests on it",
    config=dict(adopted=ADOPTED, trunc9=TRUNC9, TC=TC, rseed=RSEED, cut=CUT),
    gates=dict(passed=not fails, failures=fails), E4=E4,
    limits=["The quintiles are of apo cavity volume AT THE KNOWN SITE, so the binning variable is "
            "not available at prediction time; this measures where the deficit is, not a usable rule.",
            "One random seed per bin for R4, not five as Phase 428 used; the control is indicative.",
            "F4's guard was checked population-wide in Phase 428, not per bin; size3 and prec3 are "
            "recorded per bin so the limbs can be read, but no guard verdict is issued here."],
), indent=1), encoding="utf-8")
print("wrote %s" % OUT_P, flush=True)
