#!/usr/bin/env python3
"""Phase 428: re-rank fpocket's pockets with the residue probabilities. Pre-registered in prereg428.md.

Nothing is trained and no GPU is used. Phase 423 ran six fpocket arms and every one kept fpocket's own
rank order; this supplies the ordering Phase 395 gave P2Rank and never gave fpocket.

Lifted by text so nothing can drift:
  measure                        phase416/sweep416.py   (via score423.py's own idiom)
  mcnemar                        phase417/paired417.py
  the coordinate join + GATE M   phase423/score423.py
  fp_pockets                     phase423/score423.py
  pockets, judge, G              phase327/pockets327.py (imported)

usage: rerank428.py <records.pkl> <fpocket.json> <out.json>
"""
import json, pickle, sys
from math import comb
from pathlib import Path
import numpy as np

CP = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(CP / "phase327")); sys.path.insert(0, str(CP / "phase377"))
from pockets327 import pockets, judge, G                                   # noqa: E402

REC_P, FP_P, OUT_P = (Path(a) for a in sys.argv[1:4])
CUT = 8.0
ADOPTED = ("grow", 30, 12.0, 3)
TRUNC = (9, 12)                       # prereg428.md section 2: F2 and F3, fixed before any arm ran
RSEEDS = (4280, 4281, 4282, 4283, 4284)
PUBN = {"cv": (528, 760), "strict114": (79, 114), "clean37": (23, 37), "testother166": (129, 166)}


def _lift(path, head, tail):
    s = (CP / path).read_text(encoding="utf-8")
    i = s.index(head)
    return s[i:s.index(tail, i)]


_ns = {"np": np, "comb": comb}
exec(compile("CUT = 8.0\nDEPTHS = (1, 3)\n" + _lift("phase416/sweep416.py", "def measure(", "\n\n# ----"),
             "sweep416.py::measure", "exec"), _ns)                         # noqa: S102
exec(compile(_lift("phase417/paired417.py", "def mcnemar(", "\n\nOUT = {"),
             "paired417.py::mcnemar", "exec"), _ns)                        # noqa: S102
measure, mcnemar = _ns["measure"], _ns["mcnemar"]
print("lifted measure (sweep416) and mcnemar (paired417)", flush=True)

from homflags import load_flags, make_lookup, describe                     # noqa: E402
HOM = load_flags(); describe(HOM)
LK = {"benchmark set": make_lookup(HOM["csb_leak"], label="csb_leak", verbose=False),
      "CryptoBench test": make_lookup(HOM["cbtest_leak"], label="cbtest_leak", verbose=False)}
_clean = lambda r: not LK[r["source"]](r["key"])                           # noqa: E731
POP = {"cv": G["cv"], "strict114": G["strict"],
       "clean37": [r for r in G["strict"] if _clean(r)], "testother166": G["test other"]}
print("populations " + " | ".join("%s %d" % (k, len(v)) for k, v in POP.items()), flush=True)

FP = json.loads(FP_P.read_text())
CH = FP["chains"]
fails = []

# ---- the coordinate join, lifted verbatim from score423.py (it is the published join)
JOIN = _lift("phase423/score423.py", "from scipy.spatial import cKDTree",
             "# ---------------------------------------------------------------- GATE A2")
assert "MATCH_TOL = 0.2" in JOIN and "cKDTree(b).query" in JOIN, "join span changed"
_jn = {"np": np, "CH": CH, "POP": POP, "fails": fails, "print": print}
exec(compile(JOIN, "score423.py::join", "exec"), _jn)                      # noqa: S102
MAP, TIER = _jn["MAP"], _jn["TIER"]

# ---- fp_pockets, lifted verbatim
FPP = _lift("phase423/score423.py", "def fp_pockets(", "\n\nARMS = {}")
assert 'key=lambda z: z["rank"]' in FPP, "fp_pockets span changed"
_fp = {"np": np, "CH": CH, "MAP": MAP}
exec(compile(FPP, "score423.py::fp_pockets", "exec"), _fp)                 # noqa: S102
fp_pockets = _fp["fp_pockets"]

# ---------------------------------------------------------------- GATE D: the published reference
REF, failD = {}, []
for nm, rows in POP.items():
    REF[nm] = measure([judge(r, pockets(r["p"], r["cen"], *ADOPTED)) for r in rows])
    hit, n = PUBN[nm]
    if abs(REF[nm]["s3"] - hit / n) > 1e-12 or REF[nm]["n"] != n:
        failD.append("%s s3 %.13f vs %d/%d" % (nm, REF[nm]["s3"], hit, n))
fails += ["GATE D: " + m for m in failD]
print("GATE D %s -- the adopted configuration against the four published figures, from integer counts"
      % ("PASSED" if not failD else "FAILED"), flush=True)


def wsum(r, idx):
    return float(r["p"][idx].sum())


def reorder(r, pk, trunc=None, rng=None):
    """F1/F2/F3: rank by summed residue probability, probability-weighted centre, optional truncation
    to the `trunc` highest-probability residues. rng not None -> random order, for the control."""
    out = []
    for q in pk:
        idx = q["idx"]
        if trunc is not None and len(idx) > trunc:
            w = r["p"][idx]
            idx = idx[np.argsort(-w, kind="stable")[:trunc]]
            idx = np.asarray(sorted(idx), int)
        w = r["p"][idx]
        ctr = (r["cen"][idx] * w[:, None]).sum(0) / max(w.sum(), 1e-12)
        out.append(dict(idx=idx, score=float(w.sum()), centre=ctr))
    if rng is not None:
        rng.shuffle(out)
        return out
    return sorted(out, key=lambda z: -z["score"])


def dedupe(pk):
    seen, out = set(), []
    for q in pk:
        t = tuple(int(i) for i in q["idx"])
        if t in seen:
            continue
        seen.add(t); out.append(q)
    return out


ARMS, MEMB = {}, {}
for name in ("F0", "F1", "F2", "F3"):
    ARMS[name] = {}
    for nm, rows in POP.items():
        JS, nd = [], 0
        for r in rows:
            pk = fp_pockets(r, "chain", 1, False)
            if pk is None:
                nd += 1; continue
            if name == "F0":
                use = pk
            elif name == "F1":
                use = reorder(r, pk)
            else:
                use = reorder(r, pk, trunc=TRUNC[0] if name == "F2" else TRUNC[1])
            if nm == "clean37":
                MEMB.setdefault(name, {})[r["key"]] = sorted(tuple(int(i) for i in q["idx"])
                                                             for q in use)
            JS.append(judge(r, use))
        ARMS[name][nm] = measure(JS)
        ARMS[name][nm]["dropped_chains"] = nd
    print("  %s cv s3 %.4f | strict114 %.4f | clean37 %.4f | testother %.4f | reach %.4f"
          % (name, ARMS[name]["cv"]["s3"], ARMS[name]["strict114"]["s3"],
             ARMS[name]["clean37"]["s3"], ARMS[name]["testother166"]["s3"],
             ARMS[name]["cv"]["reach"]), flush=True)

# ---- GATE A: F0 reproduces Phase 423's FP-chain exactly
P423 = json.loads((CP / "phase423" / "out" / "phase423_scored.json").read_text())
failA = []
for nm in POP:
    a, b = ARMS["F0"][nm], P423["arms"]["FP-chain"][nm]
    for k in ("s1", "s3", "reach", "prec3", "size3", "shown3", "n"):
        if abs(float(a[k]) - float(b[k])) > 1e-12:
            failA.append("%s %s %.13f vs %.13f" % (nm, k, a[k], b[k]))
fails += ["GATE A: " + m for m in failA[:4]]
print("GATE A %s -- F0 reproduces phase423_scored.json's FP-chain on all four populations"
      % ("PASSED" if not failA else "FAILED :: " + failA[0]), flush=True)

# ---- GATE B: F1 changes order and centre only, never membership
failB = [k for k in MEMB.get("F0", {}) if MEMB["F0"][k] != MEMB.get("F1", {}).get(k)]
fails += ["GATE B: membership differs on %d clean-37 chains" % len(failB)] if failB else []
print("GATE B %s -- F1's pocket membership is identical to F0's on every clean-37 chain"
      % ("PASSED" if not failB else "FAILED"), flush=True)

# ---- GATE C: truncated arms are subsets
failC = 0
for nm in ("F2", "F3"):
    for k, v in MEMB.get(nm, {}).items():
        base = {frozenset(t) for t in MEMB["F1"][k]}
        if not all(any(set(t) <= b for b in base) for t in v):
            failC += 1
fails += ["GATE C: %d chains whose truncated pockets are not subsets" % failC] if failC else []
print("GATE C %s -- every truncated pocket is a subset of its untruncated original"
      % ("PASSED" if not failC else "FAILED"), flush=True)

# ---------------------------------------------------------------- F4: the union, and its control
# Phase 415's lesson: a pooled generator is read only beside a count- and size-matched random control.
F4, R4, SIZES = {}, {}, {}
for nm, rows in POP.items():
    JS4, JSR = [], {s: [] for s in RSEEDS}
    nd = 0
    for r in rows:
        fpk = fp_pockets(r, "chain", 1, False)
        if fpk is None:
            nd += 1; continue
        own = pockets(r["p"], r["cen"], *ADOPTED)
        own = [dict(idx=np.asarray(q["idx"], int)) for q in own]
        pool = dedupe(reorder(r, [dict(idx=np.asarray(q["idx"], int)) for q in fpk] + own,
                              trunc=TRUNC[0]))
        JS4.append(judge(r, pool))
        sizes = [len(q["idx"]) for q in pool]
        SIZES.setdefault(nm, []).append(len(pool))
        n_res = len(r["p"])
        for s in RSEEDS:                                        # ---- GATE E: matched count and sizes
            rng = np.random.RandomState(s + len(pool))
            rp = []
            for sz in sizes:
                idx = np.asarray(sorted(rng.choice(n_res, size=min(sz, n_res), replace=False)), int)
                w = r["p"][idx]
                rp.append(dict(idx=idx, score=float(rng.rand()),
                               centre=(r["cen"][idx] * w[:, None]).sum(0) / max(w.sum(), 1e-12)))
            JSR[s].append(judge(r, sorted(rp, key=lambda z: -z["score"])))
    F4[nm] = measure(JS4); F4[nm]["dropped_chains"] = nd
    rs = [measure(JSR[s]) for s in RSEEDS]
    R4[nm] = {k: float(np.mean([x[k] for x in rs])) for k in ("s1", "s3", "reach", "prec3",
                                                              "size3", "shown3", "n_pockets")}
    R4[nm]["s3_seeds"] = [float(x["s3"]) for x in rs]
print("  F4 cv s3 %.4f (random %.4f) | clean37 %.4f (random %.4f) | candidates/chain cv %.2f"
      % (F4["cv"]["s3"], R4["cv"]["s3"], F4["clean37"]["s3"], R4["clean37"]["s3"],
         float(np.mean(SIZES["cv"]))), flush=True)
gateE = all(abs(F4[nm]["n_pockets"] - R4[nm]["n_pockets"]) < 1e-9 for nm in POP)
fails += [] if gateE else ["GATE E: the random control's candidate count does not match F4's"]
print("GATE E %s -- the random control draws the same candidate count and size multiset"
      % ("PASSED" if gateE else "FAILED"), flush=True)

ARMS["F4"] = F4
ARMS["R4"] = R4

# ---------------------------------------------------------------- the guard, Phase 408's thresholds
_P327 = (CP / "phase327" / "pockets327.py").read_text(encoding="utf-8")
assert 'res[c]["size"] <= 25' in _P327, "Phase 327's size limb is not on size <= 25"
assert "mean top-3 pocket size is <= 25 residues" in _P327, "Phase 327's guard docstring changed"
print("GATE G PASSED -- the size limb is Phase 327's own: MEAN top-3 pocket size (size3) <= 25",
      flush=True)
P408 = json.loads((CP / "phase408" / "out" / "phase408_coverage.json").read_text())
P408KEY = {"cv": "cv760", "strict114": "strict114", "clean37": "clean37",
           "testother166": "testother166"}
THR = {nm: float(P408["d1"][P408KEY[nm]][0]["guard_prec_threshold"]) for nm in POP}
GUARD = {}
for arm in ARMS:
    # GATE G: the size limb is Phase 327's own -- res[c]["size"] <= 25, the MEAN top-3 pocket size,
    # which measure() calls size3. score423.py tested shown3, the SUM over the top 3, which is about
    # three times stricter; v1 of this script lifted that idiom and inherited the defect. Phases 419,
    # 420 and 421 all test size3 and are unaffected. shown3 is still reported, as context, not a limb.
    GUARD[arm] = {nm: dict(size_ok=bool(ARMS[arm][nm]["size3"] <= 25.0),
                           prec_ok=bool(ARMS[arm][nm]["prec3"] >= THR[nm]),
                           size3=float(ARMS[arm][nm]["size3"]),
                           shown3=float(ARMS[arm][nm]["shown3"]),
                           prec3=float(ARMS[arm][nm]["prec3"]), threshold=THR[nm]) for nm in POP}

# ---------------------------------------------------------------- paired against the adopted config
def hit3(J):
    """measure()'s own top-3 rule, so the paired test and the table cannot disagree."""
    return bool(any(j["dcc"] <= CUT for j in J[:3]))


PAIR = {}
for arm in ("F1", "F2", "F3", "F4"):
    for nm, rows in POP.items():
        ref, alt = [], []
        for r in rows:
            pk = fp_pockets(r, "chain", 1, False)
            if pk is None:
                continue
            own = pockets(r["p"], r["cen"], *ADOPTED)
            ref.append(hit3(judge(r, own)))
            if arm == "F1":
                use = reorder(r, pk)
            elif arm in ("F2", "F3"):
                use = reorder(r, pk, trunc=TRUNC[0] if arm == "F2" else TRUNC[1])
            else:
                own2 = [dict(idx=np.asarray(q["idx"], int)) for q in own]
                use = dedupe(reorder(r, [dict(idx=np.asarray(q["idx"], int)) for q in pk] + own2,
                                     trunc=TRUNC[0]))
            alt.append(hit3(judge(r, use)))
        # mcnemar(a, b) counts gained = "a missed, b found", so the BASELINE goes first and
        # `gained` is then the candidate's wins, which is what the printed +/- claims. Passing the
        # candidate first silently reverses both labels: v1 of this script did, and printed F4 as
        # +3/-0 on the clean 37 while its own table had F4 at 20/37 against the adopted 23/37.
        PAIR["%s|%s" % (arm, nm)] = mcnemar(np.array(ref, bool), np.array(alt, bool))
        PAIR["%s|%s" % (arm, nm)]["arm_s3"] = float(np.mean(alt))
        PAIR["%s|%s" % (arm, nm)]["adopted_s3"] = float(np.mean(ref))

# ---------------------------------------------------------------- the bar (prereg428.md section 4)
ADOPT = {}
for arm in ("F1", "F2", "F3", "F4"):
    g = GUARD[arm]
    guard_ok = all(g[nm]["size_ok"] and g[nm]["prec_ok"] for nm in POP)
    margin = ARMS[arm]["cv"]["s3"] - PUBN["cv"][0] / PUBN["cv"][1]
    worse = [nm for nm in ("strict114", "clean37")
             if ARMS[arm][nm]["s3"] < PUBN[nm][0] / PUBN[nm][1]]
    ADOPT[arm] = dict(guard_ok=guard_ok, cv_margin=float(margin), worse_on_cryptic=worse,
                      adoptable=bool(guard_ok and margin >= 0.02 and not worse))

# ---------------------------------------------------------------- verdicts
V = {
 "P1": dict(statement="F1 beats F0 on every population",
            held=bool(all(ARMS["F1"][nm]["s3"] > ARMS["F0"][nm]["s3"] for nm in POP)),
            vals={nm: [ARMS["F0"][nm]["s3"], ARMS["F1"][nm]["s3"]] for nm in POP}),
 "P2": dict(statement="F1 does not reach fpocket's pool reach",
            held=bool(all(ARMS["F1"][nm]["s3"] < ARMS["F1"][nm]["reach"] - 1e-9 for nm in POP)),
            vals={nm: [ARMS["F1"][nm]["s3"], ARMS["F1"][nm]["reach"]] for nm in POP}),
 "P3": dict(statement="F1 and F3 fail the guard; F2 is the only arm with a chance",
            held=bool(not ADOPT["F1"]["guard_ok"] and not ADOPT["F3"]["guard_ok"])),
 "P4": dict(statement="F4 does not beat the adopted configuration at a matched budget",
            held=bool(ARMS["F4"]["cv"]["s3"] - PUBN["cv"][0] / PUBN["cv"][1] < 0.02)),
 "P5": dict(statement="nothing adoptable",
            held=bool(not any(ADOPT[a]["adoptable"] for a in ADOPT))),
}
print()
for k in sorted(V):
    print("  %s %-7s %s" % (k, "HELD" if V[k]["held"] else "REFUTED", V[k]["statement"]), flush=True)
print()
print("%-4s %-9s %8s %8s %8s %8s %8s %8s %7s" % ("arm", "pop", "s1", "s3", "reach", "prec3",
                                                 "size3", "shown3", "guard"))
for arm in ("F0", "F1", "F2", "F3", "F4", "R4"):
    for nm in ("cv", "strict114", "clean37", "testother166"):
        a, g = ARMS[arm][nm], GUARD[arm][nm]
        print("%-4s %-9s %8.4f %8.4f %8s %8.4f %8.2f %8.2f %7s"
              % (arm, nm, a["s1"], a["s3"],
                 ("%8.4f" % a["reach"]) if "reach" in a else "      --",
                 a["prec3"], a["size3"], a["shown3"],
                 "both" if (g["size_ok"] and g["prec_ok"]) else
                 ("size" if g["size_ok"] else ("prec" if g["prec_ok"] else "none"))))
print()
print("paired against the adopted configuration (exact McNemar):")
for arm in ("F1", "F2", "F3", "F4"):
    for nm in ("cv", "strict114", "clean37", "testother166"):
        p = PAIR["%s|%s" % (arm, nm)]
        print("  %-3s %-13s +%-4d -%-4d n=%-4d p=%.4f" % (arm, nm, p["gained"], p["lost"],
                                                          p["n_discordant"], p["p"]))

# ---- GATE F: every paired test must reconcile with the arm table it sits beside
failF = []
for arm in ("F1", "F2", "F3", "F4"):
    for nm in POP:
        p_ = PAIR["%s|%s" % (arm, nm)]
        implied = p_["adopted_s3"] + (p_["gained"] - p_["lost"]) / ARMS[arm][nm]["n"]
        if abs(implied - ARMS[arm][nm]["s3"]) > 1e-9:
            failF.append("%s|%s implied %.6f vs table %.6f" % (arm, nm, implied, ARMS[arm][nm]["s3"]))
fails += ["GATE F: " + m for m in failF[:3]]
print("\nGATE F %s -- every paired test reconciles with its arm's own success@3"
      % ("PASSED" if not failF else "FAILED :: " + failF[0]), flush=True)

dec = "nothing adoptable -- NULL" if V["P5"]["held"] else \
      "ADOPTABLE: " + ",".join(a for a in ADOPT if ADOPT[a]["adoptable"])
print("\nDECISION (prereg428.md section 4): %s" % dec)

OUT_P.write_text(json.dumps(dict(adopted=ADOPTED, trunc=list(TRUNC), rseeds=list(RSEEDS),
                                 reference=REF, arms=ARMS, guard=GUARD, guard_threshold=THR,
                                 paired=PAIR, adopt=ADOPT, verdicts=V, decision=dec,
                                 gates=dict(failures=fails, passed=not fails)), indent=1, default=float))
print("GATES %s" % ("ALL PASSED" if not fails else "FAILED :: " + "; ".join(fails[:3])))
print("wrote %s" % OUT_P)
