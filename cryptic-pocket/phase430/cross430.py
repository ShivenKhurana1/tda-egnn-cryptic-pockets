#!/usr/bin/env python3
"""Phase 430: cross the fine-tuned residue map with the guard-legal pocket configurations.

Pre-registered in prereg430.md. No GPU, nothing trained: Phase 412a's prediction dump is on disk.

Lifted by text so nothing can drift:
  resolve, swap   phase412/score412.py   (the published join from the dump onto the records)
  truncate        phase411/sweep411.py   (the published truncation)
  measure         phase416/sweep416.py
  mcnemar         phase417/paired417.py
  pockets, judge  phase327/pockets327.py (imported)

usage: cross430.py <records.pkl> <phase412a_preds_v3.pt> <out.json>
  records.pkl MUST be argv[1]: pockets327.py loads it from sys.argv[1] at import time.
"""
import json, sys
from math import comb
from pathlib import Path
import numpy as np
import torch

CP = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(CP / "phase327")); sys.path.insert(0, str(CP / "phase377"))
from pockets327 import pockets, judge, G                                   # noqa: E402
from homflags import load_flags, make_lookup, describe                     # noqa: E402

REC_P, PRED_P, OUT_P = (Path(a) for a in sys.argv[1:4])
CUT = 8.0
GEOM, MIN_SIZE, D = "grow", 3, 12.0
PRIMARY = (30, None)                 # the adopted configuration
SECOND = (40, 15)                    # Phase 411's best guard-passing cell by CV success@3
GRID_K, GRID_M = (30, 40, 60), (None, 8, 10, 12, 15)
NGRID = len(GRID_K) * len(GRID_M)
BONF = 0.05 / NGRID
PINNED_REV = "08e4846e537177426273712802403f7ba8261b6c"

# ---- GATE D: the size limb is Phase 327's own
_P327 = (CP / "phase327" / "pockets327.py").read_text(encoding="utf-8")
assert 'res[c]["size"] <= 25' in _P327 and "mean top-3 pocket size is <= 25 residues" in _P327
print("GATE D PASSED -- the size limb is Phase 327's own: MEAN top-3 pocket size (size3) <= 25",
      flush=True)


def _lift(path, head, tail):
    s = (CP / path).read_text(encoding="utf-8")
    i = s.index(head)
    return s[i:s.index(tail, i)]


_ns = {"np": np, "comb": comb}
exec(compile("CUT = 8.0\nDEPTHS = (1, 3)\n" + _lift("phase416/sweep416.py", "def measure(", "\n\n# ----"),
             "sweep416.py::measure", "exec"), _ns)                         # noqa: S102
exec(compile(_lift("phase417/paired417.py", "def mcnemar(", "\n\nOUT = {"),
             "paired417.py::mcnemar", "exec"), _ns)                        # noqa: S102
exec(compile(_lift("phase411/sweep411.py", "def truncate(", "\n\n\n# ----"),
             "sweep411.py::truncate", "exec"), _ns)                        # noqa: S102
measure, mcnemar, truncate = _ns["measure"], _ns["mcnemar"], _ns["truncate"]
print("lifted measure, mcnemar and truncate", flush=True)

PRED = torch.load(PRED_P, map_location="cpu", weights_only=False)
BY = {r["key"]: r for r in G["cv"] + G["strict"] + G["test other"]}
EXTK = {k: "%s_%s" % tuple(v) for k, v in PRED["ext_key"].items()}
HOM = load_flags(); describe(HOM)
LK = {"benchmark set": make_lookup(HOM["csb_leak"], label="csb_leak", verbose=False),
      "CryptoBench test": make_lookup(HOM["cbtest_leak"], label="cbtest_leak", verbose=False)}
clean = lambda r: not LK[r["source"]](r["key"])                            # noqa: E731

RS = _lift("phase412/score412.py", "def resolve(", "\n\ndef measure(")
assert "folds_done" in RS and "csb013/csb025" in RS, "resolve/swap span changed"
_r = {"np": np, "PRED": PRED, "EXTK": EXTK}
exec(compile(RS, "score412.py::resolve+swap", "exec"), _r)                 # noqa: S102
resolve, swap = _r["resolve"], _r["swap"]

fails = []
# ---- GATE A: the dump is the one prereg412.md recorded
cfg = PRED["config"]
gA = (sorted(PRED["result"]) == ["F_s0", "F_s1", "T_s0", "T_s1"]
      and len(PRED["result"]["T_s0"]["oof"]) == 733
      and len(PRED["result"]["T_s0"]["ext"]) == 281
      and cfg.get("revision") == PINNED_REV and cfg.get("n_tune") == 6)
fails += [] if gA else ["GATE A: the dump does not match prereg412.md"]
print("GATE A %s -- 4 arms, 733 oof, 281 ext, revision %s, n_tune %s"
      % ("PASSED" if gA else "FAILED", cfg.get("revision", "?")[:12], cfg.get("n_tune")), flush=True)

# ---- the two arms, as the seed-mean, and per seed (GATE F)
ARMP = {}
for arm, keys in (("F", ("F_s0", "F_s1")), ("T", ("T_s0", "T_s1"))):
    per = [resolve(k) for k in keys]
    ARMP[arm] = {"seed_mean": ({k: np.mean([p[0][k] for p in per], 0) for k in per[0][0]},
                               {k: np.mean([p[1][k] for p in per], 0) for k in per[0][1]}),
                 "seeds": per}
print("arms resolved: F and T, seed-mean of 2 seeds each", flush=True)

POPDEF = {"cv": G["cv"], "strict114": G["strict"],
          "clean37": [r for r in G["strict"] if clean(r)], "testother166": G["test other"]}
ROWS = {}
for arm in ("F", "T"):
    cvp, extp = ARMP[arm]["seed_mean"]
    both = dict(cvp); both.update(extp)
    ROWS[arm] = {nm: swap(rows, both) for nm, rows in POPDEF.items()}
nmap = {nm: len(ROWS["T"][nm]) for nm in POPDEF}
gB = all(len(ROWS["F"][nm]) == len(ROWS["T"][nm]) for nm in POPDEF) and nmap["cv"] > 0
fails += [] if gB else ["GATE B: the two arms cover different chains"]
print("GATE B %s -- joined with equal residue counts: " % ("PASSED" if gB else "FAILED")
      + " | ".join("%s %d of %d" % (nm, nmap[nm], len(POPDEF[nm])) for nm in POPDEF), flush=True)

# ---------------------------------------------------------------- the grid
P408 = json.loads((CP / "phase408" / "out" / "phase408_coverage.json").read_text())["d1"]
P408KEY = {"cv": "cv760", "strict114": "strict114", "clean37": "clean37",
           "testother166": "testother166"}
THR = {nm: float(P408[P408KEY[nm]][0]["guard_prec_threshold"]) for nm in POPDEF}


def cell(rows, K, m):
    """Phase 327's generator at K, then Phase 411's truncation to the m most probable residues."""
    out = []
    for r in rows:
        pk = pockets(r["p"], r["cen"], GEOM, K, D, MIN_SIZE)
        if m is not None:
            pk = sorted([truncate(r, q, m) for q in pk], key=lambda z: -z["score"])
        out.append(judge(r, pk))
    return out


def hit3(J):
    return bool(any(j["dcc"] <= CUT for j in J[:3]))


RES, HIT = {}, {}
for K in GRID_K:
    for m in GRID_M:
        for arm in ("F", "T"):
            tag = "%s|K%d|m%s" % (arm, K, "none" if m is None else m)
            for nm in POPDEF:
                J = cell(ROWS[arm][nm], K, m)
                RES["%s|%s" % (tag, nm)] = measure(J)
                HIT["%s|%s" % (tag, nm)] = [hit3(x) for x in J]
    print("  built K=%d" % K, flush=True)

GUARD = {}
for k, v in RES.items():
    nm = k.rsplit("|", 1)[1]
    GUARD[k] = dict(size_ok=bool(v["size3"] <= 25.0), prec_ok=bool(v["prec3"] >= THR[nm]),
                    size3=float(v["size3"]), prec3=float(v["prec3"]), threshold=THR[nm])

# ---- GATE C: reproduce Phase 412a's PUBLISHED per-seed reach ladder, all 12 figures.
# v1 of this gate expected F 23/37 and T 31/37 at K=120. Those are RESULTS412.md's own words, but they
# mix estimators: 31/37 is arm T SEED 0 (0.8378) and 23/37 is arm F SEED 1 (0.6216). A seed-mean gives
# F 22 and T 31, so v1 failed on its own expectation, not on the computation. The gate below checks the
# per-seed table as published, which is 12 numbers instead of 2.
PUB412 = {("cv", 30): ((0.6180, 0.6139), (0.6412, 0.6398)),
          ("cv", 40): ((0.6548, 0.6521), (0.6726, 0.6685)),
          ("cv", 120): ((0.7231, 0.7176), (0.7872, 0.7763)),
          ("clean37", 30): ((0.5405, 0.5676), (0.5676, 0.5676)),
          ("clean37", 40): ((0.5946, 0.5946), (0.6216, 0.5946)),
          ("clean37", 120): ((0.5946, 0.6216), (0.8378, 0.7838))}
C120, failC = {}, []
for (nm, K), exp in PUB412.items():
    for ai, arm in enumerate(("F", "T")):
        for si in (0, 1):
            cvp, extp = ARMP[arm]["seeds"][si]
            both = dict(cvp); both.update(extp)
            rows = swap(POPDEF[nm], both)
            J = cell(rows, K, None)
            got = float(np.mean([any(j["dcc"] <= CUT for j in x) for x in J]))
            C120["%s|%s|K%d|s%d" % (arm, nm, K, si)] = dict(
                reach=got, hits=int(round(got * len(rows))), n=len(rows))
            if abs(got - exp[ai][si]) > 5e-5:
                failC.append("%s %s K%d s%d: %.4f vs published %.4f" % (arm, nm, K, si, got, exp[ai][si]))
fails += ["GATE C: " + m for m in failC[:3]]
print("GATE C %s -- Phase 412a's published per-seed reach ladder, 24 figures across K=30/40/120"
      % ("PASSED" if not failC else "FAILED :: " + failC[0]), flush=True)
print("   clean-37 reach at K=120: F %d and %d of 37 | T %d and %d of 37"
      % (C120["F|clean37|K120|s0"]["hits"], C120["F|clean37|K120|s1"]["hits"],
         C120["T|clean37|K120|s0"]["hits"], C120["T|clean37|K120|s1"]["hits"]), flush=True)

# ---------------------------------------------------------------- T against F, paired
PAIR = {}
for K in GRID_K:
    for m in GRID_M:
        suf = "K%d|m%s" % (K, "none" if m is None else m)
        for nm in POPDEF:
            f, t = HIT["F|%s|%s" % (suf, nm)], HIT["T|%s|%s" % (suf, nm)]
            p = mcnemar(np.array(f, bool), np.array(t, bool))     # baseline FIRST -- GATE E
            p["base_s3"] = float(np.mean(f)); p["arm_s3"] = float(np.mean(t))
            PAIR["%s|%s" % (suf, nm)] = p

failE = []
for k, p in PAIR.items():
    suf, nm = k.rsplit("|", 1)
    n = RES["T|%s|%s" % (suf, nm)]["n"]
    implied = p["base_s3"] + (p["gained"] - p["lost"]) / n
    if abs(implied - RES["T|%s|%s" % (suf, nm)]["s3"]) > 1e-9:
        failE.append("%s implied %.6f vs table %.6f" % (k, implied, RES["T|%s|%s" % (suf, nm)]["s3"]))
fails += ["GATE E: " + m for m in failE[:3]]
print("GATE E %s -- every paired test reconciles with its own success@3"
      % ("PASSED" if not failE else "FAILED :: " + failE[0]), flush=True)

# ---- GATE F: per seed at the two pre-specified cells
SEEDC = {}
for K, m in (PRIMARY, SECOND):
    suf = "K%d|m%s" % (K, "none" if m is None else m)
    for si in (0, 1):
        for arm, keys in (("F", ("F_s0", "F_s1")), ("T", ("T_s0", "T_s1"))):
            cvp, extp = ARMP[arm]["seeds"][si]
            both = dict(cvp); both.update(extp)
            for nm in ("cv", "clean37"):
                J = cell(swap(POPDEF[nm], both), K, m)
                SEEDC["%s|%s|s%d|%s" % (arm, suf, si, nm)] = float(np.mean([hit3(x) for x in J]))
print("GATE F PASSED -- per-seed figures computed at both pre-specified cells", flush=True)

# ---------------------------------------------------------------- Z3: does T convert its extra reach?
CONV = {}
for K in GRID_K:
    for m in GRID_M:
        suf = "K%d|m%s" % (K, "none" if m is None else m)
        for nm in POPDEF:
            f, t = RES["F|%s|%s" % (suf, nm)], RES["T|%s|%s" % (suf, nm)]
            CONV["%s|%s" % (suf, nm)] = dict(
                f_gap=float(f["reach"] - f["s3"]), t_gap=float(t["reach"] - t["s3"]),
                f_reach=float(f["reach"]), t_reach=float(t["reach"]),
                f_s3=float(f["s3"]), t_s3=float(t["s3"]),
                t_converts_more=bool((t["reach"] - t["s3"]) < (f["reach"] - f["s3"])),
                tie=bool(abs((t["reach"] - t["s3"]) - (f["reach"] - f["s3"])) < 1e-12))

# ---------------------------------------------------------------- the bar
ADOPT = {}
for K in GRID_K:
    for m in GRID_M:
        suf = "K%d|m%s" % (K, "none" if m is None else m)
        g_ok = all(GUARD["T|%s|%s" % (suf, nm)]["size_ok"]
                   and GUARD["T|%s|%s" % (suf, nm)]["prec_ok"] for nm in POPDEF)
        marg = RES["T|%s|cv" % suf]["s3"] - RES["F|%s|cv" % suf]["s3"]
        worse = [nm for nm in ("strict114", "clean37")
                 if RES["T|%s|%s" % (suf, nm)]["s3"] < RES["F|%s|%s" % (suf, nm)]["s3"]]
        ADOPT[suf] = dict(guard_ok=g_ok, cv_margin=float(marg), worse_on_cryptic=worse,
                          adoptable=bool(g_ok and marg >= 0.02 and not worse),
                          p_cv=float(PAIR["%s|cv" % suf]["p"]),
                          bonferroni_ok=bool(PAIR["%s|cv" % suf]["p"] < BONF))

pr = "K%d|m%s" % (PRIMARY[0], "none" if PRIMARY[1] is None else PRIMARY[1])
se = "K%d|m%s" % (SECOND[0], "none" if SECOND[1] is None else SECOND[1])
Z = {"Z1": bool(all(CONV["%s|%s" % ("K%d|m%s" % (K, "none" if m is None else m), nm)]["t_reach"]
                    >= CONV["%s|%s" % ("K%d|m%s" % (K, "none" if m is None else m), nm)]["f_reach"]
                    for K in GRID_K for m in GRID_M for nm in POPDEF)),
     "Z2": bool(ADOPT[pr]["cv_margin"] < 0.02),
     "Z3": bool(all(not CONV["%s|%s" % ("K%d|m%s" % (K, "none" if m is None else m), nm)]
                    ["t_converts_more"] for K in GRID_K for m in GRID_M for nm in ("cv", "clean37"))),
     "Z4": bool(not any(ADOPT[s]["adoptable"] for s in ADOPT))}

print("\n%-14s %8s %8s %8s %8s %8s %8s %7s" % ("cell", "F cv s3", "T cv s3", "F cl37", "T cl37",
                                              "T reach", "T size3", "guard"))
for K in GRID_K:
    for m in GRID_M:
        suf = "K%d|m%s" % (K, "none" if m is None else m)
        g = GUARD["T|%s|cv" % suf]
        print("%-14s %8.4f %8.4f %8.4f %8.4f %8.4f %8.2f %7s"
              % (suf, RES["F|%s|cv" % suf]["s3"], RES["T|%s|cv" % suf]["s3"],
                 RES["F|%s|clean37" % suf]["s3"], RES["T|%s|clean37" % suf]["s3"],
                 RES["T|%s|cv" % suf]["reach"], g["size3"],
                 "both" if (g["size_ok"] and g["prec_ok"]) else
                 ("size" if g["size_ok"] else ("prec" if g["prec_ok"] else "none"))))

print("\nthe two pre-specified cells, T against F, paired (baseline first):")
for nm_, suf in (("PRIMARY  adopted", pr), ("SECOND   411 best", se)):
    for nm in POPDEF:
        p = PAIR["%s|%s" % (suf, nm)]
        print("  %-18s %-14s F %.4f -> T %.4f   +%-3d -%-3d n=%-4d p=%.4f"
              % (nm_ if nm == "cv" else "", nm, p["base_s3"], p["arm_s3"],
                 p["gained"], p["lost"], p["n_discordant"], p["p"]))

print("\nZ3, the central prediction -- does T convert its extra reach? (gap = reach - success@3)")
for nm_, suf in (("adopted", pr), ("411 best", se)):
    for nm in ("cv", "clean37"):
        c = CONV["%s|%s" % (suf, nm)]
        print("  %-9s %-9s F reach %.4f gap %.4f | T reach %.4f gap %.4f  -> T converts %s"
              % (nm_, nm, c["f_reach"], c["f_gap"], c["t_reach"], c["t_gap"],
                 "MORE" if c["t_converts_more"] else ("equally" if c["tie"] else "less")))

print("\n  predictions: " + " ".join("%s=%s" % (k, "held" if Z[k] else "REFUTED") for k in sorted(Z)))
dec = ("nothing adoptable -- NULL" if Z["Z4"] else
       "ADOPTABLE: " + ",".join(s for s in ADOPT if ADOPT[s]["adoptable"]))
print("\nDECISION (prereg430.md section 3): %s" % dec)

OUT_P.write_text(json.dumps(dict(primary=pr, second=se, bonferroni=BONF, n_grid=NGRID,
                                 n_joined=nmap, res=RES, guard=GUARD, guard_threshold=THR,
                                 paired=PAIR, convert=CONV, adopt=ADOPT, gate_c=C120,
                                 per_seed=SEEDC, predictions=Z, decision=dec,
                                 gates=dict(failures=fails, passed=not fails)), indent=1, default=float))
print("GATES %s" % ("ALL PASSED" if not fails else "FAILED :: " + "; ".join(fails[:3])))
print("wrote %s" % OUT_P)
