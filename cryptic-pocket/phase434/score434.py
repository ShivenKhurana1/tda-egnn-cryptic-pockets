#!/usr/bin/env python3
"""Phase 434a scoring: the learning curve on the closed-site stratum. Pre-registered in prereg434.md.

Usage:  score434.py <records.pkl> <phase434a_preds.pt> <out.json>
        records.pkl MUST be argv[1]: pockets327.py loads it from sys.argv[1] at import time.

The kernel scores nothing. It dumps out-of-fold residue probabilities per training-set size and
per seed; this runs the ADOPTED pocket stage over them locally, exactly as Phases 428-433 do.

Lifted by text so nothing can drift:
  measure                     phase416/sweep416.py
  mcnemar                     phase417/paired417.py   (BASELINE FIRST -- see defect 160)
  pockets, judge, G           phase327/pockets327.py  (imported)

The dump is written after every (size, seed), so a partial dump is normal mid-run: this reports
whatever is present and issues the pre-registered verdicts ONLY when all sizes x seeds are there.
"""
import json, sys
from math import comb
from pathlib import Path
import numpy as np

CP = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(CP / "phase327")); sys.path.insert(0, str(CP / "phase377"))
from pockets327 import pockets, judge, G                                   # noqa: E402

import torch                                                               # noqa: E402

REC_P, DUMP_P, OUT_P = (Path(a) for a in sys.argv[1:4])
CUT = 8.0
ADOPTED = ("grow", 30, 12.0, 3)
TC = 414
PUB_CV_S3 = 0.6947368421052632
RESEED_VAR = 0.0263
PUB_VAL_PR = [0.4757, 0.4676, 0.4669, 0.4754, 0.4614, 0.4980, 0.4477, 0.4741]
SIZES = ("0.25", "0.50", "0.75", "1.00")
SEEDS = (0, 1, 2, 3)
# Phase 433 E3's two most-closed quintile edges, for prediction F4
E3_CLOSED_POOLED = None          # filled from phase433's artifact below
fails, notes = [], []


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

# ---- GATE B: the adopted depth-3 slice and the size limb are Phase 327's own literals
_P327 = (CP / "phase327" / "pockets327.py").read_text(encoding="utf-8")
assert 'any(j["dcc"] <= 8 for j in judge(r, pockets(r["p"], r["cen"], *best))[:3])' in _P327
assert 'res[c]["size"] <= 25' in _P327
print("GATE B PASSED -- depth-3 slice and the size limb are Phase 327's own literals", flush=True)

# ---- GATE F: mcnemar takes the BASELINE first (defect 160 cannot return silently)
_MC = _lift("phase417/paired417.py", "def mcnemar(", "\n\nOUT = {")
assert "b wins where a lost" in _MC, "mcnemar's documented argument order changed"
_chk = mcnemar([True, False, False], [True, True, False])
assert _chk["gained"] == 1 and _chk["lost"] == 0, _chk
print("GATE F PASSED -- mcnemar(baseline, candidate): a 0->1 flip reads as gained=1, lost=0",
      flush=True)

DU = torch.load(DUMP_P, map_location="cpu", weights_only=False)
CFG = DU.get("config", {})
CURVE = DU.get("curve", {})
BYK = {r["key"]: r for r in G["cv"] + G["strict"] + G["test other"]}

# ---- the kernel's own gates, carried through rather than re-asserted here
gr = CFG.get("gate_r", {})
if gr:
    print("GATE R %s (from the kernel) -- max |val PR - published| = %.4f"
          % ("PASSED" if gr.get("passed") else "FAILED", gr.get("max_dev", float("nan"))), flush=True)
    if not gr.get("passed"):
        fails.append("GATE R: max dev %.4f" % gr.get("max_dev", float("nan")))
else:
    notes.append("GATE R absent from the dump: stage 1 had not finished when this was fetched")
gz = CFG.get("gate_z", {})
if gz:
    print("GATE Z %s (from the kernel) -- %d distinct oof key sets of size %d, closed share "
          "%.4f..%.4f" % ("PASSED" if gz.get("passed") else "FAILED", gz.get("n_keysets", -1),
                          gz.get("n_oof", -1), gz.get("closed_share_min", float("nan")),
                          gz.get("closed_share_max", float("nan"))), flush=True)
    if not gz.get("passed"):
        fails.append("GATE Z: keysets %s" % gz.get("n_keysets"))
else:
    notes.append("GATE Z absent from the dump: the curve had not finished when this was fetched")

have = [(f, s) for f in SIZES for s in SEEDS
        if f in CURVE and s in CURVE[f].get("seeds", {})]
complete = len(have) == len(SIZES) * len(SEEDS)
print("dump holds %d of %d (size, seed) cells -- %s"
      % (len(have), len(SIZES) * len(SEEDS), "COMPLETE" if complete else "PARTIAL"), flush=True)
if not complete:
    notes.append("PARTIAL dump: %d of %d cells; no pre-registered verdict is issued"
                 % (len(have), len(SIZES) * len(SEEDS)))

# ---- GATE J: every scored chain joins the records with the same residue count
allk = sorted({k for f, s in have for k in CURVE[f]["seeds"][s]["oof"]})
kname = {k: "%s_%s" % (k[0], k[1]) for k in allk}
miss = [k for k in allk if kname[k] not in BYK]
badlen = sorted({k for f, s_ in have for k in CURVE[f]["seeds"][s_]["oof"]
                 if kname.get(k) in BYK
                 and len(CURVE[f]["seeds"][s_]["oof"][k]["p"]) != len(BYK[kname[k]]["p"])})
if miss or badlen:
    fails.append("GATE J: %d unjoined, %d length mismatches" % (len(miss), len(badlen)))
print("GATE J %s -- %d out-of-fold chains, %d unjoined, %d residue-count mismatches"
      % ("PASSED" if not (miss or badlen) else "FAILED", len(allk), len(miss), len(badlen)),
      flush=True)

# ---- the strata, fixed in prereg434.md section 2
CRY = json.load(open(CP / "phase300" / "crypticity_counts.json"))


def stratum(k):
    c = CRY.get(kname[k])
    return "nocount" if c is None else ("closed" if c["apo"] <= TC else "open")


STR = {s: [k for k in allk if stratum(k) == s] for s in ("closed", "open", "nocount")}
print("strata over the out-of-fold chains: " + "  ".join("%s %d" % (s, len(v)) for s, v in STR.items()),
      flush=True)

# Phase 433 E3's quintile edges, read from its artifact rather than retyped
E3P = CP / "phase433" / "out" / "phase433_datalim.json"
if E3P.exists():
    E3 = json.loads(E3P.read_text())["E3"]
    ed = E3["edges"]
    q_lo = [k for k in allk if kname[k] in CRY and CRY[kname[k]]["apo"] <= ed[2]]
    q_hi = [k for k in allk if kname[k] in CRY and CRY[kname[k]]["apo"] > ed[4]]
    nb = [b for b in E3["bins"]][:2]
    E3_CLOSED_POOLED = float(sum(b["success3"] * b["n"] for b in nb) / sum(b["n"] for b in nb))
    print("Phase 433 E3: two most-closed quintiles pooled success@3 = %.4f (edges <= %.0f)"
          % (E3_CLOSED_POOLED, ed[2]), flush=True)
else:
    q_lo = q_hi = []
    notes.append("phase433_datalim.json absent: F4 and the quintile rows are not computed")
STR["q_closed2"], STR["q_open1"] = q_lo, q_hi


def hits_for(f, s, keys):
    """Chain-level hit3 booleans for one (size, seed) over `keys`, through the adopted stage."""
    oof = CURVE[f]["seeds"][s]["oof"]
    out = []
    for k in keys:
        r = BYK[kname[k]]
        p = np.asarray(oof[k]["p"], dtype=float)
        J = judge(r, pockets(p, r["cen"], *ADOPTED))
        out.append(bool(any(j["dcc"] <= CUT for j in J[:3])))
    return out


# ---- the curve
RES = {}
print("\nlearning curve, adopted configuration, success@3 by stratum (mean +- sd over seeds)",
      flush=True)
hdr = ("  %-6s %-10s " % ("size", "n_train")) + " ".join("%-17s" % s for s in
                                                         ("closed", "open", "ALL oof"))
print(hdr, flush=True)
HITS = {}
for f in SIZES:
    if f not in CURVE:
        continue
    row = {"frac": float(f), "seeds_present": sorted(CURVE[f]["seeds"])}
    ntr = [CURVE[f]["seeds"][s].get("n_train_total") for s in row["seeds_present"]]
    row["n_train_total"] = ntr
    for lab, keys in list(STR.items()) + [("all", allk)]:
        if not keys:
            continue
        per = []
        for s in row["seeds_present"]:
            h = hits_for(f, s, keys)
            HITS[(f, s, lab)] = h
            per.append(float(np.mean(h)))
        row[lab] = dict(n=len(keys), per_seed=per, mean=float(np.mean(per)),
                        sd=float(np.std(per, ddof=1)) if len(per) > 1 else 0.0)
    RES[f] = row
    print("  %-6s %-10s " % (f, ntr[0] if ntr and ntr[0] else "?")
          + " ".join("%.4f +- %.4f  " % (row[s]["mean"], row[s]["sd"])
                     for s in ("closed", "open", "all") if s in row), flush=True)

# ---- GATE X: at size 1.00 the fold path lands near the published CV figure
GX = None
if "1.00" in RES and "all" in RES["1.00"]:
    d = abs(RES["1.00"]["all"]["mean"] - PUB_CV_S3)
    GX = bool(d <= RESEED_VAR)
    if not GX:
        fails.append("GATE X: |%.4f - %.4f| = %.4f > %.4f"
                     % (RES["1.00"]["all"]["mean"], PUB_CV_S3, d, RESEED_VAR))
    print("\nGATE X %s -- size 1.00 fold-path success@3 %.4f vs published %.4f, |diff| %.4f "
          "against the 0.0263 reseed variance"
          % ("PASSED" if GX else "FAILED", RES["1.00"]["all"]["mean"], PUB_CV_S3, d), flush=True)
    notes.append("GATE X compares %d out-of-fold chains with a published figure over 760; that "
                 "%d-chain difference is a property of the fold pool, not of the arm."
                 % (len(allk), abs(760 - len(allk))))

# ---- slopes and the paired top-step test
SLOPE = {}
for lab in ("closed", "open", "all", "q_closed2", "q_open1"):
    xs = [f for f in SIZES if f in RES and lab in RES[f]]
    if len(xs) < 2:
        continue
    ys = [RES[f][lab]["mean"] for f in xs]
    SLOPE[lab] = dict(sizes=xs, means=ys,
                      monotone=all(ys[i] <= ys[i + 1] for i in range(len(ys) - 1)),
                      span=float(ys[-1] - ys[0]),
                      top_step=float(ys[-1] - ys[-2]))

PAIR = {}
for lab in ("closed", "open"):
    if ("0.75", 0, lab) not in HITS or ("1.00", 0, lab) not in HITS:
        continue
    per = []
    for s in SEEDS:
        if ("0.75", s, lab) not in HITS or ("1.00", s, lab) not in HITS:
            continue
        m = mcnemar(HITS[("0.75", s, lab)], HITS[("1.00", s, lab)])   # BASELINE FIRST
        per.append(dict(seed=s, gained=int(m["gained"]), lost=int(m["lost"]), p=float(m["p"])))
    if per:
        up = sum(1 for z in per if z["gained"] > z["lost"])
        PAIR[lab] = dict(per_seed=per, seeds_up=up, n_seeds=len(per),
                         gained_total=sum(z["gained"] for z in per),
                         lost_total=sum(z["lost"] for z in per))
        print("  paired 0.75 -> 1.00 on %-6s: %d of %d seeds up, gained %d / lost %d, "
              "per-seed p %s" % (lab, up, len(per), PAIR[lab]["gained_total"],
                                 PAIR[lab]["lost_total"],
                                 ", ".join("%.3f" % z["p"] for z in per)), flush=True)

# ---- the pre-registered verdicts
V = {}
if complete and not fails:
    cs = SLOPE.get("closed", {})
    os_ = SLOPE.get("open", {})
    V["F1_closed_monotone"] = bool(cs.get("monotone"))
    V["F2_closed_top_slope_ge_0.02"] = bool(cs.get("top_step", -9) >= 0.02)
    V["F3_open_top_slope_smaller"] = bool(os_.get("top_step", 9) < cs.get("top_step", -9))
    V["F4_within_0.05_of_E3"] = (bool(abs(RES["1.00"]["closed"]["mean"] - E3_CLOSED_POOLED) <= 0.05)
                                 if E3_CLOSED_POOLED is not None else None)
    V["F5_no_size_reaches_0.80_closed"] = bool(max(cs.get("means", [0])) < 0.80)
    print("\npredictions: " + "  ".join("%s=%s" % (k, "held" if v else ("REFUTED" if v is False
                                                                       else "n/a"))
                                        for k, v in V.items()), flush=True)
else:
    print("\nno verdicts issued: %s" % ("gates failed" if fails else "partial dump"), flush=True)

print("GATES %s" % ("ALL PASSED" if not fails else "FAILED :: " + "; ".join(fails[:3])), flush=True)
for n in notes:
    print("note: %s" % n, flush=True)

OUT_P.write_text(json.dumps(dict(
    config=dict(adopted=ADOPTED, cut=CUT, TC=TC, sizes=list(SIZES), seeds=list(SEEDS),
                pub_cv_s3=PUB_CV_S3, reseed_var=RESEED_VAR, kernel_config=CFG),
    complete=complete, gates=dict(passed=not fails, failures=fails, gate_x=GX,
                                  gate_r=gr, gate_z=gz),
    strata={s: len(v) for s, v in STR.items()}, n_oof=len(allk),
    e3_closed_pooled=E3_CLOSED_POOLED,
    curve={f: {k: v for k, v in RES[f].items()} for f in RES},
    slopes=SLOPE, paired_top_step=PAIR, verdicts=V, notes=notes,
    limits=["The kernel's fold pool is the 733 CV chains carrying a fold; the published 0.6947 is "
            "over 760, so GATE X tolerates that 27-chain difference within the 0.0263 reseed "
            "variance and nothing finer should be read from it.",
            "Four seeds give little power for the paired top-step test: F2 is a point estimate "
            "against a pre-registered +0.02 bar, not a significance test, exactly as prereg434 "
            "section 3 states.",
            "The strata use apo cavity volume AT THE KNOWN SITE, which is not available at "
            "prediction time; they locate the effect and are not a usable rule.",
            "The crypticity count does not cover every chain; 'nocount' is reported separately "
            "and never pooled into closed or open."],
), indent=1), encoding="utf-8")
print("wrote %s" % OUT_P, flush=True)
