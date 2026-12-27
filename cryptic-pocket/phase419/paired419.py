#!/usr/bin/env python3
"""Phase 419, the paired test on G3.

prereg419.md §3 condition 2 is an exact two-sided McNemar against the adopted configuration; that test is
pre-registered. The per-population breakdown against G0 on the SAME cavities is POST-HOC -- it tests a pattern
read off the point estimates after seeing them (G3 losing 0.0276 on CV while gaining on both cryptic
instruments), and it is labelled as such wherever it is reported.

Only G3 is retrained here, so this runs in minutes instead of the full sweep's hour. Every line of the
cavity build, the feature code and the training loop is lifted VERBATIM by text from scorer419.py, so the two
cannot diverge, and GATE P asserts that G3's CV success@3 reproduces the sweep's figure exactly.

usage: paired419.py <records.pkl> <sphere_cache.pkl> <out.json> [expected_cv_s3]
"""
import json, re, sys, time, pickle
from math import comb
from pathlib import Path
import numpy as np
import torch
import torch.nn as nn
from sklearn.model_selection import GroupKFold

CP = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(CP / "phase327")); sys.path.insert(0, str(CP / "phase377"))
sys.path.insert(0, str(CP / "phase416"))
from pockets327 import pockets, judge, G                                   # noqa: E402
from homflags import load_flags, make_lookup, describe                     # noqa: E402
from cavity416 import spheres, cluster, cavities, random_pockets           # noqa: E402

CUT, FOLDS, EPOCHS = 8.0, 5, 20
SEEDS = (0, 1)
DEPTHS = (1, 3)
ADOPTED = ("grow", 30, 12.0, 3)
CELLS = {"b55_l3_m9_s4": (55, 3.0, 9, 4), "b55_l3_m10_s4": (55, 3.0, 10, 4)}
PRIMARY = "b55_l3_m9_s4"
SPH_CAP = 64
torch.set_num_threads(4)


def _lift(path, head, tail):
    s = (CP / path).read_text(encoding="utf-8")
    i = s.index(head)
    return s[i:s.index(tail, i)]


_ns = {"np": np, "comb": comb}
exec(compile(_lift("phase416/sweep416.py", "def by_stack(", "def by_oracle("),
             "sweep416.py::by_stack", "exec"), _ns)                        # noqa: S102
exec(compile("CUT = 8.0\nDEPTHS = (1, 3)\n"
             + _lift("phase416/sweep416.py", "def measure(", "\n\n# ----"),
             "sweep416.py::measure", "exec"), _ns)                         # noqa: S102
exec(compile(_lift("phase417/paired417.py", "def mcnemar(", "\n\nOUT = {"),
             "paired417.py::mcnemar", "exec"), _ns)                        # noqa: S102
by_stack, measure, mcnemar = _ns["by_stack"], _ns["measure"], _ns["mcnemar"]

_src = (CP / "phase382" / "scorer382.py").read_text(encoding="utf-8")
_m = re.search(r"\nFEATS = \(.*?\n\ndef features\(p, cen, pk\):.*?\n    return X\n", _src, re.S)
_ns2 = {"np": np}
exec(compile(_m.group(0), "scorer382.py::features", "exec"), _ns2)         # noqa: S102
FEATS, pfeatures = _ns2["FEATS"], _ns2["features"]

GEO = ("nsph", "log_nsph", "rad_mean", "rad_max", "rad_min", "rad_std", "bury_mean", "bury_max",
       "cav_rg", "cav_vol", "depth_norm", "atoms8", "rank_nsph", "n_cav", "chain_len")

# the cavity build, the features, the nets and the whole training path, lifted verbatim from scorer419.py
_g = dict(np=np, torch=torch, nn=nn, GEO=GEO, FEATS=FEATS, CUT=CUT, FOLDS=FOLDS, EPOCHS=EPOCHS,
          SEEDS=SEEDS, SPH_CAP=SPH_CAP, GroupKFold=GroupKFold, cluster=cluster, judge=judge,
          measure=measure, by_stack=by_stack, pockets=pockets, ADOPTED=ADOPTED)
_a = _lift("phase419/scorer419.py", "def build(r, cfg, sph):", "\n\n# ================")
_b = _lift("phase419/scorer419.py", "def feat_of(e, kind):", "\n\n# ================")
exec(compile(_a, "scorer419.py::build+feats+nets", "exec"), _g)            # noqa: S102
exec(compile(_b, "scorer419.py::train+eval", "exec"), _g)                  # noqa: S102
build, geo_feats, train_arm = _g["build"], _g["geo_feats"], _g["train_arm"]
evaluate, hit3 = _g["evaluate"], _g["hit3"]
print("lifted %d + %d chars of scorer419.py verbatim (build, features, nets, training, evaluation)"
      % (len(_a), len(_b)), flush=True)

HOM = load_flags(); describe(HOM)
LK = {"benchmark set": make_lookup(HOM["csb_leak"], label="csb_leak", verbose=False),
      "CryptoBench test": make_lookup(HOM["cbtest_leak"], label="cbtest_leak", verbose=False)}
_clean = lambda r: not LK[r["source"]](r["key"])                           # noqa: E731
POP = {"cv": G["cv"], "strict114": G["strict"],
       "clean37": [r for r in G["strict"] if _clean(r)], "testother166": G["test other"]}
_g["POP"] = POP

RECS = pickle.load(open(sys.argv[1], "rb"))
RECS = RECS if isinstance(RECS, list) else list(RECS.values())
SPH = pickle.load(open(sys.argv[2], "rb"))
ATOMS = {r["key"]: np.vstack([np.asarray(a, np.float64) for a in r["per"]]) for r in RECS}

t0 = time.time()
DATA = {}
for cell, cfg in CELLS.items():
    DATA[cell] = {}
    for nm, rows in POP.items():
        ent = []
        for r in rows:
            pk = build(r, cfg, SPH[r["key"]])
            ent.append(dict(r=r, pk=pk,
                            X=geo_feats(r, pk, ATOMS[r["key"]]) if pk else np.zeros((0, len(GEO)), np.float32),
                            P=pfeatures(r["p"], r["cen"], pk) if pk else np.zeros((0, len(FEATS)), np.float32),
                            J=judge(r, pk)))
        DATA[cell][nm] = ent
_g["DATA"] = DATA
print("cavities rebuilt in %.0fs" % (time.time() - t0), flush=True)

OUT = {"declared": "prereg419.md section 3 condition 2 (paired vs the adopted configuration) is "
                   "pre-registered. The per-population breakdown against G0 on the same cavities is "
                   "POST-HOC: it tests a pattern read off the point estimates after seeing them.",
       "cells": {}, "gates": {}}

# the adopted configuration's per-chain top-3 hit, and G0's, on the same cavities
ADOPT_HIT = {nm: [any(j["dcc"] <= CUT for j in judge(r, pockets(r["p"], r["cen"], *ADOPTED))[:3])
                  for r in POP[nm]] for nm in POP}

fails = []
for cell in CELLS:
    t0 = time.time()
    sc0 = {nm: [np.array([float(e["r"]["p"][q["idx"]].sum()) for q in e["pk"]])
                for e in DATA[cell][nm]] for nm in POP}
    oof, ext = train_arm(cell, "G3")
    sc3 = {"cv": [np.asarray(o, float) for o in oof]}
    sc3.update({nm: [np.asarray(v, float) for v in ext[nm]] for nm in ext})
    ev0, ev3 = evaluate(cell, sc0), evaluate(cell, sc3)
    h0 = {nm: hit3(cell, sc0, nm) for nm in POP}
    h3 = {nm: hit3(cell, sc3, nm) for nm in POP}
    rec = {"seconds": time.time() - t0,
           "s3": {nm: {"G0": ev0[nm]["s3"], "G3": ev3[nm]["s3"],
                       "adopted": float(np.mean(ADOPT_HIT[nm]))} for nm in POP},
           "vs_adopted_PREREGISTERED": {nm: mcnemar(ADOPT_HIT[nm], h3[nm]) for nm in POP},
           "vs_G0_POSTHOC": {nm: mcnemar(h0[nm], h3[nm]) for nm in POP},
           "G0_vs_adopted_POSTHOC": {nm: mcnemar(ADOPT_HIT[nm], h0[nm]) for nm in POP}}
    OUT["cells"][cell] = rec
    print("\n%s  [%.0fs]" % (cell, rec["seconds"]), flush=True)
    print("  %-14s %8s %8s %8s | %-26s | %-26s"
          % ("population", "adopted", "G0", "G3", "G3 vs adopted (prereg)", "G3 vs G0 (post-hoc)"), flush=True)
    for nm in POP:
        a = rec["vs_adopted_PREREGISTERED"][nm]; b = rec["vs_G0_POSTHOC"][nm]
        print("  %-14s %8.4f %8.4f %8.4f | +%-3d -%-3d n=%-3d p=%.4f | +%-3d -%-3d n=%-3d p=%.4f"
              % (nm, rec["s3"][nm]["adopted"], rec["s3"][nm]["G0"], rec["s3"][nm]["G3"],
                 a["gained"], a["lost"], a["n_discordant"], a["p"],
                 b["gained"], b["lost"], b["n_discordant"], b["p"]), flush=True)

# GATE P -- G3's CV figure must reproduce the full sweep's
if len(sys.argv) > 4:
    want = float(sys.argv[4])
    got = OUT["cells"][PRIMARY]["s3"]["cv"]["G3"]
    if abs(got - want) > 1e-12:
        fails.append("GATE P: G3 CV s3 %.13f here vs %.13f in the sweep" % (got, want))
    print("\nGATE P %s -- G3 CV success@3 %.13f against the sweep's %.13f"
          % ("PASSED" if not fails else "FAILED", got, want), flush=True)
OUT["gates"] = {"failures": fails, "all_passed": not fails}

Path(sys.argv[3]).parent.mkdir(parents=True, exist_ok=True)
Path(sys.argv[3]).write_text(json.dumps(OUT, indent=1, sort_keys=True, default=float))
print("\nwrote %s" % sys.argv[3], flush=True)
