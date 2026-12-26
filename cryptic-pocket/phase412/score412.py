#!/usr/bin/env python3
"""Phase 412a: score the encoder fine-tune dump locally, as prereg412.md section 3 defers.

Nothing is trained here. The Phase 327 pocket code is imported verbatim; the only new code is the
join from the kernel's (pdb, chain) keys onto the records' "pdb_chain" keys, and the per-arm reach.

The primary endpoint is POOL REACH AT K = 30 on CV: the fraction of chains for which at least one
candidate pocket, at any depth, lands within 8 A of the site centroid. Section 2 of the
pre-registration forbids comparing either arm to any published figure; only T minus F is read.

usage: score412.py <records.pkl> <preds.pt> <out.json>
"""
import json, sys
from pathlib import Path
import numpy as np
import torch
from sklearn.metrics import roc_auc_score, average_precision_score

CP = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(CP / "phase327")); sys.path.insert(0, str(CP / "phase377"))
from pockets327 import pockets, judge, G                                   # noqa: E402
from homflags import load_flags, make_lookup                               # noqa: E402

CUT = 8.0
GEOM = ("grow", 30, 12.0)          # the Phase 327 adopted geometry; min_size 3
MIN_SIZE = 3
LADDER = [30, 40, 120]             # K=30 is the endpoint; 40 and 120 are context only
DEPTHS = (1, 3)

PRED = torch.load(sys.argv[2], map_location="cpu", weights_only=False)
OUT = {}

BY = {r["key"]: r for r in G["cv"] + G["strict"] + G["test other"]}
EXTK = {k: "%s_%s" % tuple(v) for k, v in PRED["ext_key"].items()}

HOM = load_flags()
LK = {"benchmark set": make_lookup(HOM["csb_leak"], label="csb_leak", verbose=False),
      "CryptoBench test": make_lookup(HOM["cbtest_leak"], label="cbtest_leak", verbose=False)}
clean = lambda r: not LK[r["source"]](r["key"])                            # noqa: E731


def resolve(arm_key):
    """Map one arm's dump to {record key: probability vector}, for CV and for the external sets."""
    res = PRED["result"][arm_key]
    assert res.get("folds_done") == 4, "arm %s is partial (folds_done=%s)" % (arm_key,
                                                                             res.get("folds_done"))
    cv, ext = {}, {}
    for k, v in res["oof"].items():
        cv["%s_%s" % k] = np.asarray(v, dtype=np.float64)
    for k, v in res["ext"].items():
        rk = EXTK.get(k, "%s_%s" % k)
        if rk in ext:                      # csb013/csb025 are two sites on the same chain, 2XB1_A
            continue
        ext[rk] = np.asarray(v, dtype=np.float64)
    return cv, ext


def swap(rows, pmap):
    """A shallow copy of each record with its probability vector replaced, length checked."""
    out = []
    for r in rows:
        if r["key"] not in pmap:
            continue
        p = pmap[r["key"]]
        assert len(p) == len(r["p"]), "length mismatch at %s: %d vs %d" % (r["key"], len(p),
                                                                          len(r["p"]))
        q = dict(r); q["p"] = p
        out.append(q)
    return out


def measure(rows, K):
    """Reach (a hit at any depth) and success at depths 1 and 3, plus the guard quantities."""
    n = len(rows)
    reach = 0; succ = {d: 0 for d in DEPTHS}
    ns = nn = 0; sizes = []
    for r in rows:
        pk = pockets(r, GEOM[0], K, GEOM[2], MIN_SIZE)
        J = judge(r, pk)
        d8 = [j for j in J if j["dcc"] <= CUT]
        if d8:
            reach += 1
        for d in DEPTHS:
            if any(j["dcc"] <= CUT for j in J[:d]):
                succ[d] += 1
        for j in J[:3]:
            ns += j["n_site"]; nn += j["n"]; sizes.append(j["n"])
    return dict(n=n, reach=reach / n, **{"s%d" % d: succ[d] / n for d in DEPTHS},
                prec3=(ns / nn if nn else 0.0), size3=(float(np.mean(sizes)) if sizes else 0.0))


def residue_auc(rows, pmap):
    y = np.concatenate([r["y"].numpy() if hasattr(r["y"], "numpy") else np.asarray(r["y"])
                        for r in rows])
    p = np.concatenate([pmap[r["key"]] for r in rows])
    return float(roc_auc_score(y, p)), float(average_precision_score(y, p))


ARMS = sorted(PRED["result"])
print("arms in the dump:", ARMS, flush=True)
print("config:", json.dumps(PRED["config"], sort_keys=True), flush=True)

CVROWS = {r["key"]: r for r in G["cv"]}
STRICT = {r["key"]: r for r in G["strict"]}

for a in ARMS:
    cvp, extp = resolve(a)
    cv_rows = swap(G["cv"], cvp)
    st_rows = swap(G["strict"], extp)
    cl_rows = [r for r in st_rows if clean(r)]
    # GATE A: the kernel's own residue figures must reproduce here, from the dumped probabilities.
    roc, pr = residue_auc(cv_rows, cvp)
    print("%-5s CV chains %3d | residue ROC-AUC %.4f  PR-AUC %.4f" % (a, len(cv_rows), roc, pr),
          flush=True)
    rec = dict(n_cv=len(cv_rows), n_strict=len(st_rows), n_clean=len(cl_rows),
               cv_roc=roc, cv_pr=pr, pops={})
    for nm, rows in (("cv", cv_rows), ("strict", st_rows), ("clean", cl_rows)):
        rec["pops"][nm] = {str(K): measure(rows, K) for K in LADDER}
        m = rec["pops"][nm]["30"]
        print("   %-7s K=30  reach %.4f  s1 %.4f  s3 %.4f  prec3 %.4f  size3 %.1f  (n=%d)"
              % (nm, m["reach"], m["s1"], m["s3"], m["prec3"], m["size3"], m["n"]), flush=True)
    OUT[a] = rec

# --- the pre-registered contrast: arm T minus arm F, paired by seed ----------------------------
seeds = sorted({a.split("_s")[1] for a in ARMS})
OUT["contrast"] = {}
for s in seeds:
    f, t = OUT.get("F_s" + s), OUT.get("T_s" + s)
    if not (f and t):
        continue
    c = dict(d_roc=t["cv_roc"] - f["cv_roc"], d_pr=t["cv_pr"] - f["cv_pr"])
    for nm in ("cv", "strict", "clean"):
        for K in LADDER:
            c["d_reach_%s_K%d" % (nm, K)] = (t["pops"][nm][str(K)]["reach"]
                                             - f["pops"][nm][str(K)]["reach"])
            c["d_s3_%s_K%d" % (nm, K)] = (t["pops"][nm][str(K)]["s3"]
                                          - f["pops"][nm][str(K)]["s3"])
    OUT["contrast"]["seed" + s] = c
    print("seed %s  T-F: residue PR-AUC %+.4f  ROC-AUC %+.4f | CV reach@K30 %+.4f | CV s3@K30 %+.4f"
          % (s, c["d_pr"], c["d_roc"], c["d_reach_cv_K30"], c["d_s3_cv_K30"]), flush=True)

if len(OUT["contrast"]) > 1:
    keys = sorted(next(iter(OUT["contrast"].values())))
    OUT["contrast"]["mean"] = {k: float(np.mean([v[k] for v in OUT["contrast"].values()]))
                               for k in keys}
    mn = OUT["contrast"]["mean"]
    print("mean over %d seeds  T-F: residue PR-AUC %+.4f | CV reach@K30 %+.4f | CV s3@K30 %+.4f"
          % (len(seeds), mn["d_pr"], mn["d_reach_cv_K30"], mn["d_s3_cv_K30"]), flush=True)

Path(sys.argv[3]).write_text(json.dumps(OUT, indent=1, sort_keys=True))
print("wrote", sys.argv[3], flush=True)
