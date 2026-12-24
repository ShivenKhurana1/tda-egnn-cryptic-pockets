#!/usr/bin/env python3
"""Phase 408: the coverage diagnostics pre-registered in prereg408.md.

No model is trained and no external tool is run. The Phase 327 pocket code is imported verbatim; the
only new code here is the ladder over K, the rank bookkeeping and the nulls.

usage: diag408.py <records.pkl> <out.json>
"""
import json, sys
from pathlib import Path
import numpy as np

CP = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(CP / "phase327")); sys.path.insert(0, str(CP / "phase377"))
from pockets327 import pockets, judge, p2rank_pockets, top20, G          # noqa: E402
from homflags import load_flags, make_lookup, describe                    # noqa: E402

CUT = 8.0
ADOPTED = ("grow", 30, 12.0)
LADDER = [20, 30, 40, 60, 80, 120, 160, 240, 320, 480]
DEPTHS = (1, 3, 5, 10, 20)
RNG = np.random.RandomState(408)

HOM = load_flags(); describe(HOM)
LK = {"benchmark set": make_lookup(HOM["csb_leak"], label="csb_leak", verbose=False),
      "CryptoBench test": make_lookup(HOM["cbtest_leak"], label="cbtest_leak", verbose=False)}
clean = lambda r: not LK[r["source"]](r["key"])                            # noqa: E731

POP = {"cv760": G["cv"], "strict114": G["strict"], "clean37": [r for r in G["strict"] if clean(r)],
       "testother166": G["test other"]}
print("populations " + " | ".join("%s %d" % (k, len(v)) for k, v in POP.items()), flush=True)

OUT = {"adopted": list(ADOPTED), "cut": CUT, "ladder": LADDER, "depths": list(DEPTHS),
       "n": {k: len(v) for k, v in POP.items()}}


def hits(r, pk):
    return [j["dcc"] <= CUT for j in judge(r, pk)]


def p20(rows):
    return sum(float(r["y"][np.argsort(-r["p"], kind="stable")[:20]].sum()) for r in rows) / (20.0 * len(rows))


# ---------------------------------------------------------------- GATE A / C: the adopted point
gateA = {}
unreach = {}
for nm, rows in POP.items():
    H = [hits(r, pockets(r["p"], r["cen"], *ADOPTED)) for r in rows]
    s3 = float(np.mean([any(h[:3]) for h in H])); s1 = float(np.mean([any(h[:1]) for h in H]))
    gateA[nm] = dict(s1=s1, s3=s3, hit_any=float(np.mean([any(h) for h in H])),
                     mean_pockets=float(np.mean([len(h) for h in H])))
    unreach[nm] = [r["key"] for r, h in zip(rows, H) if not any(h)]
PUB = {"strict114": 0.6929824561403509, "cv760": 0.6947368421052632}
ok = all(abs(gateA[k]["s3"] - v) < 1e-12 for k, v in PUB.items())
print("GATE A %s -- strict114 %.13f (published %.13f) | cv %.13f (published %.13f)"
      % ("PASSED" if ok else "FAILED", gateA["strict114"]["s3"], PUB["strict114"],
         gateA["cv760"]["s3"], PUB["cv760"]), flush=True)
assert ok, "the adopted configuration does not reproduce the published figures through this code path"
P406 = {"clean37": 14, "strict114": 34}
okc = all(len(unreach[k]) == v for k, v in P406.items())
print("GATE C %s -- unreachable clean37 %d (phase 406: 14) | strict114 %d (phase 406: 34)"
      % ("PASSED" if okc else "FAILED", len(unreach["clean37"]), len(unreach["strict114"])), flush=True)
assert okc, "the unreachable set does not match Phase 406"
OUT["gate_adopted"] = gateA
OUT["unreachable_keys"] = unreach

# ---------------------------------------------------------------- D0: where are the site residues ranked?
d0 = {}
for nm, rows in POP.items():
    recs = []
    for r in rows:
        order = np.argsort(-r["p"], kind="stable")
        rank_of = np.empty(len(order), dtype=np.int64); rank_of[order] = np.arange(len(order))
        site = np.where(r["y"].astype(bool))[0]
        best = int(rank_of[site].min()) + 1                 # 1-based rank of the best-ranked site residue
        med = float(np.median(rank_of[site]) + 1)
        recs.append(dict(key=str(r["key"]), n=int(len(order)), best=best, med=med,
                         frac=best / float(len(order)), unreach=str(r["key"]) in set(unreach[nm])))
    u = [x for x in recs if x["unreach"]]; h = [x for x in recs if not x["unreach"]]
    def q(v, f):
        return float(np.percentile([x[f] for x in v], [50])[0]) if v else float("nan")
    d0[nm] = dict(
        n=len(recs), n_unreach=len(u),
        best_median_all=q(recs, "best"), best_median_unreach=q(u, "best"), best_median_hit=q(h, "best"),
        chain_median_len=float(np.median([x["n"] for x in recs])),
        unreach_best_le={str(k): int(sum(1 for x in u if x["best"] <= k)) for k in LADDER},
        unreach_best_values=sorted(x["best"] for x in u),
        site_median_rank_unreach=q(u, "med"), site_median_rank_hit=q(h, "med"))
    print("D0 %-13s best-ranked site residue, median: all %5.0f | reachable %5.0f | UNREACHABLE %6.0f  "
          "(median chain %4.0f residues)" % (nm, d0[nm]["best_median_all"], d0[nm]["best_median_hit"],
                                             d0[nm]["best_median_unreach"], d0[nm]["chain_median_len"]), flush=True)
OUT["d0"] = d0
for nm in ("clean37", "strict114"):
    print("D0 %-13s unreachable chains whose best site residue is within the top K:" % nm,
          " ".join("K%d:%d/%d" % (k, d0[nm]["unreach_best_le"][str(k)], d0[nm]["n_unreach"]) for k in LADDER), flush=True)

# ---------------------------------------------------------------- D1: coverage against cost
d1 = {}
for nm, rows in POP.items():
    thr = 0.8 * p20(rows)
    rowsout = []
    for K in LADDER:
        PK = [pockets(r["p"], r["cen"], "grow", K, 12.0, 3) for r in rows]
        H = [hits(r, pk) for r, pk in zip(rows, PK)]
        J = [judge(r, pk) for r, pk in zip(rows, PK)]
        e = dict(K=K, mean_pockets=float(np.mean([len(h) for h in H])),
                 hit_any=float(np.mean([any(h) for h in H])))
        for k in DEPTHS:
            e["hit%d" % k] = float(np.mean([any(h[:k]) for h in H]))
            e["res%d" % k] = float(np.mean([sum(j["n"] for j in js[:k]) for js in J]))
            e["fres%d" % k] = float(np.mean([sum(j["n"] for j in js[:k]) / len(r["p"])
                                             for r, js in zip(rows, J)]))
        e["guard_size3"] = float(np.mean([np.mean([j["n"] for j in js[:3]]) if js else 0.0 for js in J]))
        tot = sum(sum(j["n"] for j in js[:3]) for js in J)
        sit = sum(sum(j["n_site"] for j in js[:3]) for js in J)
        e["guard_prec3"] = float(sit) / tot if tot else 0.0
        e["guard_prec_threshold"] = float(thr)
        e["guard_size_ok"] = bool(e["guard_size3"] <= 25.0)
        e["guard_prec_ok"] = bool(e["guard_prec3"] >= thr)
        rowsout.append(e)
    d1[nm] = rowsout
OUT["d1"] = d1
g = [e for e in d1["strict114"] if e["K"] == 30][0]
okb = abs(g["hit3"] - gateA["strict114"]["s3"]) < 1e-12
print("GATE B %s -- ladder K=30 hit@3 %.13f vs adopted %.13f"
      % ("PASSED" if okb else "FAILED", g["hit3"], gateA["strict114"]["s3"]), flush=True)
assert okb, "the ladder does not contain the published point"

# ---------------------------------------------------------------- D1 nulls: blob and random residues
nulls = {}
for nm, rows in POP.items():
    ent = []
    for K in LADDER:
        # the same K residues as one pocket, no grouping
        hb = []
        for r in rows:
            gidx = np.argsort(-r["p"], kind="stable")[:K]; w = r["p"][gidx]
            c = (r["cen"][gidx] * w[:, None]).sum(0) / w.sum()
            sc = r["cen"][r["y"].astype(bool)].mean(0)
            hb.append(float(np.linalg.norm(c - sc)) <= CUT)
        # K residues chosen at random, as one pocket
        hr = []
        for r in rows:
            m = len(r["p"]); gidx = RNG.choice(m, size=min(K, m), replace=False)
            c = r["cen"][gidx].mean(0); sc = r["cen"][r["y"].astype(bool)].mean(0)
            hr.append(float(np.linalg.norm(c - sc)) <= CUT)
        ent.append(dict(K=K, blob_hit=float(np.mean(hb)), random_hit=float(np.mean(hr))))
    nulls[nm] = ent
OUT["d1_nulls"] = nulls

# ---------------------------------------------------------------- D2: P2Rank union
d2 = {}
for nm, rows in POP.items():
    us = set(unreach[nm]); got = []; have = 0
    ours = {}; theirs = {}; union = {}
    for r in rows:
        po = pockets(r["p"], r["cen"], *ADOPTED); pp = p2rank_pockets(r, rescore=False)
        ho = hits(r, po); hp = hits(r, pp)
        ours[str(r["key"])] = any(ho); theirs[str(r["key"])] = any(hp)
        union[str(r["key"])] = any(ho) or any(hp)
        if len(pp): have += 1
        if str(r["key"]) in us and any(hp): got.append(str(r["key"]))
    n = float(len(rows))
    d2[nm] = dict(n=len(rows), with_p2rank=have,
                  ours_any=sum(ours.values()) / n, p2rank_any=sum(theirs.values()) / n,
                  union_any=sum(union.values()) / n,
                  recovered=len(got), recovered_keys=sorted(got), n_unreach=len(us),
                  p2rank_mean_pockets=float(np.mean([len(p2rank_pockets(r, False)) for r in rows])))
    print("D2 %-13s ours %.4f | P2Rank %.4f | UNION %.4f | of %d unreachable, P2Rank reaches %d "
          "| chains with P2Rank pockets %d/%d (mean %.1f)"
          % (nm, d2[nm]["ours_any"], d2[nm]["p2rank_any"], d2[nm]["union_any"], d2[nm]["n_unreach"],
             d2[nm]["recovered"], have, len(rows), d2[nm]["p2rank_mean_pockets"]), flush=True)
OUT["d2"] = d2

json.dump(OUT, open(sys.argv[2], "w"), indent=1, sort_keys=True)
print("wrote " + sys.argv[2], flush=True)
