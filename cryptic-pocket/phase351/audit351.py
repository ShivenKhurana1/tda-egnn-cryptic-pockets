#!/usr/bin/env python3
"""Phase 351: are the shipped system's strict misses pockets the PDB has independently annotated as ligand sites?
The shipped configuration (grown30, summed-probability ordering, 8 A hit rule) on the strict 114, with Phase 342a's BioLiP
retrieval reused as the annotation channel and a matched random-triple chance baseline at every threshold.
Nothing is retrained and strict top-3 is not redefined; see prereg351.md.
usage: python3 audit351.py <p327_records.pkl> <phase342a_retrieval.npz> <out.json>
"""
import json, sys
from pathlib import Path
import numpy as np

CP = Path(__file__).resolve().parents[1]
REC, NPZ, OUT = sys.argv[1], sys.argv[2], sys.argv[3]
sys.argv = [sys.argv[0], REC]
sys.path.insert(0, str(CP / "phase327"))
from pockets327 import pockets, judge, G as G327      # noqa: E402

KGROW, DGROW = 30, 12.0
RMAX, RCOV = 0.5, 0.5            # pre-registered annotation thresholds
NDRAW, NBOOT = 1000, 2000
rng = np.random.default_rng(0)
Z = np.load(NPZ, allow_pickle=True)
ARMS = ("deploy", "strict")


def prior(arm, key, n):
    v, c = Z[f"{arm}|{key}|vote"], Z[f"{arm}|{key}|cov"]
    m = min(len(v), n)
    pr = np.zeros(n); cv = np.zeros(n)
    pr[:m] = np.divide(v[:m], np.maximum(c[:m], 1e-9)); cv[:m] = c[:m]
    return pr, cv


def feats(pool, pr, cv):
    """r_max and r_cov per pocket, the Phase 342b expressions."""
    out = []
    for q in pool:
        g = np.asarray(q["idx"], int)
        out.append((float(pr[g].max()), float((cv[g] > 0).mean())) if len(g) else (0.0, 0.0))
    return np.array(out) if out else np.zeros((0, 2))


def annot(F, thr):
    return (F[:, 0] >= thr) & (F[:, 1] >= RCOV) if len(F) else np.zeros(0, bool)


def boot(d):
    b = [d[rng.integers(0, len(d), len(d))].mean() for _ in range(NBOOT)]
    return float(d.mean()), float(np.percentile(b, 2.5)), float(np.percentile(b, 97.5))


C = []
for r in G327["strict"]:
    pool = pockets(r["p"], r["cen"], "grow", KGROW, DGROW)
    J = judge(r, pool)
    hit = np.array([j["dcc"] <= 8 for j in J])
    dcc = np.array([j["dcc"] for j in J])
    site = int(np.argmin(dcc)) if len(dcc) and dcc.min() <= 8 else -1
    c = dict(key=r["key"], n=len(pool), hit=hit, site=site,
             h1=bool(hit[:1].any()), h3=bool(hit[:3].any()))
    for a in ARMS:
        pr, cv = prior(a, r["key"], len(r["p"]))
        c[a] = feats(pool, pr, cv); c[a + "_cov"] = bool(cv.sum() > 0)
    C.append(c)

s3 = float(np.mean([c["h3"] for c in C])); s1 = float(np.mean([c["h1"] for c in C]))
print(f"strict chains {len(C)}  success@1 {s1:.3f}  success@3 {s3:.3f}")
assert abs(s3 - 0.693) < 5e-4 and abs(s1 - 0.500) < 5e-4, f"instrument moved: @1 {s1:.4f} @3 {s3:.4f}"

# pre-drawn random triples per chain, shared across arms and thresholds so every comparison is paired
TRIP = {c["key"]: [rng.choice(c["n"], min(3, c["n"]), replace=False) for _ in range(NDRAW)]
        if c["n"] else None for c in C}
SING = {c["key"]: rng.integers(0, max(c["n"], 1), NDRAW) for c in C}

res = {"instrument": dict(n=len(C), success1=s1, success3=s3), "arms": {}}
for a in ARMS:
    cov = [c for c in C if c[a + "_cov"]]
    gateA = len(cov) >= 90
    print(f"\n==== arm {a} ====\nGATE A coverage {len(cov)}/{len(C)} >= 90: {'PASS' if gateA else 'FAIL'}")

    # Gate B positive control: the true site's pocket vs one random pocket from the same chain
    sb = [c for c in cov if c["site"] >= 0]
    A = annot_cache = {thr: {c["key"]: annot(c[a], thr) for c in C} for thr in np.round(np.arange(0.1, 1.0, 0.1), 1)}
    ya = A[RMAX]
    d = np.array([float(ya[c["key"]][c["site"]]) - float(ya[c["key"]][SING[c["key"]]].mean()) for c in sb])
    m, lo, hi = boot(d)
    site_rate = float(np.mean([ya[c["key"]][c["site"]] for c in sb]))
    rand1 = float(np.mean([ya[c["key"]][SING[c["key"]]].mean() for c in sb]))
    gateB = lo > 0
    print(f"GATE B site pocket annotated {site_rate:.3f} vs random pocket {rand1:.3f} on n {len(sb)} "
          f"({m:+.3f} [{lo:+.3f}, {hi:+.3f}]): {'PASS' if gateB else 'FAIL'}")

    def triple(c, yt):
        t = TRIP[c["key"]]; y = yt[c["key"]]
        return float(np.mean([y[t[i]].any() for i in range(len(t))])) if t is not None else 0.0

    miss = [c for c in cov if not c["h3"]]
    rand3 = float(np.mean([triple(c, ya) for c in miss])) if miss else 0.0
    gateC = rand3 < 0.60
    print(f"GATE C random triple annotated on misses {rand3:.3f} < 0.60: {'PASS' if gateC else 'FAIL'}")

    chose = float(np.mean([ya[c["key"]][:3].any() for c in miss]))
    d = np.array([float(ya[c["key"]][:3].any()) - triple(c, ya) for c in miss])
    pm, plo, phi = boot(d)
    print(f"PRIMARY misses n {len(miss)}: top-3 annotated {chose:.3f} vs random triple {rand3:.3f} "
          f"({pm:+.3f} [{plo:+.3f}, {phi:+.3f}])")

    hits = [c for c in cov if c["h3"]]
    hrate = float(np.mean([ya[c["key"]][:3].any() for c in hits])) if hits else 0.0
    allp = float(np.mean(np.concatenate([ya[c["key"]] for c in cov])))
    nonsite = float(np.mean(np.concatenate([ya[c["key"]][~c["hit"]] for c in cov if (~c["hit"]).any()])))
    print(f"context: hit chains top-3 annotated {hrate:.3f} | every pocket {allp:.3f} | non-site pockets {nonsite:.3f}")

    sweep = {}
    print("  thr   chosen  random     diff            site   rand1")
    for thr in sorted(A):
        yt = A[thr]
        ch = float(np.mean([yt[c["key"]][:3].any() for c in miss]))
        rd = float(np.mean([triple(c, yt) for c in miss]))
        dd = np.array([float(yt[c["key"]][:3].any()) - triple(c, yt) for c in miss])
        sm, slo, shi = boot(dd)
        sr = float(np.mean([yt[c["key"]][c["site"]] for c in sb]))
        r1 = float(np.mean([yt[c["key"]][SING[c["key"]]].mean() for c in sb]))
        sweep[f"{thr:.1f}"] = dict(chosen=ch, random=rd, diff=sm, ci=[slo, shi], site=sr, rand1=r1)
        print(f"  {thr:.1f}  {ch:.3f}  {rd:.3f}  {sm:+.3f} [{slo:+.3f},{shi:+.3f}]  {sr:.3f}  {r1:.3f}")

    # POST HOC, not pre-registered, reported as exploratory: the top-1 form of the primary. The triple criterion saturates
    # (Gate C), so the same question is asked of one pocket against one random pocket, which is the comparison Phase 326b was
    # reaching for. Labelled post hoc wherever it appears.
    d1 = np.array([float(ya[c["key"]][0]) - float(ya[c["key"]][SING[c["key"]]].mean()) for c in miss])
    t1m, t1lo, t1hi = boot(d1)
    top1 = float(np.mean([ya[c["key"]][0] for c in miss]))
    r1m = float(np.mean([ya[c["key"]][SING[c["key"]]].mean() for c in miss]))
    print(f"POST HOC misses top-1 annotated {top1:.3f} vs random single pocket {r1m:.3f} ({t1m:+.3f} [{t1lo:+.3f}, {t1hi:+.3f}])")
    hm = [c for c in cov if c["h3"]]
    h1 = float(np.mean([ya[c["key"]][0] for c in hm])) if hm else 0.0
    print(f"POST HOC hit chains top-1 annotated {h1:.3f}")

    res["arms"][a] = dict(coverage=len(cov), gateA=gateA, gateB=gateB, gateC=gateC,
                          posthoc_top1=dict(miss_top1=top1, miss_random_single=r1m, diff=[t1m, t1lo, t1hi], hit_top1=h1),
                          site_rate=site_rate, rand_single=rand1, site_minus_rand=[m, lo, hi],
                          n_miss=len(miss), chosen=chose, random_triple=rand3, primary=[pm, plo, phi],
                          hit_chains=hrate, all_pockets=allp, nonsite_pockets=nonsite, sweep=sweep)

json.dump(res, open(OUT, "w"), indent=1)
print("\nwrote", OUT)
