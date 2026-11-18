#!/usr/bin/env python3
"""Phase 346 stage 2: the pre-registered calibration reading of the shipped pocket confidence on two post-cutoff populations.

Primary endpoint, exactly as prereg346.md fixes it: expected calibration error over all pockets, fixed bins of width 0.1,
weighted by bin size, bootstrapped by resampling chains. Decision at 0.10. Secondaries: per-chain reliability by top-pocket
confidence, the direction of any bias, transfer of an isotonic correction fitted on one population and tested on the other, and
whether the confidence orders pockets inside a chain.

usage: reliability346.py <pockets_A.json> <pockets_B.json> <out.json>
"""
import json
import sys

import numpy as np

A_PATH, B_PATH, OUT = sys.argv[1], sys.argv[2], sys.argv[3]
BINS = np.arange(0, 1.0001, 0.1)
B_DRAWS = 20000
RNG = np.random.default_rng(0)


def load(p):
    d = json.load(open(p))
    return d["chains"]


def ece(chains):
    """Bin-size-weighted mean |observed hit rate - mean claimed confidence| over all pockets of these chains."""
    c = np.array([q["confidence"] for ch in chains for q in ch["pockets"]])
    h = np.array([q["hit"] for ch in chains for q in ch["pockets"]], float)
    if not len(c):
        return float("nan"), []
    idx = np.clip(np.digitize(c, BINS) - 1, 0, len(BINS) - 2)
    err = w = 0.0
    table = []
    for b in range(len(BINS) - 1):
        m = idx == b
        if not m.any():
            continue
        err += m.sum() * abs(h[m].mean() - c[m].mean())
        w += m.sum()
        table.append(dict(lo=round(float(BINS[b]), 1), hi=round(float(BINS[b + 1]), 1), n=int(m.sum()),
                          claimed=round(float(c[m].mean()), 3), observed=round(float(h[m].mean()), 3)))
    return err / w, table


def boot_ece(chains):
    v = []
    for _ in range(B_DRAWS // 20):            # 1,000 chain-level draws of the ECE, which is a statistic over bins
        s = [chains[i] for i in RNG.integers(0, len(chains), len(chains))]
        e, _ = ece(s)
        v.append(e)
    return float(np.percentile(v, 2.5)), float(np.percentile(v, 97.5))


def isotonic(x, y):
    """Pool adjacent violators, the same shape of map the shipped calibration uses."""
    o = np.argsort(x, kind="stable")
    xs, ys = np.asarray(x, float)[o], np.asarray(y, float)[o]
    lvl = [[v] for v in ys]
    xr = [[v] for v in xs]
    i = 0
    while i < len(lvl) - 1:
        if np.mean(lvl[i]) > np.mean(lvl[i + 1]) + 1e-12:
            lvl[i] += lvl.pop(i + 1)
            xr[i] += xr.pop(i + 1)
            if i:
                i -= 1
        else:
            i += 1
    knots = np.array([np.mean(g) for g in xr])
    vals = np.array([np.mean(g) for g in lvl])
    return lambda q: np.interp(np.asarray(q, float), knots, vals)


POP = {"A strictly cryptic (65)": load(A_PATH), "B borderline cryptic (150)": load(B_PATH)}
out = {}

print("PRIMARY: expected calibration error of the shipped pocket confidence, all pockets, 0.1 bins")
for name, ch in POP.items():
    e, table = ece(ch)
    lo, hi = boot_ece(ch)
    verdict = "MISCALIBRATED, over the 0.10 line" if lo > 0.10 else (
        "calibrated within the 0.10 line" if hi <= 0.10 else "straddles the 0.10 line")
    print(f"  {name:28s} pockets {sum(len(c['pockets']) for c in ch):4d}  ECE {e:.3f} [{lo:.3f}, {hi:.3f}]  {verdict}")
    out[name] = dict(ece=e, ci=[lo, hi], bins=table, n_chains=len(ch),
                     n_pockets=sum(len(c["pockets"]) for c in ch))

print("\n  reliability table, claimed against observed")
for name, ch in POP.items():
    print(f"  {name}")
    for r in out[name]["bins"]:
        gap = r["observed"] - r["claimed"]
        print(f"    confidence {r['lo']:.1f}-{r['hi']:.1f}  n={r['n']:4d}  claimed {r['claimed']:.3f}  "
              f"observed {r['observed']:.3f}  {gap:+.3f}")

print("\nSECONDARY 1: per-chain success by the top pocket's confidence")
for name, ch in POP.items():
    print(f"  {name}")
    conf = np.array([c["pockets"][0]["confidence"] for c in ch])
    s1 = np.array([c["pockets"][0]["hit"] for c in ch], float)
    s3 = np.array([any(q["hit"] for q in c["pockets"][:3]) for c in ch], float)
    for lo_, hi_ in zip(BINS[:-1], BINS[1:]):
        m = (conf >= lo_) & (conf < hi_ + (1e-9 if hi_ == 1.0 else 0))
        if m.sum():
            def ci(v):
                d = RNG.integers(0, len(v), (5000, len(v)))
                return np.percentile(v[d].mean(1), 2.5), np.percentile(v[d].mean(1), 97.5)
            l1, h1 = ci(s1[m]); l3, h3 = ci(s3[m])
            print(f"    top confidence {lo_:.1f}-{hi_:.1f}  n={int(m.sum()):3d}  claimed {conf[m].mean():.3f}  "
                  f"top-1 {s1[m].mean():.3f} [{l1:.3f}, {h1:.3f}]  top-3 {s3[m].mean():.3f} [{l3:.3f}, {h3:.3f}]")
    out[name]["chain_level"] = dict(confidence=conf.tolist(), top1=s1.tolist(), top3=s3.tolist())

print("\nSECONDARY 2: direction of the bias, pocket level")
for name, ch in POP.items():
    c = np.array([q["confidence"] for x in ch for q in x["pockets"]])
    h = np.array([q["hit"] for x in ch for q in x["pockets"]], float)
    print(f"  {name:28s} mean claimed {c.mean():.3f}, observed {h.mean():.3f}, "
          f"{'under' if h.mean() > c.mean() else 'over'}confident by {abs(h.mean() - c.mean()):.3f}")

print("\nSECONDARY 3: an isotonic correction fitted on one population, read on the other")
keys = list(POP)
for fit, test in ((keys[0], keys[1]), (keys[1], keys[0])):
    cf = np.array([q["confidence"] for x in POP[fit] for q in x["pockets"]])
    hf = np.array([q["hit"] for x in POP[fit] for q in x["pockets"]], float)
    f = isotonic(cf, hf)
    ch = [dict(key=x["key"], pockets=[dict(q, confidence=float(f(q["confidence"]))) for q in x["pockets"]])
          for x in POP[test]]
    e0, _ = ece(POP[test])
    e1, _ = ece(ch)
    lo, hi = boot_ece(ch)
    print(f"  fitted on {fit[:1]}, tested on {test[:1]}:  ECE {e0:.3f} -> {e1:.3f} [{lo:.3f}, {hi:.3f}]")
    out[f"transfer_{fit[0]}_to_{test[0]}"] = dict(before=e0, after=e1, ci=[lo, hi])

print("\nSECONDARY 4: does the confidence order pockets inside a chain?")
for name, ch in POP.items():
    sub = [c for c in ch if any(q["hit"] for q in c["pockets"])]
    top = np.mean([max(c["pockets"], key=lambda q: q["confidence"])["hit"] for c in sub])
    many = [c for c in sub if len(c["pockets"]) > 1]
    print(f"  {name:28s} of {len(sub)} chains with a hitting pocket, the highest-confidence pocket is the hit "
          f"{top:.3f} of the time ({len(many)} of them have more than one pocket)")
    out[name]["ordering"] = dict(n=len(sub), top_is_hit=float(top), n_multi=len(many))

json.dump(out, open(OUT, "w"), indent=1)
print(f"\nwrote {OUT}")
