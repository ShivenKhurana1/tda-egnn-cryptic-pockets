#!/usr/bin/env python3
"""Phase 347 stage 2: the pre-registered reading of whether the open/closed call picks the right reliability row.

usage: analyze347.py <call_A.json> <call_B.json> <out.json>
"""
import json
import sys

import numpy as np

A_PATH, B_PATH, OUT = sys.argv[1], sys.argv[2], sys.argv[3]
STRICT = 0.06255          # the Phase 327b crypticity threshold that drew the two columns of the Phase 346 table
CONF = 0.50               # the top pre-registered bin of Phase 346, not a cut chosen here
RNG = np.random.default_rng(0)
DRAWS = 20000


def load(p, pop):
    d = json.load(open(p))
    out = []
    for c in d["chains"]:
        if not c["pockets"]:
            continue
        t = c["pockets"][0]
        out.append(dict(key=c["key"], pop=pop, conf=t["confidence"], state=t["state"], p2=t["p2rank_mean"],
                        site_p2=c["site_p2rank_mean"], strict=bool(c["site_p2rank_mean"] < STRICT),
                        top1=bool(t["hit"]), top3=bool(any(q["hit"] for q in c["pockets"][:3]))))
    return out


R = load(A_PATH, "A") + load(B_PATH, "B")
print(f"{len(R)} chains pooled: {sum(r['pop'] == 'A' for r in R)} from A, {sum(r['pop'] == 'B' for r in R)} from B")


def two_group(sub, field="top3"):
    o = np.array([r[field] for r in sub if r["state"] == "open"], float)
    c = np.array([r[field] for r in sub if r["state"] == "closed"], float)
    if not len(o) or not len(c):
        return None
    d = o.mean() - c.mean()
    s = (o[RNG.integers(0, len(o), (DRAWS, len(o)))].mean(1)
         - c[RNG.integers(0, len(c), (DRAWS, len(c)))].mean(1))
    lo, hi = float(np.percentile(s, 2.5)), float(np.percentile(s, 97.5))
    return dict(n_open=len(o), n_closed=len(c), open=float(o.mean()), closed=float(c.mean()),
                difference=float(d), ci=[lo, hi], excludes=bool(lo > 0 or hi < 0))


out = {}
print(f"\nPRIMARY: top-3 success by the call, among chains whose top pocket carries a confidence of {CONF} or more")
hi_conf = [r for r in R if r["conf"] >= CONF]
p = two_group(hi_conf)
out["primary"] = p
print(f"  n={len(hi_conf)}  open {p['open']:.3f} (n={p['n_open']}) against closed {p['closed']:.3f} (n={p['n_closed']})  "
      f"difference {p['difference']:+.3f} [{p['ci'][0]:+.3f}, {p['ci'][1]:+.3f}]")
print("  DECISION: " + ("the call recovers the split, the tool prints the matching regime"
                        if p["ci"][0] > 0 else
                        "the call does not refine the table, the tool prints the conservative figure"))

print("\nSECONDARY 1: the same difference without conditioning on confidence, and at top-1")
for field in ("top3", "top1"):
    q = two_group(R, field)
    out[f"all_{field}"] = q
    print(f"  all {len(R)} chains, {field}: open {q['open']:.3f} (n={q['n_open']}) against closed {q['closed']:.3f} "
          f"(n={q['n_closed']})  {q['difference']:+.3f} [{q['ci'][0]:+.3f}, {q['ci'][1]:+.3f}]")
q = two_group(hi_conf, "top1")
out["primary_top1"] = q
print(f"  confidence {CONF} or more, top1: open {q['open']:.3f} against closed {q['closed']:.3f}  "
      f"{q['difference']:+.3f} [{q['ci'][0]:+.3f}, {q['ci'][1]:+.3f}]")

print("\nSECONDARY 2: does the call measure what the two columns were drawn from?")
tab = {}
for s in (True, False):
    for st in ("closed", "open"):
        tab[(s, st)] = sum(1 for r in R if r["strict"] == s and r["state"] == st)
print(f"  label strictly cryptic and top pocket closed  {tab[(True, 'closed')]:3d}   open  {tab[(True, 'open')]:3d}")
print(f"  label not strictly cryptic and closed         {tab[(False, 'closed')]:3d}   open  {tab[(False, 'open')]:3d}")
agree = (tab[(True, "closed")] + tab[(False, "open")]) / len(R)
sens = tab[(True, "closed")] / max(1, tab[(True, "closed")] + tab[(True, "open")])
spec = tab[(False, "open")] / max(1, tab[(False, "closed")] + tab[(False, "open")])
print(f"  agreement {agree:.3f}, sensitivity to a strictly cryptic site {sens:.3f}, specificity {spec:.3f}")
out["agreement"] = dict(table={f"{s}_{st}": v for (s, st), v in tab.items()}, agreement=agree,
                        sensitivity=sens, specificity=spec)

print("\nSECONDARY 3: how often the call is closed, and what it is reacting to")
for pop in ("A", "B"):
    s = [r for r in R if r["pop"] == pop]
    print(f"  population {pop}: top pocket closed {np.mean([r['state'] == 'closed' for r in s]):.3f} of {len(s)} chains, "
          f"mean pocket P2Rank {np.mean([r['p2'] for r in s]):.4f}, mean site P2Rank {np.mean([r['site_p2'] for r in s]):.4f}")
cc = np.corrcoef([r["p2"] for r in R], [r["site_p2"] for r in R])[0, 1]
print(f"  correlation between the top pocket's P2Rank mean and the true site's: {cc:.3f}")
out["closed_rates"] = {pop: float(np.mean([r["state"] == "closed" for r in R if r["pop"] == pop])) for pop in ("A", "B")}
out["pocket_site_correlation"] = float(cc)

print("\nSECONDARY 4: the reliability table a user would read, by call and confidence")
for st in ("closed", "open"):
    for lo_, hi_ in ((0.0, 0.4), (0.4, 0.5), (0.5, 1.0)):
        s = [r for r in R if r["state"] == st and lo_ <= r["conf"] < hi_]
        if len(s) >= 5:
            v = np.array([r["top3"] for r in s], float)
            d = v[RNG.integers(0, len(v), (5000, len(v)))].mean(1)
            print(f"  {st:6s} confidence {lo_:.1f}-{hi_:.1f}  n={len(s):3d}  top-3 {v.mean():.3f} "
                  f"[{np.percentile(d, 2.5):.3f}, {np.percentile(d, 97.5):.3f}]")
            out[f"{st}_{lo_}_{hi_}"] = dict(n=len(s), top3=float(v.mean()),
                                            ci=[float(np.percentile(d, 2.5)), float(np.percentile(d, 97.5))])

out["rows"] = R
json.dump(out, open(OUT, "w"), indent=1)
print(f"\nwrote {OUT}")
