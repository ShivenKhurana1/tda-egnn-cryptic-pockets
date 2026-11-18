#!/usr/bin/env python3
"""Phase 345 secondary reads, all regenerated from the committed files so nothing in the write-up is typed by hand:
phase345_result.json (the eval kernel's per-chain rows), phase345h_homology.json (the MMseqs2 audit) and
phase345_eclipse.json (the ECLIPSE arm with its confidences). usage: python3 analyze345.py"""
import json
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
R = json.load(open(HERE / "phase345_result.json"))
ROWS = {r["key"]: r for r in R["rows"]}
HOM = json.load(open(HERE / "phase345h_homology.json"))
E = json.load(open(HERE / "phase345_eclipse.json"))
RNG = np.random.default_rng(0)
B = 20000


def diff(a, b):
    """Paired bootstrap of the mean difference, the eval kernel's estimator with its seed and draw count."""
    a, b = np.asarray(a, float), np.asarray(b, float)
    d = a - b
    idx = RNG.integers(0, len(d), (B, len(d)))
    s = d[idx].mean(1)
    return float(d.mean()), float(np.percentile(s, 2.5)), float(np.percentile(s, 97.5))


def rule(r, t=0.45, k=3):
    if r["conf"] < t and r[f"probe{k}"] is not None:
        return bool(r[f"probe{k}"])
    return bool(r[f"eclipse{k}"])


def report(label, keys, t=0.45, k=3):
    sub = [ROWS[x] for x in keys]
    if not sub:
        print(f"{label:38s} empty")
        return
    a = [rule(r, t, k) for r in sub]
    b = [r[f"eclipse{k}"] for r in sub]
    m, lo, hi = diff(a, b)
    ns = sum(r["conf"] < t and r[f"probe{k}"] is not None for r in sub)
    sign = "harms" if hi < 0 else ("helps" if lo > 0 else "includes zero")
    print(f"{label:38s} n={len(sub):3d} switched={ns:3d}  rule {np.mean(a):.3f} vs ECLIPSE {np.mean(b):.3f}  "
          f"{m:+.3f} [{lo:+.3f}, {hi:+.3f}]  {sign}")


print("1. The primary, and the same comparison on the homology-screened subset")
report("all 150, T=0.45", sorted(ROWS))
report("no post-cutoff pool homolog (79)", sorted(HOM["primary"]))
report("has a post-cutoff pool homolog (71)", sorted(k for k in ROWS if k not in set(HOM["primary"])))
report("no 30% homolog anywhere", sorted(k for k in ROWS if not HOM["leak30"][k]))

print("\n2. What the rule does on the chains it actually touches")
for t in (0.40, 0.45, 0.50):
    sw = [k for k in ROWS if ROWS[k]["conf"] < t and ROWS[k]["probe3"] is not None]
    e3 = np.mean([ROWS[k]["eclipse3"] for k in sw])
    p3 = np.mean([ROWS[k]["probe3"] for k in sw])
    e1 = np.mean([ROWS[k]["eclipse1"] for k in sw])
    p1 = np.mean([ROWS[k]["probe1"] for k in sw])
    print(f"   T={t:.2f}  {len(sw):2d} switched   ECLIPSE@3 {e3:.3f} -> probes@3 {p3:.3f}   "
          f"ECLIPSE@1 {e1:.3f} -> probes@1 {p1:.3f}")

print("\n3. Probes against ECLIPSE on the 46 probed chains, by chain length (Phase 344 found length, not ligand, drives probes)")
pr = [ROWS[k] for k in ROWS if ROWS[k]["probe3"] is not None]
for lo_, hi_ in ((0, 120), (120, 200), (200, 280), (280, 10000)):
    s = [r for r in pr if lo_ <= r["n"] < hi_]
    if s:
        print(f"   {lo_:3d}-{hi_ if hi_ < 10000 else 'inf':>4} residues  n={len(s):2d}  probes@3 {np.mean([r['probe3'] for r in s]):.3f}  "
              f"ECLIPSE@3 {np.mean([r['eclipse3'] for r in s]):.3f}")

print("\n4. Is the confidence informative about ECLIPSE at all on this population?")
conf = np.array([ROWS[k]["conf"] for k in sorted(ROWS)])
e3 = np.array([ROWS[k]["eclipse3"] for k in sorted(ROWS)], float)
e1 = np.array([ROWS[k]["eclipse1"] for k in sorted(ROWS)], float)
for name, y in (("@3", e3), ("@1", e1)):
    lo_, hi_ = y[conf < 0.45], y[conf >= 0.45]
    print(f"   ECLIPSE{name}: below 0.45 {lo_.mean():.3f} (n={len(lo_)}), at or above {hi_.mean():.3f} (n={len(hi_)})")
u, c = np.unique(np.round(conf, 3), return_counts=True)
print(f"   distinct confidence values among 150 chains: {len(u)}; the largest ties: "
      f"{sorted(zip(c.tolist(), u.tolist()), reverse=True)[:5]}")

print("\n5. The complement that is left, scored without a label (the Phase 344 lead)")
pa = np.array([r["probe3"] for r in pr], float)
ec = np.array([r["eclipse3"] for r in pr], float)
m, lo_, hi_ = diff(np.maximum(pa, ec), ec)
print(f"   oracle union on the 46: {np.maximum(pa, ec).mean():.3f} vs ECLIPSE {ec.mean():.3f}  {m:+.3f} [{lo_:+.3f}, {hi_:+.3f}]")
bc = [r for r in pr if r["probe_conf"] is not None]
sel = np.array([r["probe3"] if r["probe_conf"] > np.median([q["probe_conf"] for q in bc]) else r["eclipse3"]
                for r in bc], float)
ec2 = np.array([r["eclipse3"] for r in bc], float)
m, lo_, hi_ = diff(sel, ec2)
print(f"   Boltz-2 confidence above its median as the switch: {sel.mean():.3f} vs {ec2.mean():.3f}  "
      f"{m:+.3f} [{lo_:+.3f}, {hi_:+.3f}]")
