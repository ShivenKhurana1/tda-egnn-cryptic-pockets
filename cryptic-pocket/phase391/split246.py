#!/usr/bin/env python3
"""Phase 391, companion: the per-benchmark seed-paired contrasts for Phases 236/246/247, derived
entirely from the published `per_seed_by_benchmark` arrays. No kernel, no retraining.

Phases 246 and 247 saved no checkpoints, so they cannot be re-scored; but their per-seed rates are
published per benchmark, so the seed-paired half of the analysis is fully recoverable. The
structure bootstrap is not -- that needs per-structure hits, which were never saved.
"""
import json
from pathlib import Path
from itertools import combinations

CP = Path(__file__).resolve().parents[1]
ARMS = ["no-topo", "full", "geom", "geom+topo"]
COMPS = [("full", "no-topo"), ("geom", "no-topo"), ("geom", "full"),
         ("geom+topo", "geom"), ("geom+topo", "full")]
DEN = {"coach420": 174, "holo4k": 968, "pooled": 1142}


def wilcoxon_exact(d):
    """exact two-sided signed-rank p for n<=8, no scipy dependency"""
    d = [x for x in d if x != 0.0]
    n = len(d)
    if n == 0: return 1.0
    order = sorted(range(n), key=lambda i: abs(d[i]))
    ranks = [0.0] * n
    i = 0
    while i < n:
        j = i
        while j + 1 < n and abs(d[order[j + 1]]) == abs(d[order[i]]): j += 1
        r = (i + j + 2) / 2.0
        for k in range(i, j + 1): ranks[order[k]] = r
        i = j + 1
    w = sum(ranks[i] for i in range(n) if d[i] > 0)
    tot = sum(ranks)
    # enumerate all 2^n sign assignments
    cnt = 0
    for mask in range(1 << n):
        s = sum(ranks[i] for i in range(n) if mask >> i & 1)
        if min(s, tot - s) <= min(w, tot - w) + 1e-12: cnt += 1
    return min(1.0, cnt / float(1 << n))


def mean(v): return sum(v) / len(v)


def report(phase):
    d = json.load(open(CP / ("phase%s/results/phase%s_summary.json" % (phase, phase))))
    pb = d["per_seed_by_benchmark"]
    series = {"pooled": {a: d["per_seed"][a] for a in ARMS}}
    for src in ("coach420", "holo4k"):
        series[src] = {a: pb["%s|%s" % (a, src)] for a in ARMS}

    print("\n===== Phase %s =====" % phase)
    print("  %-10s%7s   %s" % ("subset", "n", "".join("%12s" % a for a in ARMS)))
    for s in ("pooled", "coach420", "holo4k"):
        print("  %-10s%7d   %s" % (s, DEN[s], "".join("%12.4f" % mean(series[s][a]) for a in ARMS)))
    print("  (per-seed means over 8 seeds; the pooled row's ensemble rates are %s)"
          % ", ".join("%s %.4f" % (a, d["ensemble_rate"][a]) for a in ARMS))

    print("  %-10s%-22s%16s%7s%11s" % ("subset", "comparison (a - b)", "per-seed delta", "wins", "Wilcoxon p"))
    rows = []
    for s in ("pooled", "coach420", "holo4k"):
        for a, b in COMPS:
            dd = [x - y for x, y in zip(series[s][a], series[s][b])]
            p = wilcoxon_exact(dd)
            rows.append(dict(phase=phase, subset=s, a=a, b=b, n=DEN[s], mean_delta=mean(dd),
                             wins=sum(1 for x in dd if x > 0), wilcoxon_p=p))
            print("  %-10s%-22s%+16.4f%5d/8%11.4f%s"
                  % (s, a + " - " + b, mean(dd), sum(1 for x in dd if x > 0), p,
                     "  *" if p < 0.05 else ""))
    return rows


all_rows = []
for ph in ("236", "246", "247"):
    all_rows += report(ph)
print("\n  * = exact signed-rank p < 0.05 over 8 seeds. No multiplicity correction; 45 contrasts here.")
print("  The structure bootstrap is NOT recoverable for any of these -- per-structure hits were")
print("  never saved -- so these are seed-paired only, a weaker test than Phase 390's.")

out = CP / "phase391/out/phase391_published_splits.json"
out.parent.mkdir(parents=True, exist_ok=True)
json.dump(dict(note=("per-benchmark seed-paired contrasts derived from the published "
                     "per_seed_by_benchmark arrays of Phases 236/246/247; no rescoring, no "
                     "structure bootstrap (per-structure hits were never saved)"),
               denominators=DEN, rows=all_rows), open(out, "w"), indent=1)
print("\nwrote %s" % out)
