#!/usr/bin/env python3
"""Phase 392: derive the write-up figures for both rescores, and put all three scales side by side."""
import json
from pathlib import Path

CP = Path(__file__).resolve().parents[1]
ARMS = ["no-topo", "full", "geom", "geom+topo"]
D = {p: json.load(open(CP / ("phase392/out/phase392_%s_rescored.json" % p))) for p in ("246", "247")}
P391 = json.load(open(CP / "phase391/out/phase391_reverify.json"))

for p in ("246", "247"):
    d = D[p]
    print("===== Phase %s (%s) =====" % (p, d["scale"]))
    print("  gates: " + "  ".join("%s %s" % (g, "PASS" if d[g] else "FAIL") for g in ("gate1", "gate2", "gate3", "gate4")))
    print("  grouped %d | scored %d (coach420 %d + holo4k %d) | pool %d | bench chains %d"
          % (d["n_grouped"], d["n_scored"], d["n_scored_coach420"], d["n_scored_holo4k"],
             d["n_train_chains"], d["n_bench_chains"]))
    A = {}
    for r in d["arms"]: A.setdefault(r["subset"], {})[r["arm"]] = r
    print("  %-18s%6s   %s" % ("subset", "n", "".join("%12s" % a for a in ARMS)))
    for sub in A:
        n = A[sub][ARMS[0]]["n"]
        print("  %-18s%6d   %s" % (sub, n, "".join("%12.4f" % A[sub][a]["ensemble"] for a in ARMS)))
    print("  %-18s%6s   %s" % ("PUBLISHED", d["published"]["n_structures"],
                               "".join("%12.4f" % d["published"]["ensemble_rate"][a] for a in ARMS)))
    print("  shift, clean - published: %s"
          % "  ".join("%s %+.4f" % (a, A["clean"][a]["ensemble"] - d["published"]["ensemble_rate"][a]) for a in ARMS))
    print()

# all three scales, the contrasts that matter, per benchmark
SRC = {"35M (236)": P391, "650M (246)": D["246"], "3B (247)": D["247"]}
for comp in (("geom", "full"), ("geom+topo", "geom"), ("full", "no-topo"), ("geom", "no-topo")):
    print("=== %s - %s, residual-free, ensemble delta [95%% structure bootstrap] ===" % comp)
    print("  %-12s%-30s%-30s%-30s" % ("scale", "pooled (1136)", "COACH420 (173)", "HOLO4K (963)"))
    for lab, d in SRC.items():
        cells = []
        for sub in ("clean", "clean_coach420", "clean_holo4k"):
            r = [x for x in d["contrasts"] if x["subset"] == sub and x["a"] == comp[0] and x["b"] == comp[1]]
            if not r: cells.append("%-30s" % "-"); continue
            r = r[0]
            star = "*" if not (r["ens_lo"] <= 0 <= r["ens_hi"]) else " "
            cells.append("%+.4f [%+.4f,%+.4f]%s " % (r["ens_delta"], r["ens_lo"], r["ens_hi"], star))
        print("  %-12s%-30s%-30s%-30s" % (lab, cells[0], cells[1], cells[2]))
    print()

print("=== arms by benchmark, residual-free, all three scales ===")
print("  %-14s%-10s%s" % ("scale", "benchmark", "".join("%12s" % a for a in ARMS)))
for lab, d in SRC.items():
    A = {}
    for r in d["arms"]: A.setdefault(r["subset"], {})[r["arm"]] = r
    for sub, nm in (("clean_coach420", "COACH420"), ("clean_holo4k", "HOLO4K")):
        print("  %-14s%-10s%s" % (lab, nm, "".join("%12.4f" % A[sub][a]["ensemble"] for a in ARMS)))

print("\n=== V4, clean vs the 6 residual-leaked (all underpowered) ===")
for lab, d in SRC.items():
    v = d["v4_clean_vs_leaked"]
    if not v: print("  %-12s not computed" % lab); continue
    print("  %-12s%s" % (lab, "  ".join("%s %.3f/%.3f" % (a, v[a]["clean"], v[a]["leaked"]) for a in ARMS)))
print("  note: where every one of the 6 leaked structures is a hit, its bootstrap has zero variance")
print("        and the interval is degenerate -- not evidence. Check for leaked == 1.0000.")
