#!/usr/bin/env python3
"""Phase 389: read the COACH420 flag artifact and derive the write-up's figures.

Kept separate from the kernel so every number in RESULTS389.md comes off the artifact.
usage: python3 read389.py [phase389/out/phase389_coach420.json]
"""
import json, sys
from collections import Counter
from pathlib import Path

CP = Path(__file__).resolve().parents[1]
d = json.load(open(sys.argv[1] if len(sys.argv) > 1 else CP / "phase389/out/phase389_coach420.json"))
SIDES = ["blob_leak", "pool7178_leak", "pool7004_leak", "cbtrain_leak"]

print("=== gates ===")
for g in ("gate1", "gate2", "gate3", "gate4"):
    print("  %-7s %s" % (g, "PASSED" if d[g] else "FAILED"))
print("  training side of the blob clustering: %d (Phase 251 excluded 332)" % d["train_side_332"])
print("  Phase 374 reading (b): cbtest %d, csb %d, mismatches %d and %d"
      % (d["reading_b_cbtest"], d["reading_b_csb"], len(d["r_cbtest_mismatch"]), len(d["r_csb_mismatch"])))
print("  Phase 374 reading (a): cbtest %d, csb %d  (49, 82)" % (d["reading_a_cbtest"], d["reading_a_csb"]))
print("  COACH420 entries: %d | named chain absent for %d | clusterings run %d"
      % (d["n_coach"], len(d["coach_named_chain_absent"]), d["mmseqs_runs"]))

print("\n=== flags, one clustering per training side ===")
n = d["n_coach"]
for s in SIDES:
    k = sum(d[s].values())
    print("  %-14s %3d of %d leaked (%5.1f%%)   clean %3d" % (s, k, n, 100.0 * k / n, n - k))
print("  %-14s %3d of %d clean on EVERY side (%.1f%%)"
      % ("clean_all", len(d["clean_every_side"]), n, 100.0 * len(d["clean_every_side"]) / n))

# how the screen moved COACH420's own status
b, p78 = {k for k, v in d["blob_leak"].items() if v}, {k for k, v in d["pool7178_leak"].items() if v}
p04 = {k for k, v in d["pool7004_leak"].items() if v}
print("\n  Phase 251's screen cleared %d of the %d entries leaked against the raw blob; %d survived it"
      % (len(b - p78), len(b), len(p78)))
print("  entries leaked against 7,178 but NOT against the blob: %d %s" % (len(p78 - b), sorted(p78 - b)[:6]))
print("  7,004 vs 7,178: %d leaked vs %d; cleared by the Phase 266a drops: %d" % (len(p04), len(p78), len(p78 - p04)))

print("\n=== V3 direct inclusion ===")
di = d["direct_inclusion"]
print("  entries present in a training set as the same PDB entry: %d" % len(di))
for q in sorted(di)[:8]:
    print("   ", q, "->", json.dumps(di[q])[:170])

print("\n=== V4 does Phase 387's residual explain the 7,178 leak? ===")
print("  witness chains %d | inside Phase 387's 50-chain residual %d | outside %d"
      % (len(d["v4_witness_chains"]), len(d["v4_inside_res251"]), len(d["v4_outside_res251"])))
print("  outside:", d["v4_outside_res251"][:12])

w = d.get("witness_pool7178", {})
if w:
    per = Counter()
    for q, ws in w.items():
        for x in ws: per[x] += 1
    print("\n  distinct witnesses of the 7,178 leak: %d; COACH420 entries per witness: max %d, median %d"
          % (len(per), per.most_common(1)[0][1], sorted(per.values())[len(per) // 2]))
    print("  widest:", ", ".join("%s(%d)" % (k.split("__", 1)[-1], v) for k, v in per.most_common(6)))

# overlap with Phase 388's HOLO4K exclusion list, on the shared protein space
try:
    h = json.load(open(CP / "phase388/out/phase388_pool_exclusions.json"))
    hp = set(h["drop_pool"])
    wit78 = {x.split("__", 1)[-1] for x in d["v4_witness_chains"]}
    print("\n=== against Phase 388's HOLO4K exclusion list ===")
    print("  witnesses of the COACH420 7,178 leak that HOLO4K's screen also removes: %d of %d"
          % (len(wit78 & hp), len(wit78)))
except FileNotFoundError:
    pass
