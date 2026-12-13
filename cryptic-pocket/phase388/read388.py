#!/usr/bin/env python3
"""Phase 388: read the HOLO4K screen's artifact and derive the figures the write-up needs.

Kept separate from the kernel so every number in RESULTS388.md is read off the artifact rather
than transcribed from a console, and so the same derivation runs on any version of the output.

usage: python3 read388.py phase388/out/phase388_holo4k.json
"""
import json, sys
from pathlib import Path

CP = Path(__file__).resolve().parents[1]
d = json.load(open(sys.argv[1] if len(sys.argv) > 1 else CP / "phase388/out/phase388_holo4k.json"))

print("=== gates ===")
for g in ("gate1", "gate2", "gate2a", "gate3", "gate4"):
    if g in d: print("  %-7s %s" % (g, "PASSED" if d[g] else "FAILED"))
print("  reading (a): cbtest %s, csb %s  (Phase 374 reading_a: 49, 82)"
      % (d.get("reading_a_cbtest"), d.get("reading_a_csb")))
print("  C: %d COACH420-homologous blob chains (Phase 251: 332)" % d["c_leaked"])

print("\n=== coverage ===")
print("  HOLO4K .ds entries %d | fetched %d | structures with a usable chain %d | chains %d"
      % (d["n_holo_entries"], d["n_holo_fetched"], d["n_holo_struct_usable"], d["n_holo_chains"]))
print("  pool %d | finetune %d | COACH420 %d | CSB %d | CryptoBench test %d"
      % (d["n_pool7004"], d["n_cbtrain"], d["n_coach"], d["n_csb"], d["n_cbtest"]))
print("  mmseqs clusterings run: %d" % d["mmseqs_runs"])

fp = d["fixpoint"]
print("\n=== the iteration ===")
print("  %-6s %-7s %-9s %-7s %-9s %s" % ("round", "pool", "drop", "finetune", "drop", "HOLO4K chains leaked"))
for h in fp["history"]:
    print("  %-6s %-7d %-9d %-7d %-9d %-6d%s"
          % (h["round"], h["n_pool"], h["n_drop_pool"], h["n_train"], h["n_drop_train"],
             h["holo_chains_leaked"], "   POST-HOC" if h.get("post_hoc") else ""))
print("  converged: %s  (within the pre-registered cap of %s: %s)"
      % (fp.get("converged"), d.get("prereg_cap"), fp.get("converged_within_prereg_cap")))

pre = d.get("v2_prereg")
if pre:
    print("\n  V2 as pre-registered: %s, %s %d pool + %s %d finetune"
          % ("converged" if pre["converged"] else "not converged",
             "" if pre["converged"] else ">=", pre["n_drop_pool"],
             "" if pre["converged"] else ">=", pre["n_drop_train"]))
print("  V2 continued        : %d pool + %d finetune; pool %d -> %d (%.2f%%), finetune %d -> %d (%.2f%%)"
      % (len(d["drop_pool"]), len(d["drop_train"]), d["n_pool7004"], d["n_pool_if_screened"],
         100.0 * len(d["drop_pool"]) / d["n_pool7004"], d["n_cbtrain"], d["n_train_if_screened"],
         100.0 * len(d["drop_train"]) / d["n_cbtrain"]))

v3 = d["v3"]
print("\n=== HOLO4K, against the pool as it actually is ===")
print("  chains leaked     %d of %d (%.1f%%)" % (v3["n_chains_leaked"], v3["n_chains_total"],
                                                 100.0 * v3["n_chains_leaked"] / v3["n_chains_total"]))
print("  structures leaked %d of %d (%.1f%%)" % (v3["n_structs_leaked"], v3["n_structs_total"],
                                                 100.0 * v3["n_structs_leaked"] / v3["n_structs_total"]))
print("  via the finetune set alone: %d chains (no pool change can fix these)" % v3["n_via_finetune_only"])

# --- how concentrated is the leak? ---------------------------------------------------------------
wit = d.get("witness", {})
if wit:
    from collections import Counter
    per_witness = Counter()
    for q, ws in wit.items():
        for w in ws: per_witness[w] += 1
    top = per_witness.most_common(8)
    print("\n  distinct training-side witnesses: %d" % len(per_witness))
    print("  HOLO4K chains per witness: max %d, median %d" % (top[0][1], sorted(per_witness.values())[len(per_witness)//2]))
    print("  widest witnesses:", ", ".join("%s(%d)" % (k, v) for k, v in top))
    nw = Counter(len(v) for v in wit.values())
    print("  witnesses per leaked HOLO4K chain: %s" % dict(sorted(nw.items())[:6]))

# --- composability with Phase 386 -----------------------------------------------------------------
try:
    p386 = json.load(open(CP / "phase386/out/phase386_pool_exclusions.json"))
    a_p, a_t = set(d["drop_pool"]), set(d["drop_train"])
    # Phase 386 stores [pdb, chain] pairs; this phase stores "PDB_CHAIN" strings
    key = lambda x: x if isinstance(x, str) else "%s_%s" % tuple(x)
    b_p = {key(x) for x in p386["drop"]}; b_t = {key(x) for x in p386["drop_finetune"]}
    print("\n=== overlap with Phase 386's benchmark/CryptoBench exclusion list ===")
    print("  pool    : HOLO4K %d | Phase 386 %d | both %d | union %d" % (len(a_p), len(b_p), len(a_p & b_p), len(a_p | b_p)))
    print("  finetune: HOLO4K %d | Phase 386 %d | both %d | union %d" % (len(a_t), len(b_t), len(a_t & b_t), len(a_t | b_t)))
    print("  a pool surviving BOTH screens would hold %d chains, before the re-verification"
          % (d["n_pool7004"] - len(a_p | b_p)))
    print("  (unioning is not sufficient: Phase 387 showed removal reshuffles clusters)")
except FileNotFoundError:
    print("\n  Phase 386 exclusion list not on disk; skipping the overlap")
