#!/usr/bin/env python3
"""Phase 394 G5, done locally and independently: every training-side witness of every one of the 114
cryptic chains must be removed by the Phase 386 lists.

The prereg asked for an in-kernel re-screen. Phase 394b has no pool sequences (its sources are the
CryptoBench blob and the external graphs, not the Phase 96 blob), so mmseqs cannot run there. This is
the check done instead, and it is NOT a re-read of Phase 386's own `verified_zero_leaked` field: it
walks Phase 374's per-chain WITNESS lists -- the specific training chains that made each of the 114
leaked -- and asserts each one is in the drop list for its own side. A surviving witness means a
still-leaked evaluation chain.
"""
import json
from pathlib import Path

CP = Path(__file__).resolve().parents[1]
H = json.loads((CP / "phase374/out/phase374_homology.json").read_text())
X = json.loads((CP / "phase386/out/phase386_pool_exclusions.json").read_text())

POOL_DROP = {(str(a).upper(), str(b).upper()) for a, b in X["drop"]}
FT_DROP = {(str(a).lower(), str(b).upper()) for a, b in X["drop_finetune"]}
print("Phase 386 lists: %d pool, %d finetune" % (len(POOL_DROP), len(FT_DROP)))

csb = sorted(H["csb_leak"]); cb16 = sorted(H["cb16"])
print("114 = %d csb + %d cb16; disjoint: %s"
      % (len(csb), len(cb16), not ({c.lower() for c in csb} & {c.lower() for c in cb16})))
gate_count = (len(csb) == 98 and len(cb16) == 16)
print("GATE 4 (local): 114 reconstructs as 16 + 98 ->", "PASSED" if gate_count else "FAILED")

WIT = {}
for k, v in H["witness_csb"].items():  WIT.setdefault(k.split("__", 1)[1], []).extend(v)
for k, v in H["witness"].items():      WIT.setdefault(k.split("__", 1)[1], []).extend(v)

def parse(w):
    side, rest = w.split("__", 1)
    pdb, ch = rest.rsplit("_", 1)
    return side, pdb, ch

survivors, checked, n_wit = [], 0, 0
for chain, ws in WIT.items():
    base = chain.lower()
    if base not in {c.lower() for c in csb} | {c.lower() for c in cb16}:
        continue
    checked += 1
    for w in ws:
        n_wit += 1
        side, pdb, ch = parse(w)
        if side == "POOL7004":
            if (pdb.upper(), ch.upper()) not in POOL_DROP: survivors.append((chain, w, "pool witness kept"))
        elif side == "CBTRAIN":
            if (pdb.lower(), ch.upper()) not in FT_DROP:   survivors.append((chain, w, "finetune witness kept"))
        elif side == "EXTRA335":
            pass            # never in the 7,004 pool, so no checkpoint ever saw it
        else:
            survivors.append((chain, w, "unrecognised training side %r" % side))

print("checked %d of the 114 that had any witness; %d witnesses examined" % (checked, n_wit))
gate5 = (len(survivors) == 0)
if survivors:
    for s in survivors[:12]: print("   SURVIVING:", s)
print("GATE 5 (local, witness-level): %s" % ("PASSED -- every witness of every one of the 114 is removed"
                                             if gate5 else "FAILED -- %d witnesses survive" % len(survivors)))

out = dict(n_pool_drop=len(POOL_DROP), n_ft_drop=len(FT_DROP), n_csb=len(csb), n_cb16=len(cb16),
           n_chains_with_witnesses=checked, n_witnesses=n_wit,
           survivors=[list(s) for s in survivors], gate4=bool(gate_count), gate5=bool(gate5))
(Path(__file__).resolve().parent / "out" / "phase394_verify114.json").write_text(json.dumps(out, indent=1) + "\n")
print("wrote phase394/out/phase394_verify114.json")
raise SystemExit(0 if (gate5 and gate_count) else 1)
