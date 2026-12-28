#!/usr/bin/env python3
"""Phase 421 correction: the published figures as exact integer counts, not truncated float literals.

Phases 419, 420 and 421 all compared an arm's success@3 against a hard-coded decimal for the published
figure. For strict 114 that decimal, 0.6929824561404, is a 13-digit truncation that is LARGER than the exact
value 79/114 = 0.6929824561403509 by 4.9e-14. Any arm that ties the published figure at 79 of 114 therefore
fails a `>=` test against it. Phase 421's L_trunc9 is exactly such an arm.

This recomputes Phase 421's four conditions from integer counts and rewrites the artifact's decision block,
keeping the original under `decision_v1_truncated_literal` so the defect stays on the record rather than
disappearing. Phases 419 and 420 are checked and were not affected: their best arms on strict 114 were
0.6754385964912 and 0.675439, both below 79/114, so no verdict there turned on the literal.

usage: fixpub421.py <artifact.json>
"""
import json, sys
from pathlib import Path

PUB_COUNT = {"cv": (528, 760), "strict114": (79, 114),
             "clean37": (23, 37), "testother166": (129, 166)}

p = Path(sys.argv[1])
D = json.loads(p.read_text())
THR = D["guard_threshold"]

print("%-13s %-10s %-10s %s" % ("population", "published", "exact", "as a count"))
for nm, (k, n) in PUB_COUNT.items():
    print("%-13s %-10.6f %-10.6f %d of %d" % (nm, k / n, k / n, k, n))
print()

verdict, adoptable, changed = {}, [], []
for arm, a in D["arms"].items():
    mc = D["paired"][arm]["vs_adopted"]["cv"]
    hit = {nm: round(a[nm]["s3"] * n) for nm, (_k, n) in PUB_COUNT.items()}
    cond = dict(
        margin=bool(a["cv"]["s3"] - PUB_COUNT["cv"][0] / PUB_COUNT["cv"][1] >= 0.02),
        paired=bool(mc["p"] < 0.05 and mc["gained"] > mc["lost"]),
        guard=bool(a["cv"]["guard_size_ok"] and a["cv"]["guard_prec_ok"]),
        # integer counts: an arm that TIES the published figure is not "down"
        cryptic=bool(all(hit[nm] >= PUB_COUNT[nm][0] for nm in ("strict114", "clean37", "testother166"))),
        counts=hit)
    cond["adoptable"] = all(cond[k] for k in ("margin", "paired", "guard", "cryptic"))
    verdict[arm] = cond
    if adoptable_was := D["decision"]["conditions"].get(arm):
        for k in ("margin", "paired", "guard", "cryptic"):
            if bool(adoptable_was[k]) != bool(cond[k]):
                changed.append("%s.%s %s -> %s" % (arm, k, adoptable_was[k], cond[k]))
    if cond["adoptable"]:
        adoptable.append(arm)

print("conditions that changed when recomputed from integer counts:")
for c in changed or ["  (none)"]:
    print("  " + c if changed else c)
print()
print("%-12s %-7s %-7s %-7s %-7s %-10s %s"
      % ("arm", "margin", "paired", "guard", "cryptic", "adoptable", "counts s/c/o"))
for arm in D["arms"]:
    v = verdict[arm]
    print("%-12s %-7s %-7s %-7s %-7s %-10s %d/%d/%d"
          % (arm, v["margin"], v["paired"], v["guard"], v["cryptic"], v["adoptable"],
             v["counts"]["strict114"], v["counts"]["clean37"], v["counts"]["testother166"]))
print("\npublished counts for reference: strict114 79, clean37 23, testother166 129")

D["decision_v1_truncated_literal"] = D["decision"]
D["decision"] = {"conditions": verdict, "adoptable": adoptable or None,
                 "published_counts": {k: list(v) for k, v in PUB_COUNT.items()},
                 "rule": D["decision"]["rule"],
                 "correction": "Recomputed from integer chain counts. The v1 block used a 13-digit decimal "
                               "for strict 114 (0.6929824561404) that exceeds the exact 79/114 by 4.9e-14, "
                               "so an arm tying the published figure failed its >= test. The original block "
                               "is kept above under decision_v1_truncated_literal."}
p.write_text(json.dumps(D, indent=1, sort_keys=True, default=float))
print("\nDECISION (recomputed): %s" % (", ".join(adoptable) if adoptable else "nothing adoptable -- NULL"))
print("rewrote %s" % p)
