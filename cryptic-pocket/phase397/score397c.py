#!/usr/bin/env python3
"""Phase 397c: run variance on the CV 760, answering prereg397c.md.

The CV instrument reseeded (finetune seeds 8-15, published Phase 266b pretrain via seed % 8) against
the published seeds 0-7, scored out-of-fold on the same 760 chains with the same labels and pockets.

Same no-rebuild shortcut as Phase 397, gated the same way: records327.py's cv block bakes an 8-seed
mean of (p, ps, pa) into `p` and copies the structural fields from chain_parse, which do not depend on
the model. GATE 5 proves the reconstruction reproduces the published pickle's stored cv `p` exactly.

usage: score397c.py <p327_records.pkl> <out.json> <322b_cv_preds.pt> <397c_cv_preds.pt>
"""
import json, sys
from pathlib import Path
import numpy as np
import torch
from sklearn.metrics import average_precision_score

CP = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(CP / "phase327"))
sys.argv_backup = list(sys.argv)
sys.argv = [sys.argv[0], sys.argv[1]]                      # pockets327 reads argv[1] at import
from pockets327 import pockets, judge, G as GS             # noqa: E402
sys.argv = list(sys.argv_backup)

ADOPTED, DEPTH, B, SEED = ("grow", 30, 12.0, 3), 3, 5000, 0
PUB3 = 0.6947368421052632      # Phase 380 sweep and Phase 395 benchmark agree exactly
PUB1 = 0.5223684210526316
BAR = 0.02

ROWS = GS["cv"]
assert len(ROWS) == 760, len(ROWS)
print("scaffold: cv %d chains" % len(ROWS))


def load(p):
    return torch.load(p, map_location="cpu", weights_only=False)["preds"]["stack3"]


def cv_dep(v):
    """records327.py's cv formula, literally: mean over apo, PDB siblings and the AlphaFold model."""
    return np.concatenate([v["p"][None], v["ps"].astype(np.float32),
                           v["pa"].astype(np.float32)]).mean(0)


def seed_p(E, r, seeds):
    s0 = min(E)
    pdb, ch = r["key"].rsplit("_", 1)
    k = (pdb, ch)
    if k not in E[s0]:
        cand = [kk for kk in E[s0] if kk[0].lower() == pdb.lower() and kk[1] == ch]
        if not cand: return None
        k = cand[0]
    return np.mean([cv_dep(E[s][k]) for s in seeds], 0)


EPUB, ENEW = load(sys.argv[3]), load(sys.argv[4])

# ---------------------------------------------------------------- GATE 2  seeds
g2 = sorted(EPUB) == list(range(8)) and sorted(ENEW) == list(range(8, 16))
print("\nseeds: published %s | reseeded %s" % (sorted(EPUB), sorted(ENEW)))
print("GATE 2", "PASSED -- the reseed really ran 8-15, disjoint from the published 0-7" if g2
      else "FAILED -- seed indices are not as pre-registered")
assert g2

# ---------------------------------------------------------------- GATE 5  the shortcut
worst, nchk = 0.0, 0
for r in ROWS:
    q = seed_p(EPUB, r, range(8))
    if q is None: continue
    worst = max(worst, float(np.abs(q - np.asarray(r["p"], float)).max())); nchk += 1
g5 = worst == 0.0 and nchk == len(ROWS)
print("\nreconstructed published cv p vs the pickle's own: %d chains, max |dp| %.3g" % (nchk, worst))
print("GATE 5", "PASSED -- the shortcut reproduces records327's cv block exactly" if g5
      else "FAILED -- rebuild the records instead")
assert g5


def score(E, seeds):
    out = []
    for r in ROWS:
        p = seed_p(E, r, seeds)
        J = judge(dict(r, p=p), pockets(p, r["cen"], *ADOPTED))
        out.append(dict(key=r["key"],
                        hit3=bool(any(j["dcc"] <= 8.0 for j in J[:DEPTH])),
                        hit1=bool(any(j["dcc"] <= 8.0 for j in J[:1]))))
    return out


PUB = score(EPUB, range(8))
NEW = score(ENEW, range(8, 16))

# ---------------------------------------------------------------- GATE 4  code-path reproduction
p3 = float(np.mean([c["hit3"] for c in PUB])); p1 = float(np.mean([c["hit1"] for c in PUB]))
g4 = abs(p3 - PUB3) < 1e-9 and abs(p1 - PUB1) < 1e-9
print("\npublished run through THIS code path: success@3 %.13f (expected %.13f) | success@1 %.13f (%.13f)"
      % (p3, PUB3, p1, PUB1))
print("GATE 4", "PASSED -- reproduces Phase 380 and Phase 395 exactly; differences are seeds not code"
      if g4 else "FAILED -- drift; the comparison would be between code versions")
assert g4


def paired(a, b, seed=SEED):
    d = np.array(a, float) - np.array(b, float)
    rng = np.random.RandomState(seed)
    bs = d[rng.randint(0, len(d), (B, len(d)))].mean(1)
    lo, hi = float(np.percentile(bs, 2.5)), float(np.percentile(bs, 97.5))
    return float(d.mean()), lo, hi, not (lo <= 0 <= hi)


print("\n=== V1  net difference on the CV 760 (one chain = %.6f) ===" % (1 / 760))
V1 = {}
for name, key in (("success@3", "hit3"), ("success@1", "hit1")):
    new = [c[key] for c in NEW]; old = [c[key] for c in PUB]
    d, lo, hi, clears = paired(new, old)
    V1[name] = dict(published=float(np.mean(old)), reseeded=float(np.mean(new)), diff=d,
                    lo=lo, hi=hi, clears=clears, absdiff=abs(d), n=len(new))
    print("  %-10s seeds 0-7 %.4f | seeds 8-15 %.4f | diff %+.4f [%+.4f,%+.4f] %s"
          % (name, np.mean(old), np.mean(new), d, lo, hi, "*" if clears else ""))
a3 = V1["success@3"]["absdiff"]
verdict = a3 >= BAR
print("  -> |difference| on success@3 = %.4f (= %.1f chains), against the +%.2f adopt bar: %s"
      % (a3, a3 * 760, BAR, "AT OR INSIDE the noise" if verdict else "the bar SURVIVES"))

print("\n=== V2  churn, the quantity Phase 397 found stable ===")
V2 = {}
PB = {c["key"]: c for c in PUB}
for name, key in (("success@3", "hit3"), ("success@1", "hit1")):
    up = sum(1 for c in NEW if c[key] and not PB[c["key"]][key])
    dn = sum(1 for c in NEW if PB[c["key"]][key] and not c[key])
    V2[name] = dict(gained=up, lost=dn, net=up - dn, churn=up + dn, churn_frac=(up + dn) / 760)
    print("  %-10s +%d / -%d  net %+d (%+.4f)  CHURN %d of 760 = %.1f%%"
          % (name, up, dn, up - dn, (up - dn) / 760, up + dn, 100 * (up + dn) / 760))

print("\n=== V3  is the flip direction asymmetric? ===")
u, l = V2["success@3"]["gained"], V2["success@3"]["lost"]
tot = u + l
sk = abs(u - l) / tot if tot else 0.0
print("  success@3: %d up vs %d down -> skew %.2f (0 = balanced cancellation, 1 = all one way)" % (u, l, sk))
print("  -> %s" % ("ASYMMETRIC: the net is a real seed-draw effect" if sk >= 0.3
                   else "BALANCED: the net is mostly cancellation, as the n-scaling argument predicted"))

print("\n=== V4  pooled held-out PR-AUC per seed (protocol-level, independent of the pocket stage) ===")
V4 = {}
for lbl, E, seeds in (("published 0-7", EPUB, range(8)), ("reseeded 8-15", ENEW, range(8, 16))):
    apo, allm = [], []
    for s in seeds:
        ks = sorted(E[s])
        yy = np.concatenate([E[s][k]["y"] for k in ks])
        apo.append(average_precision_score(yy, np.concatenate([E[s][k]["p"] for k in ks])))
        allm.append(average_precision_score(yy, np.concatenate([cv_dep(E[s][k]) for k in ks])))
    V4[lbl] = dict(apo=[float(x) for x in apo], allstruct=[float(x) for x in allm],
                   apo_mean=float(np.mean(apo)), all_mean=float(np.mean(allm)))
    print("  %-14s apo %.4f-%.4f (mean %.4f) | +siblings+AlphaFold %.4f-%.4f (mean %.4f)"
          % (lbl, min(apo), max(apo), np.mean(apo), min(allm), max(allm), np.mean(allm)))

json.dump(dict(adopted=ADOPTED, depth=DEPTH, b=B, bar=BAR, pub3=PUB3, pub1=PUB1,
               gates=dict(seeds=bool(g2), shortcut=bool(g5), shortcut_max_dp=worst,
                          g4=bool(g4), pub3_recomputed=p3, pub1_recomputed=p1),
               v1=V1, v2=V2, v3=dict(up=u, down=l, skew=sk, asymmetric=bool(sk >= 0.3)), v4=V4,
               verdict_bar_inside_noise=bool(verdict),
               per_chain=dict(published=PUB, reseeded=NEW)),
          open(sys.argv[2], "w"), indent=1)
print("\nwrote %s" % sys.argv[2])
