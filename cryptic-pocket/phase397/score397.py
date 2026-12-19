#!/usr/bin/env python3
"""Phase 397: like-for-like 8-vs-8 run variance on the cryptic instrument, answering prereg397.md.

Three runs, all scored on the SAME 114 cryptic + 166 test-other chains with the same labels:
  ref   -- Phase 394b, pretrain 394a seeds 0-7  + finetune seeds 0-7   (the reference, 0.6491)
  armA  -- Phase 397a,  pretrain 394a seeds 0-7  + finetune seeds 8-15  (finetune-only variance)
  armB  -- Phase 397bs, pretrain 397b seeds 8-15 + finetune seeds 8-15  (full two-stage variance)

No records rebuild. `records327.py` bakes an 8-seed mean into `p` and copies the structural fields
(`cen`, `y`, `ca`, `p2r`, ...) straight from `chain_parse`, which does not depend on the model. So the
structural scaffold is taken from the published pickle once and `p` is reconstructed per run from each
dump. GATE S proves that shortcut is exact by reproducing a rebuild I already have on disk
(p394_records.pkl, built by records327.py from the 394b dump) from the scaffold plus that same dump.
A rebuild would also give every run a SEPARATE parse; sharing one scaffold is strictly better for a
paired design, because then nothing but the model can differ between the arms.

usage: score397.py <p327_records.pkl> <p394_records.pkl> <out.json> \
                   <322e_all_preds.pt> <394b_all_preds.pt> <397a_all_preds.pt> <397bs_all_preds.pt>
"""
import json, pickle, sys
from pathlib import Path
import numpy as np
import torch

CP = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(CP / "phase327"))
sys.argv_backup = list(sys.argv)
sys.argv = [sys.argv[0], sys.argv[1]]                      # pockets327 reads argv[1] at import
from pockets327 import pockets, judge, G as GS             # noqa: E402
sys.argv = list(sys.argv_backup)

ADOPTED, DEPTH, B, SEED = ("grow", 30, 12.0, 3), 3, 5000, 0
REF_HIT3, REF_HIT1 = 0.6491228070175439, 0.5350877192982456   # Phase 396 V1, the 394b reference run
BAR = 0.02                                                    # the adopt bar every refuted arm faced
SET = {"CryptoBench test": "test", "benchmark set": "csb_cryptic"}

assert len(GS["strict"]) == 114 and len(GS["test other"]) == 166, {k: len(v) for k, v in GS.items()}
ROWS = {"cryptic 114": GS["strict"], "test-other 166": GS["test other"]}
ALL = GS["strict"] + GS["test other"]
print("scaffold: strict %d, test other %d  (cv group present but not read)" % (114, 166))


def load(path):
    return torch.load(path, map_location="cpu", weights_only=False)["stack3"]["seeds"]


def _dep(v):
    return np.concatenate([v["p"][None]] + [np.asarray(v[f], np.float32)
                                            for f in ("ps", "pa") if f in v and len(v[f])]).mean(0)


def seed_p(E, r, seeds):
    """The ensemble mean over `seeds` for chain `r`, read out of dump `E`."""
    st = SET[r["source"]]
    s0 = min(E)                                            # arm dumps are keyed 8..15, not 0..7
    pdb, ch = r["key"].rsplit("_", 1)
    k = (pdb, ch)
    if k not in E[s0][st]:
        cand = [kk for kk in E[s0][st] if kk[0].lower() == pdb.lower() and kk[1] == ch]
        if not cand: return None
        k = cand[0]
    return np.mean([_dep(E[s][st][k]) for s in seeds], 0)


E322, E394, E397A, E397B = (load(sys.argv[i]) for i in (4, 5, 6, 7))

# ---------------------------------------------------------------- GATE 2  seed disjointness
g2 = sorted(E397A) == list(range(8, 16)) and sorted(E397B) == list(range(8, 16)) \
    and sorted(E394) == list(range(8)) and sorted(E322) == list(range(8))
print("\nseeds in each dump: 322e %s | 394b %s | 397a %s | 397bs %s"
      % (sorted(E322), sorted(E394), sorted(E397A), sorted(E397B)))
print("GATE 2", "PASSED -- the arms really ran seeds 8-15, disjoint from the reference 0-7" if g2
      else "FAILED -- seed indices are not as pre-registered")
assert g2

# ---------------------------------------------------------------- GATE S  the no-rebuild shortcut
with open(sys.argv[2], "rb") as fh:
    REB = {(r["group"], r["key"]): r for r in pickle.load(fh) if r["group"] in ("strict", "test other")}
worst_s, n_s = 0.0, 0
for r in ALL:
    q = seed_p(E394, r, range(8))
    o = REB.get((r["group"], r["key"]))
    if q is None or o is None: continue
    worst_s = max(worst_s, float(np.abs(q - np.asarray(o["p"], float)).max())); n_s += 1
    assert np.array_equal(r["y"], o["y"]), "labels differ between scaffold and rebuild: %s" % (r["key"],)
gS = worst_s == 0.0 and n_s == len(ALL)
print("\nscaffold+dump vs a real records327 rebuild of the same dump: %d chains, max |dp| %.3g"
      % (n_s, worst_s))
print("GATE S", "PASSED -- the shortcut reproduces a rebuild exactly; no rebuild needed" if gS
      else "FAILED -- the shortcut does not reproduce records327; rebuild instead")
assert gS

# ---------------------------------------------------------------- GATE R  published reconstruction
worst_r, n_r = 0.0, 0
for r in ALL:
    q = seed_p(E322, r, range(8))
    if q is None: continue
    worst_r = max(worst_r, float(np.abs(q - np.asarray(r["p"], float)).max())); n_r += 1
gR = worst_r == 0.0 and n_r == len(ALL)
print("published dump vs the scaffold's own stored p: %d chains, max |dp| %.3g" % (n_r, worst_r))
print("GATE R", "PASSED -- the published path reconstructs too" if gR else "FAILED")
assert gR


def score(E, seeds, rows):
    out = []
    for r in rows:
        p = seed_p(E, r, seeds)
        J = judge(dict(r, p=p), pockets(p, r["cen"], *ADOPTED))
        y = r["y"].astype(bool)
        if y.any() and not y.all():
            o = np.argsort(p, kind="stable"); rk = np.empty(len(p)); rk[o] = np.arange(1, len(p) + 1)
            n1 = int(y.sum()); auc = float((rk[y].sum() - n1 * (n1 + 1) / 2) / (n1 * (len(p) - n1)))
        else:
            auc = float("nan")
        out.append(dict(key=r["key"], hit3=bool(any(j["dcc"] <= 8.0 for j in J[:DEPTH])),
                        hit1=bool(any(j["dcc"] <= 8.0 for j in J[:1])), auc=auc))
    return out


RUNS = {}
for lbl, E, seeds in (("ref", E394, range(8)), ("armA", E397A, range(8, 16)), ("armB", E397B, range(8, 16))):
    RUNS[lbl] = {g: score(E, seeds, rows) for g, rows in ROWS.items()}

# ---------------------------------------------------------------- GATE 4  code-path reproduction
r3 = float(np.mean([c["hit3"] for c in RUNS["ref"]["cryptic 114"]]))
r1 = float(np.mean([c["hit1"] for c in RUNS["ref"]["cryptic 114"]]))
g4 = abs(r3 - REF_HIT3) < 1e-9 and abs(r1 - REF_HIT1) < 1e-9
print("\nreference run through THIS code path: success@3 %.10f (Phase 396 %.10f) | success@1 %.10f (%.10f)"
      % (r3, REF_HIT3, r1, REF_HIT1))
print("GATE 4", "PASSED -- same code path as Phase 396, so differences are seeds not code" if g4
      else "FAILED -- drift from Phase 396; the comparison would be between code versions")
assert g4


def paired(a, b, seed=SEED):
    """mean(a) - mean(b) with a paired chain bootstrap; a and b are per-chain booleans, same order."""
    d = np.array(a, float) - np.array(b, float)
    rng = np.random.RandomState(seed)
    bs = d[rng.randint(0, len(d), (B, len(d)))].mean(1)
    lo, hi = float(np.percentile(bs, 2.5)), float(np.percentile(bs, 97.5))
    return float(d.mean()), lo, hi, not (lo <= 0 <= hi)


OUT = {}
for lbl, title in (("armA", "V1  arm A -- finetune-only variance (same 8 pretrain checkpoints)"),
                   ("armB", "V2  arm B -- full two-stage variance (fresh pretrain too)")):
    print("\n=== %s ===" % title)
    OUT[lbl] = {}
    for g in ROWS:
        for name, key in (("success@3", "hit3"), ("success@1", "hit1")):
            new = [c[key] for c in RUNS[lbl][g]]
            old = [c[key] for c in RUNS["ref"][g]]
            d, lo, hi, clears = paired(new, old)
            OUT[lbl]["%s|%s" % (g, name)] = dict(ref=float(np.mean(old)), arm=float(np.mean(new)),
                                                 diff=d, lo=lo, hi=hi, clears=clears, n=len(new),
                                                 absdiff=abs(d))
            print("  %-15s %-10s seeds 0-7 %.4f | seeds 8-15 %.4f | diff %+.4f [%+.4f,%+.4f] %s"
                  % (g, name, np.mean(old), np.mean(new), d, lo, hi, "*" if clears else ""))
    a = OUT[lbl]["cryptic 114|success@3"]["absdiff"]
    print("  -> |difference| on the cryptic 114 = %.4f, against the +%.2f adopt bar: %s"
          % (a, BAR, "AT OR INSIDE the noise" if a >= BAR else "the bar SURVIVES"))

# ---------------------------------------------------------------- V3
print("\n=== V3  is arm B's spread larger than arm A's? ===")
aA = OUT["armA"]["cryptic 114|success@3"]["absdiff"]
aB = OUT["armB"]["cryptic 114|success@3"]["absdiff"]
print("  arm A %.4f | arm B %.4f -> %s" % (aA, aB, "B >= A, as expected (pretrain noise adds)"
                                           if aB >= aA else "B < A: two-stage noise is NOT simply additive"))

# ---------------------------------------------------------------- V4
print("\n=== V4  does Phase 396's published-vs-retrain contrast survive the run spread? ===")
P396 = -0.0438596491228069
spread = max(aA, aB)
print("  Phase 396 paired contrast on the 114: %+.4f [-0.1053,+0.0088] (did not clear zero)" % P396)
print("  largest 8-vs-8 run spread measured here: %.4f" % spread)
print("  -> %s" % ("the contrast is INSIDE the run spread; it is not distinguishable from seed noise"
                   if abs(P396) <= spread else
                   "the contrast EXCEEDS the run spread, so it is not explained by seed noise alone"))

json.dump(dict(adopted=ADOPTED, depth=DEPTH, b=B, bar=BAR, ref_hit3=REF_HIT3, ref_hit1=REF_HIT1,
               gates=dict(seeds=bool(g2), shortcut=bool(gS), shortcut_max_dp=worst_s, n_shortcut=n_s,
                          recon=bool(gR), recon_max_dp=worst_r, g4=bool(g4), ref3=r3, ref1=r1),
               arms=OUT, v3=dict(armA=aA, armB=aB, b_ge_a=bool(aB >= aA)),
               v4=dict(p396=P396, spread=spread, inside=bool(abs(P396) <= spread)),
               per_chain={k: v["cryptic 114"] for k, v in RUNS.items()},
               per_chain_other={k: v["test-other 166"] for k, v in RUNS.items()}),
          open(sys.argv[3], "w"), indent=1)
print("\nwrote %s" % sys.argv[3])
