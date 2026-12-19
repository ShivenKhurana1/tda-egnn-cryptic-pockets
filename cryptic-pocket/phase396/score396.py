#!/usr/bin/env python3
"""Phase 396: score the Phase 394 clean-114 retrain, answering prereg394.md sections 5-6.

The 114 cryptic chains are ALL homology-clean against this model's training data, so the primary
figure is read on 114 chains rather than the 37 the published model allowed.

usage: score396.py <p394_records.pkl> <p327_records.pkl> <out.json> <phase394b_all_preds.pt>
  argv[1] -- records built from phase394b_all_preds.pt (the retrain)
  argv[2] -- records built from phase322e_all_preds.pt (the published model), for the paired contrast
"""
import json, pickle, sys
from pathlib import Path
import numpy as np

CP = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(CP / "phase327")); sys.path.insert(0, str(CP / "phase377"))
sys.argv_backup = list(sys.argv)
sys.argv = [sys.argv[0], sys.argv[1]]                      # pockets327 reads argv[1] at import
from pockets327 import pockets, judge, G as G394            # noqa: E402
sys.argv = list(sys.argv_backup)
from homflags import load_flags, make_lookup                # noqa: E402

ADOPTED, DEPTH, B, SEED = ("grow", 30, 12.0, 3), 3, 5000, 0
PUB37 = 0.6216216216216216        # the published model's clean-37 top-3, Phase 374/395

# ---- the CV group in argv[1]'s pickle comes from phase322b_cv_preds.pt, i.e. the PUBLISHED
# ---- pretrain, because 394b ran no CV. It is stale here and must never be read.
assert len(G394["strict"]) == 114 and len(G394["test other"]) == 166, \
    {k: len(v) for k, v in G394.items()}
print("retrain records: strict %d, test other %d  (cv group present but STALE -- not read)"
      % (len(G394["strict"]), len(G394["test other"])))

HOM = load_flags()
LK = {"benchmark set": make_lookup(HOM["csb_leak"], label="csb_leak", verbose=False),
      "CryptoBench test": make_lookup(HOM["cbtest_leak"], label="cbtest_leak", verbose=False)}
was_clean = lambda r: not LK[r["source"]](r["key"])        # clean for the PUBLISHED model


def metrics(rows):
    out = []
    for r in rows:
        J = judge(r, pockets(r["p"], r["cen"], *ADOPTED))
        y = r["y"].astype(bool); p = r["p"]
        if y.any() and not y.all():
            o = np.argsort(p, kind="stable"); rk = np.empty(len(p)); rk[o] = np.arange(1, len(p) + 1)
            n1 = int(y.sum()); auc = float((rk[y].sum() - n1 * (n1 + 1) / 2) / (n1 * (len(p) - n1)))
        else:
            auc = float("nan")
        out.append(dict(key=r["key"], hit3=bool(any(j["dcc"] <= 8.0 for j in J[:DEPTH])),
                        hit1=bool(any(j["dcc"] <= 8.0 for j in J[:1])), auc=auc,
                        clean_for_published=was_clean(r)))
    return out


def boot(v, b=B, seed=SEED):
    v = np.asarray(v, float); v = v[~np.isnan(v)]
    rng = np.random.RandomState(seed)
    d = v[rng.randint(0, len(v), (b, len(v)))].mean(1)
    return float(v.mean()), float(np.percentile(d, 2.5)), float(np.percentile(d, 97.5))


NEW = {g: metrics(G394[g]) for g in ("strict", "test other")}

# ---------------------------------------------------------------- GATE: is this really a new model?
OLD_PKL = sys.argv[2]
with open(OLD_PKL, "rb") as fh:
    OLDR = pickle.load(fh)
OLD_BY = {(r["group"], r["key"]): r for r in OLDR if r["group"] in ("strict", "test other")}
same, diff, maxdp = 0, 0, 0.0
for r in G394["strict"] + G394["test other"]:
    o = OLD_BY.get((r["group"], r["key"]))
    if o is None: continue
    dp = float(np.abs(np.asarray(r["p"], float) - np.asarray(o["p"], float)).max())
    maxdp = max(maxdp, dp)
    if dp == 0.0: same += 1
    else: diff += 1
    assert np.array_equal(r["y"], o["y"]), "labels differ: %s" % (r["key"],)
print("vs the published records: %d chains identical, %d differ, max |dp| %.4g" % (same, diff, maxdp))
gA = (diff > 0 and maxdp > 1e-3)
print("GATE A", "PASSED -- these are genuinely different predictions" if gA
      else "FAILED -- the dump may be the published one")
gB = all(np.array_equal(r["y"], OLD_BY[(r["group"], r["key"])]["y"])
         for r in G394["strict"] if (r["group"], r["key"]) in OLD_BY)
print("GATE B", "PASSED -- labels and chains identical to the published records" if gB else "FAILED")
assert gA and gB

# ---------------------------------------------------------------- V1
print("\n=== V1  the retrained model, Phase 327 geometry, depth 3 ===")
V1 = {}
for g, rows in (("cryptic 114", NEW["strict"]), ("test-other 166", NEW["test other"])):
    for name, key in (("success@3", "hit3"), ("success@1", "hit1"), ("residue AUC", "auc")):
        m, lo, hi = boot([c[key] for c in rows])
        V1["%s|%s" % (g, name)] = dict(mean=m, lo=lo, hi=hi, n=len(rows), halfwidth=(hi - lo) / 2)
        print("  %-15s %-12s n=%3d  %.4f [%.4f,%.4f]  half-width %.4f"
              % (g, name, len(rows), m, lo, hi, (hi - lo) / 2))

# ---------------------------------------------------------------- V2
print("\n=== V2  does the published clean-37 figure sit inside the new 114 interval? ===")
c114 = V1["cryptic 114|success@3"]
inside = c114["lo"] <= PUB37 <= c114["hi"]
print("  published clean-37 top-3 %.4f | new 114 interval [%.4f,%.4f] -> %s"
      % (PUB37, c114["lo"], c114["hi"], "INSIDE" if inside else "OUTSIDE"))
sub37 = [c for c in NEW["strict"] if c["clean_for_published"]]
m37, lo37, hi37 = boot([c["hit3"] for c in sub37])
print("  the SAME 37 chains on the retrained model: n=%d  %.4f [%.4f,%.4f]" % (len(sub37), m37, lo37, hi37))
sub77 = [c for c in NEW["strict"] if not c["clean_for_published"]]
m77, _, _ = boot([c["hit3"] for c in sub77])
print("  the other 77 (leaked for the published model, clean for this one): n=%d  %.4f" % (len(sub77), m77))
print("  -> the 37 were a %s subset of the 114"
      % ("HARD" if m37 < c114["mean"] - 0.02 else "EASY" if m37 > c114["mean"] + 0.02 else "representative"))

# ---------------------------------------------------------------- V3
print("\n=== V3  half-width ===")
print("  expected about +/-0.09; got +/-%.4f on the 114" % c114["halfwidth"])
print("  published clean-37 was about +/-0.16 -> narrowed by %.0f%%"
      % (100 * (1 - c114["halfwidth"] / 0.1617)))

# ---------------------------------------------------------------- V4  run variance, 4+4 halves
print("\n=== V4  training-run variance on the cryptic instrument, disjoint 4+4 seed halves ===")
# `per` is per-residue STRUCTURE data from chain_parse, not per-seed predictions, and records327
# bakes the 8-seed mean into `p`. So reconstruct the per-seed values from the dump, and GATE that
# reconstruction against records327's own averaging before trusting any half of it.
import torch                                                                      # noqa: E402
E = torch.load(sys.argv[4], map_location="cpu", weights_only=False)["stack3"]["seeds"]
SET = {"CryptoBench test": "test", "benchmark set": "csb_cryptic"}


def _dep(v):
    return np.concatenate([v["p"][None]] + [np.asarray(v[f], np.float32)
                                            for f in ("ps", "pa") if f in v and len(v[f])]).mean(0)


def seed_p(r, seeds):
    st = SET[r["source"]]
    pdb, ch = r["key"].rsplit("_", 1)
    k = (pdb, ch)
    if k not in E[0][st]:
        cand = [kk for kk in E[0][st] if kk[0].lower() == pdb.lower() and kk[1] == ch]
        if not cand: return None
        k = cand[0]
    return np.mean([_dep(E[s][st][k]) for s in seeds], 0)


worst, nchk = 0.0, 0
for r in G394["strict"] + G394["test other"]:
    q = seed_p(r, range(8))
    if q is None: continue
    worst = max(worst, float(np.abs(q - np.asarray(r["p"], float)).max())); nchk += 1
gC = worst < 1e-6 and nchk == len(G394["strict"]) + len(G394["test other"])
print("  reconstructed 8-seed mean vs the pickle's p: %d chains, max |dp| %.3g" % (nchk, worst))
print("  GATE C", "PASSED -- the per-seed reconstruction matches records327 exactly" if gC
      else "FAILED -- reconstruction does not reproduce the stored 8-seed mean")
assert gC


def half_metrics(rows, seeds):
    out = []
    for r in rows:
        p = seed_p(r, seeds)
        J = judge(dict(r, p=p), pockets(p, r["cen"], *ADOPTED))
        out.append(bool(any(j["dcc"] <= 8.0 for j in J[:DEPTH])))
    return out


V4 = {}
if True:
    for g, rows in (("cryptic 114", G394["strict"]), ("test-other 166", G394["test other"])):
        a = half_metrics(rows, (0, 1, 2, 3)); b_ = half_metrics(rows, (4, 5, 6, 7))
        ma, mb = float(np.mean(a)), float(np.mean(b_))
        d = np.array(a, float) - np.array(b_, float)
        rng = np.random.RandomState(SEED)
        bs = d[rng.randint(0, len(d), (B, len(d)))].mean(1)
        V4[g] = dict(halfA=ma, halfB=mb, diff=ma - mb, lo=float(np.percentile(bs, 2.5)),
                     hi=float(np.percentile(bs, 97.5)), n=len(rows))
        print("  %-15s seeds 0-3 %.4f | seeds 4-7 %.4f | difference %+.4f [%+.4f,%+.4f]"
              % (g, ma, mb, ma - mb, np.percentile(bs, 2.5), np.percentile(bs, 97.5)))
    print("  NOTE: a 4-seed half is noisier than the 8-seed ensembles the refuted arms used, so this")
    print("        is an UPPER BOUND on their run variance, as prereg394.md section 5 states.")
# ------------------------------------------------- paired published-vs-retrained, split 37 / 77
# Both models are scored on the SAME 114 chains with the same labels and pockets, so this is a
# within-chain design. The 37 were homology-clean for BOTH models; the 77 were leaked for the
# published model and are clean for this one. If the drop concentrates in the 77, that isolates the
# leakage advantage with a paired test -- stronger than Phase 374's between-group comparison.
print("\n=== Paired: published model vs the clean-114 retrain, same chains ===")
OLD_STRICT = [r for r in OLDR if r["group"] == "strict"]
OLDM = {c["key"]: c for c in metrics(OLD_STRICT)}
NEWM = {c["key"]: c for c in NEW["strict"]}
shared = [k for k in NEWM if k in OLDM]
PAIR = {}
for lbl, keys in (("all 114", shared),
                  ("the 37 (clean for both)", [k for k in shared if NEWM[k]["clean_for_published"]]),
                  ("the 77 (leaked -> clean)", [k for k in shared if not NEWM[k]["clean_for_published"]])):
    d = np.array([float(NEWM[k]["hit3"]) - float(OLDM[k]["hit3"]) for k in keys])
    rng = np.random.RandomState(SEED)
    bs = d[rng.randint(0, len(d), (B, len(d)))].mean(1)
    lo, hi = float(np.percentile(bs, 2.5)), float(np.percentile(bs, 97.5))
    PAIR[lbl] = dict(n=len(keys), old=float(np.mean([OLDM[k]["hit3"] for k in keys])),
                     new=float(np.mean([NEWM[k]["hit3"] for k in keys])), diff=float(d.mean()),
                     lo=lo, hi=hi, clears=not (lo <= 0 <= hi))
    print("  %-26s n=%3d  published %.4f -> retrained %.4f  diff %+.4f [%+.4f,%+.4f] %s"
          % (lbl, len(keys), PAIR[lbl]["old"], PAIR[lbl]["new"], d.mean(), lo, hi,
             "*" if not (lo <= 0 <= hi) else ""))

json.dump(dict(paired=PAIR, adopted=ADOPTED, depth=DEPTH, b=B, pub37=PUB37,
               gates=dict(a=bool(gA), b=bool(gB), c=bool(gC), recon_max_dp=worst, n_diff=diff, max_dp=maxdp),
               v1=V1, v2=dict(inside=bool(inside), same37=m37, same37_lo=lo37, same37_hi=hi37,
                              n37=len(sub37), other77=m77, n77=len(sub77)),
               v3=dict(halfwidth=c114["halfwidth"]), v4=V4,
               per_chain=NEW["strict"]),
          open(sys.argv[3], "w"), indent=1)
print("\nwrote %s" % sys.argv[3])
