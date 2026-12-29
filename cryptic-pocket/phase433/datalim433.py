#!/usr/bin/env python3
"""Phase 433 -- is the clean-37 deficit a DATA problem?  Pre-registered in prereg433.md.

Usage:  datalim433.py <records.pkl> <phase312_holo_preds.pt> <out.json>
        records.pkl MUST be argv[1]: pockets327.py loads it from sys.argv[1] at import time.

Three local measurements, no GPU:
  E1  seed consistency over the EIGHT seeds in the Phase 312 dump
  E2  training-pool crypticity composition
  E3  dose-response of success@3 against apo openness on the CV pool
"""
import json, pickle, sys
from pathlib import Path
import numpy as np
import torch
from scipy import stats

CP = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(CP / "phase327")); sys.path.insert(0, str(CP / "phase377"))
from pockets327 import pockets, judge, G                                   # noqa: E402
from homflags import load_flags, make_lookup, describe                     # noqa: E402

REC_P, DUMP_P, OUT_P = (Path(a) for a in sys.argv[1:4])
CUT = 8.0
GEOM, K, D, MIN_SIZE = "grow", 30, 12.0, 3
TC = 414                                   # Phase 300's own fitted threshold
fails = []

# ---- GATE B: the adopted depth-3 slice is Phase 327's own literal
_P327 = (CP / "phase327" / "pockets327.py").read_text(encoding="utf-8")
_SLICE = 'any(j["dcc"] <= 8 for j in judge(r, pockets(r["p"], r["cen"], *best))[:3])'
assert _SLICE in _P327, "the depth-3 slice is not where Phase 431 found it"
assert 'res[c]["size"] <= 25' in _P327
print("GATE B PASSED -- depth-3 slice and the size limb are Phase 327's own literals", flush=True)

# ---- the corrected clean-37, with defect 167 locked out
HOM = load_flags(); describe(HOM)
LK = {"benchmark set": make_lookup(HOM["csb_leak"], label="csb_leak", verbose=False),
      "CryptoBench test": make_lookup(HOM["cbtest_leak"], label="cbtest_leak", verbose=False)}
clean = lambda r: not LK[r["source"]](r["key"])                            # noqa: E731
CLEAN37 = [r for r in G["strict"] if clean(r)]
legacy = sum(1 for r in G["strict"] if r.get("clean"))
if len(CLEAN37) != 37 or legacy == 37:
    fails.append("GATE A: clean=%d legacy=%d" % (len(CLEAN37), legacy))
print("GATE A %s -- corrected clean-37 = %d, legacy flag = %d (must not be 37)"
      % ("PASSED" if not fails else "FAILED", len(CLEAN37), legacy), flush=True)

hit3 = lambda J: bool(any(j["dcc"] <= CUT for j in J[:3]))                  # noqa: E731


def run_stage(p, r):
    return hit3(judge(r, pockets(np.asarray(p, dtype=float), r["cen"], GEOM, K, D, MIN_SIZE)))


# ================= E1: seed consistency =================
DU = torch.load(DUMP_P, map_location="cpu", weights_only=False)
_SD = DU["stack3"]["seeds"]
# the dump stores seeds as a dict keyed by seed index, not a list: normalise, and assert it
SEEDS = [_SD[i] for i in sorted(_SD)] if isinstance(_SD, dict) else list(_SD)
assert all(isinstance(s, dict) and "test" in s for s in SEEDS), "seed records are not dicts"
if len(SEEDS) != 8:
    fails.append("GATE C: %d seeds" % len(SEEDS))
print("GATE C %s -- %d independently seeded runs in the dump"
      % ("PASSED" if len(SEEDS) == 8 else "FAILED", len(SEEDS)), flush=True)

BYK = {r["key"]: r for r in G["cv"] + G["strict"] + G["test other"]}
DKEY = {k: "%s_%s" % (k[0], k[1]) for k in SEEDS[0]["test"]}
C37K = {r["key"] for r in CLEAN37}
S114K = {r["key"] for r in G["strict"]}

use_clean = sorted(k for k, s in DKEY.items() if s in C37K)
use_str = sorted(k for k, s in DKEY.items() if s in S114K)
badlen = [k for k in use_str
          if len(SEEDS[0]["test"][k]["p"]) != len(BYK[DKEY[k]]["p"])]
if badlen:
    fails.append("GATE D: %d residue-count mismatches" % len(badlen))
print("GATE D %s -- dump joins records with %d mismatches; cryptic chains in dump: "
      "strict-114 %d, clean-37 %d"
      % ("PASSED" if not badlen else "FAILED", len(badlen), len(use_str), len(use_clean)),
      flush=True)

E1 = {}
for lab, keys in (("clean37_in_dump", use_clean), ("strict114_in_dump", use_str)):
    H = np.zeros((len(SEEDS), len(keys)), dtype=bool)
    for si, sd in enumerate(SEEDS):
        for ci, k in enumerate(keys):
            H[si, ci] = run_stage(sd["test"][k]["p"], BYK[DKEY[k]])
    miss = (~H).sum(0)                                   # per-chain: seeds that MISS it
    q = float((~H).mean())                               # pooled miss rate
    n = len(SEEDS)
    frac = miss / n
    var_obs = float(np.var(frac, ddof=1)) if len(keys) > 1 else 0.0
    var_bin = q * (1 - q) / n
    VR = var_obs / var_bin if var_bin > 0 else float("nan")
    extreme = int(((miss == 0) | (miss == n)).sum())
    # chi-square dispersion on the per-chain miss counts
    chi = float(np.sum((miss - n * q) ** 2) / (n * q * (1 - q))) if 0 < q < 1 else float("nan")
    dfree = len(keys) - 1
    pchi = float(stats.chi2.sf(chi, dfree)) if dfree > 0 and np.isfinite(chi) else float("nan")
    per_seed = [float(H[si].mean()) for si in range(n)]
    E1[lab] = dict(n_chains=len(keys), pooled_miss_rate=q, per_seed_success=per_seed,
                   success_mean=float(np.mean(per_seed)), success_sd=float(np.std(per_seed, ddof=1)),
                   var_obs=var_obs, var_binom=var_bin, VR=VR,
                   n_extreme=extreme, frac_extreme=extreme / max(1, len(keys)),
                   hist={str(i): int((miss == i).sum()) for i in range(n + 1)},
                   chi2=chi, df=dfree, p_chi2=pchi,
                   chains=[{"key": DKEY[k], "n_miss": int(m)} for k, m in zip(keys, miss)])
    print("E1 %-18s n=%2d  pooled miss %.4f  per-seed s3 %.4f+-%.4f  VR %.2f  "
          "k=0 or 8: %d/%d  chi2 p %.3e"
          % (lab, len(keys), q, np.mean(per_seed), np.std(per_seed, ddof=1), VR,
             extreme, len(keys), pchi), flush=True)

# ================= E2: training-pool composition =================
CRY = json.load(open(CP / "phase300" / "crypticity_counts.json"))


def apo_of(r):
    v = CRY.get(r["key"])
    return None if v is None else float(v["apo"])


E2 = {}
for lab, rows in (("cv760", G["cv"]), ("clean37", CLEAN37),
                  ("strict114", G["strict"]), ("testother166", G["test other"])):
    a = [apo_of(r) for r in rows]
    have = [x for x in a if x is not None]
    closed = sum(1 for x in have if x <= TC)
    E2[lab] = dict(n=len(rows), n_counted=len(have), n_closed=closed,
                   frac_counted=len(have) / len(rows),
                   frac_closed_of_counted=closed / len(have) if have else None,
                   q10=float(np.percentile(have, 10)) if have else None,
                   median=float(np.median(have)) if have else None,
                   q90=float(np.percentile(have, 90)) if have else None,
                   n_zero=sum(1 for x in have if x == 0))
    print("E2 %-14s n %4d  counted %4d  closed(<=%d) %4d = %.3f of counted  "
          "apo voxels q10/med/q90 %.0f/%.0f/%.0f  zeros %d"
          % (lab, len(rows), len(have), TC, closed,
             closed / len(have) if have else float("nan"),
             E2[lab]["q10"] or -1, E2[lab]["median"] or -1, E2[lab]["q90"] or -1,
             E2[lab]["n_zero"]), flush=True)

# ================= E3: dose-response on the CV pool =================
rows = [(r, apo_of(r)) for r in G["cv"]]
rows = [(r, a) for r, a in rows if a is not None]
vals = np.array([a for _, a in rows])
edges = [0] + [float(np.percentile(vals, p)) for p in (20, 40, 60, 80)] + [float(vals.max()) + 1]
E3 = {"edges": edges, "n_counted": len(rows), "bins": []}
print("E3 dose-response on the CV pool, quintiles of apo voxel count", flush=True)
for i in range(5):
    lo, hi = edges[i], edges[i + 1]
    sel = [r for r, a in rows if (a >= lo if i == 0 else a > lo) and a <= hi]
    if not sel:
        continue
    h = [run_stage(r["p"], r) for r in sel]
    E3["bins"].append(dict(lo=lo, hi=hi, n=len(sel), success3=float(np.mean(h))))
    print("   (%8.0f, %8.0f]  n %3d  success@3 %.4f" % (lo, hi, len(sel), np.mean(h)), flush=True)
sp = stats.spearmanr(vals, [run_stage(r["p"], r) for r, _ in rows])
E3["spearman_rho"], E3["spearman_p"] = float(sp.statistic), float(sp.pvalue)
b = E3["bins"]
E3["span_most_open_minus_most_closed"] = b[-1]["success3"] - b[0]["success3"] if len(b) >= 2 else None
E3["monotone"] = all(b[i]["success3"] <= b[i + 1]["success3"] for i in range(len(b) - 1))
print("   spearman rho %+.4f  p %.3e  |  open-minus-closed span %+.4f  monotone %s"
      % (E3["spearman_rho"], E3["spearman_p"],
         E3["span_most_open_minus_most_closed"], E3["monotone"]), flush=True)

# ================= verdicts =================
V = {
    "E1a_overdispersed_VR_gt_2": bool(E1["clean37_in_dump"]["VR"] > 2),
    "E1b_half_at_extremes": bool(E1["clean37_in_dump"]["frac_extreme"] >= 0.5),
    "E2_train_pool_above_40pc_closed": bool(E2["cv760"]["frac_closed_of_counted"] > 0.40),
    "E3_monotone_and_span_ge_0.15": bool(E3["monotone"]
                                         and (E3["span_most_open_minus_most_closed"] or 0) >= 0.15),
}
print("\npredictions: " + "  ".join("%s=%s" % (k, "held" if v else "REFUTED") for k, v in V.items()),
      flush=True)
print("GATES %s" % ("ALL PASSED" if not fails else "FAILED :: " + "; ".join(fails[:3])), flush=True)

OUT_P.write_text(json.dumps(dict(
    config=dict(geom=GEOM, K=K, d=D, min_size=MIN_SIZE, cut=CUT, TC=TC, n_seeds=len(SEEDS)),
    gates=dict(passed=not fails, failures=fails),
    E1=E1, E2=E2, E3=E3, verdicts=V,
    limits=["E1 reads the Phase 312 dump, whose test p differs from the shipped stack's by up "
            "to 0.63 (Phase 429); seed-to-seed agreement WITHIN the dump is the comparison, and "
            "no absolute level here is comparable to a published figure.",
            "E2 reports the CV pool, not the 673 chains 394b trains on after the Phase 386 "
            "finetune exclusion; the difference is 87 chains and is not resolved here.",
            "No learning curve is computed: the slope needs retraining at several sizes on a GPU."],
), indent=1), encoding="utf-8")
print("wrote %s" % OUT_P, flush=True)
