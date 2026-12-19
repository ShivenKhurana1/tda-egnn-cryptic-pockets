#!/usr/bin/env python3
"""Phase 395: NSE (Normalised Search Effort), its pre-registered power test, and the model benchmark.

No model is run. The Phase 327 pocket code is imported verbatim, so NSE and top-3 are computed from
ONE call to pockets() per chain per configuration -- they differ only in how a ranked list is scored.

usage: nse395.py <p327_records.pkl> <out.json>
"""
import json, sys, zlib
from pathlib import Path
import numpy as np

CP = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(CP / "phase327")); sys.path.insert(0, str(CP / "phase377"))
from pockets327 import pockets, p2rank_pockets, top20, judge, G          # noqa: E402
from homflags import load_flags, make_lookup, describe                   # noqa: E402

B, SEED, NPERM = 5000, 0, 200
ADOPTED = ("grow", 30, 12.0, 3)          # Phase 327
RICH = ("grow", 30, 6.0, 2)              # Phase 380 candidate A

HOM = load_flags(); describe(HOM)
LK = {"benchmark set": make_lookup(HOM["csb_leak"], label="csb_leak", verbose=False),
      "CryptoBench test": make_lookup(HOM["cbtest_leak"], label="cbtest_leak", verbose=False)}
clean = lambda r: not LK[r["source"]](r["key"])
POP = {"strict_clean37": [r for r in G["strict"] if clean(r)],
       "strict114": G["strict"],
       "strict_leaked": [r for r in G["strict"] if not clean(r)],
       "testother_clean": [r for r in G["test other"] if clean(r)],
       "cv760": G["cv"]}
print("populations: " + "  ".join("%s %d" % (k, len(v)) for k, v in POP.items()))

# ------------------------------------------------------------------ the metric
def nse_of(r, pk):
    """Fraction of the chain inspected, following this ranking, before the first site residue.
    Union, so residues shared between pockets are counted once. 1.0 when no pocket meets a site."""
    y = r["y"]; n = len(y)
    seen = np.zeros(n, bool)
    for q in pk:
        seen[q["idx"]] = True
        if y[q["idx"]].any():
            return float(seen.sum()) / n, False
    return 1.0, True

def nse_perm(r, pk, rng):
    """Permutation null for the SAME pockets. Returns the GEOMETRIC mean, not the arithmetic one.

    Version 1 used the arithmetic mean and GATE 4 failed: a random ranking scored lift +0.205 when it
    must score 0, because lift is log2(null / x) and for one random draw x,
    E[log2(mean/x)] = log2(E x) - E[log2 x] > 0 by Jensen. The geometric mean makes
    E[log2(geo/x)] = 0 under the null by construction, which is what the gate demands."""
    if not pk: return 1.0, 1.0
    v = []
    for _ in range(NPERM):
        order = rng.permutation(len(pk))
        v.append(nse_of(r, [pk[i] for i in order])[0])
    v = np.asarray(v, float)
    return float(np.exp(np.log(np.maximum(v, 1e-12)).mean())), float(v.mean())

def per_chain(rows, maker):
    """NSE, lift, censoring, top-3 hit and residue AUC for every chain, from ONE pocket list each."""
    rng = np.random.RandomState(SEED)
    out = []
    for r in rows:
        pk = maker(r)
        J = judge(r, pk)
        v, cens = nse_of(r, pk)
        vp, vp_arith = nse_perm(r, pk, rng)
        lift = 0.0 if (v >= 1.0 and vp >= 1.0) else float(np.log2(max(vp, 1e-9) / max(v, 1e-9)))
        y = r["y"].astype(bool); p = r["p"]
        if y.any() and not y.all():
            o = np.argsort(p, kind="stable"); ranks = np.empty(len(p)); ranks[o] = np.arange(1, len(p) + 1)
            n1 = int(y.sum()); n0 = len(p) - n1
            auc = float((ranks[y].sum() - n1 * (n1 + 1) / 2) / (n1 * n0))
        else:
            auc = float("nan")
        out.append(dict(key=r["key"], n=len(p), n_site=int(y.sum()), nse=v, perm=vp, perm_arith=vp_arith, lift=lift,
                        censored=bool(cens), hit3=bool(any(j["dcc"] <= 8.0 for j in J[:3])),
                        hit1=bool(any(j["dcc"] <= 8.0 for j in J[:1])), auc=auc, npk=len(pk)))
    return out

def boot(v, b=B, seed=SEED):
    v = np.asarray(v, float); v = v[~np.isnan(v)]
    if len(v) == 0: return float("nan"), float("nan"), float("nan")
    rng = np.random.RandomState(seed)
    d = v[rng.randint(0, len(v), (b, len(v)))].mean(1)
    return float(v.mean()), float(np.percentile(d, 2.5)), float(np.percentile(d, 97.5))

def diff_boot(a, b_, b=B, seed=SEED):
    a = np.asarray(a, float); b_ = np.asarray(b_, float)
    a = a[~np.isnan(a)]; b_ = b_[~np.isnan(b_)]
    rng = np.random.RandomState(seed)
    d = (a[rng.randint(0, len(a), (b, len(a)))].mean(1) - b_[rng.randint(0, len(b_), (b, len(b_)))].mean(1))
    return float(a.mean() - b_.mean()), float(np.percentile(d, 2.5)), float(np.percentile(d, 97.5))

def _rerank(pk, alpha):
    """The same pockets, re-ordered by score / n**alpha. alpha=0 is the adopted summed-probability
    order, alpha=1 ranks by mean probability, alpha=0.5 sits between."""
    return sorted(pk, key=lambda q: -(q["score"] / (len(q["idx"]) ** alpha)))


def _shuffled(pk, r):
    """The adopted pockets in a chain-deterministic random order: the no-ranking-information control.
    np.array() on a list of dicts is not safe, so permute indices and index the list."""
    # NOT hash(): Python randomises string hashing per process, so the control would not reproduce.
    rng = np.random.RandomState(zlib.crc32(str(r["key"]).encode()) % (2 ** 31))
    return [pk[i] for i in rng.permutation(len(pk))]


MAKERS = {
    "stack3 adopted":   lambda r: pockets(r["p"], r["cen"], *ADOPTED),
    "stack3 rich geom": lambda r: pockets(r["p"], r["cen"], *RICH),
    # stack3 adopted ranks by SUMMED probability, which favours large pockets -- and NSE charges for
    # residues inspected. These two re-rank the SAME pockets to test whether that is the mechanism
    # behind its negative lift. Nothing else differs: same generator, same pockets, same chains.
    "rank by mean prob": lambda r: _rerank(pockets(r["p"], r["cen"], *ADOPTED), 1.0),
    "rank by prob/sqrt": lambda r: _rerank(pockets(r["p"], r["cen"], *ADOPTED), 0.5),
    "P2Rank raw":       lambda r: p2rank_pockets(r, False),
    "P2Rank rescored":  lambda r: p2rank_pockets(r, True),
    "prob top-20 blob": lambda r: top20(r),
    "random ranking":   lambda r: _shuffled(pockets(r["p"], r["cen"], *ADOPTED), r),
}

PC = {m: {p: per_chain(rows, mk) for p, rows in POP.items()} for m, mk in MAKERS.items()}
print("per-chain values computed for %d models x %d populations" % (len(MAKERS), len(POP)))

# ------------------------------------------------------------------ GATES
A = PC["stack3 adopted"]["strict114"]
pub = dict(s1=0.5000, s3=0.6930, s3_6=0.5263)
got = dict(s1=float(np.mean([c["hit1"] for c in A])), s3=float(np.mean([c["hit3"] for c in A])))
gate1 = abs(got["s1"] - pub["s1"]) < 5e-4 and abs(got["s3"] - pub["s3"]) < 5e-4
print("strict114 success@1 %.4f (pub %.4f) | @3 %.4f (pub %.4f)" % (got["s1"], pub["s1"], got["s3"], pub["s3"]))
print("GATE 1", "PASSED -- the rebuilt records reproduce Phase 327a" if gate1 else "FAILED")

bad3 = [c for m in PC for p in PC[m] for c in PC[m][p]
        if not (0 < c["nse"] <= 1.0) or (c["censored"] != (c["nse"] == 1.0))]
single = [c for c in PC["prob top-20 blob"]["strict114"] if c["npk"] == 1 and not c["censored"]]
gate3 = (len(bad3) == 0)
print("GATE 3", "PASSED -- NSE in (0,1] and censoring == (NSE==1.0) for all %d chain-model cells"
      % sum(len(PC[m][p]) for m in PC for p in PC[m]) if gate3 else "FAILED -- %d bad" % len(bad3))

rl = float(np.mean([c["lift"] for c in PC["random ranking"]["strict114"]]))
gate4 = abs(rl) < 0.05
print("random-ranking lift, with a chain bootstrap -- bias or sampling noise?")
g4rows = []
for pz in POP:
    lv = [c["lift"] for c in PC["random ranking"][pz]]
    m, lo, hi = boot(lv)
    g4rows.append(dict(pop=pz, n=len(lv), lift=m, lo=lo, hi=hi, covers0=bool(lo <= 0 <= hi)))
    print("  %-16s n=%3d  lift %+.4f [%+.4f,%+.4f]  %s"
          % (pz, len(lv), m, lo, hi, "covers 0" if lo <= 0 <= hi else "EXCLUDES 0"))
gate4 = all(r["covers0"] for r in g4rows)
print("GATE 4", "PASSED -- every population's control covers zero" if gate4
      else "FAILED -- the control is biased on: %s" % [r["pop"] for r in g4rows if not r["covers0"]])
assert gate1 and gate3, "prereg395.md section 4"

# ------------------------------------------------------------------ V1 power
print("\n=== V1  power on Phase 374's clean-vs-leaked contrast, strict cryptic ===")
cl, lk = PC["stack3 adopted"]["strict_clean37"], PC["stack3 adopted"]["strict_leaked"]
rows = []
for name, key, sign in (("top-3 success", "hit3", +1), ("residue AUC", "auc", +1), ("NSE", "nse", -1)):
    e, lo, hi = diff_boot([c[key] for c in cl], [c[key] for c in lk])
    hw = (hi - lo) / 2
    rows.append(dict(metric=name, effect=e, lo=lo, hi=hi, halfwidth=hw, power=abs(e) / hw if hw else float("nan"),
                     clears=not (lo <= 0 <= hi)))
    print("  %-14s clean %.4f  leaked %.4f  diff %+.4f [%+.4f,%+.4f]  half-width %.4f  |eff|/hw %.2f  %s"
          % (name, np.nanmean([c[key] for c in cl]), np.nanmean([c[key] for c in lk]), e, lo, hi, hw,
             abs(e) / hw if hw else float("nan"), "clears zero" if not (lo <= 0 <= hi) else "-"))
v1 = [r for r in rows if r["metric"] == "NSE"][0]
print("  V1: NSE beats top-3 (0.57)?" , v1["power"] > [r for r in rows if r["metric"] == "top-3 success"][0]["power"],
      "| beats residue AUC?", v1["power"] > [r for r in rows if r["metric"] == "residue AUC"][0]["power"])

# ------------------------------------------------------------------ V2 agreement
print("\n=== V2  agreement with top-3 ===")
from scipy.stats import spearmanr
for p in ("strict114", "testother_clean", "cv760"):
    c = PC["stack3 adopted"][p]
    rho = spearmanr([x["nse"] for x in c], [float(x["hit3"]) for x in c]).statistic
    mh = np.mean([x["nse"] for x in c if x["hit3"]]); mm = np.mean([x["nse"] for x in c if not x["hit3"]])
    print("  %-16s spearman(NSE, hit@3) %+.3f | mean NSE  hit %.4f  miss %.4f" % (p, rho, mh, mm))

# ------------------------------------------------------------------ V3 size confound
print("\n=== V3  protein size ===")
for p in ("strict114", "strict_clean37", "testother_clean", "cv760"):
    c = PC["stack3 adopted"][p]
    n = [x["n"] for x in c]
    print("  %-16s n=%3d  median length %4.0f  spearman(len, hit@3) %+.3f  spearman(len, NSE) %+.3f"
          % (p, len(c), np.median(n), spearmanr(n, [float(x["hit3"]) for x in c]).statistic,
             spearmanr(n, [x["nse"] for x in c]).statistic))
print("  (lift, which is null-normalised, should be the size-robust one:)")
for p in ("strict114", "testother_clean", "cv760"):
    c = PC["stack3 adopted"][p]
    print("    %-16s spearman(len, lift) %+.3f" % (p, spearmanr([x["n"] for x in c], [x["lift"] for x in c]).statistic))
a = [x["n"] for x in PC["stack3 adopted"]["strict_clean37"]]; b_ = [x["n"] for x in PC["stack3 adopted"]["testother_clean"]]
e, lo, hi = diff_boot(a, b_)
print("  clean-37 minus test-other median/mean length: %+.0f residues [%+.0f,%+.0f]" % (e, lo, hi))

# ------------------------------------------------------------------ V4 benchmark
print("\n=== V4  every model, NSE / lift / censoring / success@3 ===")
print("  %-18s%-17s%7s%9s%9s%8s%9s" % ("model", "population", "n", "NSE", "lift", "cens", "succ@3"))
bench = []
for m in MAKERS:
    for p in POP:
        c = PC[m][p]
        v, lo, hi = boot([x["nse"] for x in c])
        lift = float(np.mean([x["lift"] for x in c])); cens = float(np.mean([x["censored"] for x in c]))
        s3 = float(np.mean([x["hit3"] for x in c]))
        bench.append(dict(model=m, pop=p, n=len(c), nse=v, nse_lo=lo, nse_hi=hi, lift=lift, cens=cens, s3=s3))
        print("  %-18s%-17s%7d%9.4f%+9.3f%8.3f%9.4f" % (m, p, len(c), v, lift, cens, s3))

# ------------------------------------------------------- paired contrasts (same chains, same pockets)
print("\n=== Paired contrasts: NSE and success@3 move in OPPOSITE directions for the ranking ===")
def paired(a_name, b_name, pz, key):
    A = {c["key"]: c for c in PC[a_name][pz]}; Bq = {c["key"]: c for c in PC[b_name][pz]}
    ks = [k for k in A if k in Bq]
    d = np.array([A[k][key] - Bq[k][key] for k in ks], float)
    d = d[~np.isnan(d)]
    rng = np.random.RandomState(SEED)
    bs = d[rng.randint(0, len(d), (B, len(d)))].mean(1)
    return float(d.mean()), float(np.percentile(bs, 2.5)), float(np.percentile(bs, 97.5)), len(d)

pairs = [("stack3 adopted", "random ranking"), ("rank by mean prob", "stack3 adopted"),
         ("stack3 rich geom", "stack3 adopted"), ("stack3 adopted", "P2Rank rescored"),
         ("stack3 adopted", "prob top-20 blob")]
contrasts = []
for a_name, b_name in pairs:
    print("  %s  minus  %s" % (a_name, b_name))
    for pz in ("strict_clean37", "strict114", "cv760"):
        en, ln, hn, n = paired(a_name, b_name, pz, "nse")
        es, ls, hs, _ = paired(a_name, b_name, pz, "hit3")
        contrasts.append(dict(a=a_name, b=b_name, pop=pz, n=n, dnse=en, dnse_lo=ln, dnse_hi=hn,
                              ds3=es, ds3_lo=ls, ds3_hi=hs))
        print("    %-16s n=%3d  dNSE %+.4f [%+.4f,%+.4f] %-9s | dsucc@3 %+.4f [%+.4f,%+.4f] %s"
              % (pz, n, en, ln, hn, "*" if not (ln <= 0 <= hn) else "", es, ls, hs,
                 "*" if not (ls <= 0 <= hs) else ""))

json.dump(dict(contrasts=contrasts, gate4_rows=g4rows, adopted=ADOPTED, rich=RICH, nperm=NPERM, b=B,
               gates=dict(g1=bool(gate1), g3=bool(gate3), g4=bool(gate4)),
               v1=rows, benchmark=bench,
               per_chain={m: {p: PC[m][p] for p in PC[m]} for m in ("stack3 adopted",)}),
          open(sys.argv[2], "w"), indent=1)
print("\nwrote %s" % sys.argv[2])
