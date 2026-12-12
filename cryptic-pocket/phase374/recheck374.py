"""Phase 374: recompute Phase 371 (strict 114) and Phase 373 (test other 166) on a given set of
homology flags, so the corrected-pool screen can be read against the published ones. Reports only;
fits nothing. Written and committed before the kernel returned, so no split size is baked in: pass the
sizes the kernel itself reports and the script asserts them.

usage: python3 recheck374.py FLAGS.json OUT.json [--expect strict_clean,strict_leaked,to_clean,to_leaked]
"""
import collections, json, os, sys
import numpy as np

CP = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
J = lambda p: json.load(open(os.path.join(CP, p)))
FLAGS = json.load(open(sys.argv[1]))
OUT = sys.argv[2]
EXPECT = None
if "--expect" in sys.argv:
    EXPECT = tuple(int(x) for x in sys.argv[sys.argv.index("--expect") + 1].split(","))

CBT = FLAGS["cbtest_leak"]
CSB = {k.upper(): v for k, v in FLAGS["csb_leak"].items()}   # benchmark keys are upper case downstream

P327 = J("phase327/p327b.json")
KEYS = [r["key"] for r in P327]
assert len(set(KEYS)) == len(KEYS) == 280
ALL280 = sorted(KEYS)
POS = {k: i for i, k in enumerate(ALL280)}
GROUP = {r["key"]: r["group"] for r in P327}
SRC = {r["key"]: r["source"] for r in P327}

def leaked(k):
    if SRC[k] == "CryptoBench test":
        assert k in CBT, k
        return bool(CBT[k])
    assert k.upper() in CSB, k
    return bool(CSB[k.upper()])

GRP = {k: ("leaked" if leaked(k) else "clean") for k in ALL280}
ST = sorted(k for k in ALL280 if GROUP[k] == "strict")
TO = sorted(k for k in ALL280 if GROUP[k] == "test other")
SPLIT = {}
for nm, ks in (("strict114", ST), ("test_other166", TO)):
    c = [k for k in ks if GRP[k] == "clean"]; l = [k for k in ks if GRP[k] == "leaked"]
    SPLIT[nm] = dict(n=len(ks), n_clean=len(c), n_leaked=len(l), clean=c, leaked=l)
    print("%-14s %3d = %3d clean + %3d leaked" % (nm, len(ks), len(c), len(l)))
if EXPECT is not None:
    got = (SPLIT["strict114"]["n_clean"], SPLIT["strict114"]["n_leaked"],
           SPLIT["test_other166"]["n_clean"], SPLIT["test_other166"]["n_leaked"])
    if got != EXPECT:
        sys.exit("ABORT: split %s, expected %s -- refusing to report" % (got, EXPECT))
    print("split matches --expect")

B = 10000
IDX = {}
def idx(keys):
    t = tuple(keys)
    if t not in IDX:
        IDX[t] = np.random.default_rng(0).integers(0, len(keys), (B, len(keys)))
    return IDX[t]

def boot(keys, vals, den=None, agg="mean"):
    j = np.array([POS[k] for k in keys]); v = vals[j]; ix = idx(keys)
    if den is not None:
        d = den[j]
        pt = v.sum() / max(d.sum(), 1e-12)
        draws = v[ix].sum(1) / np.maximum(d[ix].sum(1), 1e-12)
    elif agg == "median":
        pt = np.median(v); draws = np.median(v[ix], axis=1)
    else:
        pt = v.mean(); draws = v[ix].mean(1)
    return float(pt), float(np.percentile(draws, 2.5)), float(np.percentile(draws, 97.5)), draws

# ---- the metrics, over all 280 chains so any subset can be read off them ----------------------
POK = {r["key"]: r["pockets"] for r in P327}
P326 = {r["key"]: r for r in J("phase326/p326_rows.json") if r["group"] in ("strict", "test other")}
assert set(P326) == set(ALL280)
PC = J("phase335/phase335_precheck.json")
CLS = {r["key"]: r["cls"] for r in PC["strict"]["rows"]}
CLS.update({r["key"]: r["cls"] for r in PC["test other"]["rows"]})
assert set(CLS) == set(ALL280)
RHO = {r["key"]: r["rho"] for r in J("phase350/phase350_gate0a.json")["rows"]
       if r["group"] in ("strict", "test other")}

A = lambda f: np.array([f(k) for k in ALL280], float)
s3 = A(lambda k: any(q["dcc"] <= 8.0 for q in POK[k][:3]))
s1 = A(lambda k: any(q["dcc"] <= 8.0 for q in POK[k][:1]))
size = A(lambda k: np.mean([q["n"] for q in POK[k][:3]]) if POK[k] else 0.0)
nsite = A(lambda k: sum(q["n_site"] for q in POK[k][:3]))
npok = A(lambda k: sum(q["n"] for q in POK[k][:3]))
p20 = A(lambda k: P326[k]["p20"])
auc = A(lambda k: P326[k]["auc"])
aucp2 = A(lambda k: P326[k]["auc_p2r"])
hit20 = A(lambda k: P326[k]["hit20"])
far = A(lambda k: CLS[k] == "far")
orc = A(lambda k: CLS[k] in ("hit", "near"))
rho = A(lambda k: RHO.get(k, np.nan))

METRICS = [("top-3 success", s3, None, "mean"), ("top-1 success", s1, None, "mean"),
           ("residue AUC", auc, None, "mean"), ("AUC minus P2Rank, paired", auc - aucp2, None, "mean"),
           ("hit@20", hit20, None, "mean"), ("top-20 residue precision", p20, None, "mean"),
           ("mean top-3 pocket size", size, None, "mean"), ("top-3 site precision", nsite, npok, "mean"),
           ("share far", far, None, "mean"), ("pool ceiling (hit-or-near)", orc, None, "mean")]
# "pool ceiling" is a misnomer kept for continuity with the published JSONs: Phase 335's classes are
# defined on the top 3 pockets, so hit-or-near is a RE-CENTRING ceiling. Phase 379 measures the pool's
# own ceiling (a pocket centre within 8 A anywhere in the pool) and finds it equal to success@3.

res = dict(split=SPLIT, flags_file=os.path.abspath(sys.argv[1]), bootstrap=B, seed=0)

for nm, ks in (("strict114", ST), ("test_other166", TO)):
    cl, lk = SPLIT[nm]["clean"], SPLIT[nm]["leaked"]
    print("\n=== %s: clean %d vs leaked %d ===" % (nm, len(cl), len(lk)))
    res[nm] = {}
    for mn, vals, den, agg in METRICS:
        pa, loa, hia, _ = boot(ks, vals, den, agg)
        pc, loc, hic, dc = boot(cl, vals, den, agg)
        pl, lol, hil, dl = boot(lk, vals, den, agg) if lk else (float("nan"),) * 3 + (None,)
        if lk:
            d = dc - dl
            dlo, dhi = float(np.percentile(d, 2.5)), float(np.percentile(d, 97.5))
            half = (dhi - dlo) / 2
            v = ("leakage-driven" if not (loa <= pc <= hia) else "differs, clean level inside the published interval") \
                if (dlo > 0 or dhi < 0) else ("survives" if half < 0.10 else "not established")
        else:
            dlo = dhi = half = float("nan"); v = "no leaked chains left"
        res[nm][mn] = dict(published=pa, published_ci=[loa, hia], clean=pc, clean_ci=[loc, hic],
                           leaked=pl, leaked_ci=[lol, hil], diff=float(pc - pl), diff_ci=[dlo, dhi],
                           half_width=float(half), verdict=v)
        print("  %-27s pub %7.4f [%7.4f,%7.4f]  clean %7.4f [%7.4f,%7.4f]  leaked %7.4f  diff %+.4f [%+.4f,%+.4f]  %s"
              % (mn, pa, loa, hia, pc, loc, hic, pl, pc - pl, dlo, dhi, v))
    # the Phase 327 guard and the Phase 350 premise, per group
    res[nm]["guard_holds"] = {}
    for g, kk in (("published", ks), ("clean", cl), ("leaked", lk)):
        if not kk: continue
        j = np.array([POS[k] for k in kk])
        res[nm]["guard_holds"][g] = bool(size[j].mean() <= 25 and nsite[j].sum() / npok[j].sum() >= 0.8 * p20[j].mean())
    sub = [k for k in ks if k in RHO]; subc = [k for k in cl if k in RHO]; subl = [k for k in lk if k in RHO]
    res[nm]["median_rho"] = dict(n=[len(sub), len(subc), len(subl)],
                                 published=boot(sub, rho, agg="median")[:3],
                                 clean=boot(subc, rho, agg="median")[:3],
                                 leaked=(boot(subl, rho, agg="median")[:3] if subl else None))
    res[nm]["median_rho"]["premise_holds"] = dict(
        published=bool(res[nm]["median_rho"]["published"][2] < 0),
        clean=bool(res[nm]["median_rho"]["clean"][2] < 0),
        leaked=(bool(res[nm]["median_rho"]["leaked"][2] < 0) if subl else None))
    res[nm]["classes"] = {g: dict(collections.Counter(CLS[k] for k in kk))
                          for g, kk in (("published", ks), ("clean", cl), ("leaked", lk)) if kk}
    res[nm]["raw_success3"] = {g: [int(sum(s3[POS[k]] for k in kk)), len(kk)]
                               for g, kk in (("published", ks), ("clean", cl), ("leaked", lk)) if kk}
    print("  guard:", res[nm]["guard_holds"], " ENM premise:", res[nm]["median_rho"]["premise_holds"])
    print("  classes:", res[nm]["classes"], " raw @3:", res[nm]["raw_success3"])

# ---- the cryptic-minus-general gap, both sides screened the same way --------------------------
print("\n=== the cryptic-minus-general gap on clean chains (Phase 373 T10) ===")
res["gap_clean"] = {}
cs, ct = SPLIT["strict114"]["clean"], SPLIT["test_other166"]["clean"]
for mn, vals, den, agg in METRICS:
    pa, loa, hia, da = boot(ct, vals, den, agg)
    pb, lob, hib, db = boot(cs, vals, den, agg)
    d = da - db
    dlo, dhi = float(np.percentile(d, 2.5)), float(np.percentile(d, 97.5))
    res["gap_clean"][mn] = dict(clean_test_other=pa, clean_test_other_ci=[loa, hia], clean_strict=pb,
                                clean_strict_ci=[lob, hib], gap=float(pa - pb), gap_ci=[dlo, dhi],
                                n=[len(ct), len(cs)],
                                verdict="gap survives" if (dlo > 0 or dhi < 0) else "gap not established")
    print("  %-27s clean test-other %7.4f  clean strict %7.4f  gap %+.4f [%+.4f,%+.4f]  %s"
          % (mn, pa, pb, pa - pb, dlo, dhi, res["gap_clean"][mn]["verdict"]))

json.dump(res, open(OUT, "w"), indent=1)
print("\nwrote", OUT)
