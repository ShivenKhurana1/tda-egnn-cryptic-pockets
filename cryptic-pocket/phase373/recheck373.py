"""Phase 373: re-check the "test other" 166-chain instrument on its 123 homology-clean chains.
Reports only; fits nothing. Pre-registered in prereg373.md.
usage: python3 recheck373.py [out.json] [phase372_homology.json]
"""
import json, os, sys
import numpy as np

CP = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
J = lambda p: json.load(open(os.path.join(CP, p)))
OUT = sys.argv[1] if len(sys.argv) > 1 else os.path.join(CP, "phase373/p373_recheck.json")
HOMP = sys.argv[2] if len(sys.argv) > 2 else os.path.join(CP, "phase372/out/phase372_homology.json")

H = json.load(open(HOMP))
CBT = H["cbtest_leak"]                       # measured, all 182 CryptoBench test chains
# the benchmark-set keys are upper case in both p327b/p326_rows and phase277c_homology
CSB = {k.upper(): v for k, v in J("phase277/results/phase277c_homology.json")["csb_leak"].items()}
WIT = H["witness"]

P327 = J("phase327/p327b.json")
KEYS = [r["key"] for r in P327]
assert len(set(KEYS)) == len(KEYS) == 280, len(KEYS)   # the two groups share no chain
TO = [r for r in P327 if r["group"] == "test other"]
ST = [r for r in P327 if r["group"] == "strict"]
assert (len(TO), len(ST)) == (166, 114)
assert all(r["source"] == "CryptoBench test" for r in TO)

# ---- the clean / leaked split of the 166 -----------------------------------------------------
GRP = {}
for r in TO:
    k = r["key"]; assert k in CBT, k
    GRP[k] = "leaked" if CBT[k] else "clean"
ALL = sorted(GRP)
CLEAN = [k for k in ALL if GRP[k] == "clean"]
LEAK = [k for k in ALL if GRP[k] == "leaked"]
if (len(CLEAN), len(LEAK)) != (123, 43):
    sys.exit("ABORT: clean %d / leaked %d, expected 123 / 43 -- the split is not what the prereg "
             "describes, refusing to report" % (len(CLEAN), len(LEAK)))
_cbtrain = [k for k in LEAK if any(m.startswith("CBTRAIN__") for m in WIT["CBTEST__" + k])]
print("test other 166 = %d clean + %d leaked" % (len(CLEAN), len(LEAK)))
print("  of the %d leaked: %d with a CryptoBench-train witness, %d POOL-only"
      % (len(LEAK), len(_cbtrain), len(LEAK) - len(_cbtrain)))

# the strict side, screened the same way, for T10 (Phase 372's clean 26)
SGRP = {}
for r in ST:
    k = r["key"]
    if r["source"] == "CryptoBench test":
        assert k in CBT, k
        SGRP[k] = "leaked" if CBT[k] else "clean"
    else:
        assert k.upper() in CSB, k
        SGRP[k] = "leaked" if CSB[k.upper()] else "clean"
SCLEAN = sorted(k for k in SGRP if SGRP[k] == "clean")
if len(SCLEAN) != 26:
    sys.exit("ABORT: strict clean %d, expected 26 (Phase 372)" % len(SCLEAN))
print("  strict side for T10: %d clean of 114" % len(SCLEAN))

B = 10000
IDX = {}                                        # one resample matrix per group, shared by every metric
def idx(keys):
    t = tuple(keys)
    if t not in IDX:
        IDX[t] = np.random.default_rng(0).integers(0, len(keys), (B, len(keys)))
    return IDX[t]

ALL280 = sorted(KEYS)
POS = {k: i for i, k in enumerate(ALL280)}      # arrays span both groups, so T10 can cross them

def boot(keys, vals, den=None, agg="mean"):
    """Point estimate and 10,000-resample percentile interval over chains."""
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


def row(name, vals, den=None, agg="mean"):
    la, lo_a, hi_a, _ = boot(ALL, vals, den, agg)
    lc, lo_c, hi_c, dc = boot(CLEAN, vals, den, agg)
    ll, lo_l, hi_l, dl = boot(LEAK, vals, den, agg)
    d = dc - dl; dp = lc - ll
    dlo, dhi = float(np.percentile(d, 2.5)), float(np.percentile(d, 97.5))
    half = (dhi - dlo) / 2
    if dlo > 0 or dhi < 0:
        v = "leakage-driven" if not (lo_a <= lc <= hi_a) else "differs, clean level inside the published interval"
    elif half < 0.10:
        v = "survives"
    else:
        v = "not established"
    out = dict(name=name, published166=la, published166_ci=[lo_a, hi_a], clean=lc, clean_ci=[lo_c, hi_c],
               leaked=ll, leaked_ci=[lo_l, hi_l], diff=float(dp), diff_ci=[dlo, dhi],
               half_width=float(half), verdict=v)
    print("  %-30s 166 %7.4f [%7.4f,%7.4f]  clean %7.4f [%7.4f,%7.4f]  leaked %7.4f  diff %+.4f [%+.4f,%+.4f]  %s"
          % (name, la, lo_a, hi_a, lc, lo_c, hi_c, ll, dp, dlo, dhi, v))
    return out

A = lambda f: np.array([f(k) for k in ALL280], float)
res = {}

# ---- T1-T3, the pocket instrument ------------------------------------------------------------
POK = {r["key"]: r["pockets"] for r in P327}
P326 = {r["key"]: r for r in J("phase326/p326_rows.json") if r["group"] in ("test other", "strict")}
assert set(P326) == set(ALL280)

print("\nT1-T2, the pocket instrument (DCC <= 8 A):")
s3 = A(lambda k: any(q["dcc"] <= 8.0 for q in POK[k][:3]))
s1 = A(lambda k: any(q["dcc"] <= 8.0 for q in POK[k][:1]))
res["T1_success3"] = row("top-3 success", s3)
res["T2_success1"] = row("top-1 success", s1)

print("\nT3, the Phase 327 guard:")
size = A(lambda k: np.mean([q["n"] for q in POK[k][:3]]) if POK[k] else 0.0)
nsite = A(lambda k: sum(q["n_site"] for q in POK[k][:3]))
npok = A(lambda k: sum(q["n"] for q in POK[k][:3]))
p20 = A(lambda k: P326[k]["p20"])
res["T3_top3_size"] = row("mean top-3 pocket size", size)
res["T3_top3_precision"] = row("top-3 site precision", nsite, den=npok)
res["T7_p20"] = row("top-20 residue precision", p20)
res["T3_guard_holds"] = {}
for g, ks in (("published166", ALL), ("clean", CLEAN), ("leaked", LEAK)):
    j = np.array([POS[k] for k in ks])
    res["T3_guard_holds"][g] = bool(size[j].mean() <= 25 and nsite[j].sum() / npok[j].sum() >= 0.8 * p20[j].mean())
print("  guard holds:", res["T3_guard_holds"])

# ---- T4-T6, the residue instrument -----------------------------------------------------------
print("\nT4-T6, the residue instrument:")
auc = A(lambda k: P326[k]["auc"])
aucp2 = A(lambda k: P326[k]["auc_p2r"])
hit20 = A(lambda k: P326[k]["hit20"])
res["T4_auc"] = row("residue AUC", auc)
res["T5_auc_p2rank"] = row("apo P2Rank residue AUC", aucp2)
res["T5_auc_minus_p2rank"] = row("AUC minus P2Rank, paired", auc - aucp2)
res["T6_hit20"] = row("hit@20", hit20)
res["site_p2rank"] = row("mean site P2Rank probability", A(lambda k: P326[k]["site_p2r"]))

# ---- T8, Phase 335 oracle headroom -----------------------------------------------------------
print("\nT8, Phase 335 oracle headroom:")
PC = J("phase335/phase335_precheck.json")
CLS = {r["key"]: r["cls"] for r in PC["test other"]["rows"]}
CLS.update({r["key"]: r["cls"] for r in PC["strict"]["rows"]})
assert set(CLS) == set(ALL280)
for c in ("hit", "near", "far"):
    res["T8_share_" + c] = row("share " + c, A(lambda k, c=c: CLS[k] == c))
orc = A(lambda k: CLS[k] in ("hit", "near"))
res["T8_oracle_success3"] = row("oracle top-3", orc)
res["T8_oracle_gain"] = row("oracle gain over top-3", orc - s3)

# ---- T9, Phase 350 ENM openness --------------------------------------------------------------
print("\nT9, Phase 350 gate 0a, the ENM openness coordinate:")
RHO = {r["key"]: r["rho"] for r in J("phase350/phase350_gate0a.json")["rows"]
       if r["group"] in ("test other", "strict")}
miss = sorted(set(GRP) - set(RHO))
print("  test-other chains with no ENM rho: %d %s" % (len(miss), miss))
rho = A(lambda k: RHO.get(k, np.nan))
_ALL, _CLEAN, _LEAK = ALL, CLEAN, LEAK
ALL = [k for k in _ALL if k in RHO]
CLEAN = [k for k in _CLEAN if k in RHO]
LEAK = [k for k in _LEAK if k in RHO]
res["T9_median_rho"] = row("median ENM rho", rho, agg="median")
res["T9_median_rho"]["n"] = [len(ALL), len(CLEAN), len(LEAK)]
res["T9_median_rho"]["premise_holds"] = dict(
    published166=bool(res["T9_median_rho"]["published166_ci"][1] < 0),
    clean=bool(res["T9_median_rho"]["clean_ci"][1] < 0),
    leaked=bool(res["T9_median_rho"]["leaked_ci"][1] < 0))
print("  anti-correlation premise holds:", res["T9_median_rho"]["premise_holds"])
ALL, CLEAN, LEAK = _ALL, _CLEAN, _LEAK

# ---- T10, the Phase 360/361 comparator claim, both sides screened the same way ---------------
# Phases 360/361 take the strict-vs-test-other gap as a fact about crypticity. Phase 370 showed one
# cohort gap to be homology instead. Here both sides are the homology-clean subset: 123 vs 26.
print("\nT10, the comparator claim on clean chains only (clean 123 vs Phase 372's clean 26):")
res["T10_comparator"] = {}
for nm, vals in (("top-3 success", s3), ("top-1 success", s1), ("residue AUC", auc),
                 ("AUC minus P2Rank, paired", auc - aucp2), ("hit@20", hit20),
                 ("top-20 residue precision", p20), ("share far", A(lambda k: CLS[k] == "far")),
                 ("oracle top-3", orc)):
    ga, _, _, da = boot(CLEAN, vals)
    gb, _, _, db = boot(SCLEAN, vals)
    pa, loa, hia, _ = boot(CLEAN, vals); pb, lob, hib, _ = boot(SCLEAN, vals)
    d = da - db
    dlo, dhi = float(np.percentile(d, 2.5)), float(np.percentile(d, 97.5))
    v = "gap survives" if (dlo > 0 or dhi < 0) else "gap not established"
    res["T10_comparator"][nm] = dict(clean_test_other=pa, clean_test_other_ci=[loa, hia],
                                     clean_strict=pb, clean_strict_ci=[lob, hib],
                                     gap=float(pa - pb), gap_ci=[dlo, dhi],
                                     half_width=float((dhi - dlo) / 2), verdict=v,
                                     n=[len(CLEAN), len(SCLEAN)])
    print("  %-26s clean test-other %7.4f [%7.4f,%7.4f]  clean strict %7.4f  gap %+.4f [%+.4f,%+.4f]  %s"
          % (nm, pa, loa, hia, pb, pa - pb, dlo, dhi, v))

# the same gap as published, both sides unscreened, for the comparison
print("\n  the same gaps as published (166 vs 114, neither screened):")
res["T10_published_gap"] = {}
for nm, vals in (("top-3 success", s3), ("top-1 success", s1), ("residue AUC", auc)):
    _, _, _, da = boot(ALL, vals); _, _, _, db = boot(sorted(SGRP), vals)
    pa = boot(ALL, vals)[0]; pb = boot(sorted(SGRP), vals)[0]
    d = da - db
    res["T10_published_gap"][nm] = dict(test_other166=pa, strict114=pb, gap=float(pa - pb),
                                        gap_ci=[float(np.percentile(d, 2.5)), float(np.percentile(d, 97.5))])
    print("    %-26s %7.4f vs %7.4f  gap %+.4f [%+.4f,%+.4f]" % (nm, pa, pb, pa - pb,
          *res["T10_published_gap"][nm]["gap_ci"]))

# ---- supplementary: raw counts, the oracle definition, and a covariate confound check -------
import collections
PC335 = PC
res["class_counts"] = {}
# "pool ceiling" here is a RE-CENTRING ceiling: the Phase 335 classes are defined on the top 3 pockets.
# Phase 379 measures the candidate pool's own ceiling separately.
print("\nraw Phase 335 classes and the pool ceiling:")
for nm, ks in (("published166", ALL), ("clean123", CLEAN), ("leaked43", LEAK)):
    c = collections.Counter(CLS[k] for k in ks); n = len(ks)
    res["class_counts"][nm] = dict(n=n, hit=c["hit"], near=c["near"], far=c["far"],
                                   pool_ceiling=(c["hit"] + c["near"]) / n)
    print("  %-13s n=%3d  hit %3d  near %2d  far %2d  pool ceiling %.4f"
          % (nm, n, c["hit"], c["near"], c["far"], res["class_counts"][nm]["pool_ceiling"]))

# Phase 335's published oracle is NOT hit-or-near: it applies a measured near_recovered (the share of
# the near set an oracle can actually bring under 8 A) -- 0.933 on test other, 0.737 on strict. That
# rate is not stored per chain, so the clean subset's true oracle cannot be measured from local data.
# What T8 reports above is the pool ceiling, hit-or-near, which is an upper bound on it.
NR = PC335["test other"]["near_recovered"]; NRS = PC335["strict"]["near_recovered"]
res["T8_oracle_definition"] = dict(
    note=("T8's 'oracle top-3' above is the pool ceiling (hit-or-near). Phase 335's published oracle "
          "applies a measured near_recovered -- 0.933 test other, 0.737 strict -- which is not stored "
          "per chain, so the clean subset's oracle cannot be measured here, only bounded above and "
          "estimated by carrying the group's published recovery rate across."),
    near_recovered_test_other=NR, near_recovered_strict=NRS,
    published_oracle_166=PC335["test other"]["oracle_success3"],
    published_oracle_strict114=PC335["strict"]["oracle_success3"])
for nm, ks, r in (("published166", ALL, NR), ("clean123", CLEAN, NR), ("leaked43", LEAK, NR),
                  ("strict_clean26", SCLEAN, NRS)):
    c = collections.Counter(CLS[k] for k in ks); n = len(ks)
    res["T8_oracle_definition"]["estimate_" + nm] = (c["hit"] + r * c["near"]) / n
print("  oracle carrying the published near_recovered across: 166 %.4f  clean123 %.4f  leaked43 %.4f  strict clean26 %.4f"
      % tuple(res["T8_oracle_definition"]["estimate_" + k] for k in
              ("published166", "clean123", "leaked43", "strict_clean26")))

# Phase 370's covariates, which explained one cohort gap. If the clean and leaked halves of this
# instrument match on them, the near-null differences above are not a covariate artifact.
print("\nconfound check, clean 123 vs leaked 43 on the Phase 370 covariates:")
res["confound_covariates"] = {}
for nm, f in (("chain length", lambda k: P326[k]["n"]),
              ("labelled site size", lambda k: P326[k]["n_site"]),
              ("positive rate", lambda k: P326[k]["n_site"] / P326[k]["n"])):
    v = A(f)
    pa, loa, hia, da = boot(CLEAN, v); pb, lob, hib, db = boot(LEAK, v)
    d = da - db
    res["confound_covariates"][nm] = dict(clean=pa, leaked=pb, diff=float(pa - pb),
                                          diff_ci=[float(np.percentile(d, 2.5)), float(np.percentile(d, 97.5))])
    print("  %-19s clean %9.4f  leaked %9.4f  diff %+9.4f [%+.4f,%+.4f]"
          % (nm, pa, pb, pa - pb, *res["confound_covariates"][nm]["diff_ci"]))

res["raw_counts"] = {nm: dict(success3=int(sum(s3[POS[k]] for k in ks)),
                              success1=int(sum(s1[POS[k]] for k in ks)), n=len(ks))
                     for nm, ks in (("published166", ALL), ("clean123", CLEAN), ("leaked43", LEAK),
                                    ("strict_clean26", SCLEAN))}
print("  raw: " + "  ".join("%s %d/%d @3" % (k, v["success3"], v["n"]) for k, v in res["raw_counts"].items()))

res["meta"] = dict(n_clean=len(CLEAN), n_leaked=len(LEAK), clean=CLEAN, leaked=LEAK,
                   leaked_with_cbtrain_witness=_cbtrain, strict_clean26=SCLEAN,
                   bootstrap=B, seed=0, split_source="phase372 mmseqs2 cbtest_leak, measured",
                   pool_caveat=("both Phase 277c and Phase 372 screen against 7,339 pool chains while "
                                "phase266b-pretrain-3b-clean.log records training on 7,004; up to 335 "
                                "chains' worth of flags may be false positives, and %d of the %d leaked "
                                "test-other chains rest on a POOL witness alone. False positives dilute "
                                "the leaked group, so the measured effects are conservative."
                                % (len(LEAK) - len(_cbtrain), len(LEAK))),
                   out_of_scope=("Phase 342's retrieval-alone AUC (0.806 test other, 0.717 strict) is the "
                                 "most homology-dependent number in the repo but only its aggregates were "
                                 "kept, so it cannot be re-split here; the 760 CV chains are CryptoBench "
                                 "train and are leaked against the fine-tuning set by definition."))
json.dump(res, open(OUT, "w"), indent=1)
print("\nwrote", OUT)
