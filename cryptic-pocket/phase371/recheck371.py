"""Phase 371: re-check the strict-114 conclusions on the 32 homology-clean cryptic chains.
Reports only; fits nothing. Pre-registered in prereg371.md. usage: python3 recheck371.py [out.json]
"""
import json, os, sys
import numpy as np

CP = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
J = lambda p: json.load(open(os.path.join(CP, p)))
OUT = sys.argv[1] if len(sys.argv) > 1 else os.path.join(CP, "phase371/p371_recheck.json")
# Optional second argument: phase372_homology.json, which replaces the construction argument for the
# 16 CryptoBench chains with a measured mmseqs2 flag. Without it the CryptoBench 16 are all clean,
# which is what Phase 371 reported and Phase 372 then showed to be wrong for 6 of them.
MEAS = json.load(open(sys.argv[2]))["cbtest_leak"] if len(sys.argv) > 2 else None

# ---- the clean / leaked split ----------------------------------------------------------------
# these keys are upper case, and so are the benchmark-set keys in p327b and p326_rows
HOM = {k.upper(): v for k, v in J("phase277/results/phase277c_homology.json")["csb_leak"].items()}
P327 = [r for r in J("phase327/p327b.json") if r["group"] == "strict"]
assert len(P327) == 114, len(P327)

GRP, SRC = {}, {}
for r in P327:
    k = r["key"]; SRC[k] = r["source"]
    if r["source"] == "CryptoBench test":
        if MEAS is None:
            GRP[k] = "clean"                   # clean by construction, see prereg371.md
        else:
            assert k in MEAS, k
            GRP[k] = "leaked" if MEAS[k] else "clean"
    else:
        assert k.upper() in HOM, k
        GRP[k] = "leaked" if HOM[k.upper()] else "clean"
ALL = sorted(GRP)
CLEAN = [k for k in ALL if GRP[k] == "clean"]
LEAK = [k for k in ALL if GRP[k] == "leaked"]
EXP = (26, 88) if MEAS is not None else (32, 82)
if (len(CLEAN), len(LEAK)) != EXP:
    sys.exit("ABORT: clean %d / leaked %d, expected %d / %d -- the split is not what the prereg "
             "describes, refusing to report" % (len(CLEAN), len(LEAK), *EXP))
CB16 = [k for k in CLEAN if SRC[k] == "CryptoBench test"]
CSB16 = [k for k in CLEAN if SRC[k] == "benchmark set"]
print("strict 114 = %d clean + %d leaked" % (len(CLEAN), len(LEAK)))
print("  clean: %d of the CryptoBench test16 (%s) + %d benchmark chains with csb_leak False"
      % (len(CB16), "measured, Phase 372" if MEAS is not None else "by construction", len(CSB16)))

B = 10000
IDX = {}                                        # one resample matrix per group, shared by every metric
def idx(keys):
    t = tuple(keys)
    if t not in IDX:
        IDX[t] = np.random.default_rng(0).integers(0, len(keys), (B, len(keys)))
    return IDX[t]

POS = {k: i for i, k in enumerate(ALL)}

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


def row(name, vals, den=None, agg="mean", keep=None):
    la, lo_a, hi_a, _ = boot(ALL, vals, den, agg)
    lc, lo_c, hi_c, dc = boot(CLEAN, vals, den, agg)
    ll, lo_l, hi_l, dl = boot(LEAK, vals, den, agg)
    pc = boot(CLEAN, vals, den, agg)[0]; pl = boot(LEAK, vals, den, agg)[0]
    d = dc - dl; dp = pc - pl
    dlo, dhi = float(np.percentile(d, 2.5)), float(np.percentile(d, 97.5))
    half = (dhi - dlo) / 2
    if dlo > 0 or dhi < 0:
        v = "leakage-driven" if not (lo_a <= lc <= hi_a) else "differs, clean level inside the strict interval"
    elif half < 0.10:
        v = "survives"
    else:
        v = "not established"
    out = dict(name=name, strict114=la, strict114_ci=[lo_a, hi_a], clean=lc, clean_ci=[lo_c, hi_c],
               leaked=ll, leaked_ci=[lo_l, hi_l], diff=float(dp), diff_ci=[dlo, dhi],
               half_width=float(half), verdict=v)
    print("  %-30s strict %7.4f [%7.4f,%7.4f]  clean %7.4f [%7.4f,%7.4f]  leaked %7.4f  diff %+.4f [%+.4f,%+.4f]  %s"
          % (name, la, lo_a, hi_a, lc, lo_c, hi_c, ll, dp, dlo, dhi, v))
    if keep is not None: keep.append(out)
    return out

A = lambda f: np.array([f(k) for k in ALL], float)
res = {}

# ---- C1-C3, the pocket instrument ------------------------------------------------------------
POK = {r["key"]: r["pockets"] for r in P327}
P326 = {r["key"]: r for r in J("phase326/p326_rows.json") if r["group"] == "strict"}
assert set(P326) == set(GRP)

print("\nC1-C2, the pocket instrument (DCC <= 8 A):")
s3 = A(lambda k: any(q["dcc"] <= 8.0 for q in POK[k][:3]))
s1 = A(lambda k: any(q["dcc"] <= 8.0 for q in POK[k][:1]))
res["C1_success3"] = row("top-3 success", s3)
res["C2_success1"] = row("top-1 success", s1)

print("\nC3, the Phase 327 guard:")
size = A(lambda k: np.mean([q["n"] for q in POK[k][:3]]) if POK[k] else 0.0)
nsite = A(lambda k: sum(q["n_site"] for q in POK[k][:3]))
npok = A(lambda k: sum(q["n"] for q in POK[k][:3]))
p20 = A(lambda k: P326[k]["p20"])
res["C3_top3_size"] = row("mean top-3 pocket size", size)
res["C3_top3_precision"] = row("top-3 site precision", nsite, den=npok)
res["C3_p20"] = row("top-20 residue precision", p20)
res["C3_guard_holds"] = {}
for g, ks in (("strict114", ALL), ("clean", CLEAN), ("leaked", LEAK)):
    j = np.array([POS[k] for k in ks])
    res["C3_guard_holds"][g] = bool(size[j].mean() <= 25 and nsite[j].sum() / npok[j].sum() >= 0.8 * p20[j].mean())
print("  guard holds:", res["C3_guard_holds"])

# ---- C4-C7, the residue instrument -----------------------------------------------------------
print("\nC4-C7, the residue instrument:")
auc = A(lambda k: P326[k]["auc"])
aucp2 = A(lambda k: P326[k]["auc_p2r"])
res["C4_auc"] = row("residue AUC", auc)
res["C5_auc_p2rank"] = row("apo P2Rank residue AUC", aucp2)
res["C5_auc_minus_p2rank"] = row("AUC minus P2Rank, paired", auc - aucp2)
res["C6_site_p2rank"] = row("mean site P2Rank probability", A(lambda k: P326[k]["site_p2r"]))
res["C7_hit20"] = row("hit@20", A(lambda k: P326[k]["hit20"]))

# ---- C8, Phase 335 oracle headroom -----------------------------------------------------------
print("\nC8, Phase 335 oracle headroom:")
CLS = {r["key"]: r["cls"] for r in J("phase335/phase335_precheck.json")["strict"]["rows"]}
assert set(CLS) == set(GRP)
for c in ("hit", "near", "far"):
    res["C8_share_" + c] = row("share " + c, A(lambda k, c=c: CLS[k] == c))
orc = A(lambda k: CLS[k] in ("hit", "near"))
res["C8_oracle_success3"] = row("oracle top-3", orc)
res["C8_oracle_gain"] = row("oracle gain over top-3", orc - s3)
res["C8_note"] = ("near_recovered is the share of 'near' chains the oracle converts, which is 1.0 by the "
                  "construction of that class once the oracle is defined as hit-or-near, so only the class "
                  "shares and the oracle rates carry information and it is not re-estimated here")
print("  " + res["C8_note"])

# ---- C9, Phase 350 ENM openness --------------------------------------------------------------
print("\nC9, Phase 350 gate 0a, the ENM openness coordinate:")
RHO = {r["key"]: r["rho"] for r in J("phase350/phase350_gate0a.json")["rows"] if r["group"] == "strict"}
miss = sorted(set(GRP) - set(RHO))
print("  chains with no ENM rho: %d %s" % (len(miss), miss))
sub = [k for k in ALL if k in RHO]
subPOS = {k: i for i, k in enumerate(sub)}
rho = np.array([RHO[k] for k in sub], float)
_POS, ALL_, CLEAN_, LEAK_ = POS, ALL, CLEAN, LEAK
POS, ALL = subPOS, sub
CLEAN, LEAK = [k for k in CLEAN_ if k in RHO], [k for k in LEAK_ if k in RHO]
res["C9_median_rho"] = row("median ENM rho", rho, agg="median")
res["C9_median_rho"]["n"] = [len(sub), len(CLEAN), len(LEAK)]
res["C9_median_rho"]["premise_holds"] = dict(
    strict114=bool(res["C9_median_rho"]["strict114_ci"][1] < 0),
    clean=bool(res["C9_median_rho"]["clean_ci"][1] < 0),
    leaked=bool(res["C9_median_rho"]["leaked_ci"][1] < 0))
print("  anti-correlation premise holds:", res["C9_median_rho"]["premise_holds"])
POS, ALL, CLEAN, LEAK = _POS, ALL_, CLEAN_, LEAK_

# ---- the two halves of the clean 32, for the record ------------------------------------------
print("\nthe clean group split by cohort, for the record:")
res["clean_by_cohort"] = {}
for nm, vals in (("success3", s3), ("success1", s1), ("auc", auc)):
    a = boot(CB16, vals)[:3]; b = boot(CSB16, vals)[:3]
    res["clean_by_cohort"][nm] = dict(n=[len(CB16), len(CSB16)], cryptobench_clean=a[0],
                                      cryptobench_clean_ci=list(a[1:]), csb_clean16=b[0], csb_clean16_ci=list(b[1:]))
    print("  %-10s CryptoBench clean (n=%d) %.4f [%.4f, %.4f]   csb-clean (n=%d) %.4f [%.4f, %.4f]"
          % (nm, len(CB16), *a, len(CSB16), *b))

# ---- the confound control: clean vs leaked inside the benchmark cohort alone -----------------
# the clean group is half CryptoBench, a cohort that differs from the benchmark set in annotation
# convention (Phase 370: longer chains, half the positive rate, smaller sites, some multi-site).
# Comparing the 16 clean benchmark chains with the 82 leaked ones holds the cohort fixed.
hit20 = A(lambda k: P326[k]["hit20"]); far = A(lambda k: CLS[k] == "far")
print("\nconfound control, within the benchmark cohort only (16 clean vs 82 leaked; unaffected by the\n  Phase 372 measurement, which touches only CryptoBench chains):")
_ALL, _CLEAN = ALL, CLEAN
ALL, CLEAN = CSB16 + LEAK, CSB16
res["within_csb98"] = {}
for nm, vals in (("top-3 success", s3), ("top-1 success", s1), ("residue AUC", auc),
                 ("AUC minus P2Rank, paired", auc - aucp2), ("hit@20", hit20),
                 ("top-20 residue precision", p20), ("share far", far),
                 ("oracle top-3", orc)):
    res["within_csb98"][nm] = row(nm, vals)
ALL, CLEAN = _ALL, _CLEAN

# ---- C6 footnote: 0.06255 is a flag threshold, not the selection rule ------------------------
sp2 = {k: P326[k]["site_p2r"] for k in sorted(GRP)}
res["C6_threshold_breakdown"] = {g: dict(n=len(ks), mean=float(np.mean([sp2[k] for k in ks])),
                                         median=float(np.median([sp2[k] for k in ks])),
                                         share_below_0_06255=float(np.mean([sp2[k] < 0.06255 for k in ks])))
                                 for g, ks in (("strict114", sorted(GRP)), ("cryptobench_clean", CB16),
                                               ("benchmark98", [k for k in sorted(GRP) if SRC[k] == "benchmark set"]))}
print("\nC6 footnote, share of chains below the Phase 327b flag threshold 0.06255:")
for g, d in res["C6_threshold_breakdown"].items():
    print("  %-14s n=%3d  mean %.4f  median %.4f  share below %.3f" % (g, d["n"], d["mean"], d["median"], d["share_below_0_06255"]))

res["split_source"] = ("measured: phase372 mmseqs2 flags for the CryptoBench 16" if MEAS is not None
                       else "Phase 371 as reported: the CryptoBench 16 clean by construction")
res["meta"] = dict(n_clean=len(CLEAN), n_leaked=len(LEAK), clean=CLEAN, leaked=LEAK,
                   cryptobench16=CB16, csb_clean16=CSB16, bootstrap=B, seed=0,
                   out_of_scope=("the arms refuted in Phases 331-358 were scored off this machine and only "
                                 "their aggregates were kept; Phase 347's open/closed instrument is its own "
                                 "65-chain population and shares no chain with the strict 114; Phase 340's "
                                 "strict arm is the 16 CryptoBench chains only, which are already all clean"))
json.dump(res, open(OUT, "w"), indent=1)
print("\nwrote", OUT)
