"""Phase 375: re-read every remaining repository conclusion that rests on the superseded homology flags.

Re-read only: every number comes from per-chain artifacts already on disk; nothing is fitted and no
kernel is run. Each site first reproduces its published figure with the old flags (the gate), then the
corrected split is reported. Pre-registered in prereg375.md.

usage: python3 -I audit375.py [out.json]
"""
import csv, json, os, sys
import numpy as np
from scipy.stats import mannwhitneyu
from sklearn.metrics import average_precision_score, roc_auc_score

CP = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
J = lambda p: json.load(open(os.path.join(CP, p)))
OUT = sys.argv[1] if len(sys.argv) > 1 else os.path.join(CP, "phase375/p375_audit.json")

OLD = J("phase277/results/phase277c_homology.json")["csb_leak"]        # the superseded flags
NEW = J("phase374/out/phase374_homology.json")["csb_leak"]             # Phase 374, authoritative
NEWCB = J("phase374/out/phase374_homology.json")["cbtest_leak"]
assert set(OLD) == set(NEW) and len(NEW) == 98
flip = sorted(k for k in OLD if OLD[k] and not NEW[k])
assert not any(NEW[k] and not OLD[k] for k in NEW), "a chain got more leaked on a smaller pool"
print("benchmark flags: %d leaked -> %d leaked, %d flipped clean" % (sum(OLD.values()), sum(NEW.values()), len(flip)))
print("  flipped:", flip)

B = 10000
RNG = lambda: np.random.default_rng(0)
res = dict(flipped_benchmark=flip, n_old_leaked=sum(OLD.values()), n_new_leaked=sum(NEW.values()))


def ci(v, agg=np.mean):
    v = np.asarray(v, float); ix = RNG().integers(0, len(v), (B, len(v)))
    d = agg(v[ix], axis=1)
    return float(agg(v)), float(np.percentile(d, 2.5)), float(np.percentile(d, 97.5))


def two(a, b):
    """clean, leaked and the difference, groups resampled independently."""
    a = np.asarray(a, float); b = np.asarray(b, float)
    r = RNG()
    da = a[r.integers(0, len(a), (B, len(a)))].mean(1)
    db = b[r.integers(0, len(b), (B, len(b)))].mean(1)
    d = da - db
    return (float(a.mean()), float(b.mean()), float(a.mean() - b.mean()),
            float(np.percentile(d, 2.5)), float(np.percentile(d, 97.5)))


def verdict(clean, all_lo, all_hi, dlo, dhi):
    if dlo > 0 or dhi < 0:
        return "leakage-driven" if not (all_lo <= clean <= all_hi) else "differs, clean level inside the published interval"
    return "survives" if (dhi - dlo) / 2 < 0.10 else "not established"


# ---- A1: Phase 277d protein-level PR/ROC on csb98, 8 seeds -----------------------------------
print("\nA1  Phase 277d, protein-level csb98 (phase277_csb_protein_per_seed.csv)")
rows = list(csv.DictReader(open(os.path.join(CP, "phase277/results/phase277_csb_protein_per_seed.csv"))))
assert len(rows) == 784, len(rows)
for r in rows:
    r["pr"] = float(r["pr"]); r["roc"] = float(r["roc"]); r["seed"] = int(r["seed"])
seeds = sorted({r["seed"] for r in rows})
# gate: the csv's own clean flag must agree with the old flag file
bad = [r["key"] for r in rows if (r["clean"] == "True") != (not OLD[r["key"]])]
print("    GATE, csv clean flag against the superseded flag file: %d disagreeing rows" % len(bad))
if bad:
    sys.exit("ABORT: the csv does not carry the flags it was built with -- refusing to re-read it")
res["A1"] = {}
for metric in ("roc", "pr"):
    per_seed = {}
    for nm, keep in (("all", lambda k: True), ("clean_old", lambda k: not OLD[k]), ("clean_new", lambda k: not NEW[k]),
                     ("leaked_new", lambda k: NEW[k])):
        vals = [np.mean([r[metric] for r in rows if r["seed"] == s and keep(r["key"])]) for s in seeds]
        per_seed[nm] = dict(seed_mean=float(np.mean(vals)), seed_sd=float(np.std(vals, ddof=1)),
                            n_chains=len({r["key"] for r in rows if keep(r["key"])}))
    # chain-level bootstrap on the 8-seed mean per chain
    bychain = {}
    for r in rows:
        bychain.setdefault(r["key"], []).append(r[metric])
    cm = {k: float(np.mean(v)) for k, v in bychain.items()}
    a = [cm[k] for k in cm]; cl = [cm[k] for k in cm if not NEW[k]]; lk = [cm[k] for k in cm if NEW[k]]
    pa, alo, ahi = ci(a)
    c, l, d, dlo, dhi = two(cl, lk)
    per_seed["chain_bootstrap"] = dict(all=pa, all_ci=[alo, ahi], clean=c, leaked=l, diff=d, diff_ci=[dlo, dhi],
                                       verdict=verdict(c, alo, ahi, dlo, dhi))
    res["A1"][metric] = per_seed
    print("    %-4s seed-mean  all %.4f (n=%d)  clean_old %.4f (n=%d)  clean_new %.4f (n=%d)  leaked_new %.4f (n=%d)"
          % (metric, per_seed["all"]["seed_mean"], per_seed["all"]["n_chains"],
             per_seed["clean_old"]["seed_mean"], per_seed["clean_old"]["n_chains"],
             per_seed["clean_new"]["seed_mean"], per_seed["clean_new"]["n_chains"],
             per_seed["leaked_new"]["seed_mean"], per_seed["leaked_new"]["n_chains"]))
    print("         chain bootstrap  all %.4f [%.4f,%.4f]  clean %.4f  leaked %.4f  diff %+.4f [%+.4f,%+.4f]  %s"
          % (pa, alo, ahi, c, l, d, dlo, dhi, per_seed["chain_bootstrap"]["verdict"]))

# ---- A2: Phase 369, pooled and per-protein over any subset -----------------------------------
print("\nA2  Phase 369, csb98 residue predictions (p369_csb98.json)")
P369 = J("phase369/p369_csb98.json")
CH = {k: v for k, v in P369["chains"].items() if v.get("auc") is not None}
UP = {k.upper(): k for k in CH}
assert len(CH) == 98
def sub(keep):
    ks = [UP[k] for k in sorted(NEW) if keep(k) and k in UP]
    y = np.concatenate([np.asarray(CH[k]["y"], float).ravel() for k in ks])
    p = np.concatenate([np.asarray(CH[k]["p"], float).ravel() for k in ks])
    return ks, y, p
res["A2"] = dict(published_pooled_roc=P369.get("pooled_roc"), published_per_protein_roc=P369.get("per_protein_roc"),
                 published_per_protein_ci=P369.get("per_protein_ci"))
_, y0, p0 = sub(lambda k: True)
g_pool = float(roc_auc_score(y0, p0)); g_prot = float(np.mean([CH[k]["auc"] for k in CH]))
print("    GATE, reproducing the published figures: pooled ROC %.4f (stored %.4f)  per-protein %.4f (stored %.4f)"
      % (g_pool, P369.get("pooled_roc", float("nan")), g_prot, P369.get("per_protein_roc", float("nan"))))
ok = abs(g_pool - P369["pooled_roc"]) < 5e-4 and abs(g_prot - P369["per_protein_roc"]) < 5e-4
print("    GATE:", "PASSED" if ok else "FAILED")
res["A2"]["gate_passed"] = bool(ok)
if not ok:
    sys.exit("ABORT: cannot reproduce Phase 369's stored figures -- refusing to re-read it")
for nm, keep in (("all", lambda k: True), ("clean_old", lambda k: not OLD[k]),
                 ("clean_new", lambda k: not NEW[k]), ("leaked_new", lambda k: NEW[k])):
    ks, y, p = sub(keep)
    pp = [CH[k]["auc"] for k in ks]
    mean, lo, hi = ci(pp)
    res["A2"][nm] = dict(n=len(ks), pooled_roc=float(roc_auc_score(y, p)), pooled_pr=float(average_precision_score(y, p)),
                         per_protein_roc=mean, per_protein_ci=[lo, hi], n_res=int(len(y)), n_pos=int(y.sum()))
    print("    %-11s n=%2d  pooled ROC %.4f  pooled PR %.4f  per-protein %.4f [%.4f, %.4f]"
          % (nm, len(ks), res["A2"][nm]["pooled_roc"], res["A2"][nm]["pooled_pr"], mean, lo, hi))
cl = [CH[UP[k]]["auc"] for k in NEW if not NEW[k] and k in UP]
lk = [CH[UP[k]]["auc"] for k in NEW if NEW[k] and k in UP]
c, l, d, dlo, dhi = two(cl, lk)
res["A2"]["difference"] = dict(clean=c, leaked=l, diff=d, diff_ci=[dlo, dhi],
                               mw_p=float(mannwhitneyu(cl, lk, alternative="two-sided").pvalue),
                               verdict=verdict(c, *res["A2"]["all"]["per_protein_ci"], dlo, dhi))
print("    clean vs leaked, per-protein: %+.4f [%+.4f, %+.4f]  MW p=%.4f  %s"
      % (d, dlo, dhi, res["A2"]["difference"]["mw_p"], res["A2"]["difference"]["verdict"]))

# ---- A3: Phase 326's clean-vs-leaked benchmark comparison ------------------------------------
print("\nA3  Phase 326 failure analysis, benchmark-set clean vs leaked (p326_rows.json)")
P326 = {r["key"]: r for r in J("phase326/p326_rows.json") if r["group"] == "strict"}
BEN = [k for k in P326 if P326[k]["source"] == "benchmark set"]
assert len(BEN) == 98
gate_old = [P326[k]["clean"] == (not OLD[k]) for k in BEN]
print("    GATE, the stored clean field against the superseded flags: %d/%d agree" % (sum(gate_old), len(BEN)))
if not all(gate_old):
    sys.exit("ABORT: p326_rows.json's clean field is not the Phase 277c flags -- refusing to re-read it")
res["A3"] = {}
for nm, f in (("old", OLD), ("new", NEW)):
    cl = [P326[k]["auc"] for k in BEN if not f[k]]; lk = [P326[k]["auc"] for k in BEN if f[k]]
    c, l, d, dlo, dhi = two(cl, lk)
    res["A3"][nm] = dict(n_clean=len(cl), n_leaked=len(lk), clean=c, leaked=l, diff=d, diff_ci=[dlo, dhi],
                         mw_p=float(mannwhitneyu(cl, lk, alternative="two-sided").pvalue))
    print("    %s flags: clean %.4f (n=%d) vs leaked %.4f (n=%d)  diff %+.4f [%+.4f, %+.4f]  MW p=%.4g"
          % (nm, c, len(cl), l, len(lk), d, dlo, dhi, res["A3"][nm]["mw_p"]))

# ---- A4: Phase 370d, the adjusted homology effect --------------------------------------------
print("\nA4  Phase 370d, homology adjusted for label density, chain length and crypticity severity")
BENCH = {"%s_%s" % (r["apo"].lower(), r["apo_chain"]): r
         for r in J("phase276/cryptic_benchmark.json") if r["label"] == "cryptic"}
res["A4"] = dict(published=J("phase370/p370_model.json"))
for nm, f in (("old", OLD), ("new", NEW)):
    rows_m = []
    for k, v in CH.items():
        # p369 keys are like 1gou_A: the flag files upper-case the whole key, the benchmark file
        # lower-cases only the PDB id, so the two lookups need different spellings of the same chain
        if k.upper() not in f or k not in BENCH:
            continue
        rows_m.append((v["auc"], 1.0 if f[k.upper()] else 0.0, v["n_pos"] / v["n_res"],
                       np.log(v["n_res"]), float(BENCH[k]["apo_voxels"])))
    A = np.array(rows_m, float)
    y = A[:, 0]
    X = np.column_stack([np.ones(len(A)), A[:, 1], A[:, 2], A[:, 3], A[:, 4]])
    names = ["intercept", "has training homolog", "positive rate", "log(chain length)", "apo_voxels"]
    beta, *_ = np.linalg.lstsq(X, y, rcond=None)
    r370 = np.random.default_rng(370); bb = []
    for _ in range(20000):
        i = r370.integers(0, len(A), len(A))
        if len(np.unique(X[i][:, 1])) < 2:
            continue
        b, *_ = np.linalg.lstsq(X[i], y[i], rcond=None); bb.append(b)
    bb = np.array(bb)
    jh = names.index("has training homolog")
    lo, hi = np.percentile(bb[:, jh], [2.5, 97.5])
    res["A4"][nm] = dict(n=len(A), n_homolog=int(A[:, 1].sum()), beta={names[j]: float(beta[j]) for j in range(len(names))},
                         homolog_effect=float(beta[jh]), homolog_ci=[float(lo), float(hi)],
                         survives=bool(not (lo < 0 < hi)))
    print("    %s flags (n=%d, %d with a homolog): adjusted effect %+.4f [%+.4f, %+.4f] -> %s"
          % (nm, len(A), int(A[:, 1].sum()), beta[jh], lo, hi, "survives" if not (lo < 0 < hi) else "does NOT survive"))

# ---- A5: the stale clean field, and a corrected sidecar --------------------------------------
print("\nA5  the stale clean field in p326_rows.json")
wrong = [k for k in BEN if P326[k]["clean"] != (not NEW[k])]
res["A5"] = dict(n_benchmark_rows=len(BEN), n_now_wrong=len(wrong), now_wrong=sorted(wrong),
                 note=("the stored clean field is the Phase 277c flag and is superseded for these rows; "
                       "phase375/corrected_clean_flags.json carries the Phase 374 value for every chain "
                       "of all three instruments, including the CryptoBench chains the field left as null"))
print("    %d of %d benchmark rows now carry the wrong value: %s" % (len(wrong), len(BEN), sorted(wrong)))

SIDE = {}
for r in J("phase327/p327b.json"):
    k = r["key"]
    SIDE[k] = dict(group=r["group"], source=r["source"],
                   clean=(not NEWCB[k]) if r["source"] == "CryptoBench test" else (not NEW[k.upper()]))
json.dump(dict(note=("Phase 374 homology flags, keyed as phase326/p326_rows.json and phase327/p327b.json "
                     "key their rows. clean=True means no >=30% identity homolog in CryptoBench train or "
                     "the 7,004-chain pool the shipped checkpoints trained on. Supersedes the clean field "
                     "stored in p326_rows.json and the null clean field in p327b.json."),
                source="phase374/out/phase374_homology.json", rows=SIDE),
          open(os.path.join(CP, "phase375/corrected_clean_flags.json"), "w"), indent=1)
print("    wrote phase375/corrected_clean_flags.json (%d chains)" % len(SIDE))

# ---- B: what cannot be re-read here ----------------------------------------------------------
res["not_reread"] = {
    "B1_phase277d_pooled": ("phase277_csb_pooled_per_seed.csv reports pooled residue metrics over the clean "
                            "subset; recomputing them needs Phase 277d's residue predictions, which are not "
                            "on this machine. Its protein-level counterpart is re-read above as A1."),
    "B2_phase311_summary": ("phase311_summary.json stores csb_cryptic_clean and pocketminer_clean as "
                            "aggregates; Phase 311's predictions are not on this machine."),
    "B3_pm_leak": ("the PocketMiner flags, 35 chains, 29 leaked / 6 clean, come from the same Phase 277c "
                   "screen against the same 7,339-chain pool and have never been re-screened. Those 35 "
                   "queries were not in the Phase 374 run. Direction is known -- the training side only "
                   "shrinks, so pocketminer_clean can only grow from 6 -- but the size is not, and this "
                   "phase does not guess it. Fixing it needs a kernel run."),
}
print("\nnot re-read here: B1 Phase 277d pooled, B2 Phase 311 summary, B3 pm_leak (never re-screened)")
json.dump(res, open(OUT, "w"), indent=1, default=float)
print("\nwrote", OUT)
