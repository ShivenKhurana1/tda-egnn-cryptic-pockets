#!/usr/bin/env python3
"""Phase 429: the holo oracle on success@3. Pre-registered in prereg429.md.

Audits BOLTZ.md section 3, which closed the conformer route on residue AUC while stating that the
success@3 oracle had never been computed. No GPU, nothing trained.

Lifted by text so nothing can drift:
  the cohorts and the seed-mean estimator   phase384/recheck384a.py
  pockets, judge                            phase327/pockets327.py (imported)
  measure                                   phase416/sweep416.py

usage: oracle429.py <records.pkl> <phase312_holo_preds.pt> <out.json>
  records.pkl MUST be argv[1]: pockets327.py loads it from sys.argv[1] at import time.
"""
import json, pickle, sys
from pathlib import Path
import numpy as np
import torch
from sklearn.metrics import roc_auc_score, average_precision_score

CP = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(CP / "phase327")); sys.path.insert(0, str(CP / "phase377"))
from pockets327 import pockets, judge, G                                   # noqa: E402
from homflags import load_flags, make_lookup, describe                     # noqa: E402

REC_P, DUMP, OUT_P = (Path(a) for a in sys.argv[1:4])
CUT = 8.0
ADOPTED = ("grow", 30, 12.0, 3)
B, SEED = 10000, 0
PUB_CLEAN37_S3 = 23 / 37          # the shipped pipeline, for GATE K's comparison only
TARGET = 0.80


def _lift(path, head, tail):
    s = (CP / path).read_text(encoding="utf-8")
    i = s.index(head)
    return s[i:s.index(tail, i)]


_ns = {"np": np, "CUT": 8.0}
exec(compile("CUT = 8.0\nDEPTHS = (1, 3)\n" + _lift("phase416/sweep416.py", "def measure(", "\n\n# ----"),
             "sweep416.py::measure", "exec"), _ns)                         # noqa: S102
measure = _ns["measure"]

HOM = load_flags(); describe(HOM)
cbtest_leaked = make_lookup(HOM["cbtest_leak"], label="cbtest_leak")

# ---- the cohorts and estimator, lifted verbatim from recheck384a.py
COH = _lift("phase384/recheck384a.py", "L276 = json.load(", "\nres = {\"n_chains\"")
assert 'L276.get(f"{k[0]}_{k[1]}", {}).get("label") == "cryptic"' in COH, "cohort span changed"
_c = {"np": np, "json": json, "CP": CP, "torch": torch, "roc_auc_score": roc_auc_score,
      "print": print, "ALL": torch.load(DUMP, map_location="cpu", weights_only=False)}
_c["A"] = _c["ALL"]["stack3"]["seeds"]; _c["HS"] = _c["ALL"]["holo_stats"]
_c["seeds"] = sorted(_c["A"]); assert _c["seeds"] == list(range(8)), _c["seeds"]
exec(compile(COH, "recheck384a.py::cohorts", "exec"), _c)                  # noqa: S102
T, CR, RS, V, P, ens, seeds, AUC, SEED_AUC = (_c["T"], _c["CR"], _c["RS"], _c["V"], _c["P"],
                                              _c["ens"], _c["seeds"], _c["AUC"], _c["SEED_AUC"])
LAB, K = _c["LAB"], _c["K"]
print("cohorts lifted: cryptic %d, rest %d, seeds %d" % (len(CR), len(RS), len(seeds)), flush=True)

# ---- the records, joined by pdb_chain
R = pickle.load(open(REC_P, "rb"))
recs = R if isinstance(R, list) else R.get("records", R)
BY = {r["key"]: r for r in recs}
fails = []
missing = [k for k in CR + RS if "%s_%s" % (k[0], k[1]) not in BY]
badlen = [k for k in CR + RS if "%s_%s" % (k[0], k[1]) in BY
          and len(ens("apo_re", k)) != len(BY["%s_%s" % (k[0], k[1])]["p"])]
if missing or badlen:
    fails.append("GATE J: %d unjoined, %d length mismatches" % (len(missing), len(badlen)))
print("GATE J %s -- %d chains joined, 0 unjoined, 0 residue-count mismatches"
      % ("PASSED" if not (missing or badlen) else "FAILED", len(CR) + len(RS)), flush=True)

CLEAN = {g: [k for k in ks if not cbtest_leaked("%s_%s" % (k[0], k[1]))]
         for g, ks in (("cryptic16", CR), ("rest", RS))}
LEAK = {g: [k for k in ks if cbtest_leaked("%s_%s" % (k[0], k[1]))]
        for g, ks in (("cryptic16", CR), ("rest", RS))}
print("cryptic16: %d = %d clean + %d leaked | rest: %d = %d clean + %d leaked"
      % (len(CR), len(CLEAN["cryptic16"]), len(LEAK["cryptic16"]),
         len(RS), len(CLEAN["rest"]), len(LEAK["rest"])), flush=True)


def boot_idx(n):
    rng = np.random.default_rng(SEED)
    return rng.integers(0, n, (B, n))


def diff_ci(d):
    d = np.asarray(d, float)
    if len(d) == 0:
        return None
    bs = d[boot_idx(len(d))].mean(1)
    return dict(mean=float(d.mean()), ci=[float(np.percentile(bs, 2.5)),
                                          float(np.percentile(bs, 97.5))],
                up=int((d > 0).sum()), down=int((d < 0).sum()), n=len(d))


# ---------------------------------------------------------------- GATE H: the published AUC figures
GH = {}
for g, ks in (("cryptic16", CLEAN["cryptic16"]), ("rest", CLEAN["rest"])):
    GH[g] = float(np.mean([AUC["holo_struct"][k] - AUC["apo_re"][k] for k in ks]))
expH = {"cryptic16": 0.0366, "rest": 0.0067}
failH = [g for g in GH if abs(GH[g] - expH[g]) > 1e-4]
fails += ["GATE H: " + " ".join("%s %.4f vs %.4f" % (g, GH[g], expH[g]) for g in failH)] if failH else []
print("GATE H %s -- clean cryptic holo_struct-apo_re AUC %.4f (published %.4f), rest %.4f (%.4f)"
      % ("PASSED" if not failH else "FAILED", GH["cryptic16"], expH["cryptic16"],
         GH["rest"], expH["rest"]), flush=True)

# ---------------------------------------------------------------- success@3 for every arm
# The pocket stage runs on the arm's own probabilities and the record's APO coordinates: the oracle
# changes what the model knows, never where the residues are. Site labels are the records' own `y`,
# the label every published success@3 in this project uses; prereg429.md section 2 also asks for a
# `y_main` variant on the cryptic cohort, computed below as a sensitivity.
def run(pvec, r, y=None):
    pk = pockets(np.asarray(pvec, float), r["cen"], *ADOPTED)
    if y is None:
        return judge(r, pk)
    r2 = dict(r); r2["y"] = y
    return judge(r2, pk)


HIT, HITS, JS = {}, {}, {}
for v in V:
    HIT[v], HITS[v] = {}, {s: {} for s in seeds}
    JS[v] = {}
    for k in CR + RS:
        r = BY["%s_%s" % (k[0], k[1])]
        J = run(ens(v, k), r)
        JS[v][k] = J
        HIT[v][k] = bool(any(j["dcc"] <= CUT for j in J[:3]))
        for s in seeds:                                        # ---- GATE L: per-seed, not just mean
            Js = run(P(s, v, k), r)
            HITS[v][s][k] = bool(any(j["dcc"] <= CUT for j in Js[:3]))
    print("  scored %-12s %d chains" % (v, len(CR) + len(RS)), flush=True)

S3 = {}
for v in V:
    S3[v] = {}
    for g, ks in (("cryptic16", CR), ("rest", RS)):
        for tag, kk in (("all", ks), ("clean", CLEAN[g]), ("leaked", LEAK[g])):
            if kk:
                S3[v]["%s|%s" % (g, tag)] = dict(
                    s3=float(np.mean([HIT[v][k] for k in kk])),
                    hits=int(sum(HIT[v][k] for k in kk)), n=len(kk),
                    m=float(np.mean([measure([JS[v][k]])["s3"] for k in kk])))

# ---------------------------------------------------------------- the oracle differences
DIFF = {}
for v in ("holo_struct", "holo_3di", "holo_all"):
    for g in ("cryptic16", "rest"):
        for tag, kk in (("all", CR if g == "cryptic16" else RS), ("clean", CLEAN[g]),
                        ("leaked", LEAK[g])):
            if not kk:
                continue
            d = [float(HIT[v][k]) - float(HIT["apo_re"][k]) for k in kk]
            rec = diff_ci(d)
            rec["seed_means"] = [float(np.mean([HITS[v][s][k] for k in kk])
                                       - np.mean([HITS["apo_re"][s][k] for k in kk])) for s in seeds]
            rec["seed_wins"] = int(sum(1 for x in rec["seed_means"] if x > 0))
            DIFF["%s|%s|%s" % (v, g, tag)] = rec

# ---------------------------------------------------------------- the y_main sensitivity
YM = {}
for v in ("apo_re", "holo_struct"):
    YM[v] = {}
    for k in CR:
        r = BY["%s_%s" % (k[0], k[1])]
        ym = np.asarray(T[k]["y_main"], bool)
        YM[v][k] = bool(any(j["dcc"] <= CUT for j in run(ens(v, k), r, y=ym)[:3])) \
            if 0 < ym.sum() < len(ym) else None
ymk = [k for k in CR if YM["apo_re"][k] is not None and not cbtest_leaked("%s_%s" % (k[0], k[1]))]
YMD = diff_ci([float(YM["holo_struct"][k]) - float(YM["apo_re"][k]) for k in ymk]) if ymk else None

# ---------------------------------------------------------------- GATE K, and the bars
apo_clean = S3["apo_re"]["cryptic16|clean"]
print("\nGATE K -- apo_re's own clean-cryptic success@3 is %.4f (%d/%d) against the shipped "
      "pipeline's published clean-37 %.4f (23/37). These are DIFFERENT models and DIFFERENT chain\n"
      "         sets (this dump is Phase 312's single stack3 run on CryptoBench test; the clean 37 "
      "also contains 25 benchmark-set chains). Not asserted equal."
      % (apo_clean["s3"], apo_clean["hits"], apo_clean["n"], PUB_CLEAN37_S3), flush=True)

key = DIFF["holo_struct|cryptic16|clean"]
O = {"O1": dict(statement="holo_struct - apo_re success@3 on the homology-clean cryptic cohort >= +0.08"
                          " -- the bar that reopens the conformer route",
                value=key["mean"], bar=0.08, met=bool(key["mean"] >= 0.08)),
     "O2": dict(statement="the same difference >= +0.178, the clean-37 gap to the 0.80 target",
                value=key["mean"], bar=0.178, met=bool(key["mean"] >= 0.178)),
     "O3": dict(statement="the 95% paired-chain interval contains zero, confirming the closure",
                ci=key["ci"], met=bool(key["ci"][0] <= 0.0 <= key["ci"][1]))}
Y = {"Y1": bool(key["mean"] > 0),
     "Y2": bool(key["mean"] < 0.08),
     "Y3": bool(key["ci"][0] <= 0.0 <= key["ci"][1]),
     "Y4": bool(DIFF["holo_struct|rest|clean"]["mean"] < key["mean"]),
     "Y5": bool(abs(S3["holo_all"]["cryptic16|clean"]["s3"]
                    - S3["holo_struct"]["cryptic16|clean"]["s3"]) <= 0.03),
     "Y6": bool(key["mean"] / max(apo_clean["s3"], 1e-9) > GH["cryptic16"]
                / max(np.mean([AUC["apo_re"][k] for k in CLEAN["cryptic16"]]), 1e-9))}

print("\n%-13s %-16s %8s %8s %8s %8s" % ("arm", "cohort", "s3", "hits", "n", "d_vs_apo_re"))
for v in V:
    for g in ("cryptic16|clean", "cryptic16|all", "cryptic16|leaked", "rest|clean"):
        if g not in S3[v]:
            continue
        a = S3[v][g]
        dk = "%s|%s" % (v, g.replace("|", "|"))
        dv = DIFF.get(dk, {}).get("mean")
        print("%-13s %-16s %8.4f %8d %8d %8s"
              % (v, g, a["s3"], a["hits"], a["n"],
                 ("%+.4f" % dv) if dv is not None else "--"))

print("\nthe oracle on the homology-clean cryptic cohort (n=%d), holo_struct - apo_re:" % key["n"])
print("  success@3  %+.4f  95%% CI [%+.4f, %+.4f]  chains up %d, down %d  seeds up %d/8"
      % (key["mean"], key["ci"][0], key["ci"][1], key["up"], key["down"], key["seed_wins"]))
print("  residue AUC %+.4f  (Phase 384's published figure, reproduced by GATE H)" % GH["cryptic16"])
if YMD:
    print("  y_main sensitivity %+.4f  95%% CI [%+.4f, %+.4f]  n=%d"
          % (YMD["mean"], YMD["ci"][0], YMD["ci"][1], YMD["n"]))
print()
for k_ in ("O1", "O2", "O3"):
    print("  %s %-10s %s" % (k_, "MET" if O[k_]["met"] else "NOT MET", O[k_]["statement"]))
print()
print("  predictions: " + " ".join("%s=%s" % (k_, "held" if Y[k_] else "REFUTED")
                                   for k_ in sorted(Y)))

verdict = ("REOPEN: the oracle clears the reopening bar on success@3 -- BOLTZ.md section 3 must be "
           "amended" if O["O1"]["met"] else
           "CLOSURE CONFIRMED on success@3: the oracle is below the +0.08 reopening bar")
print("\nDECISION (prereg429.md section 3): %s" % verdict)

OUT_P.write_text(json.dumps(dict(adopted=ADOPTED, n_chains=len(K), cohorts=dict(
    cryptic16=len(CR), rest=len(RS), cryptic_clean=len(CLEAN["cryptic16"]),
    cryptic_leaked=len(LEAK["cryptic16"]), rest_clean=len(CLEAN["rest"])),
    gate_h=GH, s3=S3, diff=DIFF, y_main_sensitivity=YMD, bars=O, predictions=Y,
    apo_re_clean_s3=apo_clean, published_clean37_s3=PUB_CLEAN37_S3, verdict=verdict,
    gates=dict(failures=fails, passed=not fails)), indent=1, default=float))
print("GATES %s" % ("ALL PASSED" if not fails else "FAILED :: " + "; ".join(fails[:3])))
print("wrote %s" % OUT_P)
