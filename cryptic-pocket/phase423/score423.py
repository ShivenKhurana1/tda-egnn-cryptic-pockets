#!/usr/bin/env python3
"""Phase 423a scoring: real fpocket 4.2.4 as an external baseline, pre-registered in prereg423.md.

Nothing is trained. The kernel ran fpocket; this scores its pockets on the same instruments, with the
same judge, as everything else in this project.

Lifted by text so it cannot drift:
  pockets, judge, G, p2rank_pockets   phase327/pockets327.py (imported)
  measure                             phase416/sweep416.py
  mcnemar                             phase417/paired417.py
  spheres, cluster, to_pockets        phase416/cavity416.py (imported, for the concordance)

usage: score423.py <records.pkl> <sphere_cache.pkl> <fpocket.json> <out.json>
"""
import json, pickle, sys
from math import comb
from pathlib import Path
import numpy as np

CP = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(CP / "phase327")); sys.path.insert(0, str(CP / "phase377"))
sys.path.insert(0, str(CP / "phase416"))
from pockets327 import pockets, judge, G, p2rank_pockets                   # noqa: E402
from homflags import load_flags, make_lookup, describe                     # noqa: E402
from cavity416 import spheres, cluster, to_pockets                         # noqa: E402

REC_P, SPH_P, FP_P, OUT_P = (Path(a) for a in sys.argv[1:5])
CUT = 8.0
ADOPTED = ("grow", 30, 12.0, 3)
ANCHOR = (55, 3.0, 10, 4)          # Phase 416's anchor cell b55_l3_m10_s4, for the concordance
CA_TOL = 0.01                      # GATE M


def _lift(path, head, tail):
    s = (CP / path).read_text(encoding="utf-8")
    i = s.index(head)
    return s[i:s.index(tail, i)]


_ns = {"np": np, "comb": comb}
exec(compile("CUT = 8.0\nDEPTHS = (1, 3)\n" + _lift("phase416/sweep416.py", "def measure(", "\n\n# ----"),
             "sweep416.py::measure", "exec"), _ns)                         # noqa: S102
exec(compile(_lift("phase417/paired417.py", "def mcnemar(", "\n\nOUT = {"),
             "paired417.py::mcnemar", "exec"), _ns)                        # noqa: S102
measure, mcnemar = _ns["measure"], _ns["mcnemar"]
print("lifted measure (sweep416) and mcnemar (paired417)", flush=True)

# ---------------------------------------------------------------- populations, exactly as Phase 419
HOM = load_flags(); describe(HOM)
LK = {"benchmark set": make_lookup(HOM["csb_leak"], label="csb_leak", verbose=False),
      "CryptoBench test": make_lookup(HOM["cbtest_leak"], label="cbtest_leak", verbose=False)}
_clean = lambda r: not LK[r["source"]](r["key"])                           # noqa: E731
POP = {"cv": G["cv"], "strict114": G["strict"],
       "clean37": [r for r in G["strict"] if _clean(r)], "testother166": G["test other"]}
print("populations " + " | ".join("%s %d" % (k, len(v)) for k, v in POP.items()), flush=True)

FP = json.loads(FP_P.read_text())
CH = FP["chains"]
fails = []

# ---------------------------------------------------------------- GATE M: the coordinate join
# prereg423.md section 3 specified a COORDINATE-match residue mapping. score423.py v1 assumed the
# mapping was positional -- that the kernel's written residues were the record's residues in order --
# and GATE M failed: 63 chains differ in residue count and 131 more agree in count but differ by
# 0.02-0.15 A. Both come from the kernel driver's residue/atom rule, not from fpocket:
#   * chain_parse keeps residues whose NAME is in the active residue map (standard, plus modified
#     residues whose parent the file itself declares) and that have a CA. It does not require N or C.
#     The driver required N, CA and C but accepted any residue name -- so it keeps unmapped modified
#     residues (59 chains, +1 or more) and drops residues missing a backbone N or C (4 chains).
#   * chain_parse reads r["CA"], biopython's SELECTED altloc; the driver read the first CA in
#     get_unpacked_list(), which can be a different altloc. Hence the sub-0.15 A differences.
# The join below is the one the pre-registration asked for and is exact: the nearest record CA within
# MATCH_TOL, required unique, with CA-CA spacing ~3.8 A so there is no ambiguity at this tolerance.
from scipy.spatial import cKDTree                                          # noqa: E402

MATCH_TOL = 0.2          # a matched pair is the same atom under a different altloc, nothing looser
MAP, TIER = {}, {}
worst, nmiss, nuniq, surplus = 0.0, 0, 0, 0
for r in {q["key"]: q for rows in POP.values() for q in rows}.values():
    e = CH.get(r["key"])
    if e is None or "ca" not in e:
        nmiss += 1; continue
    a, b = np.asarray(e["ca"], float), np.asarray(r["ca"], float)
    d, j = cKDTree(b).query(a, k=1)
    ok = d <= MATCH_TOL
    mp = {i: int(j[i]) for i in np.where(ok)[0]}
    if len(set(mp.values())) != len(mp):
        nuniq += 1
    if ok.any():
        worst = max(worst, float(d[ok].max()))
    surplus += int((~ok).sum())
    MAP[r["key"]] = mp
    # tier 1: fpocket saw the same residues cavity416 saw. tier 2: the residue sets differ.
    TIER[r["key"]] = 1 if (len(a) == len(b) and len(mp) == len(a)) else 2
if nmiss or nuniq or worst > MATCH_TOL:
    fails.append("GATE M: %d missing, %d non-unique, max matched |ca| %.4f" % (nmiss, nuniq, worst))
n2 = sum(1 for k in TIER if TIER[k] == 2)
print("GATE M %s -- coordinate join: max matched |diff| %.4f A, %d missing, %d non-unique, "
      "%d fpocket residues with no record counterpart, %d of %d chains in tier 2"
      % ("PASSED" if not fails else "FAILED", worst, nmiss, nuniq, surplus, n2, len(TIER)), flush=True)

# ---------------------------------------------------------------- GATE A2: the published reference
PUBN = {"cv": (528, 760), "strict114": (79, 114), "clean37": (23, 37), "testother166": (129, 166)}
REF = {}
failA = []
for nm, rows in POP.items():
    REF[nm] = measure([judge(r, pockets(r["p"], r["cen"], *ADOPTED)) for r in rows])
    hit, n = PUBN[nm]
    if abs(REF[nm]["s3"] - hit / n) > 1e-12 or REF[nm]["n"] != n:
        failA.append("%s s3 %.13f vs %d/%d" % (nm, REF[nm]["s3"], hit, n))
fails += ["GATE A2: " + m for m in failA]
print("GATE A2 %s -- the adopted configuration against the four published figures, from integer counts"
      % ("PASSED" if not failA else "FAILED"), flush=True)

# ---------------------------------------------------------------- fpocket -> Phase 327-shaped pockets
def fp_pockets(r, arm, min_res=1, weighted=False):
    """fpocket's pockets for one chain, in fpocket's own rank order. centre as cavity416.to_pockets."""
    e = CH.get(r["key"])
    if e is None:
        return None
    out = []
    mp = MAP.get(r["key"], {})
    for q in sorted(e["arms"].get(arm, {}).get("pockets", []), key=lambda z: z["rank"]):
        idx = np.asarray(sorted({mp[i] for i in q["res"] if i in mp}), int)
        if len(idx) < min_res:
            continue
        if weighted:
            w = r["p"][idx]
            ctr = (r["cen"][idx] * w[:, None]).sum(0) / max(w.sum(), 1e-12)
        else:
            ctr = r["cen"][idx].mean(0)
        out.append(dict(idx=idx, score=float(q["score"]), nsph=float(q["nsph"]),
                        volume=float(q["volume"]), centre=ctr))
    return out


ARMS = {}
for arm in ("chain", "entry"):
    for min_res, weighted, tag in ((1, False, ""), (3, False, "_min3"), (1, True, "_wctr")):
        name = "FP-" + arm + tag
        ARMS[name] = {}
        for nm, rows in POP.items():
            JS, nd = [], 0
            for r in rows:
                pk = fp_pockets(r, arm, min_res, weighted)
                if pk is None:
                    nd += 1; continue
                JS.append(judge(r, pk))
            ARMS[name][nm] = measure(JS)
            ARMS[name][nm]["dropped_chains"] = nd
print("scored %d fpocket arms x %d populations" % (len(ARMS), len(POP)), flush=True)

TIER1 = {}
for arm in ("chain", "entry"):
    TIER1["FP-" + arm] = {}
    for nm, rows in POP.items():
        sub = [r for r in rows if TIER.get(r["key"]) == 1]
        JS = [judge(r, fp_pockets(r, arm, 1, False)) for r in sub if fp_pockets(r, arm, 1, False)]
        TIER1["FP-" + arm][nm] = measure(JS) if JS else None
        if JS:
            TIER1["FP-" + arm][nm]["n_tier1"] = len(sub)
print("tier-1 sensitivity: FP-chain cv s3 %.4f on %d chains (all tiers %.4f on %d)"
      % (TIER1["FP-chain"]["cv"]["s3"], TIER1["FP-chain"]["cv"]["n"],
         ARMS["FP-chain"]["cv"]["s3"], ARMS["FP-chain"]["cv"]["n"]), flush=True)

# ---------------------------------------------------------------- cavity416 by nsph, for U4
SPH = pickle.load(open(SPH_P, "rb"))
bury, link, m, minsph = ANCHOR
C416 = {}
PK416 = {}
for nm, rows in POP.items():
    JS = []
    PK416[nm] = []
    for r in rows:
        c, _rad, nb = SPH[r["key"]]
        sel = nb >= bury
        gps = cluster(c[sel], nb[sel], bury, link, minsph) if sel.any() else []
        pk = to_pockets(r["cen"], gps, m)
        PK416[nm].append(pk)
        JS.append(judge(r, pk))
    C416[nm] = measure(JS)
print("cavity416 by nsph at b55_l3_m10_s4: cv s3 %.4f, clean37 s3 %.4f"
      % (C416["cv"]["s3"], C416["clean37"]["s3"]), flush=True)

# ---------------------------------------------------------------- P2Rank, from this project's own code
P2 = {}
for nm, rows in POP.items():
    for rescore in (False, True):
        P2["p2rank" + ("_rescored" if rescore else "_raw")] = P2.get(
            "p2rank" + ("_rescored" if rescore else "_raw"), {})
        P2["p2rank" + ("_rescored" if rescore else "_raw")][nm] = measure(
            [judge(r, p2rank_pockets(r, rescore)) for r in rows])
print("P2Rank raw cv s3 %.4f | rescored cv s3 %.4f"
      % (P2["p2rank_raw"]["cv"]["s3"], P2["p2rank_rescored"]["cv"]["s3"]), flush=True)

# ---------------------------------------------------------------- the concordance: rank-1 Jaccard
JAC = {}
for nm, rows in POP.items():
    vals = []
    for r, pk416 in zip(rows, PK416[nm]):
        fp = fp_pockets(r, "chain", 1, False)
        if not fp or not pk416:
            continue
        a, b = set(fp[0]["idx"].tolist()), set(pk416[0]["idx"].tolist())
        vals.append(len(a & b) / len(a | b) if (a | b) else 0.0)
    JAC[nm] = dict(n=len(vals), mean=float(np.mean(vals)), median=float(np.median(vals)),
                   frac_zero=float(np.mean([v == 0 for v in vals])))
print("rank-1 Jaccard, fpocket vs cavity416: cv %.4f | clean37 %.4f"
      % (JAC["cv"]["mean"], JAC["clean37"]["mean"]), flush=True)

# ---------------------------------------------------------------- paired tests against the adopted
def hits(rows, pk_of):
    out = []
    for r in rows:
        pk = pk_of(r)
        J = judge(r, pk) if pk else []
        out.append(bool(any(j["dcc"] <= CUT for j in J[:3])))
    return out


PAIR = {}
for nm, rows in POP.items():
    base = hits(rows, lambda r: pockets(r["p"], r["cen"], *ADOPTED))
    for arm in ("FP-chain", "FP-entry"):
        a = arm.split("-")[1]
        h = hits(rows, lambda r, a=a: fp_pockets(r, a, 1, False))
        PAIR["%s|%s" % (arm, nm)] = mcnemar(h, base)
        PAIR["%s|%s" % (arm, nm)]["arm_s3"] = float(np.mean(h))
        PAIR["%s|%s" % (arm, nm)]["adopted_s3"] = float(np.mean(base))
print("paired tests done", flush=True)

# ---------------------------------------------------------------- the guard, Phase 408's own thresholds
P408 = json.loads((CP / "phase408" / "out" / "phase408_coverage.json").read_text())
P408KEY = {"cv": "cv760", "strict114": "strict114", "clean37": "clean37",
           "testother166": "testother166"}
THR = {nm: float(P408["d1"][P408KEY[nm]][0]["guard_prec_threshold"]) for nm in POP}
GUARD = {}
for arm in ARMS:
    GUARD[arm] = {nm: dict(size_ok=bool(ARMS[arm][nm]["shown3"] <= 25.0),
                           prec_ok=bool(ARMS[arm][nm]["prec3"] >= THR[nm]),
                           shown3=ARMS[arm][nm]["shown3"], prec3=ARMS[arm][nm]["prec3"],
                           threshold=THR[nm]) for nm in POP}

# ---------------------------------------------------------------- verdicts U1-U5
fp_c, fp_e = ARMS["FP-chain"], ARMS["FP-entry"]
p2raw, p2res = P2["p2rank_raw"], P2["p2rank_rescored"]
U = {}
lo, hi = p2raw["clean37"]["s3"], REF["clean37"]["s3"]
U["U1"] = dict(statement="clean-37 s3 between P2Rank raw and the stack, nearer P2Rank",
               fp=fp_c["clean37"]["s3"], p2rank_raw=lo, stack=hi,
               held=bool(lo <= fp_c["clean37"]["s3"] <= hi
                         and abs(fp_c["clean37"]["s3"] - lo) < abs(fp_c["clean37"]["s3"] - hi)))
U["U2"] = dict(statement="FP-entry beats FP-chain",
               chain=fp_c["cv"]["s3"], entry=fp_e["cv"]["s3"],
               held=bool(fp_e["cv"]["s3"] > fp_c["cv"]["s3"]))
U["U3"] = dict(statement="rank-1 Jaccard against cavity416 in (0.3, 0.7)",
               cv=JAC["cv"]["mean"], held=bool(0.3 < JAC["cv"]["mean"] < 0.7))
U["U4"] = dict(statement="cavity416 by nsph within 0.08 of FP-chain",
               cavity416=C416["cv"]["s3"], fp=fp_c["cv"]["s3"],
               gap=abs(C416["cv"]["s3"] - fp_c["cv"]["s3"]),
               held=bool(abs(C416["cv"]["s3"] - fp_c["cv"]["s3"]) <= 0.08))
U["U5"] = dict(statement="fpocket's depth-3 pool reach exceeds its s3 by more than 0.0171",
               reach=fp_c["cv"]["reach"], s3=fp_c["cv"]["s3"],
               gap=fp_c["cv"]["reach"] - fp_c["cv"]["s3"],
               held=bool(fp_c["cv"]["reach"] - fp_c["cv"]["s3"] > 0.0171))
for k in sorted(U):
    print("  %s %-7s %s" % (k, "HELD" if U[k]["held"] else "REFUTED", U[k]["statement"]), flush=True)

OUT = dict(fpocket_version_claimed=FP.get("fpocket_version"),
           package_sha256=FP.get("package_sha256"),
           banner_note="the binary's own banner prints 'fpocket 4.0'; see RESULTS423.md",
           n_chains=FP.get("n"), kernel_failures=FP.get("failures"),
           gates=dict(M=not any(f.startswith("GATE M") for f in fails),
                      A2=not failA, ca_max_diff=worst, failures=fails),
           adopted_reference={nm: REF[nm] for nm in POP},
           arms=ARMS, tier1=TIER1, tier=TIER, match_tol=MATCH_TOL,
           cavity416_nsph=C416, p2rank=P2, jaccard=JAC,
           paired=PAIR, guard=GUARD, guard_threshold=THR, verdicts=U,
           anchor_cell=list(ANCHOR), adopted=list(ADOPTED))
OUT_P.write_text(json.dumps(OUT, indent=1, default=float))
print()
print("GATES %s" % ("ALL PASSED" if not fails else "FAILED :: " + "; ".join(fails)))
print("wrote %s" % OUT_P)
