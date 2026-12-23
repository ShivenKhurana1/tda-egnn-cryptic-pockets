#!/usr/bin/env python3
"""Phase 398: the replication-gated pocket-stage sweep pre-registered in prereg398.md.

No model is run. Phase 380's 168 geometry cells are re-scored with the Phase 327 code verbatim, but on
TWO independent CV runs instead of one, and a cell must beat the adopted cell on both before it is
looked at on the cryptic set at all.

The scaffold shortcut: records327.py copies `cen`, `y`, `ca`, `p2r`, `p2k` straight from chain_parse,
which does not depend on the model, and bakes an 8-seed mean into `p`. So the structural scaffold is
read once from the published pickle and only `p` is swapped per run. Phase 397 GATE S proved that exact
(max |dp| 0 against a real records327 rebuild); G1 below re-proves it here rather than trusting it.

usage: sweep398.py <p327_records.pkl> <out.json> <322e> <394b> <397a> <397bs> <322b_cv> <397c_cv>
"""
import json, pickle, sys
from pathlib import Path
import numpy as np
import torch

CP = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(CP / "phase327"))
sys.path.insert(0, str(CP / "phase377"))

ADOPTED = ("grow", 30, 12.0, 3)
DEPTH = 3
METHODS, DS, KS, MINS = ("link", "grow"), (4.0, 6.0, 8.0, 10.0, 12.0, 14.0, 16.0), (20, 30, 40, 60), (2, 3, 4)
BAR = 0.02
RESEED_NET_CV = 0.010526315789473684        # Phase 397c V1: the adopted cell's own CV run-to-run net
NPERM, NSE_SEED = 200, 0

# published figures the gates must reproduce, at full stored precision
PUB_CRYPTIC = (0.6929824561403509, 0.5)                    # 79/114, 57/114
PUB_CV = (0.6947368421052632, 0.5223684210526316)          # Phase 380 sweep == Phase 395 benchmark
PUB_CV_RESEED = 0.6842105263157895                         # Phase 397c
PUB_CV_NET = -0.010526315789473684

SET = {"CryptoBench test": "test", "benchmark set": "csb_cryptic"}

# ---------------------------------------------------------------- load the scaffold
R = pickle.load(open(sys.argv[1], "rb"))
GS = {g: [r for r in R if r["group"] == g] for g in ("cv", "strict", "test other")}
print("scaffold:", {g: len(v) for g, v in GS.items()})

# pockets327 reads the pickle from sys.argv[1] at import, which is the file we were given.
from pockets327 import pockets, judge                                    # noqa: E402


def load_eval(p):
    """The eval dumps (322e, 394b, 397a, 397bs) are keyed ["stack3"]["seeds"]."""
    d = torch.load(p, map_location="cpu", weights_only=False)
    assert list(d) == ["stack3"] and "seeds" in d["stack3"], (p, list(d))
    return d["stack3"]["seeds"]


def load_cv(p):
    """The CV dumps (322b, 397c) are keyed ["preds"]["stack3"]; records327.py reads them that way."""
    d = torch.load(p, map_location="cpu", weights_only=False)
    assert "preds" in d and "stack3" in d["preds"], (p, list(d))
    return d["preds"]["stack3"]


def _dep(v):
    """records327.py's eval formula: mean of apo, PDB siblings and the AlphaFold model."""
    return np.concatenate([v["p"][None]] + [np.asarray(v[f], np.float32)
                                            for f in ("ps", "pa") if f in v and len(v[f])]).mean(0)


def _cv_dep(v):
    """records327.py's cv formula, which always stacks all three."""
    return np.concatenate([v["p"][None], v["ps"].astype(np.float32), v["pa"].astype(np.float32)]).mean(0)


def _key(E0, r):
    pdb, ch = r["key"].rsplit("_", 1)
    if (pdb, ch) in E0: return (pdb, ch)
    cand = [kk for kk in E0 if kk[0].lower() == pdb.lower() and kk[1] == ch]
    return cand[0] if cand else None


def eval_p(E, r, seeds):
    st = SET[r["source"]]; s0 = min(E)
    k = _key(E[s0][st], r)
    return None if k is None else np.mean([_dep(E[s][st][k]) for s in seeds], 0)


def cv_p(E, r, seeds):
    s0 = min(E)
    k = _key(E[s0], r)
    return None if k is None else np.mean([_cv_dep(E[s][k]) for s in seeds], 0)


EA, EB, EC, ED = (load_eval(sys.argv[i]) for i in range(3, 7))
EP, EQ = (load_cv(sys.argv[i]) for i in (7, 8))

# ---------------------------------------------------------------- G4  seeds
seeds = {n: sorted(E) for n, E in (("A", EA), ("B", EB), ("C", EC), ("D", ED), ("P", EP), ("Q", EQ))}
g4 = all(seeds[n] == list(range(8)) for n in "ABP") and all(seeds[n] == list(range(8, 16)) for n in "CDQ")
print("\nseeds:", " | ".join("%s %s" % (n, s) for n, s in seeds.items()))
assert g4, "a run does not carry the seeds it claims"
print("GATE 4 PASSED -- every run carries the seeds it claims")


def rows_of(group, E, sds, cv=False):
    """The scaffold for `group` with `p` taken from run E. Structural fields are untouched."""
    out = []
    for r in GS[group]:
        p = (cv_p if cv else eval_p)(E, r, sds)
        if p is None or len(p) != len(r["y"]): continue
        out.append(dict(r, p=np.asarray(p, np.float64)))
    return out


S07, S815 = list(range(8)), list(range(8, 16))
CRY = {n: rows_of("strict", E, s) for n, (E, s) in
       (("A", (EA, S07)), ("B", (EB, S07)), ("C", (EC, S815)), ("D", (ED, S815)))}
CVR = {n: rows_of("cv", E, s, cv=True) for n, (E, s) in (("P", (EP, S07)), ("Q", (EQ, S815)))}
print("cryptic rows:", {n: len(v) for n, v in CRY.items()}, "| cv rows:", {n: len(v) for n, v in CVR.items()})

# ---------------------------------------------------------------- G1  the shortcut is exact
dp = max(float(np.abs(a["p"] - b["p"]).max()) for a, b in zip(CRY["A"], GS["strict"]))
dpc = max(float(np.abs(a["p"] - b["p"]).max()) for a, b in zip(CVR["P"], GS["cv"]))
print("\nreconstructed vs the pickle's own p: strict max |dp| %g | cv max |dp| %g" % (dp, dpc))
assert dp == 0 and dpc == 0, "the scaffold-plus-dump shortcut is not exact"
print("GATE 1 PASSED -- reconstructing p from the dump reproduces records327 exactly")


# ---------------------------------------------------------------- scoring, Phase 380's code verbatim
def judged(rows, cell):
    m, K, d, ms = cell
    return [judge(r, pockets(r["p"], r["cen"], m, K, d, ms)) for r in rows]


def at_depth(JS, k=DEPTH):
    hit = np.array([any(j["dcc"] <= 8.0 for j in J[:k]) for J in JS])
    one = np.array([any(j["dcc"] <= 8.0 for j in J[:1]) for J in JS])
    shown_n = sum(sum(j["n"] for j in J[:k]) for J in JS)
    shown_site = sum(sum(j["n_site"] for j in J[:k]) for J in JS)
    size = float(np.mean([np.mean([j["n"] for j in J[:k]]) if J else 0.0 for J in JS]))
    return dict(s3=float(hit.mean()), s1=float(one.mean()), size=size,
                precision=shown_site / max(shown_n, 1),
                reach=float(np.mean([any(j["dcc"] <= 8.0 for j in J) for J in JS])), _hit=hit)


def p20(rows):
    """Pooled top-20 residue precision, the guard's reference, per run."""
    return sum(r["y"][np.argsort(-r["p"])[:20]].sum() for r in rows) / (20 * len(rows))


THR = {n: 0.8 * p20(rows) for n, rows in list(CVR.items()) + list(CRY.items())}
print("guard thresholds (0.8 x pooled top-20 precision): "
      + "  ".join("%s %.4f" % (n, t) for n, t in THR.items()))


def guard_ok(m, run):
    return m["size"] <= 25.0 and m["precision"] >= THR[run]


# ---------------------------------------------------------------- G2 / G3 / G5
mA = at_depth(judged(CRY["A"], ADOPTED))
mP = at_depth(judged(CVR["P"], ADOPTED))
mQ = at_depth(judged(CVR["Q"], ADOPTED))
print("\nadopted cell through THIS code path:")
print("  cryptic run A  success@3 %.13f (published %.13f) | success@1 %.13f (%.13f)"
      % (mA["s3"], PUB_CRYPTIC[0], mA["s1"], PUB_CRYPTIC[1]))
print("  cv run P       success@3 %.13f (published %.13f) | success@1 %.13f (%.13f)"
      % (mP["s3"], PUB_CV[0], mP["s1"], PUB_CV[1]))
print("  cv run Q       success@3 %.13f (Phase 397c %.13f) | net %+.13f (%+.13f)"
      % (mQ["s3"], PUB_CV_RESEED, mQ["s3"] - mP["s3"], PUB_CV_NET))
assert abs(mA["s3"] - PUB_CRYPTIC[0]) < 1e-9 and abs(mA["s1"] - PUB_CRYPTIC[1]) < 1e-9
print("GATE 2 PASSED -- reproduces the published cryptic figures")
assert abs(mP["s3"] - PUB_CV[0]) < 1e-9 and abs(mP["s1"] - PUB_CV[1]) < 1e-9
print("GATE 3 PASSED -- reproduces the published CV figures")
assert abs(mQ["s3"] - PUB_CV_RESEED) < 1e-9 and abs((mQ["s3"] - mP["s3"]) - PUB_CV_NET) < 1e-9
print("GATE 5 PASSED -- reproduces Phase 397c's reseeded CV figure and its net")

# ---------------------------------------------------------------- STAGE 1  selection on CV, P and Q
CELLS = [(m, K, d, ms) for m in METHODS for K in KS for d in DS for ms in MINS]
print("\n=== STAGE 1  selection on the CV 760, two runs, %d cells ===" % len(CELLS))
BASE = {"P": mP, "Q": mQ}
S1 = {}
for c in CELLS:
    row = {}
    for run in ("P", "Q"):
        m = at_depth(judged(CVR[run], c))
        row[run] = dict(s3=m["s3"], s1=m["s1"], size=m["size"], precision=m["precision"],
                        reach=m["reach"], guard=bool(guard_ok(m, run)),
                        d3=m["s3"] - BASE[run]["s3"], d1=m["s1"] - BASE[run]["s1"])
    row["mean_d3"] = float(np.mean([row[r]["d3"] for r in ("P", "Q")]))
    row["min_d3"] = float(min(row[r]["d3"] for r in ("P", "Q")))
    row["r1"] = bool(all(row[r]["d3"] > 0 for r in ("P", "Q")))
    row["r2"] = bool(row["mean_d3"] >= BAR)
    row["r3"] = bool(row["mean_d3"] > RESEED_NET_CV)
    row["guard"] = bool(all(row[r]["guard"] for r in ("P", "Q")))
    row["pass"] = bool(row["r1"] and row["r2"] and row["r3"] and row["guard"])
    S1["%s_K%d_d%g_m%d" % (c[0], c[1], c[2], c[3])] = row

# N1: cells clearing the bar + guard on ONE run alone, the old protocol. N2: replication-gated passes.
N1 = {r: sum(1 for v in S1.values() if v[r]["d3"] >= BAR and v[r]["guard"]) for r in ("P", "Q")}
N2 = sum(1 for v in S1.values() if v["pass"])
print("  cells clearing +0.02 and the guard on run P alone: %d" % N1["P"])
print("  cells clearing +0.02 and the guard on run Q alone: %d" % N1["Q"])
print("  cells passing R1+R2+R3+guard on BOTH runs:         %d" % N2)
ratio = (np.mean([N1["P"], N1["Q"]]) / N2) if N2 else float("inf")
print("  N1/N2 = %s  (predicted >= 5)" % ("inf" if N2 == 0 else "%.2f" % ratio))

SURV = [k for k, v in S1.items() if v["pass"]]
print("  survivors:", SURV if SURV else "(none)")
for k in sorted(S1, key=lambda k: -S1[k]["mean_d3"])[:8]:
    v = S1[k]
    print("    %-18s mean d3 %+.4f  P %+.4f  Q %+.4f  guard %s  R1 %s R2 %s R3 %s"
          % (k, v["mean_d3"], v["P"]["d3"], v["Q"]["d3"], v["guard"], v["r1"], v["r2"], v["r3"]))

# ---------------------------------------------------------------- STAGE 2  confirmation on the cryptic 114
print("\n=== STAGE 2  confirmation on the cryptic 114, runs B, C, D ===")
SHORT = SURV if SURV else [k for k in sorted(S1, key=lambda k: -S1[k]["mean_d3"]) if S1[k]["guard"]][:1]
if not SURV:
    print("  no stage-1 survivor; carrying the best guard-passing CV cell for reporting only:", SHORT)


def parse(k):
    m, K, d, ms = k.split("_")
    return (m, int(K[1:]), float(d[1:]), int(ms[1:]))


BASE_CRY = {n: at_depth(judged(CRY[n], ADOPTED)) for n in ("A", "B", "C", "D")}
print("  adopted cell on the cryptic 114: " + "  ".join(
    "%s s3 %.4f" % (n, BASE_CRY[n]["s3"]) for n in ("A", "B", "C", "D")))
sp = [BASE_CRY[n]["s3"] for n in ("B", "C", "D")]
print("  adopted cell's own spread over B,C,D: %.4f-%.4f, range %.4f, sd %.4f"
      % (min(sp), max(sp), max(sp) - min(sp), float(np.std(sp, ddof=1))))

S2 = {}
for k in SHORT:
    c = parse(k); row = {}
    for n in ("A", "B", "C", "D"):
        m = at_depth(judged(CRY[n], c))
        row[n] = dict(s3=m["s3"], s1=m["s1"], size=m["size"], precision=m["precision"],
                      guard=bool(guard_ok(m, n)),
                      d3=m["s3"] - BASE_CRY[n]["s3"], d1=m["s1"] - BASE_CRY[n]["s1"])
    row["replicates"] = bool(all(row[n]["d3"] > 0 for n in ("B", "C", "D")))
    row["mean_d3_BCD"] = float(np.mean([row[n]["d3"] for n in ("B", "C", "D")]))
    S2[k] = row
    print("  %-18s " % k + "  ".join("%s %+.4f" % (n, row[n]["d3"]) for n in ("A", "B", "C", "D"))
          + "  | mean(B,C,D) %+.4f  sign replicates on B,C,D: %s" % (row["mean_d3_BCD"], row["replicates"]))

# ---------------------------------------------------------------- STAGE 3  NSE run-variability
print("\n=== STAGE 3  is NSE less run-variable than top-3?  (adopted cell, runs B, C, D) ===")
rng = np.random.RandomState(NSE_SEED)
sys.path.insert(0, str(CP / "phase395"))


def nse_of(r, pk):
    y = r["y"]; n = len(y); seen = np.zeros(n, bool)
    for q in pk:
        seen[q["idx"]] = True
        if y[q["idx"]].any(): return float(seen.sum()) / n, False
    return 1.0, True


NSE = {}
for n in ("B", "C", "D"):
    vals, cens = [], 0
    for r in CRY[n]:
        pk = pockets(r["p"], r["cen"], *ADOPTED)
        v, c = nse_of(r, pk); vals.append(v); cens += int(c)
    NSE[n] = dict(mean=float(np.mean(vals)), censored=cens / len(CRY[n]))
    print("  %s  NSE %.4f  censored %.3f  | top-3 %.4f" % (n, NSE[n]["mean"], NSE[n]["censored"], BASE_CRY[n]["s3"]))
nv = [NSE[n]["mean"] for n in ("B", "C", "D")]
tv = [BASE_CRY[n]["s3"] for n in ("B", "C", "D")]
cv_nse = float(np.std(nv, ddof=1) / np.mean(nv)); cv_t3 = float(np.std(tv, ddof=1) / np.mean(tv))
print("  relative spread across runs: NSE %.4f vs top-3 %.4f -> NSE is %s run-variable"
      % (cv_nse, cv_t3, "LESS" if cv_nse < cv_t3 else "MORE"))

json.dump(dict(adopted=list(ADOPTED), depth=DEPTH, bar=BAR, reseed_net_cv=RESEED_NET_CV,
               gates=dict(g1_strict_dp=dp, g1_cv_dp=dpc, g2=True, g3=True, g4=g4, g5=True),
               seeds=seeds, n1=N1, n2=N2, survivors=SURV, stage1=S1, stage2=S2,
               adopted_cryptic={n: {k: v for k, v in m.items() if not k.startswith("_")}
                                for n, m in BASE_CRY.items()},
               nse=NSE, cv_nse=cv_nse, cv_top3=cv_t3),
          open(sys.argv[2], "w"), indent=1)
print("\nwrote", sys.argv[2])
