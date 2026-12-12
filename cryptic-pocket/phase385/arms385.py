#!/usr/bin/env python3
"""Phase 385: Phase 350's six openability arms, read on the strict cryptic 114 and split clean/leaked.

Phase 350 selected on CV and, because no arm cleared the bar, never read any arm on strict. This computes that
readout for the first time and splits it by training homology. It is exploratory by construction: see
prereg385.md section 1. No arm can be adopted on this evidence.

The scoring functions are COPIED VERBATIM from phase350/rank350.py and gate G5 asserts the copies are
character-identical to that file's own, so the code path is Phase 350's and not a reimplementation.

usage: arms385.py <p327_records.pkl> <p350_open_strict.pkl> [out.json]
"""
import inspect, json, pickle, sys
from pathlib import Path
import numpy as np
from scipy.stats import spearmanr

CP = Path(__file__).resolve().parents[1]

# ---- Phase 350's own loader for pockets327, verbatim from rank350.py lines 15-20
_src = (CP / "phase327/pockets327.py").read_text().splitlines()
_keep = [l for l in _src if not l.startswith("R = pickle.load(") and not l.startswith("G = {g:")]
assert len(_src) - len(_keep) == 2, len(_src) - len(_keep)
_ns = {}
exec(compile("\n".join(_keep), "pockets327.py", "exec"), _ns)    # noqa: S102
pockets, judge, p2rank_pockets = _ns["pockets"], _ns["judge"], _ns["p2rank_pockets"]

REC, OPEN = sys.argv[1], sys.argv[2]
OUT = sys.argv[3] if len(sys.argv) > 3 else None
R = pickle.load(open(REC, "rb"))
O = pickle.load(open(OPEN, "rb"))["out"]
IDX = {i: d for i, d in O.items()}
G = {g: [i for i, r in enumerate(R) if r["group"] == g] for g in ("cv", "strict")}
assert len(G["cv"]) == 760 and len(G["strict"]) == 114, (len(G["cv"]), len(G["strict"]))
assert sorted(IDX) == sorted(G["strict"]), "the openability pickle must cover exactly the strict 114"

nz = lambda v: (v - v.min()) / (v.max() - v.min()) if len(v) > 1 and v.max() > v.min() else np.zeros(len(v))
ARMS = ("base", "omax", "oslope", "hinge", "pxo", "pxoh")


def merge(cand):
    out = []
    for q in sorted(cand, key=lambda z: -z["score"]):
        a = set(q["idx"].tolist())
        if any(len(a & set(k["idx"].tolist())) / len(a | set(k["idx"].tolist())) >= 0.5 for k in out): continue
        out.append(q)
    return out


def pool(r):
    grown = pockets(r["p"], r["cen"], "grow", 100, 12.0)[:10]
    p2 = p2rank_pockets(r, False)
    for q in grown: q["src"] = 0
    for q in p2:
        q["src"] = 1
        q["score"] = float(r["p"][q["idx"]].sum())
    return merge(grown + p2)


def chain(i):
    """The rebuilt pool, its judgements, and the saved openability rows, checked against each other."""
    r = R[i]; pk = pool(r); J = judge(r, pk); rows = IDX[i]["rows"]
    assert len(pk) == len(rows), (r["key"], len(pk), len(rows))
    for q, j, w in zip(pk, J, rows):
        assert len(q["idx"]) == w["size"], (r["key"], len(q["idx"]), w["size"])
        assert abs(q["score"] - w["psum"]) < 1e-5, (r["key"], q["score"], w["psum"])
        assert abs(j["dcc"] - w["dcc"]) < 1e-4, (r["key"], j["dcc"], w["dcc"])
    return r, pk, J, rows, IDX[i].get("degenerate")


def arm_scores(rows, arm, degenerate):
    """Score every candidate under one arm. A chain with no openability falls back to the reference ordering."""
    psum = np.array([w["psum"] for w in rows], float)
    if arm == "base" or degenerate: return psum
    om = np.array([w["open_max"] for w in rows], float)
    if arm == "omax": return om
    if arm == "oslope": return np.array([w["open_slope"] for w in rows], float)
    # a pocket spanning a dynamic boundary has LOW internal correlation, so hinge ranks ascending
    if arm == "hinge": return -np.array([w["hinge"] for w in rows], float)
    if arm == "hinge_desc": return np.array([w["hinge"] for w in rows], float)
    if arm == "pxo": return nz(psum) + nz(om)
    if arm == "pxoh": return nz(psum) + nz(om) + nz(-np.array([w["hinge"] for w in rows], float))
    raise KeyError(arm)


def guard(top3, chains):
    size = np.mean([np.mean([j["n"] for j in js]) if js else 0.0 for js in top3])
    n = sum(sum(j["n"] for j in js) for js in top3); ns = sum(sum(j["n_site"] for j in js) for js in top3)
    p20 = sum(r["y"][np.argsort(-r["p"])[:20]].sum() for r in chains) / (20 * len(chains))
    return float(size), float(ns / max(n, 1)), float(p20)


# ---------------------------------------------------------------- G5: the copies are Phase 350's own code
def _src_of(name, text):
    i = text.index(f"\ndef {name}(")
    nxt = [x for x in (text.find("\ndef ", i + 1), text.find("\n# ---", i + 1)) if x > 0]
    return text[i + 1:min(nxt + [len(text)])].rstrip()


_rank = (CP / "phase350/rank350.py").read_text()
_g5 = []
for _fn in (merge, pool, chain, arm_scores, guard):
    _mine = inspect.getsource(_fn).rstrip()
    _theirs = _src_of(_fn.__name__, _rank)
    _g5.append((_fn.__name__, _mine == _theirs))
print("GATE 5  scoring functions character-identical to phase350/rank350.py: "
      + " ".join(f"{n}={'ok' if v else 'DIFFERS'}" for n, v in _g5)
      + f"   {'PASSED' if all(v for _, v in _g5) else 'FAILED'}")
if not all(v for _, v in _g5):
    sys.exit("hard gate failed; the scoring path is not Phase 350's")

# ---------------------------------------------------------------- homology split
sys.path.insert(0, str(CP / "phase377"))
from homflags import load_flags, describe                      # noqa: E402
H = load_flags(); describe(H)
CBT = H["cbtest_leak"]; CSB = {k.upper(): v for k, v in H["csb_leak"].items()}
SRC = {r["key"]: r["source"] for r in json.load(open(CP / "phase327" / "p327b.json"))}


def leaked(key):
    if SRC[key] == "CryptoBench test":
        assert key in CBT, key
        return bool(CBT[key])
    assert key.upper() in CSB, key
    return bool(CSB[key.upper()])


SPLIT = {i: leaked(R[i]["key"]) for i in G["strict"]}
POP = {"strict": G["strict"],
       "clean": [i for i in G["strict"] if not SPLIT[i]],
       "leaked": [i for i in G["strict"] if SPLIT[i]]}
print(f"\nsplit from phase374/phase376 via homflags: strict {len(POP['strict'])} = "
      f"clean {len(POP['clean'])} + leaked {len(POP['leaked'])}")

# ---------------------------------------------------------------- per-chain hits, every arm, once
CH = {i: chain(i) for i in G["strict"]}          # the G3 cross-path assertions fire here
print("GATE 3a pool/judge cross-path assertions held for all 114 strict chains                         PASSED")

ALL_ARMS = ARMS + ("hinge_desc",)
HIT3 = {a: {} for a in ALL_ARMS}; HIT1 = {a: {} for a in ALL_ARMS}; TOP3 = {a: {} for a in ALL_ARMS}
for i in G["strict"]:
    r, pk, J, rows, deg = CH[i]
    for a in ALL_ARMS:
        s = arm_scores(rows, a, deg)
        order = np.argsort(-s, kind="stable")
        js = [J[k] for k in order[:3]]
        TOP3[a][i] = js
        HIT3[a][i] = float(any(j["dcc"] <= 8.0 for j in js))
        HIT1[a][i] = float(js[0]["dcc"] <= 8.0 if js else 0.0)

# the Phase 327 reference, the same call rank350.py makes
BJ = {i: judge(R[i], pockets(R[i]["p"], R[i]["cen"], "grow", 30, 12.0)) for i in G["strict"]}
BH3 = {i: float(any(j["dcc"] <= 8.0 for js in [BJ[i][:3]] for j in js)) for i in G["strict"]}
BH1 = {i: float(BJ[i][0]["dcc"] <= 8.0 if BJ[i] else 0.0) for i in G["strict"]}
base_strict = float(np.mean([BH3[i] for i in G["strict"]]))
g3b = abs(base_strict - 0.6930) < 5e-5
print(f"GATE 3b Phase 327 reference on strict {base_strict:.6f} vs published 0.6930                      "
      f"{'PASSED' if g3b else 'FAILED'}")
if not g3b:
    sys.exit("hard gate failed; no arm figure reported with it")

# ---------------------------------------------------------------- G4: stage 0 on the rebuilt chains
dist, rho = [], []
for i in G["strict"]:
    if IDX[i].get("degenerate"): continue
    rows = IDX[i]["rows"]
    om = np.array([w["open_max"] for w in rows], float)
    ps = np.array([w["psum"] for w in rows], float)
    dist.append(len(np.unique(om)))
    if len(om) > 2: rho.append(abs(spearmanr(om, ps).statistic))
dist = np.array(dist); rho = np.array([x for x in rho if np.isfinite(x)])
share3 = float((dist >= 3).mean()); med_rho = float(np.median(rho))
ndeg = [R[i]["key"] for i in G["strict"] if IDX[i].get("degenerate")]
print(f"GATE 4  strict: share >= 3 distinct open_max {share3:.3f} >= 0.80 "
      f"{'ok' if share3 >= 0.80 else 'FAIL'} | median |rho(open_max,psum)| {med_rho:.3f} < 0.70 "
      f"{'ok' if med_rho < 0.70 else 'FAIL'} | degenerate {len(ndeg)} {ndeg}")

# ---------------------------------------------------------------- bootstrap
NB = 10000
RS = {p: np.random.default_rng(0).integers(0, len(POP[p]), (NB, len(POP[p]))) for p in POP}


def ci(vals, p):
    v = np.asarray(vals, float)
    bs = v[RS[p]].mean(1)
    return float(v.mean()), float(np.percentile(bs, 2.5)), float(np.percentile(bs, 97.5))


res = dict(split_source="phase374/out/phase374_homology.json + phase376/out/phase376_homology.json via phase377/homflags.py",
           n=dict((p, len(POP[p])) for p in POP), gates=dict(g3b=g3b, g4_share3=share3, g4_med_rho=med_rho,
                                                             n_degenerate=len(ndeg), degenerate=ndeg),
           base_strict=base_strict, bar=0.020, nboot=NB)

print(f"\nreference, the shipped Phase 327 configuration on each population "
      f"(bar is +0.020, guard needs size <= 25 and precision >= 0.8 * p20):")
for p in ("strict", "clean", "leaked"):
    ii = POP[p]
    bsz, bpr, bp20 = guard([BJ[i][:3] for i in ii], [R[i] for i in ii])
    m, lo, hi = ci([BH3[i] for i in ii], p)
    m1, _, _ = ci([BH1[i] for i in ii], p)
    # keyed "ref", NOT "base": the arm named `base` is the union pool ranked by psum, a different thing
    res[f"ref|{p}"] = dict(success3=m, lo=lo, hi=hi, success1=m1, size=bsz, prec=bpr, p20=bp20,
                           ok=bool(bsz <= 25 and bpr >= 0.8 * bp20))
    print(f"  ref    {p:7s} n {len(ii):3d}  success@3 {m:.3f} [{lo:.3f}, {hi:.3f}]  @1 {m1:.3f}  "
          f"size {bsz:5.1f}  precision {bpr:.3f} (needs >= {0.8 * bp20:.3f})  "
          f"guard {'ok ' if bsz <= 25 and bpr >= 0.8 * bp20 else 'out'}")

for p in ("strict", "clean", "leaked"):
    ii = POP[p]
    print(f"\n{p} (n {len(ii)}), every arm against that population's Phase 327 base:")
    for a in ALL_ARMS:
        sz, pr, p20 = guard([TOP3[a][i] for i in ii], [R[i] for i in ii])
        m, lo, hi = ci([HIT3[a][i] for i in ii], p)
        m1, _, _ = ci([HIT1[a][i] for i in ii], p)
        d = np.array([HIT3[a][i] - BH3[i] for i in ii], float)
        dm, dlo, dhi = ci(d, p)
        ok = bool(sz <= 25 and pr >= 0.8 * p20)
        res[f"{a}|{p}"] = dict(success3=m, lo=lo, hi=hi, success1=m1, size=sz, prec=pr, p20=p20, ok=ok,
                               diff=dm, diff_lo=dlo, diff_hi=dhi,
                               meets_bar=bool(dm >= 0.020 and ok))
        tag = "  MEETS BAR" if dm >= 0.020 and ok else ""
        note = "  (diagnostic, not eligible)" if a == "hinge_desc" else ""
        print(f"  {a:10s} success@3 {m:.3f} [{lo:.3f}, {hi:.3f}]  paired {dm:+.3f} [{dlo:+.3f}, {dhi:+.3f}]  "
              f"@1 {m1:.3f}  size {sz:5.1f}  prec {pr:.3f}  guard {'ok ' if ok else 'out'}{tag}{note}")

# clean - leaked on each arm, unpaired
print("\nclean - leaked, unpaired, on success@3:")
for a in ALL_ARMS:
    ca = np.array([HIT3[a][i] for i in POP["clean"]], float)
    la = np.array([HIT3[a][i] for i in POP["leaked"]], float)
    bs = ca[RS["clean"]].mean(1) - la[RS["leaked"]].mean(1)
    dm = float(ca.mean() - la.mean()); lo, hi = float(np.percentile(bs, 2.5)), float(np.percentile(bs, 97.5))
    res[f"{a}|clean_minus_leaked"] = [dm, lo, hi]
    print(f"  {a:10s} {dm:+.3f} [{lo:+.3f}, {hi:+.3f}]  {'clears zero' if lo > 0 or hi < 0 else 'not established'}")

# ---------------------------------------------------------------- verdicts
OPEN_ARMS = [a for a in ARMS if a != "base"]
v1 = [a for a in OPEN_ARMS if res[f"{a}|clean"]["meets_bar"]]
v2 = [a for a in OPEN_ARMS if res[f"{a}|strict"]["meets_bar"]]
v3 = [a for a in OPEN_ARMS if res[f"{a}|clean_minus_leaked"][1] > 0 or res[f"{a}|clean_minus_leaked"][2] < 0]
v4 = [a for a in OPEN_ARMS if res[f"{a}|clean"]["success3"] >= 0.80]
print(f"\nV1 any arm >= +0.020 over base on the homology-clean 37 with the guard: {v1 if v1 else 'NO'}")
print(f"V2 any arm >= +0.020 over base on the strict 114 with the guard:        {v2 if v2 else 'NO'}")
print(f"V3 any arm with a clean-vs-leaked difference clearing zero:            {v3 if v3 else 'not established'}")
print(f"V4 any arm reaching the 0.80 goal on the clean 37:                     {v4 if v4 else 'NO'}")
res["verdicts"] = dict(v1=v1, v2=v2, v3=v3, v4=v4)
if OUT:
    json.dump(res, open(OUT, "w"), indent=1); print("wrote", OUT)
