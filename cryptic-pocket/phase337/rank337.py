"""Phase 337 stage 1b, as the prereg337.md amendment fixes it: can a label-free rule convert the union pool's existence into top-3
success? Pool, merging, arms, instrument, bar and guard are all pre-registered. Selected on CV, reported once on strict. No training.
usage: python3 rank337.py <p327_records.pkl> [out.json]
"""
import json, pickle, sys
from pathlib import Path
import numpy as np

CP = Path(__file__).resolve().parents[1]
_src = (CP / "phase327/pockets327.py").read_text().splitlines()
_keep = [l for l in _src if not l.startswith("R = pickle.load(") and not l.startswith("G = {g:")]
assert len(_src) - len(_keep) == 2, len(_src) - len(_keep)
_ns = {}
exec(compile("\n".join(_keep), "pockets327.py", "exec"), _ns)    # noqa: S102
pockets, judge, p2rank_pockets = _ns["pockets"], _ns["judge"], _ns["p2rank_pockets"]

REC = sys.argv[1]; OUT = sys.argv[2] if len(sys.argv) > 2 else None
R = pickle.load(open(REC, "rb"))
G = {g: [r for r in R if r["group"] == g] for g in ("cv", "strict")}
assert len(G["cv"]) == 760 and len(G["strict"]) == 114

ARMS = ("psum", "pmean", "ptop5", "pmax", "p2mean", "mix", "pprod")
nz = lambda v: (v - v.min()) / (v.max() - v.min()) if len(v) > 1 and v.max() > v.min() else np.zeros(len(v))


def score(r, q, arm):
    """One pocket's score under one arm. p2r is P2Rank's per-residue probability, which the model never sees."""
    p, p2 = r["p"][q["idx"]], r["p2r"][q["idx"]]
    if arm == "psum": return float(p.sum())
    if arm == "pmean": return float(p.mean())
    if arm == "ptop5": return float(np.sort(p)[-5:].mean())
    if arm == "pmax": return float(p.max())
    if arm == "p2mean": return float(p2.mean())
    if arm == "pprod": return float(p.mean() * p2.mean())
    raise KeyError(arm)


def merge(cand):
    """Drop a pocket whose residue-index Jaccard with a better-scoring kept pocket is at least 0.5."""
    out = []
    for q in sorted(cand, key=lambda z: -z["s"]):
        a = set(q["idx"].tolist())
        if any(len(a & set(k["idx"].tolist())) / len(a | set(k["idx"].tolist())) >= 0.5 for k in out): continue
        out.append(q)
    return out


def ranked(r, arm):
    cand = pockets(r["p"], r["cen"], "grow", 100, 12.0) + p2rank_pockets(r, False)
    if arm == "mix":
        a = nz(np.array([float(r["p"][q["idx"]].sum()) for q in cand]))
        b = nz(np.array([float(r["p2r"][q["idx"]].mean()) for q in cand]))
        for q, v in zip(cand, a + b): q["s"] = float(v)
    else:
        for q in cand: q["s"] = score(r, q, arm)
    return merge(cand)


def guard(rows, chains):
    """Phase 327's guard quantities: mean top-3 pocket size and pooled site precision over the top-3 residues."""
    size = np.mean([np.mean([j["n"] for j in js[:3]]) if js else 0.0 for js in rows])
    n = sum(sum(j["n"] for j in js[:3]) for js in rows); ns = sum(sum(j["n_site"] for j in js[:3]) for js in rows)
    p20 = sum(r["y"][np.argsort(-r["p"])[:20]].sum() for r in chains) / (20 * len(chains))
    return float(size), float(ns / max(n, 1)), float(p20)


def run(g, arm):
    chains = G[g]
    rows = [judge(r, ranked(r, arm)) for r in chains]
    s3 = float(np.mean([any(j["dcc"] <= 8.0 for j in js[:3]) for js in rows]))
    s1 = float(np.mean([any(j["dcc"] <= 8.0 for j in js[:1]) for js in rows]))
    size, prec, p20 = guard(rows, chains)
    return dict(success3=s3, success1=s1, size=size, prec=prec, p20=p20, ok=bool(size <= 25 and prec >= 0.8 * p20)), rows


REF = {"cv": 0.695, "strict": 0.693}
print("reference, the shipped Phase 327 configuration: cv 0.695, strict 0.693")
# base on this instrument = the shipped grown30 pool with Phase 327's own ranking, measured here so the guard is judged fairly
brows = [judge(r, pockets(r["p"], r["cen"], "grow", 30, 12.0)) for r in G["cv"]]
bs3 = float(np.mean([any(j["dcc"] <= 8.0 for j in js[:3]) for js in brows]))
bsize, bprec, bp20 = guard(brows, G["cv"])
print(f"base   cv success@3 {bs3:.3f} size {bsize:.1f} precision {bprec:.3f} (guard needs <= 25 and >= {0.8 * bp20:.3f}) "
      f"{'passes' if bsize <= 25 and bprec >= 0.8 * bp20 else 'FAILS, so the guard is void'}")

res = {"base_cv": dict(success3=bs3, size=bsize, prec=bprec, p20=bp20)}
print("\nCV selection (the instrument; bar is +0.020 over 0.695):")
for a in ARMS:
    m, _ = run("cv", a)
    res[a] = {"cv": m}
    d = m["success3"] - REF["cv"]
    print(f"  {a:7s} success@3 {m['success3']:.3f} ({d:+.3f}) @1 {m['success1']:.3f} size {m['size']:5.1f} "
          f"precision {m['prec']:.3f} guard {'ok ' if m['ok'] else 'out'} {'MEETS BAR' if d >= 0.02 and m['ok'] else ''}")

cand = [a for a in ARMS if res[a]["cv"]["success3"] - REF["cv"] >= 0.02 and res[a]["cv"]["ok"]]
print(f"\narms clearing the bar with the guard: {cand if cand else 'none'}")
if cand:
    best = max(cand, key=lambda a: res[a]["cv"]["success3"])
    m, rows = run("strict", best)
    res[best]["strict"] = m
    rng = np.random.default_rng(0)
    a_ = np.array([float(any(j["dcc"] <= 8.0 for j in js[:3])) for js in rows])
    srows = [judge(r, pockets(r["p"], r["cen"], "grow", 30, 12.0)) for r in G["strict"]]
    b_ = np.array([float(any(j["dcc"] <= 8.0 for j in js[:3])) for js in srows])
    d = a_ - b_; bs = [d[rng.integers(0, len(d), len(d))].mean() for _ in range(2000)]
    lo, hi = np.percentile(bs, [2.5, 97.5])
    print(f"SELECTED {best}; reported once on strict: success@3 {m['success3']:.3f} vs base {b_.mean():.3f}, "
          f"paired {d.mean():+.3f} [{lo:+.3f}, {hi:+.3f}]")
    print(f"  goal is 0.80 on strict: {'REACHED' if m['success3'] >= 0.80 else 'not reached'}")
    res["selected"] = dict(arm=best, strict_success3=m["success3"], strict_base=float(b_.mean()),
                           paired=[float(d.mean()), float(lo), float(hi)])
else:
    print("KILL CRITERION (prereg337.md): no label-free rule converts the union pool, stage 2 is not run, and what remains is a"
          " trained scorer over the union pool, which is a GPU phase this scope does not authorise.")
if OUT:
    json.dump(res, open(OUT, "w"), indent=1); print("wrote", OUT)
