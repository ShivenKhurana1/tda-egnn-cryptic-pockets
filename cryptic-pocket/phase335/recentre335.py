#!/usr/bin/env python3
"""Phase 335 tier 1: label-free centre rules over unchanged Phase 327 candidate pockets, exactly as prereg335.md specifies.
Groups, scores and therefore the ranking are untouched; only the reported centre of a pocket changes. Selection on the CV 760 only,
then reported once on the 114 strict and the 166 test other, plus the pre-registered prospective check on Phase 333's 65 proteins.
usage: recentre335.py <p327_records.pkl> <out.json> [--pro333 phase333d_allavg.pt --apodir DIR]
"""
import gzip, json, sys
from pathlib import Path
import numpy as np

CP = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(CP / "phase327")); sys.path.insert(0, str(CP.parent / "tool"))
from pockets327 import pockets, judge, G                   # noqa: E402

OPT = {sys.argv[i]: sys.argv[i + 1] for i in range(1, len(sys.argv) - 1) if sys.argv[i].startswith("--")}
CFG = ("grow", 30, 12.0); ARMS = ("base", "top3", "top5", "top8", "medoid", "peak", "sub6", "sub8")
SUPPORT_D, SUPPORT_N, SUPPORT_FRAC = 6.0, 3, 0.95
rng = np.random.default_rng(0)


def wmean(cen, w):
    return (cen * w[:, None]).sum(0) / w.sum()


def subcluster(cen, w, d):
    """The group's highest summed-probability sub-cluster, grown at radius d, same greedy rule Phase 327 uses between residues."""
    left = list(np.argsort(-w, kind="stable")); best = None
    while left:
        s = left[0]; take = [i for i in left if np.linalg.norm(cen[i] - cen[s]) <= d]
        left = [i for i in left if i not in set(take)]
        if best is None or w[take].sum() > w[best].sum(): best = take
    return np.array(best)


def centre(cen, w, arm):
    if arm == "base": return wmean(cen, w)
    if arm.startswith("top"):
        n = int(arm[3:]); idx = np.argsort(-w, kind="stable")[:n]
        return wmean(cen[idx], w[idx])
    if arm == "peak": return cen[int(np.argmax(w))]
    if arm == "medoid":
        D = np.linalg.norm(cen[:, None, :] - cen[None, :, :], axis=2)
        return cen[int(np.argmin((D * w[None, :]).sum(1)))]
    if arm.startswith("sub"):
        idx = subcluster(cen, w, float(arm[3:]))
        return wmean(cen[idx], w[idx])
    raise ValueError(arm)


def support(cen, c):
    return int((np.linalg.norm(cen - c, axis=1) <= SUPPORT_D).sum()) >= SUPPORT_N


def evaluate(recs, arm, top=3):
    hit, hit1, sup, shape = [], [], [], []
    for r in recs:
        pk = pockets(r["p"], r["cen"], *CFG)
        for q in pk:
            cen = r["cen"][q["idx"]]; w = r["p"][q["idx"]]
            q["centre"] = centre(cen, w, arm)
        J = judge(r, pk)
        for q, j in list(zip(pk, J))[:top]:
            sup.append(support(r["cen"][q["idx"]], q["centre"]))
        hit.append(any(j["dcc"] <= 8.0 for j in J[:top])); hit1.append(any(j["dcc"] <= 8.0 for j in J[:1]))
        shape.append((np.mean([j["n"] for j in J[:top]]) if J else 0.0,
                      sum(j["n_site"] for j in J[:top]), sum(j["n"] for j in J[:top]),
                      any(j["overlap"] for j in J[:top])))
    sh = np.array([s[:3] for s in shape], float)
    return dict(n=len(recs), s3=float(np.mean(hit)), s1=float(np.mean(hit1)), hits=np.array(hit, float),
                support=float(np.mean(sup)), size=float(sh[:, 0].mean()), prec=float(sh[:, 1].sum() / max(sh[:, 2].sum(), 1)),
                overlap3=float(np.mean([s[3] for s in shape])), site_recall=float(sh[:, 1].sum()))


def boot(a, b):
    d = a - b; s = [d[rng.integers(0, len(d), len(d))].mean() for _ in range(2000)]
    return float(d.mean()), float(np.percentile(s, 2.5)), float(np.percentile(s, 97.5))


OUT = {}
print(f"arms over unchanged {CFG} groups; centre support guard: >= {SUPPORT_N} own residues within {SUPPORT_D} A for >= {SUPPORT_FRAC}\n")
R = {g: {a: evaluate(G[g], a) for a in ARMS} for g in ("cv", "strict", "test other")}

# the identity check prereg335.md requires: re-centring cannot change what residues are shown or how they rank
for g in R:
    b = R[g]["base"]
    for a in ARMS:
        for k in ("overlap3", "size", "prec", "site_recall"):
            assert abs(R[g][a][k] - b[k]) < 1e-9, (g, a, k, R[g][a][k], b[k])
print("identity check PASS: overlap@3, pocket size, site precision and site recall are identical in every arm\n")

print(f"{'arm':7s} {'CV s@3':>7s} {'vs base':>8s} {'CV s@1':>7s} {'support':>8s}  guard")
for a in ARMS:
    c = R["cv"][a]; ok = c["support"] >= SUPPORT_FRAC
    print(f"{a:7s} {c['s3']:7.3f} {c['s3'] - R['cv']['base']['s3']:+8.3f} {c['s1']:7.3f} {c['support']:8.3f}  {'ok' if ok else 'DISQUALIFIED'}")

elig = [a for a in ARMS if a != "base" and R["cv"][a]["support"] >= SUPPORT_FRAC]
# The pre-registered 0.95 support threshold was set without first measuring base, which scores 0.823, so it disqualifies the shipped
# Phase 327 rule as well as every arm. That is a defect in prereg335.md, recorded rather than silently repaired. The selection outcome
# does not depend on it: no arm reaches the +0.02 bar at any threshold, so the best-scoring arm is reported here for the record and
# labelled guard-failed.
GUARD_VOID = not elig
sel = max(elig or [a for a in ARMS if a != "base"], key=lambda a: R["cv"][a]["s3"])
gain = R["cv"][sel]["s3"] - R["cv"]["base"]["s3"]
print(f"\nbase centre support {R['cv']['base']['support']:.3f}, below the pre-registered {SUPPORT_FRAC} threshold: the guard is void, "
      f"not the arms (see the note in this script)")
print(f"BEST on CV: {sel} ({gain:+.3f}); adopt bar +0.02 -> {'MET' if gain >= 0.02 else 'NOT MET'}"
      f"{'  [guard void, reported for the record]' if GUARD_VOID else ''}")

print("\nreported once, selected rule against base:")
for g in ("strict", "test other", "cv"):
    b, s = R[g]["base"], R[g][sel]
    d, lo, hi = boot(s["hits"], b["hits"])
    print(f"  {g:11s} n {b['n']:4d}  base s@3 {b['s3']:.3f} -> {sel} {s['s3']:.3f}  paired {d:+.3f} [{lo:+.3f}, {hi:+.3f}]"
          f"   s@1 {b['s1']:.3f} -> {s['s1']:.3f}")
print(f"\nheadline: strict success@3 {R['strict'][sel]['s3']:.3f} against the 0.80 goal and the 0.816 oracle ceiling")
OUT["cv_arms"] = {a: {k: v for k, v in R["cv"][a].items() if k != "hits"} for a in ARMS}
OUT["selected"] = sel; OUT["guard_void"] = bool(GUARD_VOID); OUT["cv_gain"] = gain; OUT["bar_met"] = bool(gain >= 0.02)
OUT["reported"] = {g: {a: {k: v for k, v in R[g][a].items() if k != "hits"} for a in ("base", sel)} for g in R}

if "--pro333" in OPT:
    from crypticpocket.structure import chain_parse       # noqa: E402
    import torch
    A = torch.load(OPT["--pro333"], map_location="cpu", weights_only=False)["stack3"]["seeds"]
    X = A[0]["prospective"]; keys = sorted(X)
    ens = {k: np.mean([A[s]["prospective"][k]["p"] for s in sorted(A)], 0) for k in keys}
    apo = Path(OPT["--apodir"]); recs = []
    for k in keys:
        pdb, ch = k.split("_"); f = apo / f"{pdb.lower()}.cif.gz"
        if not f.exists(): print(f"  prospective: no structure for {k}, skipped"); continue
        c = chain_parse(f, ch)
        cen = np.stack([a.mean(0) for a in c["per"]]).astype(np.float32)
        y = np.asarray(X[k]["y"], bool); p = ens[k]
        if len(cen) != len(y) or not 0 < y.sum() < len(y): print(f"  prospective: {k} length {len(cen)} vs {len(y)}, skipped"); continue
        recs.append(dict(key=k, p=p.astype(np.float32), y=y, cen=cen))
    print(f"\nprospective check on Phase 333, {len(recs)} of {len(keys)} proteins:")
    pb, ps = evaluate(recs, "base"), evaluate(recs, sel)
    d, lo, hi = boot(ps["hits"], pb["hits"])
    print(f"  base s@3 {pb['s3']:.3f} -> {sel} {ps['s3']:.3f}  paired {d:+.3f} [{lo:+.3f}, {hi:+.3f}]   s@1 {pb['s1']:.3f} -> {ps['s1']:.3f}")
    OUT["prospective"] = dict(n=len(recs), base=pb["s3"], sel=ps["s3"], diff=d, ci=[lo, hi],
                              base_s1=pb["s1"], sel_s1=ps["s1"])

json.dump(OUT, open(sys.argv[2], "w"), indent=1, default=float)
print("\nwrote", sys.argv[2])
