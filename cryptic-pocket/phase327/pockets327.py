#!/usr/bin/env python3
"""Phase 327a: pocket-level output from the per-residue probabilities, no retraining and no external tools (the grouping must run
inside the public tool). Pre-registered before any output:
  Grouping methods (candidate residues = the K most probable):
    link  single-linkage clusters of candidates, residues joined when their heavy-atom centroids are <= d A apart
    grow  repeatedly take the most probable unassigned candidate and claim every unassigned candidate within d A of it
  Pockets of fewer than 3 residues are dropped; pockets are ranked by the sum of their residue probabilities. Grid: K in {20, 30, 40},
  d in {6, 8, 10} for link and {8, 10, 12} for grow (18 configurations).
  Hit: pocket centre (probability-weighted mean of residue centroids) within 8 A of the site centre (mean of the site residues'
  centroids). Also reported: overlap hit (the pocket contains a site residue) and 6 A.
  Selection: the configuration with the best CV success@3 among those whose mean top-3 pocket size is <= 25 residues and whose pooled
  site precision over the top-3 pocket residues is >= 0.8 x the precision of the plain top-20 residue list. Chosen on CV only, then
  reported once on test other and strict.
  Baselines: the top-20 residue list taken as one pocket; P2Rank's own apo pockets in its order; P2Rank pockets re-ranked by summed
  model probability (needs P2Rank, so not a tool candidate).
usage: pockets327.py <records.pkl> [--config method,K,d]"""
import pickle, sys
import numpy as np
from scipy.sparse.csgraph import connected_components
from scipy.spatial import cKDTree
R = pickle.load(open(sys.argv[1], "rb")); GROUPS = ("cv", "test other", "strict")
G = {g: [r for r in R if r["group"] == g] for g in GROUPS}


def pockets(p, cen, method, K, d, min_size=3):
    cand = np.argsort(-p, kind="stable")[:K]
    out = []
    if method == "link":
        pairs = cKDTree(cen[cand]).query_pairs(d, output_type="ndarray")
        from scipy.sparse import coo_matrix
        A = coo_matrix((np.ones(len(pairs)), (pairs[:, 0], pairs[:, 1])), shape=(len(cand), len(cand)))
        _, lab = connected_components(A, directed=False)
        groups = [cand[lab == l] for l in np.unique(lab)]
    else:
        left = list(cand); groups = []
        while left:
            s = left[0]; dd = np.linalg.norm(cen[left] - cen[s], axis=1)
            take = [left[i] for i in np.where(dd <= d)[0]]; groups.append(np.array(take)); left = [x for x in left if x not in set(take)]
    for g in groups:
        if len(g) < min_size: continue
        w = p[g]; out.append(dict(idx=g, score=float(w.sum()), centre=(cen[g] * w[:, None]).sum(0) / w.sum()))
    return sorted(out, key=lambda q: -q["score"])


def judge(r, pk):
    sc = r["cen"][r["y"]].mean(0)
    return [dict(dcc=float(np.linalg.norm(q["centre"] - sc)), overlap=bool(r["y"][q["idx"]].any()), n=len(q["idx"]), n_site=int(r["y"][q["idx"]].sum())) for q in pk]


def p2rank_pockets(r, rescore):
    out = []
    for k in np.unique(r["p2k"][r["p2k"] > 0]):
        g = np.where(r["p2k"] == k)[0]
        w = r["p"][g] if rescore else np.ones(len(g))
        out.append(dict(idx=g, score=float(r["p"][g].sum()) if rescore else -float(k), centre=(r["cen"][g] * w[:, None]).sum(0) / w.sum()))
    return sorted(out, key=lambda q: -q["score"])


def summarise(J, top=3, cut=8.0):
    s1 = np.mean([any(j["dcc"] <= cut for j in js[:1]) for js in J]); s3 = np.mean([any(j["dcc"] <= cut for j in js[:top]) for js in J])
    s3_6 = np.mean([any(j["dcc"] <= 6.0 for j in js[:top]) for js in J]); o3 = np.mean([any(j["overlap"] for j in js[:top]) for js in J])
    n = [sum(j["n"] for j in js[:top]) for js in J]; ns = [sum(j["n_site"] for j in js[:top]) for js in J]
    size = np.mean([np.mean([j["n"] for j in js[:top]]) if js else 0 for js in J]); npk = np.mean([min(len(js), top) for js in J])
    return dict(s1=s1, s3=s3, s3_6=s3_6, o3=o3, prec=sum(ns) / max(sum(n), 1), size=size, shown=np.mean(n), npk=npk)


def fmt(m): return (f"success@1 {m['s1']:.3f}  @3 {m['s3']:.3f}  @3(6A) {m['s3_6']:.3f}  overlap@3 {m['o3']:.3f}  precision {m['prec']:.3f}  "
                    f"pockets {m['npk']:.1f}  size {m['size']:.1f}  shown {m['shown']:.1f}")


def top20(r):
    g = np.argsort(-r["p"], kind="stable")[:20]; w = r["p"][g]
    return [dict(idx=g, score=1.0, centre=(r["cen"][g] * w[:, None]).sum(0) / w.sum())]


CONFIGS = [("link", K, d) for K in (20, 30, 40) for d in (6, 8, 10)] + [("grow", K, d) for K in (20, 30, 40) for d in (8, 10, 12)]
if __name__ == "__main__":
    print("chains:", {g: len(v) for g, v in G.items()})
    base = {g: summarise([judge(r, top20(r)) for r in G[g]], top=1) for g in GROUPS}
    p20 = {g: np.mean([r["y"][np.argsort(-r["p"])[:20]].mean() for r in G[g]]) for g in GROUPS}
    for g in GROUPS: print(f"top-20 list as one pocket  {g:10s} " + fmt(base[g]))
    for rs, name in ((False, "P2Rank own order"), (True, "P2Rank re-ranked by model")):
        for g in GROUPS: print(f"{name:26s} {g:10s} " + fmt(summarise([judge(r, p2rank_pockets(r, rs)) for r in G[g]])))
    if "--config" in sys.argv:
        m, K, d = sys.argv[sys.argv.index("--config") + 1].split(","); best = (m, int(K), float(d))
    else:
        print("\nCV grid (selection instrument; guard: size <= 25, precision >= 0.8 x pooled top-20 precision "
              f"{0.8 * sum(r['y'][np.argsort(-r['p'])[:20]].sum() for r in G['cv']) / (20 * len(G['cv'])):.3f})")
        P20 = sum(r["y"][np.argsort(-r["p"])[:20]].sum() for r in G["cv"]) / (20 * len(G["cv"]))
        res = {}
        for c in CONFIGS:
            res[c] = summarise([judge(r, pockets(r["p"], r["cen"], *c)) for r in G["cv"]])
            ok = res[c]["size"] <= 25 and res[c]["prec"] >= 0.8 * P20
            print(f"  {c[0]} K={c[1]:2d} d={c[2]:4.1f} {'ok ' if ok else 'out'} " + fmt(res[c]))
        best = max([c for c in CONFIGS if res[c]["size"] <= 25 and res[c]["prec"] >= 0.8 * P20], key=lambda c: res[c]["s3"])
    print(f"\nSELECTED {best}; reported once on every group:")
    for g in GROUPS: print(f"  {g:10s} " + fmt(summarise([judge(r, pockets(r['p'], r['cen'], *best)) for r in G[g]])))
    # paired protein bootstrap (2000 draws): selected pockets success@3 minus each baseline's own success@3
    rng = np.random.default_rng(0)
    for g in GROUPS:
        a = np.array([any(j["dcc"] <= 8 for j in judge(r, pockets(r["p"], r["cen"], *best))[:3]) for r in G[g]], float)
        for name, f in (("top-20 list", lambda r: top20(r)), ("P2Rank re-ranked", lambda r: p2rank_pockets(r, True))):
            b = np.array([any(j["dcc"] <= 8 for j in judge(r, f(r))[:3]) for r in G[g]], float); dd = a - b
            bs = [dd[rng.integers(0, len(dd), len(dd))].mean() for _ in range(2000)]
            print(f"  {g:10s} minus {name:16s} {dd.mean():+.3f} [{np.percentile(bs, 2.5):+.3f}, {np.percentile(bs, 97.5):+.3f}]")
