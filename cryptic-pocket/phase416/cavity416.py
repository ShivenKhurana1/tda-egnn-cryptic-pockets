#!/usr/bin/env python3
"""Phase 416: the geometric cavity generator described in prereg416.md section 1.

Alpha spheres as in fpocket, plus a LIGSITE-style buriedness filter. Importable and side-effect free.

NOTHING HERE READS A PROBABILITY. The only inputs are a chain's heavy-atom coordinates and its
per-residue centroids; GATE D in the sweep proves it by recomputing with reversed probabilities.
"""
import numpy as np
from scipy.spatial import Delaunay, cKDTree
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import connected_components

R_MIN, R_MAX = 3.4, 6.2            # fpocket's published alpha-sphere window; not swept
BURY_RADIUS = 8.0                  # LIGSITE-style neighbour count radius


def atoms(r):
    """A chain's heavy atoms, and the residue index owning each."""
    per = [np.asarray(a, dtype=np.float64) for a in r["per"]]
    A = np.vstack(per)
    own = np.concatenate([np.full(len(a), i, dtype=np.int64) for i, a in enumerate(per)])
    return A, own


def spheres(r):
    """Alpha-sphere centres, radii and buriedness for one chain. Cacheable; no parameters swept."""
    A, own = atoms(r)
    if len(A) < 5:
        return np.zeros((0, 3)), np.zeros(0), np.zeros(0, dtype=np.int64), A
    S = Delaunay(A).simplices
    p0 = A[S[:, 0]]
    M = 2.0 * (A[S[:, 1:]] - p0[:, None, :])
    b = (A[S[:, 1:]] ** 2).sum(2) - (p0 ** 2).sum(1)[:, None]
    ok = np.abs(np.linalg.det(M)) > 1e-8
    c = np.full((len(S), 3), np.nan)
    if ok.any():
        c[ok] = np.linalg.solve(M[ok], b[ok])
    rad = np.linalg.norm(c - p0, axis=1)
    keep = ok & (rad >= R_MIN) & (rad <= R_MAX)
    c, rad = c[keep], rad[keep]
    nb = cKDTree(A).query_ball_point(c, BURY_RADIUS, return_length=True) if len(c) else \
        np.zeros(0, dtype=np.int64)
    return c, rad, np.asarray(nb, dtype=np.int64), A


def cluster(c, nb, bury, link, minsph):
    """Cluster buried sphere centres by single linkage; return a list of centre arrays."""
    sel = c[nb >= bury]
    if len(sel) < minsph:
        return []
    pr = cKDTree(sel).query_pairs(link, output_type="ndarray")
    Gm = coo_matrix((np.ones(len(pr)), (pr[:, 0], pr[:, 1])), shape=(len(sel), len(sel)))
    nl, lab = connected_components(Gm, directed=False)
    out = []
    for l in range(nl):
        m = lab == l
        if int(m.sum()) >= minsph:
            out.append(sel[m])
    return out


def to_pockets(cen, groups, m):
    """Turn cavity centres into Phase 327-shaped pockets: the m residues nearest each cavity."""
    out = []
    for g in groups:
        ctr = g.mean(0)
        idx = np.argsort(np.linalg.norm(cen - ctr, axis=1), kind="stable")[:m]
        out.append(dict(idx=idx, nsph=len(g), score=float(len(g)),
                        centre=cen[idx].mean(0), cavity_centre=ctr))
    out.sort(key=lambda q: -q["score"])
    return out


def cavities(r, bury, link, m, minsph, cache=None):
    """cache, when given, is the (centres, buriedness) pair the sweep stores per chain."""
    if cache is not None:
        c, nb = cache
    else:
        c, _rad, nb, _A = spheres(r)
    return to_pockets(r["cen"], cluster(c, nb, bury, link, minsph), m)


def random_pockets(cen, k, m, rng):
    """The matched control: k pockets of m residues each, seeded at uniformly random residues."""
    if k <= 0:
        return []
    seeds = rng.choice(len(cen), size=min(k, len(cen)), replace=False)
    out = []
    for s in seeds:
        idx = np.argsort(np.linalg.norm(cen - cen[s], axis=1), kind="stable")[:m]
        out.append(dict(idx=idx, nsph=0, score=0.0, centre=cen[idx].mean(0),
                        cavity_centre=cen[s]))
    return out
