#!/usr/bin/env python3
"""Phase 350: per-pocket openability on the Phase 337 union pool, from the apo coordinates alone.

Pool, identical to Phase 338: Phase 327 greedy grouping of the 100 most probable residues at d = 12, top 10 by summed
probability, plus all apo P2Rank pockets, merged at residue-index Jaccard 0.5 keeping the higher-scoring member. Pocket residue
sets are never recomputed on a deformed structure, so an arm can only reorder the pool.

Deformation, as pre-registered: the ten softest elastic network modes, heavy atoms moved rigidly with their residue centre,
amplitude for the softest mode set to 1.5 A RMSD and scaled by sqrt(lam_1 / lam_k) so every mode spends the same elastic
energy. Both directions, so twenty deformed structures per chain.

Cavity volume is Phase 283's own detector over a local box: the deformed heavy atoms within 15 A of the pocket's own atoms.
Absolute counts are therefore not comparable to Phase 338's `vox`; only the change across deformations is used. Only voxels
within 4 A of the pocket atoms are counted, so the box edge cannot reach them.

usage: open350.py <p327_records.pkl> <stage> [out.pkl] [--modes N] [--chains N]
  stage check  assert the fast cavity path equals Phase 283's own over a sample of pockets
  stage time   time one chain and print the projected total
  stage feats  compute the features for every cv and strict chain
"""
import pickle, sys, time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import numpy as np
from scipy.spatial import cKDTree

CP = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(CP / "phase283")); sys.path.insert(0, str(CP / "phase327")); sys.path.insert(0, str(CP / "phase350"))
A = sys.argv[1:]; sys.argv = sys.argv[:1] + [A[0]]
import cavity_voxels as CV                                 # noqa: E402
from cavity_voxels import grid_voxels, site_voxel_count   # noqa: E402
from pockets327 import pockets, judge, p2rank_pockets      # noqa: E402
from enm350 import modes                                   # noqa: E402

KGROW, DGROW, NGROW, MERGE = 100, 12.0, 10, 0.5
RMSD1 = 1.5     # A, amplitude of the softest mode
BOX = 15.0      # A, local box around the pocket atoms
SITE_R = 4.0    # A, Phase 283's site_voxel_count radius
NMODE = 10
R = None


def load(path):
    global R
    R = pickle.load(open(path, "rb"))


def merge(cand):
    out = []
    for q in sorted(cand, key=lambda z: -z["score"]):
        a = set(q["idx"].tolist())
        if any(len(a & set(k["idx"].tolist())) / len(a | set(k["idx"].tolist())) >= MERGE for k in out): continue
        out.append(q)
    return out


def pool(r):
    """The Phase 337 / 338 union pool, same code path."""
    grown = pockets(r["p"], r["cen"], "grow", KGROW, DGROW)[:NGROW]
    p2 = p2rank_pockets(r, False)
    for q in grown: q["src"] = 0
    for q in p2:
        q["src"] = 1
        q["score"] = float(r["p"][q["idx"]].sum())
    return merge(grown + p2)


def amplitudes(lam, n):
    """Equal elastic energy per mode. Eigenvectors are unit norm, so a displacement a*u has RMSD a/sqrt(n)."""
    a1 = RMSD1 * np.sqrt(n)
    return a1 * np.sqrt(lam[0] / lam)


def pocket_volume(per, g, box=BOX):
    """Cavity voxels within SITE_R of the pocket's atoms, with the grid built over a local box of atoms within `box`.
    Reference path: Phase 283's grid_voxels over the whole local box, then site_voxel_count. Correct but wasteful, because
    every voxel further than SITE_R from the pocket is computed and then discarded. Kept for the equivalence assertion."""
    pa = np.concatenate([per[x] for x in g])
    at = np.concatenate(per)
    near = cKDTree(pa).query_ball_point(at, box, return_length=True) > 0
    vox = grid_voxels(at[near])
    return site_voxel_count(vox, pa, SITE_R)


def pocket_volume_fast(per, g, box=BOX, spacing=1.5, exclude_r=1.6, near_r=4.5, ray_len=7.0, ray_step=1.4,
                       block_frac=0.85):
    """Identical count to pocket_volume, with the grid restricted to the shell site_voxel_count would keep.

    The grid origin and spacing are taken from the same local atom set as the reference path, so the candidate points are a
    subset of the reference grid at the same absolute positions, and the ray test is Phase 283's own: its RAYS, its
    RAY_CLEARANCE, its parameters. Equivalence is asserted on a sample in stage `check`, not assumed."""
    pa = np.concatenate([per[x] for x in g])
    at = np.concatenate(per)
    atoms = at[cKDTree(pa).query_ball_point(at, box, return_length=True) > 0]
    lo, hi = atoms.min(0) - near_r, atoms.max(0) + near_r
    axes = [np.arange(lo[d], hi[d], spacing) for d in range(3)]
    # keep only the grid planes that can hold a point within SITE_R of a pocket atom
    plo, phi = pa.min(0) - SITE_R, pa.max(0) + SITE_R
    sel = [ax[(ax >= plo[d] - spacing) & (ax <= phi[d] + spacing)] for d, ax in enumerate(axes)]
    if min(len(x) for x in sel) == 0: return 0
    gx, gy, gz = np.meshgrid(*sel, indexing="ij")
    grid = np.stack([gx.ravel(), gy.ravel(), gz.ravel()], 1)
    tree = cKDTree(atoms)
    d_near, _ = tree.query(grid, distance_upper_bound=near_r)
    keep = np.isfinite(d_near) & (d_near > exclude_r)
    ptree = cKDTree(pa)
    d_site, _ = ptree.query(grid, distance_upper_bound=SITE_R)
    keep &= np.isfinite(d_site)
    cand = grid[keep]
    if len(cand) == 0: return 0
    ts = np.arange(ray_step, ray_len + 1e-9, ray_step)
    samples = cand[:, None, None, :] + CV.RAYS[None, :, None, :] * ts[None, None, :, None]
    dist, _ = tree.query(samples.reshape(-1, 3), distance_upper_bound=CV.RAY_CLEARANCE)
    hit = np.isfinite(dist).reshape(len(cand), len(CV.RAYS), len(ts)).any(2)
    return int((hit.mean(1) >= block_frac).sum())


def base_rows(r, pk, J):
    """The pool with its labels and psum, and openability undefined. Used when the mode spectrum is degenerate, so that such a
    chain keeps its denominator and an openability arm falls back to the reference ordering on it."""
    return [dict(src=int(q["src"]), size=int(len(q["idx"])), psum=float(q["score"]), v0=None,
                 open_max=None, open_mean=None, open_slope=None, open_frac=None, hinge=None,
                 hit=bool(j["dcc"] <= 8), dcc=float(j["dcc"])) for q, j in zip(pk, J)]


def one(i, nmode=NMODE):
    try:
        return _one(i, nmode)
    except Exception as e:                                       # one bad chain must not kill the run
        r = R[i]
        try:
            pk = pool(r); J = judge(r, pk); rows = base_rows(r, pk, J)
        except Exception:
            rows = []
        return i, dict(key=r["key"], group=r["group"], n=len(r["cen"]), rows=rows, error=f"{type(e).__name__}: {e}")


def _one(i, nmode=NMODE):
    r = R[i]
    cen = np.asarray(r["cen"], float); per = [np.asarray(a, float) for a in r["per"]]
    pk = pool(r); J = judge(r, pk)
    if len(cen) < 20:
        return i, dict(key=r["key"], group=r["group"], n=len(cen), rows=base_rows(r, pk, J), degenerate="too short")
    lam, U = modes(cen, nmode)
    # Gate 0a's own guard, carried over: a non-positive eigenvalue makes the equal-energy amplitude undefined.
    if not np.isfinite(lam).all() or (lam <= 1e-9).any():
        return i, dict(key=r["key"], group=r["group"], n=len(cen), rows=base_rows(r, pk, J), degenerate="spectrum")
    amp = amplitudes(lam, len(cen))
    assert np.isfinite(amp).all(), "non-finite amplitude"
    v0 = [pocket_volume_fast(per, q["idx"]) for q in pk]
    gain = np.zeros((len(pk), nmode, 2))
    for k in range(nmode):
        for s, sign in enumerate((+1.0, -1.0)):
            d = sign * amp[k] * U[k]
            perd = [per[j] + d[j] for j in range(len(per))]
            for pi, q in enumerate(pk):
                gain[pi, k, s] = pocket_volume_fast(perd, q["idx"]) - v0[pi]
    # hinge: mean pairwise cosine of residue displacement within the pocket, averaged over the retained modes
    rows = []
    for pi, (q, j) in enumerate(zip(pk, J)):
        g = q["idx"]
        if len(g) > 1:
            cs = []
            for k in range(nmode):
                u = U[k][g]; nrm = np.linalg.norm(u, axis=1)
                ok = nrm > 1e-12
                if ok.sum() > 1:
                    uu = u[ok] / nrm[ok, None]
                    M = uu @ uu.T
                    cs.append((M.sum() - np.trace(M)) / (len(uu) * (len(uu) - 1)))
            hinge = float(np.mean(cs)) if cs else 0.0
        else:
            hinge = 1.0
        gk = gain[pi].mean(1)                                    # mean over the two directions, per mode
        rows.append(dict(src=int(q["src"]), size=int(len(g)), psum=float(q["score"]), v0=int(v0[pi]),
                         open_max=float(gain[pi].max()), open_mean=float(gain[pi].mean()),
                         open_slope=float(np.polyfit(np.arange(nmode), gk, 1)[0]) if np.isfinite(gk).all() else 0.0,
                         open_frac=float((gain[pi] > 0).mean()), hinge=hinge,
                         hit=bool(j["dcc"] <= 8), dcc=float(j["dcc"])))
    return i, dict(key=r["key"], group=r["group"], n=len(cen), rows=rows)


if __name__ == "__main__":
    REC, STAGE = A[0], A[1]
    nmode = int(A[A.index("--modes") + 1]) if "--modes" in A else NMODE
    load(REC)
    # optional --group restricts the rebuild to one group; absent, the pre-registered cv+strict set, unchanged
    grp = A[A.index("--group") + 1] if "--group" in A else None
    want = (grp,) if grp else ("cv", "strict")
    idx = [i for i, r in enumerate(R) if r["group"] in want]
    print(f"records {len(R)}  {grp or 'cv+strict'} {len(idx)}  modes {nmode}")
    if STAGE == "check":
        nerr = n = 0
        for i in idx[:6]:
            r = R[i]; per = [np.asarray(a, float) for a in r["per"]]
            for q in pool(r)[:6]:
                a, b = pocket_volume(per, q["idx"]), pocket_volume_fast(per, q["idx"])
                n += 1; nerr += (a != b)
                if a != b: print(f"  MISMATCH {r['key']} size {len(q['idx'])}: ref {a} fast {b}")
        print(f"equivalence: {n - nerr}/{n} pockets identical")
        sys.exit(0 if nerr == 0 else 1)
    if STAGE == "time":
        t0 = time.time(); i, d = one(idx[0], nmode); dt = time.time() - t0
        print(f"chain {d['key']}  residues {d['n']}  pockets {len(d['rows'])}  {dt:.1f}s")
        print(f"projected {len(idx)} chains single core {dt * len(idx) / 3600:.1f} h   over 4 workers "
              f"{dt * len(idx) / 3600 / 4:.1f} h")
        sys.exit(0)
    assert STAGE == "feats", f"unknown stage {STAGE}"
    OUT = A[2]
    nch = int(A[A.index("--chains") + 1]) if "--chains" in A else len(idx)
    idx = idx[:nch]
    t0 = time.time(); out = {}
    with ProcessPoolExecutor(4, initializer=load, initargs=(REC,)) as ex:
        for k, (i, d) in enumerate(ex.map(one, idx, [nmode] * len(idx), chunksize=4)):
            out[i] = d
            if k % 50 == 0: print(f"  {k}/{len(idx)}  {time.time() - t0:.0f}s", flush=True)
    pickle.dump(dict(nmode=nmode, rmsd1=RMSD1, box=BOX, site_r=SITE_R, out=out), open(OUT, "wb"))
    nerr = [d["key"] for d in out.values() if "error" in d]
    ndeg = [d["key"] for d in out.values() if "degenerate" in d]
    print(f"chains {len(out)}  pockets {sum(len(d['rows']) for d in out.values())}  {time.time() - t0:.0f}s -> {OUT}")
    print(f"degenerate (openability undefined, falls back to the reference ordering): {len(ndeg)} {ndeg}")
    print(f"errors: {len(nerr)} {nerr}")
