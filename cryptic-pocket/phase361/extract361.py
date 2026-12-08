#!/usr/bin/env python3
"""Phase 361: tune pocket extraction on the 60-chain val split, score test once.

Protocol fixed in scope361.md before any test number was computed:
  select on  mean(val DCC@1, DCC@3, Jac@1, Jac@3)   -- one scalar, argmax over the grid
  report     test for the baseline and the single selected config only

usage: python3 -I extract361.py <out.json>
"""
import json, sys, itertools
from pathlib import Path
import numpy as np

HERE = Path(__file__).resolve().parent
CP = HERE.parent
sys.path.insert(0, str(CP / "phase359")); sys.path.insert(0, str(CP.parent / "tool"))
from crypticpocket import structure as S
from cofactors359 import STAGE

ARMS = [("full", CP / "phase286" / "results" / "phase286_full_preds.pt"),
        ("base", CP / "phase287" / "results" / "phase287_base_preds.pt"),
        ("global_attn", CP / "phase287" / "results" / "phase287_global_attn_preds.pt")]

DCC_T, JAC_T, N_CAND, KS, N_BOOT = 8.0, 0.25, 30, (1, 3, 5, 10), 5000
R_GRID = (8.0, 10.0, 12.0, 14.0)
N_GRID = (None, 8, 10, 12, 14, 16, 20)
W_GRID = (0.0, 0.05, 0.1, 0.2, 0.4)
BASELINE = (12.0, None, 0.0)


def load(split):
    """{key: (p_consensus, y, loc_centred, tc_centred)} over the 24 models."""
    import torch
    p_acc, y_ref, c_acc, tc_ref = {}, {}, {}, {}
    for name, path in ARMS:
        d = torch.load(path, map_location="cpu", weights_only=False)
        assert d["arm"] == name
        for s in range(8):
            for k, rec in d["seeds"][s][split].items():
                kk = (k[0].lower(), k[1])
                p_acc.setdefault(kk, []).append(np.asarray(rec["p"], np.float64))
                c_acc.setdefault(kk, []).append(np.asarray(rec["c"], np.float64))
                y = np.asarray(rec["y"], np.int8)
                if kk in y_ref: assert np.array_equal(y_ref[kk], y), f"label disagreement {kk}"
                else: y_ref[kk] = y
                tc_ref.setdefault(kk, np.asarray(rec["tc"], np.float64))
    assert all(len(v) == 24 for v in p_acc.values()), "expected 3 arms x 8 seeds"
    return {k: (np.mean(np.stack(p_acc[k]), 0), y_ref[k].astype(bool),
                np.mean(np.stack(c_acc[k]), 0), tc_ref[k]) for k in p_acc}


def grow(p, ca, r, k=N_CAND):
    """Greedy grow: seed at highest remaining probability, absorb residues within r A, remove."""
    left, out = np.ones(len(p), bool), []
    for _ in range(k):
        if not left.any(): break
        i = int(np.flatnonzero(left)[np.argmax(p[left])])
        mem = np.flatnonzero(left & (np.linalg.norm(ca - ca[i], axis=1) <= r))
        if len(mem) == 0:
            left[i] = False; continue
        out.append(mem)
        left[mem] = False
    return out


def finish(members, p, ca, N, w, loc):
    """Trim to top-N by probability, recompute weighted centre, rank by prob_sum*exp(-w*d_loc)."""
    cands = []
    for mem in members:
        if N is not None and len(mem) > N:
            mem = mem[np.argsort(-p[mem])[:N]]
        q = p[mem]
        ctr = (q[:, None] * ca[mem]).sum(0) / max(q.sum(), 1e-9)
        s = float(q.sum()) * (np.exp(-w * float(np.linalg.norm(ctr - loc))) if w else 1.0)
        cands.append((s, ctr, set(mem.tolist())))
    cands.sort(key=lambda c: -c[0])
    return cands


def hits(cands, tc, lab):
    dcc = [float(np.linalg.norm(c[1] - tc)) <= DCC_T for c in cands]
    jac = [(len(c[2] & lab) / len(c[2] | lab) if (c[2] | lab) else 0.0) >= JAC_T for c in cands]
    return ({k: any(dcc[:k]) for k in KS}, {k: any(jac[:k]) for k in KS})


def geom(split_data):
    """Per-chain CA, file-frame site centre, label set, file-frame loc centre."""
    S.set_residue_map(1)
    g = {}
    for (pdb, chain), (p, y, c, tc) in sorted(split_data.items()):
        ca = S.chain_parse(str(STAGE / f"{pdb}.cif"), chain)["ca"].astype(float)
        assert len(ca) == len(p), f"{pdb}_{chain}: {len(ca)} CA vs {len(p)} preds"
        off = ca.mean(0)
        assert np.linalg.norm((ca[y].mean(0) - off) - tc) < 1e-3, f"{pdb}_{chain}: frame broken"
        g[(pdb, chain)] = (p, ca, ca[y].mean(0), set(np.flatnonzero(y).tolist()), c + off)
    return g


def evaluate(g, cfg):
    r, N, w = cfg
    D = {k: [] for k in KS}; J = {k: [] for k in KS}
    for key, (p, ca, tc, lab, loc) in g.items():
        d, j = hits(finish(grow(p, ca, r), p, ca, N, w, loc), tc, lab)
        for k in KS: D[k].append(d[k]); J[k].append(j[k])
    return D, J


def boot(a, b, rng):
    a, b = np.asarray(a, float), np.asarray(b, float)
    i = rng.integers(0, len(a), size=(N_BOOT, len(a)))
    d = (a[i] - b[i]).mean(1)
    return float(a.mean() - b.mean()), (float(np.percentile(d, 2.5)), float(np.percentile(d, 97.5)))


def main():
    out_path = Path(sys.argv[1])
    val_g, test_g = geom(load("val")), geom(load("test"))
    print(f"val {len(val_g)} chains, test {len(test_g)} chains, "
          f"overlap {len(set(val_g) & set(test_g))}")

    # frame check: loc head @1 on test must reproduce Phase 360's 0.610
    loc1 = np.mean([np.linalg.norm(loc - tc) <= DCC_T for _, _, tc, _, loc in test_g.values()])
    print(f"loc head @1 DCC on test = {loc1:.3f}  (Phase 360 reported 0.610)")
    assert abs(loc1 - 0.610) < 0.02, f"frame/loader mismatch: {loc1:.3f}"

    # --- val grid. grow depends only on r, so grow once per (chain, r).
    print(f"\nval grid: {len(R_GRID)}x{len(N_GRID)}x{len(W_GRID)} = "
          f"{len(R_GRID)*len(N_GRID)*len(W_GRID)} configs")
    grown = {r: {k: grow(v[0], v[1], r) for k, v in val_g.items()} for r in R_GRID}
    val_rows = []
    for r, N, w in itertools.product(R_GRID, N_GRID, W_GRID):
        D = {k: [] for k in KS}; J = {k: [] for k in KS}
        for key, (p, ca, tc, lab, loc) in val_g.items():
            d, j = hits(finish(grown[r][key], p, ca, N, w, loc), tc, lab)
            for k in KS: D[k].append(d[k]); J[k].append(j[k])
        obj = float(np.mean([np.mean(D[1]), np.mean(D[3]), np.mean(J[1]), np.mean(J[3])]))
        val_rows.append(dict(r=r, N=N, w=w, obj=obj,
                             dcc={k: float(np.mean(D[k])) for k in KS},
                             jac={k: float(np.mean(J[k])) for k in KS}))
    val_rows.sort(key=lambda q: -q["obj"])
    base_val = next(q for q in val_rows if (q["r"], q["N"], q["w"]) == BASELINE)
    sel = val_rows[0]
    print(f"\nbaseline on val: r={BASELINE[0]} N={BASELINE[1]} w={BASELINE[2]}  obj={base_val['obj']:.4f}")
    print(f"selected on val: r={sel['r']} N={sel['N']} w={sel['w']}  obj={sel['obj']:.4f}")
    print("\ntop 8 val configs:")
    for q in val_rows[:8]:
        print(f"  r={q['r']:<5} N={str(q['N']):<5} w={q['w']:<5} obj={q['obj']:.4f}  "
              f"DCC@1={q['dcc'][1]:.3f} Jac@1={q['jac'][1]:.3f}")

    # --- test, scored once, baseline vs the one selected config
    cfg_sel = (sel["r"], sel["N"], sel["w"])
    print(f"\nscoring test once: baseline {BASELINE} vs selected {cfg_sel}")
    Db, Jb = evaluate(test_g, BASELINE)
    Ds, Js = evaluate(test_g, cfg_sel)
    rng = np.random.default_rng(361)
    test = {}
    print("\n=== TEST (scored once) ===")
    for nm, B, Sx in (("DCC", Db, Ds), ("Jaccard", Jb, Js)):
        print(f"\n{nm} <= {DCC_T} A" if nm == "DCC" else f"\n{nm} >= {JAC_T}")
        print("  k   baseline  selected   selected - baseline")
        for k in KS:
            m, ci = boot(Sx[k], B[k], rng)
            test[f"{nm}@{k}"] = dict(baseline=float(np.mean(B[k])), selected=float(np.mean(Sx[k])),
                                     diff=m, ci=list(ci))
            print(f" {k:2d}    {np.mean(B[k]):.3f}     {np.mean(Sx[k]):.3f}    "
                  f"{m:+.3f} [{ci[0]:+.3f}, {ci[1]:+.3f}]")
    json.dump(dict(baseline=list(BASELINE), selected=list(cfg_sel), loc_at1_test=float(loc1),
                   val_grid=val_rows, val_baseline=base_val, test=test),
              open(out_path, "w"), indent=1)
    print(f"\nwrote {out_path}")


if __name__ == "__main__":
    main()
