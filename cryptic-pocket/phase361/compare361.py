#!/usr/bin/env python3
"""Phase 361 follow-ups, both decided after the test scoring and labelled as such.

A. VAL ONLY: extend the grow radius past the grid edge. The selected r=14 sat on the
   boundary of scope361.md's grid, so the knob may not be saturated. Val is free to
   look at again; this deliberately does NOT re-score test.
B. Head-to-head of the tuned extractor against lacuna surface-fusion, paired per chain,
   reusing the lacuna hits already stored in phase360/p360sf_scores.json.

usage: python3 -I compare361.py <out.json>
"""
import json, sys, itertools
from pathlib import Path
import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from extract361 import (load, geom, grow, finish, hits, boot, KS, DCC_T, JAC_T,
                        N_GRID, W_GRID, BASELINE)

SELECTED = (14.0, 10, 0.0)
R_EXT = (8.0, 10.0, 12.0, 14.0, 16.0, 18.0, 22.0)


def main():
    out_path = Path(sys.argv[1])
    res = {}

    # ---- A. val-only boundary check
    val_g = geom(load("val"))
    print("A. VAL ONLY - is the grow radius saturated? (test NOT re-scored)")
    grown = {r: {k: grow(v[0], v[1], r) for k, v in val_g.items()} for r in R_EXT}
    rows = []
    for r, N, w in itertools.product(R_EXT, N_GRID, W_GRID):
        D = {k: [] for k in KS}; J = {k: [] for k in KS}
        for key, (p, ca, tc, lab, loc) in val_g.items():
            d, j = hits(finish(grown[r][key], p, ca, N, w, loc), tc, lab)
            for k in KS: D[k].append(d[k]); J[k].append(j[k])
        rows.append(dict(r=r, N=N, w=w, obj=float(np.mean(
            [np.mean(D[1]), np.mean(D[3]), np.mean(J[1]), np.mean(J[3])]))))
    best_per_r = {}
    for r in R_EXT:
        sub = [q for q in rows if q["r"] == r]
        b = max(sub, key=lambda q: q["obj"])
        best_per_r[r] = b
        print(f"   r={r:<5} best obj={b['obj']:.4f}  (N={b['N']}, w={b['w']})")
    gmax = max(rows, key=lambda q: q["obj"])
    print(f"   extended-grid val optimum: r={gmax['r']} N={gmax['N']} w={gmax['w']} obj={gmax['obj']:.4f}")
    print(f"   pre-registered selection:  r={SELECTED[0]} N={SELECTED[1]} w={SELECTED[2]} "
          f"obj={[q for q in rows if (q['r'],q['N'],q['w'])==SELECTED][0]['obj']:.4f}")
    res["val_extended"] = dict(best_per_r={str(k): v for k, v in best_per_r.items()},
                               extended_optimum=gmax, selected=list(SELECTED))

    # ---- B. head-to-head vs lacuna surface-fusion on test
    sf = json.loads((HERE.parent / "phase360" / "p360sf_scores.json").read_text())
    lac = {r["key"]: r for r in sf["rows"]}
    test_g = geom(load("test"))
    print(f"\nB. tuned extractor vs lacuna surface-fusion, {len(lac)} lacuna chains")
    E = {c: {k: [] for k in KS} for c in ("dcc", "jac")}
    L = {c: {k: [] for k in KS} for c in ("dcc", "jac")}
    B = {c: {k: [] for k in KS} for c in ("dcc", "jac")}
    n = 0
    for key, (p, ca, tc, labs, loc) in test_g.items():
        kk = f"{key[0]}_{key[1]}"
        if kk not in lac: continue
        n += 1
        ds, js = hits(finish(grow(p, ca, SELECTED[0]), p, ca, SELECTED[1], SELECTED[2], loc), tc, labs)
        db, jb = hits(finish(grow(p, ca, BASELINE[0]), p, ca, BASELINE[1], BASELINE[2], loc), tc, labs)
        for k in KS:
            E["dcc"][k].append(ds[k]); E["jac"][k].append(js[k])
            B["dcc"][k].append(db[k]); B["jac"][k].append(jb[k])
            L["dcc"][k].append(bool(lac[kk]["lac_dcc"][str(k)]))
            L["jac"][k].append(bool(lac[kk]["lac_jac"][str(k)]))
    print(f"   paired on {n} chains")
    rng = np.random.default_rng(3610)
    for crit, lbl in (("dcc", f"DCC <= {DCC_T:g} A"), ("jac", f"Jaccard >= {JAC_T}")):
        print(f"\n   {lbl}")
        print("    k  lacuna  ECL base  ECL tuned   tuned - lacuna")
        blk = {}
        for k in KS:
            d, ci = boot(E[crit][k], L[crit][k], rng)
            blk[k] = dict(lacuna=float(np.mean(L[crit][k])), ecl_base=float(np.mean(B[crit][k])),
                          ecl_tuned=float(np.mean(E[crit][k])), diff=d, ci=list(ci))
            star = "*" if (ci[0] > 0 or ci[1] < 0) else " "
            print(f"   {k:2d}   {np.mean(L[crit][k]):.3f}    {np.mean(B[crit][k]):.3f}     "
                  f"{np.mean(E[crit][k]):.3f}    {d:+.3f} [{ci[0]:+.3f}, {ci[1]:+.3f}] {star}")
        res[f"vs_lacuna_{crit}"] = blk
    res["n_paired"] = n
    json.dump(res, open(out_path, "w"), indent=1)
    print(f"\nwrote {out_path}")


if __name__ == "__main__":
    main()
