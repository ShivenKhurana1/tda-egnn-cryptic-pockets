#!/usr/bin/env python3
"""Phase 359 stage 2: does the stripped-cofactor void raise predicted probability on label-negative
residues, beyond what burial alone explains?

Pre-registered in scope359b.md. Instrument: the three on-disk 8-seed test dumps (phase286 full,
phase287 base, phase287 global_attn) over the 182 CryptoBench test chains.

usage: python3 -I stage2_359.py <out.json>
"""
import json, sys
from pathlib import Path

import numpy as np
from scipy.spatial import cKDTree

HERE = Path(__file__).resolve().parent
CP = HERE.parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(CP.parent / "tool"))
from crypticpocket.structure import AA1, chain_parse                     # noqa: E402
from cofactors359 import (STAGE, BURIED_ENCLOSURE, ENCLOSURE_R,          # noqa: E402
                          NEAR_CHAIN, classify, stripped_groups)

NEAR_GROUP = 5.0        # A, residue heavy atom to group heavy atom -> "cavity-lining"
BURIAL_R = 8.0          # A, burial proxy radius around the residue centroid
BURIAL_TOL = 15.0       # max |delta burial| allowed for a match
TOP_K = 20
N_BOOT = 5000

ARMS = [("full", CP / "phase286" / "results" / "phase286_full_preds.pt"),
        ("base", CP / "phase287" / "results" / "phase287_base_preds.pt"),
        ("global_attn", CP / "phase287" / "results" / "phase287_global_attn_preds.pt")]


def load_arms():
    import torch
    out, y_ref = {}, {}
    for name, path in ARMS:
        d = torch.load(path, map_location="cpu", weights_only=False)
        assert d["arm"] == name, (d["arm"], name)
        seeds = d["seeds"]
        assert sorted(seeds) == list(range(8)), sorted(seeds)
        per_chain = {}
        for s in range(8):
            for k, rec in seeds[s]["test"].items():
                kk = (k[0].lower(), k[1])
                per_chain.setdefault(kk, []).append(np.asarray(rec["p"], dtype=np.float64))
                y = np.asarray(rec["y"], dtype=np.int8)
                if kk in y_ref:
                    assert np.array_equal(y_ref[kk], y), f"label disagreement on {kk}"
                else:
                    y_ref[kk] = y
        out[name] = {k: np.mean(np.stack(v), 0) for k, v in per_chain.items()}
        assert all(len(v) == 8 for v in per_chain.values())
    keys = set(out[ARMS[0][0]])
    for name, _ in ARMS[1:]:
        assert set(out[name]) == keys, "arms cover different chains"
    return out, y_ref, sorted(keys)


def geometry(pdb, chain):
    """Per-residue burial proxy, and per-class min distance to each stripped group, in chain_parse order."""
    path = STAGE / f"{pdb}.cif"
    ch = chain_parse(str(path), chain)
    per = ch["per"]
    cen = np.stack([p.mean(0) for p in per])
    allxyz = np.concatenate(per)
    tree = cKDTree(allxyz)
    burial = np.asarray([len(tree.query_ball_point(c, BURIAL_R)) for c in cen], dtype=np.float64)

    groups = []
    for g in stripped_groups(str(path), set(AA1)):
        d_chain = float(tree.query(g["xyz"])[0].min())
        if d_chain > NEAR_CHAIN:
            continue
        enc = float(np.mean([len(tree.query_ball_point(a, ENCLOSURE_R)) for a in g["xyz"]]))
        gt = cKDTree(g["xyz"])
        dmin = np.asarray([gt.query(p)[0].min() for p in per], dtype=np.float64)
        groups.append(dict(resname=g["resname"], cls=g["cls"], n_atoms=g["n_atoms"],
                           enclosure=enc, d_chain=d_chain, dmin=dmin))
    return len(per), burial, groups


def match_indices(cav, oth, burial, rng):
    """Greedy nearest-neighbour burial matching, without replacement."""
    pool = list(oth)
    pairs = []
    for i in sorted(cav, key=lambda j: -burial[j]):
        if not pool:
            break
        d = [abs(burial[i] - burial[j]) for j in pool]
        b = int(np.argmin(d))
        if d[b] > BURIAL_TOL:
            continue
        pairs.append((i, pool.pop(b)))
    return pairs


def boot(vals, rng):
    v = np.asarray(vals, dtype=np.float64)
    if len(v) < 2:
        return (float("nan"), float("nan"))
    idx = rng.integers(0, len(v), size=(N_BOOT, len(v)))
    m = v[idx].mean(1)
    return (float(np.percentile(m, 2.5)), float(np.percentile(m, 97.5)))


def probe_stat(key, probe_groups, y, p, burial, rng):
    """One chain, one probe class: matched and unmatched delta on label-negative residues."""
    dmin = np.minimum.reduce([g["dmin"] for g in probe_groups])
    neg = np.flatnonzero(y == 0)
    cav = [int(i) for i in neg if dmin[i] <= NEAR_GROUP]
    oth = [int(i) for i in neg if dmin[i] > NEAR_GROUP]
    if len(cav) < 3 or len(oth) < 3:
        return None
    pairs = match_indices(cav, oth, burial, rng)
    if len(pairs) < 3:
        return None
    ci = [a for a, _ in pairs]
    mi = [b for _, b in pairs]
    return dict(key=f"{key[0]}_{key[1]}", n_cav=len(cav), n_oth=len(oth), n_pairs=len(pairs),
                burial_cav=float(burial[ci].mean()), burial_matched=float(burial[mi].mean()),
                burial_oth=float(burial[oth].mean()),
                delta_matched=float(p[ci].mean() - p[mi].mean()),
                delta_unmatched=float(p[cav].mean() - p[oth].mean()),
                resnames=sorted({g["resname"] for g in probe_groups}))


def main():
    out_path = Path(sys.argv[1])
    rng = np.random.default_rng(0)
    arms, y_ref, keys = load_arms()
    arm_names = [n for n, _ in ARMS]
    print(f"arms {arm_names}, test chains {len(keys)}", flush=True)

    geo, nres = {}, {}
    for pdb, chain in keys:
        n, burial, groups = geometry(pdb, chain)
        assert n == len(y_ref[(pdb, chain)]), f"length mismatch {pdb}_{chain}: {n} vs {len(y_ref[(pdb,chain)])}"
        geo[(pdb, chain)] = (burial, groups)
        nres[(pdb, chain)] = n
    print(f"geometry done, {len(geo)} chains, alignment verified", flush=True)

    # consensus prediction: mean over seeds then over arms
    cons = {k: np.mean(np.stack([arms[n][k] for n in arm_names]), 0) for k in keys}

    probes = {"cofactor_buried": lambda g: g["cls"] == "cofactor" and g["enclosure"] >= BURIED_ENCLOSURE,
              "additive_any": lambda g: g["cls"] == "additive"}

    res = {"n_test_chains": len(keys), "arms": arm_names, "probes": {}}
    for pname, sel in probes.items():
        affected = [k for k in keys if any(sel(g) for g in geo[k][1])]
        per_arm = {}
        for src, pred in [("consensus", cons)] + [(n, arms[n]) for n in arm_names]:
            rows = []
            for k in affected:
                burial, groups = geo[k]
                gs = [g for g in groups if sel(g)]
                r = probe_stat(k, gs, y_ref[k], pred[k], burial, np.random.default_rng(0))
                if r:
                    rows.append(r)
            dm = [r["delta_matched"] for r in rows]
            du = [r["delta_unmatched"] for r in rows]
            per_arm[src] = dict(
                n_chains_affected=len(affected), n_chains_scored=len(rows),
                mean_delta_matched=float(np.mean(dm)) if dm else None,
                ci_delta_matched=boot(dm, np.random.default_rng(1)) if dm else None,
                mean_delta_unmatched=float(np.mean(du)) if du else None,
                ci_delta_unmatched=boot(du, np.random.default_rng(2)) if du else None,
                median_delta_matched=float(np.median(dm)) if dm else None,
                n_positive=int(sum(x > 0 for x in dm)),
                rows=rows if src == "consensus" else None)
        res["probes"][pname] = per_arm

    # secondary 2: top-20 enrichment of cavity-lining false positives, consensus prediction
    sel = probes["cofactor_buried"]
    affected = [k for k in keys if any(sel(g) for g in geo[k][1])]
    ratios, tops = [], []
    for k in affected:
        burial, groups = geo[k]
        gs = [g for g in groups if sel(g)]
        dmin = np.minimum.reduce([g["dmin"] for g in gs])
        y, p = y_ref[k], cons[k]
        lining = dmin <= NEAR_GROUP
        order = np.argsort(-p)[:TOP_K]
        fp_top = [int(i) for i in order if y[i] == 0]
        if not fp_top:
            continue
        share_top = float(np.mean([lining[i] for i in fp_top]))
        base = float(np.mean(lining[y == 0]))
        tops.append(dict(key=f"{k[0]}_{k[1]}", n_fp_top=len(fp_top), share_top=share_top, base=base,
                         n_lining_fp_top=int(sum(lining[i] for i in fp_top))))
        if base > 0:
            ratios.append(share_top / base)
    res["top20"] = dict(n_chains=len(tops), mean_ratio=float(np.mean(ratios)) if ratios else None,
                        ci_ratio=boot(ratios, np.random.default_rng(3)) if ratios else None,
                        pooled_share_top=float(np.mean([t["share_top"] for t in tops])) if tops else None,
                        pooled_base=float(np.mean([t["base"] for t in tops])) if tops else None,
                        rows=tops)

    # secondary 3: descriptive per-chain AP / AUC, affected vs not
    from sklearn.metrics import average_precision_score, roc_auc_score
    aff = set(affected)
    desc = {}
    for grp, ks in (("affected", [k for k in keys if k in aff]), ("unaffected", [k for k in keys if k not in aff])):
        aps, aucs = [], []
        for k in ks:
            y, p = y_ref[k], cons[k]
            if 0 < y.sum() < len(y):
                aps.append(average_precision_score(y, p)); aucs.append(roc_auc_score(y, p))
        desc[grp] = dict(n=len(aps), mean_ap=float(np.mean(aps)), mean_auc=float(np.mean(aucs)),
                         ci_ap=boot(aps, np.random.default_rng(4)), ci_auc=boot(aucs, np.random.default_rng(5)))
    res["per_chain"] = desc

    out_path.write_text(json.dumps(res, indent=1))
    print(f"wrote {out_path}", flush=True)

    P = res["probes"]["cofactor_buried"]["consensus"]
    print(f"\nPRIMARY cofactor_buried, consensus of {len(arm_names)} arms x 8 seeds")
    print(f"  affected test chains {P['n_chains_affected']}, scored {P['n_chains_scored']}")
    print(f"  burial-matched delta  {P['mean_delta_matched']:+.4f}  95% CI [{P['ci_delta_matched'][0]:+.4f}, {P['ci_delta_matched'][1]:+.4f}]")
    print(f"  unmatched delta       {P['mean_delta_unmatched']:+.4f}  95% CI [{P['ci_delta_unmatched'][0]:+.4f}, {P['ci_delta_unmatched'][1]:+.4f}]")
    print(f"  chains with positive matched delta {P['n_positive']}/{P['n_chains_scored']}")
    for n in arm_names:
        A = res["probes"]["cofactor_buried"][n]
        print(f"  arm {n:12s} matched {A['mean_delta_matched']:+.4f} [{A['ci_delta_matched'][0]:+.4f}, {A['ci_delta_matched'][1]:+.4f}]")
    C = res["probes"]["additive_any"]["consensus"]
    if C["mean_delta_matched"] is not None:
        print(f"\nCONTROL additive_any  scored {C['n_chains_scored']} chains")
        print(f"  burial-matched delta  {C['mean_delta_matched']:+.4f}  95% CI [{C['ci_delta_matched'][0]:+.4f}, {C['ci_delta_matched'][1]:+.4f}]")
    T = res["top20"]
    print(f"\nTOP-20 cavity-lining false positives on {T['n_chains']} chains")
    print(f"  share among top-20 FPs {T['pooled_share_top']:.4f} vs base {T['pooled_base']:.4f}")
    print(f"  enrichment ratio {T['mean_ratio']:.3f}  95% CI [{T['ci_ratio'][0]:.3f}, {T['ci_ratio'][1]:.3f}]")
    for g, D in res["per_chain"].items():
        print(f"\nper-chain {g:10s} n={D['n']}  AP {D['mean_ap']:.4f} [{D['ci_ap'][0]:.4f}, {D['ci_ap'][1]:.4f}]"
              f"  AUC {D['mean_auc']:.4f} [{D['ci_auc'][0]:.4f}, {D['ci_auc'][1]:.4f}]")


if __name__ == "__main__":
    main()
