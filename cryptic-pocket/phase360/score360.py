#!/usr/bin/env python3
"""Phase 360: lacuna as a comparator row on ECLIPSE's own 182 CryptoBench test chains.

Both tools were given byte-identical input: one chain, residue map v1 residues, heavy atoms, no
hetero groups (build_inputs360.py, round-trip verified on 182/182).

Scored two ways, because the two projects use different hit criteria and the choice should be shown
rather than chosen:
  DCC      a pocket hits when its centroid is within T A of the site centre  (ECLIPSE, Phase 327, T=8)
  Jaccard  a pocket hits when |lining & labelled| / |lining | labelled| >= 0.25  (lacuna's criterion)

ECLIPSE is scored from the three on-disk 8-seed dumps (phase286 full, phase287 base, phase287
global_attn), two ways:
  loc    the localization head's centre, averaged over the 24 models            -> @1 only
  grow   greedy-grow pockets from the consensus per-residue probabilities        -> @1/@3/@5
`grow` is an APPROXIMATION of Phase 327's selected configuration (greedy grow, 30 candidates, 12 A),
reimplemented here from its description; it is not that phase's own code and its absolute numbers
should not be quoted as Phase 327's.

usage: python3 -I score360.py <lacuna_out_dir> <out.json>
"""
import json, sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
CP = HERE.parent
sys.path.insert(0, str(HERE)); sys.path.insert(0, str(CP / "phase359")); sys.path.insert(0, str(CP.parent / "tool"))
from crypticpocket import structure as S
from cofactors359 import STAGE
from stage2_359 import load_arms

DCC_T = 8.0
JAC_T = 0.25
GROW_R = 12.0
N_CAND = 30
KS = (1, 3, 5, 10)
N_BOOT = 5000


def grow_pockets(p, ca, k=N_CAND, r=GROW_R):
    """Phase 327-style greedy grow: seed at the highest remaining probability, take every residue
    within r A, report the probability-weighted centre, remove, repeat. Ranked by summed probability."""
    left = np.ones(len(p), bool)
    out = []
    for _ in range(k):
        if not left.any():
            break
        i = int(np.flatnonzero(left)[np.argmax(p[left])])
        d = np.linalg.norm(ca - ca[i], axis=1)
        mem = np.flatnonzero(left & (d <= r))
        if len(mem) == 0:
            left[i] = False; continue
        w = p[mem]
        out.append(dict(score=float(w.sum()),
                        centre=(w[:, None] * ca[mem]).sum(0) / max(w.sum(), 1e-9),
                        members=set(mem.tolist())))
        left[mem] = False
    out.sort(key=lambda q: -q["score"])
    return out


def hit_at_k(cands, tc, lab, ks=KS, mode="dcc"):
    """{k: bool} -- did any of the top-k candidates hit."""
    res, best = {}, False
    flags = []
    for c in cands:
        if mode == "dcc":
            flags.append(float(np.linalg.norm(np.asarray(c["centre"]) - tc)) <= DCC_T)
        else:
            m = c["members"]
            u = len(m | lab)
            flags.append((len(m & lab) / u if u else 0.0) >= JAC_T)
    for k in ks:
        res[k] = bool(any(flags[:k]))
    return res


def boot_diff(a, b, rng):
    """Paired bootstrap over chains of mean(a) - mean(b)."""
    a, b = np.asarray(a, float), np.asarray(b, float)
    idx = rng.integers(0, len(a), size=(N_BOOT, len(a)))
    d = (a[idx] - b[idx]).mean(1)
    return float(a.mean() - b.mean()), (float(np.percentile(d, 2.5)), float(np.percentile(d, 97.5)))


def main():
    lac_dir = Path(sys.argv[1]); out_path = Path(sys.argv[2])
    arms, y_ref, keys = load_arms()
    arm_names = list(arms)
    cons = {k: np.mean(np.stack([arms[n][k] for n in arm_names]), 0) for k in keys}

    # the dumps' own true centre and the 24-model mean localization centre
    import torch
    tc_of, loc_of = {}, {}
    for name, path in [("full", CP / "phase286" / "results" / "phase286_full_preds.pt"),
                       ("base", CP / "phase287" / "results" / "phase287_base_preds.pt"),
                       ("global_attn", CP / "phase287" / "results" / "phase287_global_attn_preds.pt")]:
        d = torch.load(path, map_location="cpu", weights_only=False)
        for s in range(8):
            for kk, rec in d["seeds"][s]["test"].items():
                k = (kk[0].lower(), kk[1])
                tc_of.setdefault(k, np.asarray(rec["tc"], float))
                loc_of.setdefault(k, []).append(np.asarray(rec["c"], float))
    loc_of = {k: np.mean(np.stack(v), 0) for k, v in loc_of.items()}
    assert all(len(keys) for _ in [0]) and set(tc_of) == set(keys)

    S.set_residue_map(1)
    rows, missing = [], []
    for pdb, chain in keys:
        rep = lac_dir / f"{pdb}_{chain}" / "pocket_report.json"
        if not rep.exists():
            missing.append(f"{pdb}_{chain}"); continue
        parsed = S.chain_parse(str(STAGE / f"{pdb}.cif"), chain)
        ca = parsed["ca"].astype(float)
        num_to_i = {}
        for i, idd in enumerate(parsed["ids"]):
            num_to_i.setdefault(idd["resnum"], i)
        y = np.asarray(y_ref[(pdb, chain)], bool)
        lab = set(np.flatnonzero(y).tolist())
        # The dumps' `tc` lives in the model's CA-centroid-centred frame: verified exactly,
        # tc == centroid(labelled CA) - centroid(all CA), max error 0.000 A over a 12-chain check.
        # lacuna's centroids and the grown pockets are in the FILE frame, so the site centre used
        # for both is the labelled-CA centroid; the localization head is compared in its own frame.
        tc = ca[y].mean(0)
        assert np.linalg.norm((ca[y].mean(0) - ca.mean(0)) - tc_of[(pdb, chain)]) < 1e-3, \
            f"{pdb}_{chain}: true-centre frame assumption broken"

        lp = json.load(open(rep)).get("pockets", [])
        lac = []
        for q in lp:
            mem = set()
            for tag in q.get("lining_residues", []):
                try:
                    num = int("".join(ch for ch in tag.split(":")[0][3:] if ch.isdigit() or ch == "-"))
                except ValueError:
                    continue
                if num in num_to_i:
                    mem.add(num_to_i[num])
            lac.append(dict(centre=np.asarray(q["centroid"], float), members=mem,
                            score=-q.get("rank", 0)))
        lac.sort(key=lambda q: -q["score"])          # rank 1 first

        grow = grow_pockets(cons[(pdb, chain)], ca)
        rows.append(dict(
            key=f"{pdb}_{chain}", n_lac=len(lac), n_label=int(y.sum()),
            lac_dcc=hit_at_k(lac, tc, lab, mode="dcc"),
            lac_jac=hit_at_k(lac, tc, lab, mode="jac"),
            ecl_dcc=hit_at_k(grow, tc, lab, mode="dcc"),
            ecl_jac=hit_at_k(grow, tc, lab, mode="jac"),
            ecl_loc_dcc=bool(float(np.linalg.norm(loc_of[(pdb, chain)] - tc_of[(pdb, chain)])) <= DCC_T),
            loc_dist=float(np.linalg.norm(loc_of[(pdb, chain)] - tc_of[(pdb, chain)]))))

    rng = np.random.default_rng(0)
    res = dict(n_scored=len(rows), missing=missing, dcc_threshold=DCC_T, jaccard_threshold=JAC_T,
               note="ecl_* uses a reimplementation of Phase 327's grouping, not that phase's own code")
    for crit in ("dcc", "jac"):
        blk = {}
        for k in KS:
            a = [r[f"lac_{crit}"][k] for r in rows]
            b = [r[f"ecl_{crit}"][k] for r in rows]
            diff, ci = boot_diff(a, b, np.random.default_rng(k))
            blk[k] = dict(lacuna=float(np.mean(a)), eclipse_grow=float(np.mean(b)),
                          diff_lacuna_minus_eclipse=diff, ci=ci)
        res[crit] = blk
    res["eclipse_loc_at1_dcc"] = float(np.mean([r["ecl_loc_dcc"] for r in rows]))
    res["eclipse_loc_median_dist"] = float(np.median([r["loc_dist"] for r in rows]))
    a = [r["lac_dcc"][1] for r in rows]; b = [r["ecl_loc_dcc"] for r in rows]
    d, ci = boot_diff(a, b, np.random.default_rng(99))
    res["lacuna_at1_vs_eclipse_loc"] = dict(diff=d, ci=ci)
    res["rows"] = [{kk: (vv if not isinstance(vv, dict) else {str(a_): b_ for a_, b_ in vv.items()})
                    for kk, vv in r.items()} for r in rows]
    out_path.write_text(json.dumps(res, indent=1))

    print(f"wrote {out_path}")
    print(f"scored {len(rows)}/182 chains" + (f"; MISSING {len(missing)}: {missing[:6]}" if missing else ""))
    for crit, label in (("dcc", f"DCC <= {DCC_T:g} A (ECLIPSE / Phase 327 criterion)"),
                        ("jac", f"Jaccard >= {JAC_T} (lacuna's criterion)")):
        print(f"\n=== {label}")
        print(f"{'k':>3s}  {'lacuna':>8s} {'ECLIPSE':>8s}  {'lacuna - ECLIPSE':>18s}")
        for k in KS:
            x = res[crit][k]
            print(f"{k:3d}  {x['lacuna']:8.3f} {x['eclipse_grow']:8.3f}  "
                  f"{x['diff_lacuna_minus_eclipse']:+8.3f} [{x['ci'][0]:+.3f}, {x['ci'][1]:+.3f}]")
    print(f"\nECLIPSE localization head @1 (DCC <= {DCC_T:g} A): {res['eclipse_loc_at1_dcc']:.3f}"
          f"  median centre error {res['eclipse_loc_median_dist']:.2f} A")
    L = res["lacuna_at1_vs_eclipse_loc"]
    print(f"lacuna@1 - ECLIPSE loc@1: {L['diff']:+.3f} [{L['ci'][0]:+.3f}, {L['ci'][1]:+.3f}]")


if __name__ == "__main__":
    main()
