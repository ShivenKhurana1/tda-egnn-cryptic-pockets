#!/usr/bin/env python3
"""Phase 360: is the Jaccard result a pocket-size artifact?

The two criteria disagreed completely. My greedy-grow reimplementation produces median 28-residue
pockets where lacuna's are 20 and the labelled sites are 14, and Jaccard punishes an oversized set
through its union. Phase 327's own grouping reports 10-residue pockets, so my 12 A ball is not
representative of ECLIPSE on a set-overlap criterion.

Fix: keep each grown pocket's N highest-probability residues, with N matched per chain to lacuna's
own median pocket size on that chain. Localization is untouched; only the reported extent changes.
A third arm matches N to the labelled site size, which is an oracle on extent and an upper bound.

usage: python3 -I sizematch360.py <lacuna_out_dir> <out.json>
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
from score360 import grow_pockets, JAC_T, KS, boot_diff


def jac_hits(cands, lab, ks=KS):
    flags = []
    for c in cands:
        m = c["members"]; u = len(m | lab)
        flags.append((len(m & lab) / u if u else 0.0) >= JAC_T)
    return {k: bool(any(flags[:k])) for k in ks}


def main():
    lac_dir = Path(sys.argv[1]); out_path = Path(sys.argv[2])
    arms, y_ref, keys = load_arms()
    cons = {k: np.mean(np.stack([arms[n][k] for n in arms]), 0) for k in keys}
    S.set_residue_map(1)

    rows = []
    for pdb, chain in keys:
        rep = lac_dir / f"{pdb}_{chain}" / "pocket_report.json"
        parsed = S.chain_parse(str(STAGE / f"{pdb}.cif"), chain)
        ca = parsed["ca"].astype(float)
        num_to_i = {}
        for i, idd in enumerate(parsed["ids"]):
            num_to_i.setdefault(idd["resnum"], i)
        y = np.asarray(y_ref[(pdb, chain)], bool)
        lab = set(np.flatnonzero(y).tolist())
        p = cons[(pdb, chain)]

        lp = json.load(open(rep)).get("pockets", [])
        lac = []
        for q in lp:
            mem = set()
            for tag in q.get("lining_residues", []):
                try:
                    num = int("".join(c for c in tag.split(":")[0][3:] if c.isdigit() or c == "-"))
                except ValueError:
                    continue
                if num in num_to_i:
                    mem.add(num_to_i[num])
            lac.append(dict(members=mem, rank=q.get("rank", 99)))
        lac.sort(key=lambda q: q["rank"])
        n_lac = int(np.median([len(q["members"]) for q in lac])) if lac else 20
        n_lab = max(int(y.sum()), 1)

        grow = grow_pockets(p, ca)
        def trim(cands, n):
            out = []
            for c in cands:
                mem = sorted(c["members"], key=lambda i: -p[i])[:max(n, 1)]
                out.append(dict(members=set(mem), score=c["score"]))
            return out

        rows.append(dict(key=f"{pdb}_{chain}", n_lac_pocket=n_lac, n_label=n_lab,
                         lac=jac_hits(lac, lab),
                         ecl_raw=jac_hits(grow, lab),
                         ecl_matched=jac_hits(trim(grow, n_lac), lab),
                         ecl_oracle=jac_hits(trim(grow, n_lab), lab)))

    res = dict(n=len(rows), jaccard_threshold=JAC_T, rows=rows)
    print(f"scored {len(rows)} chains\n")
    print(f"Jaccard >= {JAC_T}, ECLIPSE pocket extent varied, localization unchanged")
    print(f"{'k':>3s}  {'lacuna':>8s} {'ECL raw':>8s} {'ECL size-matched':>17s} {'ECL extent-oracle':>18s}")
    for k in KS:
        a = [r["lac"][k] for r in rows]
        b = [r["ecl_raw"][k] for r in rows]
        c = [r["ecl_matched"][k] for r in rows]
        d = [r["ecl_oracle"][k] for r in rows]
        print(f"{k:3d}  {np.mean(a):8.3f} {np.mean(b):8.3f} {np.mean(c):17.3f} {np.mean(d):18.3f}")
        res[k] = {}
        for nm, v in (("raw", b), ("matched", c), ("oracle", d)):
            diff, ci = boot_diff(a, v, np.random.default_rng(k))
            res[k][nm] = dict(lacuna=float(np.mean(a)), eclipse=float(np.mean(v)),
                              diff_lacuna_minus_eclipse=diff, ci=ci)
    print(f"\nlacuna - ECLIPSE, paired bootstrap over chains:")
    for k in KS:
        r = res[k]
        print(f"  k={k:<3d} raw {r['raw']['diff_lacuna_minus_eclipse']:+.3f} [{r['raw']['ci'][0]:+.3f},{r['raw']['ci'][1]:+.3f}]"
              f"   size-matched {r['matched']['diff_lacuna_minus_eclipse']:+.3f} [{r['matched']['ci'][0]:+.3f},{r['matched']['ci'][1]:+.3f}]"
              f"   extent-oracle {r['oracle']['diff_lacuna_minus_eclipse']:+.3f} [{r['oracle']['ci'][0]:+.3f},{r['oracle']['ci'][1]:+.3f}]")
    out_path.write_text(json.dumps(res, indent=1))
    print(f"\nwrote {out_path}")


if __name__ == "__main__":
    main()
