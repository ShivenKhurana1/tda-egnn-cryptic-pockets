#!/usr/bin/env python3
"""Phase 359 stage 2 discriminator, added after the primary came back positive and recorded as
NOT pre-registered.

The primary says residues lining a deleted buried hetero group score far above burial-matched
negatives. Two readings:
  (a) the deleted group leaves a ligand-held-open void that the featuriser reads as a pocket;
  (b) the group's site is a genuine ligand-binding pocket, the model finds it, and CryptoBench's
      one-cryptic-site-per-chain labelling scores it as a false positive.
Reading (b) predicts those residues are labelled somewhere in CryptoBench's own wider annotation
for the chain (other records / other ligands), or that the stripped group IS the chain's cryptic
ligand. Reading (a) predicts they are unlabelled everywhere.

usage: python3 -I discrim359.py <stage2.json> <out.json>
"""
import json, sys
from pathlib import Path
import numpy as np
from scipy.spatial import cKDTree

HERE = Path(__file__).resolve().parent
CP = HERE.parent
sys.path.insert(0, str(HERE)); sys.path.insert(0, str(CP.parent / "tool"))
from crypticpocket.structure import AA1, chain_parse
from cofactors359 import (STAGE, DATASET, BURIED_ENCLOSURE, ENCLOSURE_R, NEAR_CHAIN,
                          classify, labels_for, stripped_groups)
from stage2_359 import NEAR_GROUP, TOP_K, load_arms, boot

def main():
    st2 = json.load(open(sys.argv[1]))
    out_path = Path(sys.argv[2])
    ds = json.load(open(DATASET))
    arms, y_ref, keys = load_arms()
    cons = {k: np.mean(np.stack([arms[n][k] for n in arms]), 0) for k in keys}
    affected = {r["key"] for r in st2["probes"]["cofactor_buried"]["consensus"]["rows"]}

    rows = []
    for pdb, chain in keys:
        if f"{pdb}_{chain}" not in affected:
            continue
        path = STAGE / f"{pdb}.cif"
        ch = chain_parse(str(path), chain)
        per = ch["per"]
        tree = cKDTree(np.concatenate(per))
        gs = []
        for g in stripped_groups(str(path), set(AA1)):
            if g["cls"] != "cofactor" or float(tree.query(g["xyz"])[0].min()) > NEAR_CHAIN:
                continue
            if float(np.mean([len(tree.query_ball_point(a, ENCLOSURE_R)) for a in g["xyz"]])) < BURIED_ENCLOSURE:
                continue
            gt = cKDTree(g["xyz"])
            gs.append(dict(resname=g["resname"],
                           dmin=np.asarray([gt.query(p)[0].min() for p in per])))
        dmin = np.minimum.reduce([g["dmin"] for g in gs])
        lining = dmin <= NEAR_GROUP

        union_keys, ligands = ({}, [])
        for cand in (pdb, pdb.lower(), pdb.upper()):
            union_keys, ligands = labels_for(ds, cand, chain)
            if union_keys:
                break
        # stage 1 convention: the label key is the residue number as written, nothing else
        rk = [str(i["resnum"]) for i in ch["ids"]]
        in_union = np.asarray([k in union_keys for k in rk], dtype=bool)
        assert in_union.sum() > 0, f"no labels matched for {pdb}_{chain}" 

        y, p = y_ref[(pdb, chain)], cons[(pdb, chain)]
        order = np.argsort(-p)[:TOP_K]
        fp_top = [int(i) for i in order if y[i] == 0]
        lining_fp = [i for i in fp_top if lining[i]]
        rows.append(dict(
            key=f"{pdb}_{chain}", resnames=sorted({g["resname"] for g in gs}),
            group_is_cryptic_ligand=bool({g["resname"] for g in gs} & set(ligands)),
            n_lining=int(lining.sum()),
            n_lining_neg=int((lining & (y == 0)).sum()),
            n_lining_neg_in_union=int((lining & (y == 0) & in_union).sum()),
            n_lining_fp_top=len(lining_fp),
            n_lining_fp_top_in_union=int(sum(in_union[i] for i in lining_fp)),
            n_union=int(in_union.sum()), n_y=int(y.sum()), n_res=len(per)))

    # rates
    a = sum(r["n_lining_neg_in_union"] for r in rows); b = sum(r["n_lining_neg"] for r in rows)
    c = sum(r["n_lining_fp_top_in_union"] for r in rows); e = sum(r["n_lining_fp_top"] for r in rows)
    own = [r["key"] for r in rows if r["group_is_cryptic_ligand"]]
    res = dict(n_chains=len(rows), rows=rows,
               lining_neg_in_union=a, lining_neg=b, rate_lining_neg_in_union=a / b if b else None,
               lining_fp_top_in_union=c, lining_fp_top=e, rate_fp_top_in_union=c / e if e else None,
               chains_where_group_is_cryptic_ligand=own)
    out_path.write_text(json.dumps(res, indent=1))
    print(f"wrote {out_path}\n")
    print(f"affected test chains examined: {len(rows)}")
    print(f"cavity-lining negatives that CryptoBench labels on SOME pocket of the chain: {a}/{b} = {a/b:.3f}")
    print(f"  of the top-20 cavity-lining false positives: {c}/{e} = {c/e:.3f}" if e else "")
    print(f"chains where the stripped group IS a CryptoBench cryptic ligand for that chain: {len(own)} {own}")
    for r in sorted(rows, key=lambda r: -r["n_lining_fp_top"])[:12]:
        print(f"  {r['key']:9s} {','.join(r['resnames']):14s} lining_fp_top {r['n_lining_fp_top']:2d}"
              f" of which labelled elsewhere {r['n_lining_fp_top_in_union']:2d}"
              f"   y={r['n_y']:3d} union={r['n_union']:3d} n_res={r['n_res']:4d}")

if __name__ == "__main__":
    main()
