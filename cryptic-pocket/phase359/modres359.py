#!/usr/bin/env python3
"""Phase 359 stage 3: the modified-residue defect -- full enumeration and a price.

`AA1`/`AA3`/`AA3_TO_1` (deployment parser, phase227 geometry, base ingestion -- the same 21-entry map
in all three) keep MSE and no other modified residue, and the filter drops the WHOLE residue, backbone
included. A labelled site residue with a modified name is therefore absent from the graph, from the
features and from `y`: invisible to both prediction and ground truth.

This script enumerates every dropped residue over all 942 chains and prices the test-split label loss.

usage: python3 -I modres359.py <out.json>
"""
import json, sys
from collections import Counter
from pathlib import Path

import numpy as np
from scipy.spatial import cKDTree

HERE = Path(__file__).resolve().parent
CP = HERE.parent
sys.path.insert(0, str(HERE)); sys.path.insert(0, str(CP.parent / "tool"))
from crypticpocket.structure import AA1, WATER, chain_parse, load_structure
from cofactors359 import STAGE, CHAINS, DATASET, labels_for

# parent-residue mapping for the modified residues that actually occur in CryptoBench, plus the
# common ones that do not (harmless, and the map should not need editing per dataset).
EXTRA = {
    # lysine
    "MLY": "K", "MLZ": "K", "M3L": "K", "ALY": "K", "KCX": "K", "LLP": "K", "KPI": "K", "DM0": "K",
    # serine / threonine / tyrosine phosphorylation and variants
    "SEP": "S", "TPO": "T", "PTR": "Y", "TYS": "Y", "TYI": "Y", "OMT": "M",
    # cysteine oxidation / modification
    "CSO": "C", "CSD": "C", "OCS": "C", "CME": "C", "CAS": "C", "CSX": "C", "CSS": "C", "YCM": "C",
    "SNC": "C", "SMC": "C", "CAF": "C", "CSW": "C",
    # histidine / proline / arginine / asparagine / aspartate / glutamate
    "HIC": "H", "MHS": "H", "NEP": "H", "HYP": "P", "AAR": "R", "MEN": "N", "SNN": "N",
    "DGL": "E", "CGU": "E", "PCA": "Q", "MLE": "L", "MVA": "V", "DAL": "A", "DSN": "S",
    "FME": "M", "SAC": "S", "AME": "M", "TRQ": "W", "TRO": "W", "NLE": "L", "ABA": "A",
    "SEC": "C", "PYL": "K", "ASJ": "D",
}
NEAR_SITE = 5.0


def main():
    out_path = Path(sys.argv[1])
    ds = json.load(open(DATASET))
    rows, split_of = [], {}
    for line in open(CHAINS):
        p = line.split()
        if len(p) >= 3:
            split_of[(p[0].lower(), p[1])] = p[2]

    seen = Counter()
    unmapped = Counter()
    for (pdb, chain), split in sorted(split_of.items()):
        path = STAGE / f"{pdb}.cif"
        ch = chain_parse(str(path), chain)
        per = ch["per"]
        kept = {(int(i["resnum"]), i["icode"]) for i in ch["ids"]}
        tree = cKDTree(np.concatenate(per))
        ca = ch["ca"]
        catree = cKDTree(ca)

        lab_keys, _ = ({}, None)
        for cand in (pdb, pdb.lower(), pdb.upper()):
            lab_keys, _ = labels_for(ds, cand, chain)
            if lab_keys:
                break
        y = np.asarray([str(i["resnum"]) in lab_keys for i in ch["ids"]], bool)
        assert y.sum() > 0, f"no labels for {pdb}_{chain}"

        model = next(load_structure(str(path)).get_models())
        dropped = []
        for r in model[chain]:
            name = r.get_resname().strip().upper()
            if name in AA1 or name in WATER or (int(r.id[1]), r.id[2].strip()) in kept:
                continue
            xyz = np.asarray([a.coord for a in r.get_unpacked_list() if a.element not in ("H", "D")],
                             dtype=np.float32).reshape(-1, 3)
            if len(xyz) == 0 or "CA" not in r or "N" not in r or "C" not in r:
                continue                      # not a polymer residue; ligands handled in stage 1/2
            seen[name] += 1
            if name not in EXTRA:
                unmapped[name] += 1
            is_label = str(int(r.id[1])) in lab_keys
            d_site = float(tree.query(xyz)[0].min()) if y.any() else None
            # nearest scored residue, and distance to the nearest LABELLED scored residue
            lab_idx = np.flatnonzero(y)
            d_lab = float(min(np.linalg.norm(ca[j] - np.asarray(r["CA"].coord)) for j in lab_idx))
            nb = catree.query_ball_point(np.asarray(r["CA"].coord), 10.0)
            dropped.append(dict(resname=name, resnum=int(r.id[1]), icode=r.id[2].strip(),
                                parent=EXTRA.get(name), is_label=bool(is_label),
                                d_nearest_label_ca=d_lab, n_scored_within_10A=len(nb),
                                nb_idx=[int(j) for j in nb]))
        if dropped:
            rows.append(dict(pdb=pdb, chain=chain, split=split, n_res=len(per), n_label=int(y.sum()),
                             n_label_dropped=sum(d["is_label"] for d in dropped),
                             dropped=dropped))

    by_split = Counter(r["split"] for r in rows)
    lab_split = Counter()
    for r in rows:
        if r["n_label_dropped"]:
            lab_split[r["split"]] += 1
    res = dict(n_chains_with_dropped=len(rows), by_split=dict(by_split),
               chains_with_dropped_label=dict(lab_split),
               total_dropped=int(sum(len(r["dropped"]) for r in rows)),
               total_dropped_labels=int(sum(r["n_label_dropped"] for r in rows)),
               resname_counts=dict(seen.most_common()),
               unmapped_resnames=dict(unmapped.most_common()),
               extra_map=EXTRA, rows=rows)
    out_path.write_text(json.dumps(res, indent=1))
    print(f"wrote {out_path}\n")
    print(f"chains with a dropped polymer residue: {len(rows)}  {dict(by_split)}")
    print(f"dropped polymer residues in total: {res['total_dropped']}")
    print(f"dropped residues that ARE labelled site residues: {res['total_dropped_labels']}")
    print(f"chains losing at least one labelled residue: {dict(lab_split)}")
    print(f"\nresnames: {dict(seen.most_common(20))}")
    print(f"NOT covered by the EXTRA map: {dict(unmapped)}")
    print("\nchains losing a labelled residue:")
    for r in sorted(rows, key=lambda r: (-r["n_label_dropped"], r["split"])):
        if not r["n_label_dropped"]:
            continue
        names = Counter(d["resname"] for d in r["dropped"] if d["is_label"])
        print(f"  {r['pdb']}_{r['chain']:2s} {r['split']:5s} lost {r['n_label_dropped']:2d} of "
              f"{r['n_label']:3d} labels  n_res={r['n_res']:4d}  {dict(names)}")


if __name__ == "__main__":
    main()
