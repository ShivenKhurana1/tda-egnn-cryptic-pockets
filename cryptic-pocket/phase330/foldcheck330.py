#!/usr/bin/env python3
"""Phase 330a check: are the families that cross CryptoBench folds real homologs? Identity of cross-fold same-family pairs and whether
they share a UniProt accession. usage: foldcheck330.py <families330.json>"""
import json, sys, warnings
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import numpy as np
warnings.filterwarnings("ignore")
sys.path.insert(0, str(Path(__file__).resolve().parent))
import families330 as F  # noqa: E402
if __name__ == "__main__":
    fam = json.load(open(sys.argv[1]))["chains"]; keys = sorted(fam)
    with ProcessPoolExecutor(8) as ex: S = dict(ex.map(F.seq, keys, chunksize=8))
    D = json.load(open(F.CP / "phase276/cryptobench_dataset.json"))
    uni = {k: next(e["uniprot_id"] for e in D[k.split("_")[0]] if e["apo_chain"] == k.split("_")[1]) for k in keys}
    by = defaultdict(list)
    for k in keys: by[fam[k]["family"]].append(k)
    ids, su = [], 0
    for ks in by.values():
        for a in ks:
            for b in ks:
                if a < b and fam[a]["fold"] != fam[b]["fold"]:
                    c = F.AL.align(S[a], S[b])[0].counts(); ids.append(c.identities / (c.identities + c.mismatches)); su += uni[a] == uni[b]
    ids = np.array(ids)
    print(f"cross-fold same-family pairs {len(ids)}: identity median {np.median(ids):.2f}, >= 0.9 {np.mean(ids >= .9):.2f}, >= 0.5 {np.mean(ids >= .5):.2f}, < 0.4 {np.mean(ids < .4):.2f}; same UniProt {su}")
    uf = defaultdict(set)
    for k in keys: uf[uni[k]].add(fam[k]["fold"])
    print("UniProt accessions spanning folds:", sum(len(v) > 1 for v in uf.values()), "of", len(uf))
