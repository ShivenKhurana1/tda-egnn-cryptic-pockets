"""Phase 339 companion: what else lines the ligand site in the holo structure. The project labels sites on one chain, so a site that
is really formed by two chains, or by a chain and a nucleic acid, is only half visible to the model. This script reports, for each
case study, every polymer chain and nucleic acid with a heavy atom within 4.5 A of the holo ligand (the project's own site cutoff),
so that the discussion of a miss rests on the structure rather than on a guess.

usage: python3 context339.py <phase339_cases.json> <cachedir> <out.json>
"""
import gzip
import json
import sys
import urllib.request
from pathlib import Path

import numpy as np
from Bio.PDB import MMCIFParser
from Bio.PDB.Polypeptide import is_aa

CUT = 4.5
CASES, CACHE, OUT = json.load(open(sys.argv[1]))["cases"], Path(sys.argv[2]), sys.argv[3]
CACHE.mkdir(parents=True, exist_ok=True)
par = MMCIFParser(QUIET=True)
NUC = {"DA", "DC", "DG", "DT", "DU", "A", "C", "G", "U", "I"}

out = {}
for c in CASES:
    pid, lig = c["holo"].split("_")[0].lower(), c["ligand"]
    f = CACHE / f"{pid}.cif.gz"
    if not f.exists():
        urllib.request.urlretrieve(f"https://files.rcsb.org/download/{pid.upper()}.cif.gz", f)
    with gzip.open(f, "rt") as fh:
        st = par.get_structure(pid, fh)[0]
    cop = [r for ch in st for r in ch if r.get_resname() == lig]
    assert cop, (pid, lig)
    want = c["holo"].split("_")[1]
    per = []
    for r0 in cop:
        L = np.array([a.coord for a in r0 if a.element != "H"])
        near = {}
        for ch in st:
            for r in ch:
                if r is r0:
                    continue
                kind = "protein" if is_aa(r) else ("nucleic" if r.get_resname().strip() in NUC else None)
                if kind is None:
                    continue
                xyz = np.array([a.coord for a in r if a.element != "H"])
                if len(xyz) and np.linalg.norm(xyz[:, None] - L[None], axis=2).min() <= CUT:
                    k = f"{ch.id}:{kind}"
                    near[k] = near.get(k, 0) + 1
        per.append(near)
    # the copy the labelled chain lines: the one with the most contacts to that chain
    best = max(per, key=lambda n: n.get(f"{want}:protein", 0))
    near = best
    copies = len(cop)
    out[c["key"]] = dict(holo=c["holo"], ligand=lig, copies_in_entry=copies, contacts=near,
                         n_chains=len({k.split(":")[0] for k in near}),
                         nucleic=any(k.endswith("nucleic") for k in near), labelled_chain=want,
                         all_copies=per)
    print(f"{c['key']:9s} {c['holo']:8s} {lig:6s} copies {copies}  contacts {near}")
json.dump(out, open(OUT, "w"), indent=1)
print("wrote", OUT)
