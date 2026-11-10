#!/usr/bin/env python3
"""Phase 331c (descriptive): success@3 when a hit on ANY CryptoBench-labelled pocket of the chain counts (each pocket separately: a top-3
pocket centre within 8 A of that pocket's centre), vs the main pocket only. CryptoBench test and CV chains; the benchmark set has one site.
usage: anysite331.py <p327_records.pkl> <phase322e_all_preds.pt>"""
import json, pickle, sys
from pathlib import Path
import numpy as np, torch
CP = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(CP / "phase327")); sys.path.insert(0, str(CP.parent / "tool"))
A = sys.argv[1:]; sys.argv = sys.argv[:1] + [A[0]]
from pockets327 import pockets, G  # noqa: E402
from crypticpocket.structure import chain_parse  # noqa: E402
D = json.load(open(CP / "phase276/cryptobench_dataset.json"))
for g in ("cv", "test other", "strict"):
    main = anyp = n = 0; npk = []
    for r in G[g]:
        if r["source"] == "benchmark set": continue
        pdb, ch = r["key"].split("_"); c = chain_parse(CP / f"phase325/stage/{pdb}.cif", ch); ids = [f"{i['resnum']}{i['icode']}" for i in c["ids"]]
        sites = []
        for e in D[pdb]:
            if e["apo_chain"] != ch: continue
            sel = {s.split("_", 1)[1] for s in e["apo_pocket_selection"] if s.split("_", 1)[0] == ch}
            m = np.array([i in sel for i in ids])
            if m.any() and not any((m == s).all() for s in sites): sites.append(m)
        pk = pockets(r["p"], r["cen"], "grow", 30, 12.0)[:3]
        hit = lambda m: any(np.linalg.norm(q["centre"] - r["cen"][m].mean(0)) <= 8 for q in pk)
        main += hit(r["y"]); anyp += any(hit(m) for m in sites); n += 1; npk.append(len(sites))
    print(f"  {g:10s} chains {n}: main-pocket success@3 {main / n:.3f}, any labelled pocket {anyp / n:.3f}; labelled pockets per chain median {np.median(npk):.0f}, >1 for {np.mean(np.array(npk) > 1):.0%}")
