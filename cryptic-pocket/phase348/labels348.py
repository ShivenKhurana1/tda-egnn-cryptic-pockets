#!/usr/bin/env python3
"""Phase 348 stage 1: the class-1 labels, CryptoBench's own annotated non-cryptic pockets, in the form the training kernel reads.

Source is `phase294/noncryptic-pockets.json`, the file CryptoBench ships alongside its dataset. Phase 294 used it to show that
16.3% of this model's top-20 false positives land on these residues, a 5.4x enrichment over their base rate among negatives.

Each pocket is emitted as the list of author residue number tokens it selects, the same tokens the relabel cell of the training
notebook already matches against (`str(r.id[1]) + icode` in the graph's own residue order), so the kernel maps these labels with
exactly the code that maps the official ones and no separate residue ordering is trusted. The two exclusions fixed in prereg348.md,
removing labelled positives and dropping a pocket whose centroid sits within 8 A of the labelled site, happen in the kernel where
`y` and the coordinates live. usage: labels348.py [out.json]
"""
import json
import sys
from pathlib import Path

CP = Path(__file__).resolve().parents[1]
NC = json.load(open(CP / "phase294/noncryptic-pockets.json"))
OUT = sys.argv[1] if len(sys.argv) > 1 else str(Path(__file__).resolve().parent / "phase348_noncryptic.json")

rows = {}
for pid, entries in sorted(NC.items()):
    for ch in sorted({e["apo_chain"] for e in entries}):
        pockets, seen = [], set()
        for e in entries:
            if e["apo_chain"] != ch:
                continue
            sel = tuple(sorted({s.split("_", 1)[1] for s in e["apo_pocket_selection"] if s.split("_", 1)[0] == ch}))
            if not sel or sel in seen:
                continue
            seen.add(sel)
            pockets.append(dict(res=list(sel), ligand=e.get("ligand"), holo=e.get("holo_pdb_id")))
        if pockets:
            rows[f"{pid}_{ch}"] = pockets

json.dump(dict(source="CryptoBench noncryptic-pockets.json, apo_pocket_selection residue tokens per annotated non-cryptic pocket",
               rule="the kernel matches these tokens against its own residue order, then removes labelled positives and drops "
                    "any pocket whose centroid lies within 8 A of the labelled site centroid",
               chains=rows), open(OUT, "w"))
sizes = sorted(len(p["res"]) for v in rows.values() for p in v)
print(f"{len(rows)} chains, {len(sizes)} distinct annotated non-cryptic pockets, "
      f"size median {sizes[len(sizes) // 2]} (min {sizes[0]}, max {sizes[-1]})")
print(f"chains with more than one: {sum(1 for v in rows.values() if len(v) > 1)}; "
      f"distinct residue tokens flagged {sum(len({r for p in v for r in p['res']}) for v in rows.values())} -> {OUT}")
