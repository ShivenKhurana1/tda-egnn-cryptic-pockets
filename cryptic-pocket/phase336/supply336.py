#!/usr/bin/env python3
"""Phase 336b final: the training supply definition, written from label statistics and before any training.

The 493 verified strictly cryptic chains are not all usable labels. Two things turned up on inspecting them, both recorded
here because both shrink the supply:

 (a) NAG is the ligand of 100 of the 493, a fifth of the set. N-acetylglucosamine is nearly always a glycosylation site, a
     sugar attached to an asparagine, not a cryptic pocket. It scores low on apo P2Rank for the right reason, that it sits on
     the surface, and so it passes the crypticity screen for the wrong reason. The Phase 333 stage 2f audit already flags
     bare monosaccharides, free amino acids, lipids and halogenated fragments as ambiguous rather than dropping them, which
     is the correct call for an evaluation set where the flag becomes a reported guard. For training labels the flag has to
     be acted on: Phase 309 failed precisely by training on a diluted target.
 (b) The strict subset's sites are small, median 8 residues against 14 for all mined pairs and 13 for CryptoBench's own main
     sites. A site of 3 to 7 residues is a fragment contact as often as a pocket, and smallness correlates with exactly the
     surface character that lowers the apo P2Rank score.

PRIMARY supply, fixed here: unflagged ligand AND at least 8 site residues, the 25th percentile of CryptoBench's own main-site
distribution. That is 213 chains whose site size is median 14, IQR 10 to 17, matching CryptoBench at median 13, IQR 8 to 19,
whose ligands are cofactors and substrates (CoA, ADP, GDP, glutathione, AMP, SAH, SAM, NAD, haem) at median 426 Da.
SECONDARY supply: all 493, which tests whether volume or label quality dominates, and is only worth GPU if the primary moves.
usage: supply336.py <final336_strict.json> <out_dir>"""
import json, sys
from collections import Counter
from pathlib import Path
import numpy as np

SRC, OUT = Path(sys.argv[1]), Path(sys.argv[2])
MIN_SITE = 8
S = json.load(open(SRC))
assert all(r["strict_cryptic"] for r in S)

prim = [r for r in S if not r["ambiguous_ligand"] and r["n_site_residues"] >= MIN_SITE]
print(f"verified strictly cryptic, non-redundant   {len(S):,}")
print(f"  minus flagged ligands                    {sum(not r['ambiguous_ligand'] for r in S):,}")
print(f"  minus sites under {MIN_SITE} residues (PRIMARY)      {len(prim):,}")
for name, rows in (("PRIMARY", prim), ("SECONDARY (all strict)", S)):
    ns = [r["n_site_residues"] for r in rows]
    print(f"\n{name}: {len(rows):,} chains")
    print(f"  site size      median {np.median(ns):.0f} IQR {np.percentile(ns,25):.0f}-{np.percentile(ns,75):.0f}")
    print(f"  ligand weight  median {np.median([r['ligand_mw'] for r in rows]):.0f} Da")
    print(f"  apo resolution median {np.median([r['apo_res'] for r in rows]):.2f} A")
    print(f"  chain length   median {np.median([r['apo_len'] for r in rows]):.0f}")
    print(f"  apo site mean P2Rank median {np.median([r['apo_mean_p'] for r in rows]):.4f}")
    print(f"  distinct ligands {len({r['ligand'] for r in rows}):,}, commonest "
          f"{', '.join(f'{l} {n}' for l, n in Counter(r['ligand'] for r in rows).most_common(5))}")
    print(f"  holo release dates {min(r['holo_date'] for r in rows)[:10]} to {max(r['holo_date'] for r in rows)[:10]}")
OUT.mkdir(parents=True, exist_ok=True)
json.dump(prim, open(OUT / "final336_primary.json", "w"), indent=1)
print(f"\n-> {OUT/'final336_primary.json'}")
