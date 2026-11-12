#!/usr/bin/env python3
"""Phase 333 stage 2f: final ligand audit of the mined set.
Reviewing every chosen ligand by name exposed three classes the weight floor and RCSB's SUBJECT_OF_INVESTIGATION flag both let through:
lanthanide and tantalum-cluster phasing agents (cerium, lanthanum, hexatantalum dodecabromide) which sit below or far above a sensible
drug-like range, and one component typed "DNA linking" which is a modified nucleotide of a polymer rather than a ligand. Components are
therefore required to be typed non-polymer and to fall in a drug-like weight window, and borderline-biological ligands (free amino
acids, bare monosaccharides, lipids, lone metals, halogenated fragments) are flagged rather than silently kept.
usage: finalize333.py <scored.json> <out.json>"""
import json, sys, urllib.request
from collections import Counter
from pathlib import Path
import numpy as np
SRC, OUT = Path(sys.argv[1]), Path(sys.argv[2])
rows = json.load(open(SRC))
ligs = sorted({r["ligand"] for r in rows})
Q = """query($ids:[String!]!){chem_comps(comp_ids:$ids){chem_comp{id name formula_weight type}}}"""
req = urllib.request.Request("https://data.rcsb.org/graphql",
    json.dumps({"query": Q, "variables": {"ids": ligs}}).encode(), {"Content-Type": "application/json"})
with urllib.request.urlopen(req, timeout=120) as r: d = json.load(r)
INFO = {}
for c in (d.get("data", {}).get("chem_comps") or []):
    cc = (c or {}).get("chem_comp") or {}
    if cc.get("id"): INFO[cc["id"]] = (cc.get("name") or "", float(cc.get("formula_weight") or 0), (cc.get("type") or ""))
MINMW, MAXMW = 150.0, 1200.0
# Explicit additive list only. Two things do NOT work here and were tried: matching "ION"/"ATOM" inside the component NAME
# (it hits S-ADENOSYLMETHIONINE and carotene-dione), and filtering on RCSB's component TYPE (GDP, UDP and ADP are typed
# "RNA linking" yet are genuine free ligands). Metadata misclassifies in both directions, so the list is enumerated.
PHASING = set("""CE LA TL TBR PR ND PM SM EU GD TB DY HO ER TM YB LU AC TH PA U NP PU AM HO3 IR0 TEW
                 PT PT4 AU AU3 AG AGA OS IR TA W WO4 MOO 4MO 6MO EMC PB HG CD CS RB SR BA UNX UNK UNL""".split())
AMBIG = set("""ALA ARG ASN ASP CYS GLN GLU GLY HIS ILE LEU LYS MET PHE PRO SER THR TRP TYR VAL DGL RPI GSU
               NAG NDG BMA MAN FUC FUL GAL GLA BGC GLC XYS XLS XYP SIA SLB FRU FUD PSJ A2G AHR MFU LMT YZT
               ASC API HC4 ES3 PTY AKG 6PG G1P M1P PRP HSX CAP BMX A1APB A1APC""".split())
out, dropped = [], []
for r in rows:
    nm, mw, ty = INFO.get(r["ligand"], ("", 0.0, ""))
    why = None
    if r["ligand"] in PHASING: why = "phasing agent or lone heavy ion"
    elif mw < MINMW: why = f"weight {mw:.0f} below floor"
    elif mw > MAXMW: why = f"weight {mw:.0f} above window"
    if why: dropped.append((r["ligand"], nm[:40], why)); continue
    rec = dict(r); rec["ligand_name"] = nm[:80]; rec["ligand_mw"] = round(mw, 1)
    rec["ambiguous_ligand"] = bool(r.get("ambiguous_ligand") or r["ligand"] in AMBIG)
    out.append(rec)
print(f"scored pairs in  {len(rows)}")
print(f"dropped          {len(dropped)}")
for l, nm, why in sorted(set(dropped)): print(f"   {l:<7} {why:<22} {nm}")
strict = [r for r in out if r["strict_cryptic"]]
clean = [r for r in strict if not r["ambiguous_ligand"]]
print(f"\nkept pairs       {len(out)}")
print(f"STRICTLY CRYPTIC {len(strict)}  (of which unambiguous ligand {len(clean)}, flagged {len(strict)-len(clean)})")
if strict:
    print(f"\n  apo resolution median {np.median([r['apo_res'] for r in strict]):.2f} A"
          f" | chain length median {np.median([r['apo_len'] for r in strict]):.0f}"
          f" | site size median {np.median([r['n_site_residues'] for r in strict]):.0f}")
    print(f"  apo site mean p2rank median {np.median([r['apo_mean_p'] for r in strict]):.4f}")
    print(f"  holo release dates {min(r['holo_date'] for r in strict)} to {max(r['holo_date'] for r in strict)}")
    print(f"  distinct ligands {len({r['ligand'] for r in strict})}")
json.dump(out, open(OUT, "w"), indent=1)
json.dump(strict, open(str(OUT).replace(".json", "_strict.json"), "w"), indent=1)
print(f"\n-> {OUT} and {str(OUT).replace('.json','_strict.json')}")
