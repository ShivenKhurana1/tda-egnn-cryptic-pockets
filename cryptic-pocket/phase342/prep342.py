"""Phase 342 data step (local): write one backbone PDB per records chain, residue for residue identical to p327_records.pkl, plus a
metadata table (group, sequence, UniProt, the entries that must be excluded as the query's own or as the holo that defined its
label). These go to Kaggle as a dataset so the retrieval kernel never has to re-derive a chain and cannot drift from the records.

usage: python3 prep342.py <p327_records.pkl> <outdir>
"""
import json
import pickle
import sys
from pathlib import Path

from Bio.PDB import MMCIFParser

CP = Path(__file__).resolve().parents[1]
REC, OUT = sys.argv[1], Path(sys.argv[2])
(OUT / "queries").mkdir(parents=True, exist_ok=True)
R = pickle.load(open(REC, "rb"))
D = json.load(open(CP / "phase276/cryptobench_dataset.json"))
B = {f"{e['apo'].lower()}_{e['apo_chain']}": e for e in json.load(open(CP / "phase277/cryptic_entries.json"))}
sys.path.insert(0, str(CP.parent / "tool"))
from crypticpocket.structure import chain_parse        # noqa: E402

KEEP = ("N", "CA", "C", "O", "CB")
AA3 = {"ALA", "ARG", "ASN", "ASP", "CYS", "GLN", "GLU", "GLY", "HIS", "ILE", "LEU", "LYS", "MET", "PHE", "PRO", "SER", "THR",
       "TRP", "TYR", "VAL", "MSE"}
par = MMCIFParser(QUIET=True)


def write_pdb(path, residues):
    """A single-chain backbone PDB written by hand: chain A, residues numbered 1..n in the records' own order, so a Foldseek
    query position is the record index. Bio.PDB's writer cannot do this (some entries have multi-letter chain ids)."""
    lines, serial = [], 1
    for i, res in enumerate(residues, start=1):
        name = res.get_resname().strip().upper()
        name = "MET" if name == "MSE" else name
        for at in KEEP:
            if at not in res:
                continue
            x, y, z = res[at].coord
            el = at[0]
            an = f" {at:<3s}" if len(at) < 4 else at          # PDB columns 13-16: a one or two letter atom name starts at 14
            lines.append(f"ATOM  {serial:5d} {an}{'':1s}{name:>3s} A{i:4d}{'':1s}   "
                         f"{x:8.3f}{y:8.3f}{z:8.3f}{1.0:6.2f}{0.0:6.2f}{'':10s}{el:>2s}")
            serial += 1
    lines.append("TER")
    lines.append("END")
    path.write_text("\n".join(lines) + "\n")


meta, bad = {}, []
for r in R:
    pdb, ch = r["key"].split("_", 1)
    cif = CP / (f"phase326/stage/{pdb.lower()}.cif" if r["source"] == "benchmark set" else f"phase325/stage/{pdb}.cif")
    if not cif.exists():
        bad.append(r["key"]); continue
    c = chain_parse(cif, ch)
    assert len(c["seq"]) == len(r["p"]), (r["key"], len(c["seq"]), len(r["p"]))
    st = par.get_structure(pdb, cif)[0]
    keep = [res for res in st[ch] if res.get_resname().strip().upper() in AA3 and "CA" in res]
    assert len(keep) == len(c["seq"]), (r["key"], len(keep), len(c["seq"]))
    write_pdb(OUT / "queries" / f"{r['key']}.pdb", keep)

    if r["source"] == "benchmark set":
        e = B.get(f"{pdb.lower()}_{ch}")
        uni = e.get("accession") if e else None
        holo = [e["holo"].lower()] if e else []
    else:
        e = next((x for x in D.get(pdb.lower(), []) if x.get("is_main_holo_structure") and x["apo_chain"] == ch), None)
        uni = e.get("uniprot_id") if e else None
        holo = sorted({x["holo_pdb_id"].lower() for x in D.get(pdb.lower(), []) if x["apo_chain"] == ch})
    meta[r["key"]] = dict(group=r["group"], source=r["source"], seq=c["seq"], n=len(c["seq"]), uniprot=uni,
                          exclude=sorted({pdb.lower()} | set(holo)), n_site=int(r["y"].sum()))

json.dump(meta, open(OUT / "chains342.json", "w"))
print(f"wrote {len(meta)} query chains to {OUT / 'queries'}; missing staged files: {bad}")
print("with UniProt:", sum(1 for v in meta.values() if v["uniprot"]), "median exclusions:",
      sorted(len(v["exclude"]) for v in meta.values())[len(meta) // 2])
