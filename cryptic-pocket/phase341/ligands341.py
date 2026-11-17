"""Phase 341 data step: the labelling ligand of every chain, and its chemistry. The ligand comes from the project's own records,
CryptoBench's main holo entry for the CV and test chains and phase277/cryptic_entries.json for the benchmark cryptic chains, so
it is the ligand that defined the site rather than a guess. Chemistry comes from the RCSB chemical component SMILES through
RDKit. No model, no pockets, no fitting.

usage: python3 ligands341.py <p327_records.pkl> <out.json>
"""
import json
import pickle
import sys
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from rdkit import Chem, RDLogger
from rdkit.Chem import Crippen, Descriptors, rdMolDescriptors

RDLogger.DisableLog("rdApp.*")
CP = Path(__file__).resolve().parents[1]
REC, OUT = sys.argv[1], sys.argv[2]
R = pickle.load(open(REC, "rb"))
D = json.load(open(CP / "phase276/cryptobench_dataset.json"))
B = {f"{e['apo'].lower()}_{e['apo_chain']}": e for e in json.load(open(CP / "phase277/cryptic_entries.json"))}


def ligand_of(r):
    pdb, ch = r["key"].split("_", 1)
    if r["source"] == "benchmark set":
        e = B.get(f"{pdb.lower()}_{ch}")
        return e["ligand"] if e else None
    for e in D.get(pdb.lower(), []):
        if e.get("is_main_holo_structure") and e["apo_chain"] == ch:
            return e["ligand"]
    return None


L = {r["key"]: ligand_of(r) for r in R}
miss = [k for k, v in L.items() if not v]
codes = sorted({v for v in L.values() if v})
print(f"{len(R)} chains, {len(L) - len(miss)} with a ligand code, {len(miss)} without; {len(codes)} distinct ligands")


def smiles(code):
    try:
        with urllib.request.urlopen(f"https://data.rcsb.org/rest/v1/core/chemcomp/{code}") as f:
            d = json.load(f)
        s = d.get("rcsb_chem_comp_descriptor", {})
        smi = s.get("SMILES_stereo") or s.get("SMILES")
        if not smi:                                   # fall back to the depositor descriptors
            cand = [x for x in d.get("pdbx_chem_comp_descriptor", []) if x.get("type", "").startswith("SMILES")]
            smi = next((x["descriptor"] for x in cand if x.get("type") == "SMILES_CANONICAL"), None) or \
                  next((x["descriptor"] for x in cand), None)
        return code, (smi, d.get("chem_comp", {}).get("name"), d.get("chem_comp", {}).get("formula_weight"))
    except Exception as exc:
        print(f"  {code}: {exc}"); return code, None


with ThreadPoolExecutor(8) as ex:
    SMI = dict(ex.map(smiles, codes))
print(f"SMILES for {sum(1 for v in SMI.values() if v and v[0])} of {len(codes)}")

CH = {}
for code, v in SMI.items():
    if not v or not v[0]:
        continue
    m = Chem.MolFromSmiles(v[0])
    if m is None:
        print(f"  {code}: RDKit could not parse"); continue
    CH[code] = dict(name=v[1], mw=float(Descriptors.MolWt(m)), heavy=int(m.GetNumHeavyAtoms()),
                    hbd=int(rdMolDescriptors.CalcNumHBD(m)), hba=int(rdMolDescriptors.CalcNumHBA(m)),
                    tpsa=float(rdMolDescriptors.CalcTPSA(m)), logp=float(Crippen.MolLogP(m)),
                    nrot=int(rdMolDescriptors.CalcNumRotatableBonds(m)), narom=int(rdMolDescriptors.CalcNumAromaticRings(m)),
                    charge=int(Chem.GetFormalCharge(m)),
                    halogen=int(sum(a.GetSymbol() in ("F", "Cl", "Br", "I") for a in m.GetAtoms())))
print(f"descriptors for {len(CH)} ligands; chains covered "
      f"{sum(1 for k, v in L.items() if v in CH)} of {len(L)}")
json.dump(dict(chain_ligand=L, chemistry=CH), open(OUT, "w"), indent=1)
print("wrote", OUT)
