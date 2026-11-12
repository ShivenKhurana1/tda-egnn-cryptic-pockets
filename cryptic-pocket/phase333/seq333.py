"""Apo chain sequences for the 65 Phase 333 prospective chains, same residue filter as the featurizer (standard residue or MSE with a CA)."""
import json, sys
from pathlib import Path
from Bio.PDB import MMCIFParser
AA = {"ALA":"A","ARG":"R","ASN":"N","ASP":"D","CYS":"C","GLN":"Q","GLU":"E","GLY":"G","HIS":"H","ILE":"I","LEU":"L","LYS":"K",
      "MET":"M","PHE":"F","PRO":"P","SER":"S","THR":"T","TRP":"W","TYR":"Y","VAL":"V","MSE":"M"}
STAGE, MAN, OUT = Path(sys.argv[1]), sys.argv[2], sys.argv[3]
out, diff = {}, []
for e in json.load(open(MAN)):
    model = next(MMCIFParser(QUIET=True).get_structure("s", str(STAGE / f"{e['apo']}.cif")).get_models())
    res = [r for r in model[e["apo_chain"]] if r.get_resname().strip().upper() in AA and "CA" in r]
    s = "".join(AA[r.get_resname().strip().upper()] for r in res)
    if len(s) != e["apo_len"]: diff.append((e["apo"], e["apo_chain"], len(s), e["apo_len"]))
    out[f"{e['apo']}_{e['apo_chain']}"] = s
json.dump(out, open(OUT, "w"))
print(f"chains whose CA-filtered length differs from the stage 2 length: {len(diff)} {diff}")
print(f"{len(out)} sequences, total {sum(len(v) for v in out.values())} residues -> {OUT}")
