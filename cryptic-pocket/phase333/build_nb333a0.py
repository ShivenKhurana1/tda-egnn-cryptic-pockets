#!/usr/bin/env python3
"""Phase 333a0: environment and feature-recompute check, run before the Phase 333a featurization. Kaggle's image moved to Python 3.13,
where the pins this project's featurizers were written against no longer resolve: gudhi 3.10.1 and biopython 1.84 have no cp313 wheel
(gudhi 3.11.0 and biopython 1.85 are the nearest that do). Those two libraries produce the topology and dihedral columns of every graph,
so this notebook measures the change instead of assuming it is nothing: five CryptoBench chains are re-fetched from RCSB, re-parsed and
re-featurized under the new versions, and the result is compared with the columns stored in the Phase 48 blob, which were computed under
the old ones. Tolerances are Phase 321a's apo recompute check: dihedrals below 2e-3, standardised topology below 2e-2.
CPU kernel, no model. Output phase333a0_recompute.json. usage: build_nb333a0.py <output_root>"""
import json, sys
from pathlib import Path
ROOT_OUT = Path(sys.argv[1]).resolve(); SLUG = "333a0"
HERE = Path(__file__).resolve().parent
cand = [p for p in HERE.parents[1].rglob("phase48_cryptobench_ingestion_esm3b.ipynb")]
assert cand, "phase48 ingestion notebook not found"
nb48 = json.load(open(max(cand, key=lambda p: p.stat().st_size)))
s48 = lambda i: "".join(nb48["cells"][i]["source"])
DIH = s48(14); DIH = DIH[:DIH.index("t0=time.time()")]          # the function only, not Phase 48's own loop over its records
assert "def dihedrals_for" in DIH and "topo_for_chain" in s48(10)

C = []
md = lambda s: C.append({"cell_type": "markdown", "metadata": {}, "source": s.strip("\n")})
code = lambda s: C.append({"cell_type": "code", "execution_count": None, "metadata": {}, "outputs": [], "source": s.strip("\n")})

md('''
# Phase 333a0 - do gudhi 3.11.0 and biopython 1.85 reproduce the features the model was trained on?

Phase 333a failed its first run because gudhi 3.10.1 has no wheel for the Python 3.13 image Kaggle now serves. Moving a library that
computes input features is not free, so this notebook measures the deviation on five CryptoBench chains whose features are stored in the
Phase 48 blob: re-fetch, re-parse, re-featurize, compare. Phase 321a's apo recompute tolerances apply, dihedrals below 2e-3 and
standardised topology below 2e-2. No model and no prospective data are involved.
''')
md("## Cell 1 - Install, with the nearest pins that exist for Python 3.13")
code("!pip install -q torch-geometric==2.6.1 gudhi==3.11.0 biopython==1.85 transformers==4.46.3")
code(r'''
import gzip, json, os, sys, time, urllib.request, warnings
from pathlib import Path
import numpy as np
import torch
import gudhi
import Bio
import transformers
from scipy.spatial import cKDTree
from joblib import Parallel, delayed
from Bio.PDB import MMCIFParser, PDBParser, PPBuilder
warnings.filterwarnings("ignore")
import torch_geometric
print(f"python {sys.version.split()[0]} | torch {torch.__version__} | torch_geometric {torch_geometric.__version__}")
print(f"gudhi {gudhi.__version__} (Phase 48 used 3.10.1) | biopython {Bio.__version__} (Phase 48 used 1.84) | "
      f"transformers {transformers.__version__}")
WORK = Path("/kaggle/working"); RAW = Path("/tmp/p333a0"); RAW.mkdir(parents=True, exist_ok=True)
def locate(f):
    c = []
    for r in (Path("/kaggle/input"), Path("/kaggle/working"), Path(".")):
        if r.exists(): c.extend(r.rglob(f))
    if not c: raise FileNotFoundError(f)
    return max(c, key=lambda p: p.stat().st_size)
''')
md("## Cell 2 - Five CryptoBench chains and their stored feature columns")
code(r'''
AA3_TO_1 = {"ALA":"A","ARG":"R","ASN":"N","ASP":"D","CYS":"C","GLN":"Q","GLU":"E","GLY":"G",
            "HIS":"H","ILE":"I","LEU":"L","LYS":"K","MET":"M","PHE":"F","PRO":"P","SER":"S",
            "THR":"T","TRP":"W","TYR":"Y","VAL":"V","MSE":"M"}   # Phase 48 cell 8 defines this; the spliced featurizers read it
blob = torch.load(locate("phase48_cryptobench_graphs_esm3b.pt"), map_location="cpu", weights_only=False)
tr_names, tr_mu, tr_sd = blob["topo_names"], blob["topo_mean"], blob["topo_std"]
N_PRE = int(blob["n_pre_topo"]); AAB = blob["aa_alphabet"]
ref = [d for d in blob["dataset"] if 100 <= int(d.num_nodes) <= 300][:5]
REF = [dict(pdb=str(d.pdb_id), chain=str(d.chain_id), n=int(d.num_nodes),
            seq="".join(AAB[k] for k in d.x[:, :21].argmax(1).tolist()),
            dih=d.x[:, 21:27].clone(), topo=d.x[:, N_PRE:N_PRE + len(tr_names)].clone()) for d in ref]
del blob, ref
print(f"N_PRE {N_PRE}, topology columns {len(tr_names)}")
for r in REF: print(f"  {r['pdb']}_{r['chain']}  {r['n']} residues")
''')
md("## Cell 3 - Featurizers, spliced from Phase 48 verbatim")
code(s48(10))
code(DIH)
md("## Cell 4 - Re-fetch, re-parse, re-featurize, compare")
code(r'''
def fetch(pid):
    for ext in ("cif", "pdb"):
        p = RAW / f"{pid}.{ext}.gz"
        if p.exists() and p.stat().st_size > 500: return p
    for ext in ("cif", "pdb"):
        try:
            with urllib.request.urlopen(f"https://files.rcsb.org/download/{pid}.{ext}.gz", timeout=60) as r: b = r.read()
            if len(b) > 500:
                p = RAW / f"{pid}.{ext}.gz"; p.write_bytes(b); return p
        except Exception: continue
    return None

def parse(pid, cid, path):
    parser = MMCIFParser(QUIET=True) if ".cif" in path.name else PDBParser(QUIET=True, PERMISSIVE=True)
    with gzip.open(path, "rt") as fh: model = next(parser.get_structure(pid, fh).get_models())
    residues = [r for r in model[cid] if r.get_resname().strip().upper() in AA3_TO_1 and "CA" in r]
    seq = "".join(AA3_TO_1.get(r.get_resname().strip().upper(), "X") for r in residues)
    ca = np.asarray([r["CA"].coord for r in residues], np.float32)
    per_res = [np.asarray([a.coord for a in r.get_unpacked_list() if a.element not in ("H", "D")], np.float32).reshape(-1, 3)
               for r in residues]
    return seq, ca, per_res

rows, skipped = [], []
for r in REF:
    p = fetch(r["pdb"])
    if p is None: skipped.append((r["pdb"], "not fetched")); continue
    seq, ca, per_res = parse(r["pdb"], r["chain"], p)
    if len(seq) != r["n"] or seq != r["seq"]:
        skipped.append((r["pdb"], f"chain changed: {len(seq)} vs {r['n']} residues, sequence "
                                  f"{'equal' if seq == r['seq'] else 'different'}")); continue
    t0 = time.time()
    topo = topo_for_chain(ca, per_res)
    topo_z = torch.from_numpy(((topo[:, [list(TOPO_NAMES).index(n) for n in tr_names]] - tr_mu) / tr_sd).astype(np.float32))
    dih = dihedrals_for(r["pdb"], p, r["chain"], r["n"])
    assert dih is not None and dih.shape == r["dih"].shape and topo_z.shape == r["topo"].shape
    dd = (dih - r["dih"]).abs(); dt = (topo_z - r["topo"]).abs()
    rows.append(dict(key=f"{r['pdb']}_{r['chain']}", n=r["n"], secs=round(time.time() - t0, 1),
                     dih_max=float(dd.max()), dih_mean=float(dd.mean()),
                     topo_max=float(dt.max()), topo_mean=float(dt.mean()),
                     topo_scale=float(r["topo"].abs().mean()),
                     topo_corr=float(np.corrcoef(topo_z.flatten().numpy(), r["topo"].flatten().numpy())[0, 1])))
    print(f"  {rows[-1]['key']:8s} {r['n']:4d} aa [{rows[-1]['secs']:5.1f}s] | dihedral max {rows[-1]['dih_max']:.2e} "
          f"mean {rows[-1]['dih_mean']:.2e} | topology max {rows[-1]['topo_max']:.2e} mean {rows[-1]['topo_mean']:.2e} "
          f"(scale {rows[-1]['topo_scale']:.3f}, correlation {rows[-1]['topo_corr']:.6f})")
print(f"\nchains compared {len(rows)}, skipped {skipped}")
assert rows, "no chain could be compared"
DIH_TOL, TOPO_TOL = 2e-3, 2e-2        # Phase 321a's apo recompute tolerances
dih_max = max(r["dih_max"] for r in rows); topo_max = max(r["topo_max"] for r in rows)
verdict = "PASS" if (dih_max < DIH_TOL and topo_max < TOPO_TOL) else "FAIL"
print(f"worst dihedral deviation {dih_max:.2e} (tolerance {DIH_TOL:.0e}); worst standardised topology deviation "
      f"{topo_max:.2e} (tolerance {TOPO_TOL:.0e}) -> {verdict}")
print("gudhi 3.11.0 and biopython 1.85 reproduce the trained-on features" if verdict == "PASS" else
      "the new library versions do NOT reproduce the trained-on features; Phase 333a must not run on them")
json.dump(dict(verdict=verdict, rows=rows, skipped=skipped, dih_tol=DIH_TOL, topo_tol=TOPO_TOL,
               versions=dict(python=sys.version.split()[0], gudhi=gudhi.__version__, biopython=Bio.__version__,
                             transformers=transformers.__version__, torch=torch.__version__),
               phase48_versions=dict(gudhi="3.10.1", biopython="1.84", transformers="4.46.3")),
          open(WORK / "phase333a0_recompute.json", "w"), indent=1)
print("saved -> phase333a0_recompute.json")
''')
nb = {"cells": C, "metadata": {"kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
      "language_info": {"name": "python", "version": "3.11"}}, "nbformat": 4, "nbformat_minor": 5}
d = ROOT_OUT / SLUG; d.mkdir(parents=True, exist_ok=True)
o = d / "phase333a0_recompute.ipynb"; o.write_text(json.dumps(nb, indent=1) + "\n")
(d / "kernel-metadata.json").write_text(json.dumps({
    "id": "blackpearls1/phase333a0-recompute-check", "title": "Phase333a0 Recompute Check",
    "code_file": o.name, "language": "python", "kernel_type": "notebook", "is_private": True,
    "enable_gpu": False, "enable_tpu": False, "enable_internet": True, "dataset_sources": [], "competition_sources": [],
    "kernel_sources": ["blackpearls1/tda-egnn-phase48-cryptobench-esm3b"]}, indent=2) + "\n")
print("wrote", o)
