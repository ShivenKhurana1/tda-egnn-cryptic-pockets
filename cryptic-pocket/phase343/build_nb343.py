#!/usr/bin/env python3
"""Phase 343: Boltz-2 co-folding on the 20 shortest chains of the Phase 333 primary set, as prereg343.md fixes it. GPU kernel
(T4). Boltz-2 trained on the PDB before 2023-06-01 and every holo structure here was released after 2024-05-15, so none of these
complexes is in its training data. It is given the apo chain's sequence and the ligand's SMILES, never a structure, a pocket or
any coordinates.
Predictions are written per chain as they finish, so a timeout still leaves usable results. The comparison with ECLIPSE is made
in the same kernel, from the candidate pockets and apo centroids shipped in the input dataset.
usage: build_nb343.py <output_root>"""
import json
import sys
from pathlib import Path

ROOT_OUT = Path(sys.argv[1]).resolve()
DS = "blackpearls1/phase343-cofold-input"
C = []
md = lambda s: C.append({"cell_type": "markdown", "metadata": {}, "source": s.strip("\n")})
code = lambda s: C.append({"cell_type": "code", "execution_count": None, "metadata": {}, "outputs": [], "source": s.strip("\n")})

md("""
# Phase 343: can a co-folding model find a cryptic site it has never seen

Boltz-2 (PDB cutoff 2023-06-01) against ECLIPSE on 20 chains whose complexes were released from 2024-05-15 onwards. Sequence and
ligand SMILES in, predicted complex out; the predicted site is the residues within 4.5 A of the predicted ligand, and a hit is
that set's centroid landing within 8 A of the true site centroid in apo coordinates, which is the Phase 327 criterion unchanged.
""")

code("""
import json, os, subprocess, sys, time
from pathlib import Path
import numpy as np
IN = next((p.parent for p in Path("/kaggle/input").rglob("chains343.json")), None)
assert IN is not None, [str(p) for p in Path("/kaggle/input").rglob("*")][:20]
D = json.load(open(IN / "chains343.json")); OUT = Path("/kaggle/working"); W = Path("/kaggle/temp")
print("chains", len(D), "| lengths", min(v["n"] for v in D.values()), "to", max(v["n"] for v in D.values()))
print(subprocess.run("nvidia-smi --query-gpu=name,memory.total --format=csv,noheader", shell=True, text=True,
                     capture_output=True).stdout.strip())
""")

code("""
# Kaggle's image is Python 3.13 and boltz requires >=3.10,<3.13, so the model runs in its own 3.11 environment
t0 = time.time()
def run(c, check=True, tail=600):
    r = subprocess.run(c, shell=True, text=True, capture_output=True)
    print("$", c)
    print(((r.stdout or "") + (r.stderr or ""))[-tail:].rstrip())
    assert not check or r.returncode == 0, f"exit {r.returncode}"
    return r
run("pip -q install -U uv")
run("uv --version")
run("uv python install 3.11")
run("uv venv --python 3.11 /kaggle/temp/bz")
run("uv pip install --python /kaggle/temp/bz/bin/python torch --index-url https://download.pytorch.org/whl/cu124", tail=300)
run("uv pip install --python /kaggle/temp/bz/bin/python boltz==2.2.1", tail=300)
PY = "/kaggle/temp/bz/bin/python"
BOLTZ = "/kaggle/temp/bz/bin/boltz"          # the console script; python -m boltz is not an entry point
run("pip -q install biopython")             # not in the Kaggle 3.13 image
print(subprocess.run(f"{PY} -c 'import torch; print(torch.__version__, torch.cuda.is_available())'", shell=True,
                     text=True, capture_output=True).stdout)
print("install", time.time() - t0)
""")

code("""
# one chain first: this downloads the weights and proves the whole path works before the budget is spent
IND = W / "inputs"; IND.mkdir(exist_ok=True); RES = W / "out"
def yml(k):
    v = D[k]
    (IND / f"{k}.yaml").write_text(
        "version: 1\\nsequences:\\n  - protein:\\n      id: A\\n      sequence: " + v["seq"] +
        "\\n  - ligand:\\n      id: L\\n      smiles: '" + v["smiles"].replace("'", "\\\\'") + "'\\n")
order = sorted(D, key=lambda k: D[k]["n"])
yml(order[0])
t0 = time.time()
r = subprocess.run(f"{BOLTZ} predict {IND}/{order[0]}.yaml --use_msa_server --out_dir {RES} "
                   f"--diffusion_samples 1 --output_format mmcif --override", shell=True, text=True, capture_output=True)
print(r.stdout[-1500:]); print(r.stderr[-2500:]); print("smoke test", time.time() - t0, "s")
print(sorted(p.name for p in RES.rglob("*.cif"))[:5])
""")

code("""
from Bio.PDB import MMCIFParser
par = MMCIFParser(QUIET=True)
def predicted_site(cif, n):
    \"\"\"Residues of the protein chain within 4.5 A of any predicted ligand heavy atom, as 0-based indices into the input
    sequence (Boltz numbers the chain 1..n in the order it was given).\"\"\"
    st = par.get_structure("p", cif)[0]
    prot, lig = [], []
    for ch in st:
        for r in ch:
            at = [a for a in r if a.element != "H"]
            if not at: continue
            if r.get_resname().strip() == "LIG" or len(ch) == 1 and len(at) > 3 and "CA" not in r:
                lig += at
            elif "CA" in r:
                prot.append((r.id[1], np.array([a.coord for a in at])))
    if not lig or not prot: return None, 0
    L = np.array([a.coord for a in lig])
    hit = [i for i, xyz in prot if np.linalg.norm(xyz[:, None] - L[None], axis=2).min() <= 4.5]
    return sorted({i - 1 for i in hit if 1 <= i <= n}), len(lig)
""")

code("""
rows = {}
budget = 60 * 60 * 7          # leave room inside the session limit; whatever finishes is reported with its count
t_start = time.time()
for k in order:
    if time.time() - t_start > budget:
        print("budget reached, stopping at", len(rows)); break
    v = D[k]; yml(k)
    t0 = time.time()
    r = subprocess.run(f"{BOLTZ} predict {IND}/{k}.yaml --use_msa_server --out_dir {RES} "
                       f"--diffusion_samples 1 --output_format mmcif --override", shell=True, text=True, capture_output=True)
    cifs = sorted(RES.rglob(f"*{k}*model_0.cif"))
    if r.returncode != 0 or not cifs:
        rows[k] = dict(ok=False, error=(r.stderr or "")[-400:]); print(f"{k:9s} FAILED {time.time() - t0:.0f}s"); continue
    idx, nat = predicted_site(cifs[-1], v["n"])
    conf = {}
    for j in sorted(RES.rglob(f"confidence_*{k}*model_0.json")):
        conf = json.load(open(j)); break
    rows[k] = dict(ok=True, pred=idx, n_ligand_atoms=nat, seconds=round(time.time() - t0, 1),
                   confidence={c: conf.get(c) for c in ("confidence_score", "ptm", "iptm", "ligand_iptm", "complex_plddt")})
    json.dump(rows, open(OUT / "phase343_predictions.json", "w"), indent=1)
    print(f"{k:9s} {v['n']:4d} res, {len(idx) if idx else 0} contact residues, {time.time() - t0:.0f}s, "
          f"conf {rows[k]['confidence'].get('confidence_score')}")
json.dump(rows, open(OUT / "phase343_predictions.json", "w"), indent=1)
print("done", len(rows), "chains", time.time() - t_start, "s")
""")

code("""
# the comparison, exactly as pre-registered
rng = np.random.default_rng(0)
res = []
for k, r in rows.items():
    if not r.get("ok") or not r.get("pred"): continue
    v = D[k]; cen = np.array(v["centroids"]); site = np.array(v["site"], int)
    sc = cen[site].mean(0); pc = cen[np.array(r["pred"], int)].mean(0)
    d = float(np.linalg.norm(pc - sc))
    inter = len(set(r["pred"]) & set(site.tolist()))
    res.append(dict(key=k, n=v["n"], ligand=v["ligand"], distance=round(d, 2), hit=bool(d < 8.0),
                    precision=round(inter / max(len(r["pred"]), 1), 3), recall=round(inter / max(len(site), 1), 3),
                    jaccard=round(inter / max(len(set(r["pred"]) | set(site.tolist())), 1), 3),
                    eclipse1=bool(v["eclipse"][0]["hit"]), eclipse3=bool(any(q["hit"] for q in v["eclipse"])),
                    conf=r["confidence"].get("confidence_score")))
print(f"{'chain':10s} {'lig':6s} {'dist':>6s} {'boltz':>6s} {'ecl@1':>6s} {'ecl@3':>6s} {'prec':>5s} {'rec':>5s} {'conf':>5s}")
for x in res:
    print(f"{x['key']:10s} {x['ligand']:6s} {x['distance']:6.1f} {str(x['hit']):>6s} {str(x['eclipse1']):>6s} "
          f"{str(x['eclipse3']):>6s} {x['precision']:5.2f} {x['recall']:5.2f} {(x['conf'] or 0):5.2f}")
b = np.array([x["hit"] for x in res], float); e1 = np.array([x["eclipse1"] for x in res], float)
e3 = np.array([x["eclipse3"] for x in res], float)
def ci(v):
    return [float(np.percentile([np.asarray(v)[rng.integers(0, len(v), len(v))].mean() for _ in range(5000)], q)) for q in (2.5, 97.5)]
d1 = b - e1; bs = [d1[rng.integers(0, len(d1), len(d1))].mean() for _ in range(5000)]
print(f"\\nscored {len(res)} chains")
print(f"Boltz-2 hit        {b.mean():.3f} [{ci(b)[0]:.3f}, {ci(b)[1]:.3f}]")
print(f"ECLIPSE success@1  {e1.mean():.3f} [{ci(e1)[0]:.3f}, {ci(e1)[1]:.3f}]   success@3 {e3.mean():.3f}")
print(f"PRIMARY Boltz-2 minus ECLIPSE@1: {d1.mean():+.3f} [{np.percentile(bs, 2.5):+.3f}, {np.percentile(bs, 97.5):+.3f}]")
print(f"median residue precision {np.median([x['precision'] for x in res]):.3f}, recall "
      f"{np.median([x['recall'] for x in res]):.3f}, Jaccard {np.median([x['jaccard'] for x in res]):.3f}")
cf = [x["conf"] for x in res if x["conf"] is not None]
if cf and 0 < sum(b) < len(b):
    print(f"confidence when right {np.mean([x['conf'] for x in res if x['hit'] and x['conf'] is not None]):.3f}, "
          f"when wrong {np.mean([x['conf'] for x in res if not x['hit'] and x['conf'] is not None]):.3f}")
json.dump(dict(rows=res, boltz=float(b.mean()), eclipse1=float(e1.mean()), eclipse3=float(e3.mean()),
               diff=float(d1.mean()), diff_ci=[float(np.percentile(bs, 2.5)), float(np.percentile(bs, 97.5))]),
          open(OUT / "phase343_result.json", "w"), indent=1)
print("wrote phase343_result.json")
""")

nb = dict(cells=C, metadata=dict(kernelspec=dict(display_name="Python 3", language="python", name="python3"),
                                 language_info=dict(name="python", version="3.11.0")), nbformat=4, nbformat_minor=5)
d = ROOT_OUT / "343"; d.mkdir(parents=True, exist_ok=True)
(d / "phase343_cofold.ipynb").write_text(json.dumps(nb, indent=1) + "\n")
(d / "kernel-metadata.json").write_text(json.dumps(dict(
    id="blackpearls1/phase343-cofold", title="Phase343 Cofold", code_file="phase343_cofold.ipynb", language="python",
    kernel_type="notebook", is_private=True, enable_gpu=True, machine_shape="NvidiaTeslaT4", enable_tpu=False,
    enable_internet=True, dataset_sources=[DS], competition_sources=[], kernel_sources=[]), indent=2) + "\n")
print("wrote", d)
