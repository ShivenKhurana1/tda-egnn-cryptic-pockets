#!/usr/bin/env python3
"""Phase 344: Boltz-2 with generic probes instead of the true ligand, over the 64 prospective chains of 500 residues or fewer,
as prereg344.md fixes it. Three probes per protein, the same three for every protein, the MSA fetched once per protein and reused
for its other two probes. Two GPU kernels split the chains by interleaved length rank so neither hits the session wall, and a
third CPU kernel merges them and runs the pre-registered comparison.
usage: build_nb344.py <output_root>"""
import json
import sys
from pathlib import Path

ROOT_OUT = Path(sys.argv[1]).resolve()
DS = "blackpearls1/phase344-probe-input"
PROBES = [("benzene", "c1ccccc1"), ("sulfonamide", "NS(=O)(=O)c1ccccc1"), ("propanol", "CC(C)O")]

HEAD = '''
import json, os, subprocess, sys, time
from pathlib import Path
import numpy as np
IN = next((p.parent for p in Path("/kaggle/input").rglob("chains344.json")), None)
assert IN is not None, [str(p) for p in Path("/kaggle/input").rglob("*")][:20]
D = json.load(open(IN / "chains344.json")); OUT = Path("/kaggle/working"); W = Path("/kaggle/temp")
PROBES = %s
PART, NPART = %d, %d
order = sorted(D, key=lambda k: D[k]["n"])
mine = [k for i, k in enumerate(order) if i %% NPART == PART]
print(f"part {PART} of {NPART}: {len(mine)} chains, {sum(D[k]['n'] for k in mine)} residues in all")
print(subprocess.run("nvidia-smi --query-gpu=name,memory.total --format=csv,noheader", shell=True, text=True,
                     capture_output=True).stdout.strip())
'''

INSTALL = '''
# Kaggle's image is Python 3.13 and boltz needs >=3.10,<3.13, so the model gets its own 3.11 environment (Phase 343's recipe)
t0 = time.time()
def run(c, check=True, tail=400):
    r = subprocess.run(c, shell=True, text=True, capture_output=True)
    print("$", c)
    print(((r.stdout or "") + (r.stderr or ""))[-tail:].rstrip())
    assert not check or r.returncode == 0, f"exit {r.returncode}"
    return r
run("pip -q install -U uv")
run("pip -q install biopython")
run("uv python install 3.11")
run("uv venv --python 3.11 /kaggle/temp/bz")
run("uv pip install --python /kaggle/temp/bz/bin/python torch --index-url https://download.pytorch.org/whl/cu124", tail=120)
run("uv pip install --python /kaggle/temp/bz/bin/python boltz==2.2.1", tail=120)
BOLTZ = "/kaggle/temp/bz/bin/boltz"
print("install", time.time() - t0)
'''

PREDICT = '''
from Bio.PDB import MMCIFParser
par = MMCIFParser(QUIET=True)
IND = W / "in"; IND.mkdir(exist_ok=True); RES = W / "out"

def write_yaml(name, seq, smiles, msa=None):
    lines = ["version: 1", "sequences:", "  - protein:", "      id: A", f"      sequence: {seq}"]
    if msa:
        lines.append(f"      msa: {msa}")
    lines += ["  - ligand:", "      id: L", f"      smiles: '{smiles}'"]
    p = IND / f"{name}.yaml"
    p.write_text("\\n".join(lines) + "\\n")
    return p

def predict(name, seq, smiles, msa=None):
    y = write_yaml(name, seq, smiles, msa)
    cmd = f"{BOLTZ} predict {y} --out_dir {RES} --diffusion_samples 1 --output_format mmcif --override"
    if msa is None:
        cmd += " --use_msa_server"
    r = subprocess.run(cmd, shell=True, text=True, capture_output=True)
    cif = sorted(RES.rglob(f"{name}_model_0.cif"))
    a3m = sorted(RES.rglob(f"{name}*.a3m"))
    conf = {}
    for j in sorted(RES.rglob(f"confidence_{name}_model_0.json")):
        conf = json.load(open(j)); break
    return (cif[-1] if cif else None), (a3m[-1] if a3m else None), conf, r

def predicted_site(cif, n):
    """Protein residues within 4.5 A of a predicted ligand heavy atom, as 0-based indices into the input sequence."""
    st = par.get_structure("p", cif)[0]
    prot, lig = [], []
    for ch in st:
        for r in ch:
            at = [a for a in r if a.element != "H"]
            if not at:
                continue
            if "CA" in r and len(at) > 2 and r.get_resname().strip() not in ("LIG", "UNL"):
                prot.append((r.id[1], np.array([a.coord for a in at])))
            else:
                lig += at
    if not lig or not prot:
        return None
    L = np.array([a.coord for a in lig])
    hit = [i for i, xyz in prot if np.linalg.norm(xyz[:, None] - L[None], axis=2).min() <= 4.5]
    return sorted({i - 1 for i in hit if 1 <= i <= n})
'''

LOOP = '''
rows = {}
budget = 60 * 60 * 9.5
t_start = time.time()
for ci, k in enumerate(mine):
    if time.time() - t_start > budget:
        print("budget reached after", len(rows), "chains"); break
    v = D[k]; rows[k] = {}
    msa = None
    for pi, (pname, smi) in enumerate(PROBES):
        name = f"{k}__{pname}"
        t0 = time.time()
        try:
            cif, a3m, conf, r = predict(name, v["seq"], smi, msa)
            if cif is None:
                rows[k][pname] = dict(ok=False, error=(r.stderr or "")[-300:])
            else:
                idx = predicted_site(cif, v["n"])
                rows[k][pname] = dict(ok=True, pred=idx, seconds=round(time.time() - t0, 1),
                                      confidence=conf.get("confidence_score"), ligand_iptm=conf.get("ligand_iptm"),
                                      complex_plddt=conf.get("complex_plddt"))
            if msa is None and a3m is not None:
                msa = str(a3m)                    # one MSA per protein, reused by its other probes
        except Exception as exc:
            rows[k][pname] = dict(ok=False, error=str(exc)[-300:])
        json.dump(rows, open(OUT / f"phase344_part{PART}.json", "w"), indent=1)
    got = [p for p in rows[k] if rows[k][p].get("ok")]
    print(f"[{ci + 1}/{len(mine)}] {k:9s} {v['n']:4d} res, probes ok {len(got)}/3, "
          f"{time.time() - t0:.0f}s last, elapsed {(time.time() - t_start) / 60:.0f} min")
json.dump(rows, open(OUT / f"phase344_part{PART}.json", "w"), indent=1)
print("done", len(rows), "chains in", (time.time() - t_start) / 60, "min")
'''

MERGE = '''
import json, os
from pathlib import Path
import numpy as np
IN = next((p.parent for p in Path("/kaggle/input").rglob("chains344.json")), None)
D = json.load(open(IN / "chains344.json")); OUT = Path("/kaggle/working")
parts = sorted(Path("/kaggle/input").rglob("phase344_part*.json"))
print("parts found:", [str(p) for p in parts])
R = {}
for p in parts:
    R.update(json.load(open(p)))
print(f"chains with predictions {len(R)} of {len(D)}")
PROBES = [p[0] for p in %s]

res = []
for k, pr in R.items():
    v = D[k]; cen = np.array(v["centroids"]); site = np.array(v["site"], int)
    sc = cen[site].mean(0)
    per = {}
    for name in PROBES:
        q = pr.get(name, {})
        if not q.get("ok") or not q.get("pred"):
            continue
        idx = np.array(q["pred"], int); idx = idx[idx < len(cen)]
        if not len(idx):
            continue
        d = float(np.linalg.norm(cen[idx].mean(0) - sc))
        inter = len(set(idx.tolist()) & set(site.tolist()))
        per[name] = dict(distance=round(d, 2), hit=bool(d < 8.0), conf=q.get("confidence"),
                         precision=round(inter / len(idx), 3), recall=round(inter / max(len(site), 1), 3))
    if not per:
        continue
    best = max(per, key=lambda nm: (per[nm]["conf"] if per[nm]["conf"] is not None else -1))
    res.append(dict(key=k, n=v["n"], ligand=v["ligand"], primary=v["primary"], probes=per, best_probe=best,
                    hit_best=per[best]["hit"], hit_any=any(per[nm]["hit"] for nm in per),
                    distance_best=per[best]["distance"], conf_best=per[best]["conf"],
                    eclipse1=bool(v["eclipse"][0]["hit"]), eclipse3=bool(any(q["hit"] for q in v["eclipse"]))))
print(f"scored {len(res)} chains")
rng = np.random.default_rng(0)
def ci(v):
    v = np.asarray(v, float)
    return [float(np.percentile([v[rng.integers(0, len(v), len(v))].mean() for _ in range(5000)], q)) for q in (2.5, 97.5)]
b1 = np.array([r["hit_best"] for r in res], float); ba = np.array([r["hit_any"] for r in res], float)
e1 = np.array([r["eclipse1"] for r in res], float); e3 = np.array([r["eclipse3"] for r in res], float)
print(f"\\n{'chain':10s} {'lig':6s} {'best':>6s} {'dist':>6s} {'any3':>5s} {'ecl@1':>6s} {'ecl@3':>6s} {'conf':>5s}  probe")
for r in sorted(res, key=lambda r: r["key"]):
    print(f"{r['key']:10s} {r['ligand']:6s} {str(r['hit_best']):>6s} {r['distance_best']:6.1f} {str(r['hit_any']):>5s} "
          f"{str(r['eclipse1']):>6s} {str(r['eclipse3']):>6s} {(r['conf_best'] or 0):5.2f}  {r['best_probe']}")
out = {}
for nm, a, bname, bv in (("PRIMARY best-confidence probe vs ECLIPSE@1", b1, "ECLIPSE@1", e1),
                         ("SECONDARY any of three probes vs ECLIPSE@3", ba, "ECLIPSE@3", e3)):
    d = a - bv; s = [d[rng.integers(0, len(d), len(d))].mean() for _ in range(20000)]
    lo, hi = float(np.percentile(s, 2.5)), float(np.percentile(s, 97.5))
    print(f"\\n{nm}")
    print(f"  Boltz-2 probes {a.mean():.3f} [{ci(a)[0]:.3f}, {ci(a)[1]:.3f}] vs {bname} {bv.mean():.3f} "
          f"[{ci(bv)[0]:.3f}, {ci(bv)[1]:.3f}]")
    print(f"  difference {d.mean():+.3f} [{lo:+.3f}, {hi:+.3f}]  -> {'CLEARS ZERO' if lo > 0 else 'includes zero'}")
    out[nm] = dict(boltz=float(a.mean()), other=float(bv.mean()), difference=float(d.mean()), ci=[lo, hi])
for nm in PROBES:
    h = [r["probes"][nm]["hit"] for r in res if nm in r["probes"]]
    print(f"probe {nm:12s} hit {np.mean(h):.3f} on {len(h)} chains")
ok = [r for r in res if r["conf_best"] is not None]
if ok and 0 < sum(r["hit_best"] for r in ok) < len(ok):
    print(f"confidence when right {np.mean([r['conf_best'] for r in ok if r['hit_best']]):.3f}, "
          f"when wrong {np.mean([r['conf_best'] for r in ok if not r['hit_best']]):.3f}")
pr = [r for r in res if r["primary"]]
if pr:
    print(f"Phase 333 primary subset ({len(pr)} chains): probes best {np.mean([r['hit_best'] for r in pr]):.3f}, "
          f"any {np.mean([r['hit_any'] for r in pr]):.3f}, ECLIPSE@1 {np.mean([r['eclipse1'] for r in pr]):.3f}, "
          f"@3 {np.mean([r['eclipse3'] for r in pr]):.3f}")
json.dump(dict(rows=res, summary=out), open(OUT / "phase344_result.json", "w"), indent=1)
print("wrote phase344_result.json")
'''


def nb(cells):
    return dict(cells=[{"cell_type": "code", "execution_count": None, "metadata": {}, "outputs": [], "source": c.strip("\n")}
                       for c in cells],
                metadata=dict(kernelspec=dict(display_name="Python 3", language="python", name="python3"),
                              language_info=dict(name="python", version="3.11.0")), nbformat=4, nbformat_minor=5)


def write(slug, kid, title, cells, gpu, sources=()):
    d = ROOT_OUT / slug; d.mkdir(parents=True, exist_ok=True)
    f = f"{slug}.ipynb"
    (d / f).write_text(json.dumps(nb(cells), indent=1) + "\n")
    meta = dict(id=kid, title=title, code_file=f, language="python", kernel_type="notebook", is_private=True,
                enable_gpu=gpu, enable_tpu=False, enable_internet=True, dataset_sources=[DS], competition_sources=[],
                kernel_sources=list(sources))
    if gpu:
        meta["machine_shape"] = "NvidiaTeslaT4"
    (d / "kernel-metadata.json").write_text(json.dumps(meta, indent=2) + "\n")
    print("wrote", d)


for part in (0, 1):
    write(f"344{'ab'[part]}", f"blackpearls1/phase344{'ab'[part]}-probes", f"Phase344{'AB'[part]} Probes",
          [HEAD % (json.dumps(PROBES), part, 2), INSTALL, PREDICT, LOOP], gpu=True)
write("344c", "blackpearls1/phase344c-merge", "Phase344C Merge", [MERGE % json.dumps(PROBES)], gpu=False,
      sources=["blackpearls1/phase344a-probes", "blackpearls1/phase344b-probes"])
