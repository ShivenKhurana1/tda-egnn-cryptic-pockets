#!/usr/bin/env python3
"""Phase 425a: the Boltz-2 ligand-conditioning probe kernel, pre-registered in prereg425.md.

Kaggle's image is Python 3.13 and `boltz` requires >=3.10,<3.13, so the run happens inside a micromamba
env (micromamba 2.9.0, the version Phase 403 pinned) on python 3.11 with boltz pinned to 2.2.1.

Two arms per chain, both FULLY OFFLINE (`msa: empty`, no MSA server, so no sequence leaves the machine
except to RCSB, which happened locally in prep425.py):
  P0  protein only
  PL  protein + the holo cryptic-site ligand by CCD code

`--no_kernels` is passed because the T4 is pre-Ampere and Boltz's troubleshooting names that fallback for
old GPUs. The kernel emits CA coordinates and per-residue pLDDT per sample; the measurement is local.

usage: build_nb425a.py [outdir]
"""
import json, sys
from pathlib import Path

CP = Path(__file__).resolve().parents[1]
OUT = Path(sys.argv[1] if len(sys.argv) > 1 else CP / "phase425" / "425a")
OUT.mkdir(parents=True, exist_ok=True)

INP = json.loads((CP / "phase425" / "out" / "phase425_inputs.json").read_text())
assert INP["gates"]["A"] and INP["gates"]["B"] and INP["gates"]["L"], INP["gates"]
JOBS = [{"key": r["key"], "seq": r["seq"], "ligand": r["ligand"], "n": r["n"]} for r in INP["rows"]]
assert len(JOBS) == 4 and all(j["ligand"] for j in JOBS)
print("4 chains, all with a site ligand: %s" % [(j["key"], j["ligand"], j["n"]) for j in JOBS])

MM_VER, BOLTZ_VER, SAMPLES = "2.9.0", "2.2.1", 5

C = []
code = lambda s: C.append({"cell_type": "code", "execution_count": None, "metadata": {},
                           "outputs": [], "source": s.strip("\n")})

code("!nvidia-smi --query-gpu=name,memory.total,compute_cap --format=csv\n"
     "!python -c \"import sys; print('kaggle python', sys.version.split()[0])\"")

code("!curl -Ls https://micro.mamba.pm/api/micromamba/linux-64/%s | tar -xj -C /tmp bin/micromamba\n"
     "!chmod +x /tmp/bin/micromamba\n"
     "!/tmp/bin/micromamba --version\n"
     "!/tmp/bin/micromamba create -y -q -p /tmp/bz -c conda-forge python=3.11 pip 2>&1 | tail -3"
     % MM_VER)

code('!/tmp/bin/micromamba run -p /tmp/bz pip install -q "boltz==%s" 2>&1 | tail -6\n'
     '!/tmp/bin/micromamba run -p /tmp/bz python -c "import boltz, torch; '
     'print(\'boltz\', boltz.__version__ if hasattr(boltz,\'__version__\') else \'?\'); '
     'print(\'torch\', torch.__version__, \'cuda\', torch.cuda.is_available())"\n'
     '!/tmp/bin/micromamba run -p /tmp/bz pip show boltz | head -2' % BOLTZ_VER)

code("(open('/kaggle/working/jobs425.json','w')).write(" + repr(json.dumps(JOBS)) + ")")

DRIVER = r'''
"""Runs inside the pinned env. One YAML per (chain, arm); boltz predict; then CA coordinates and
per-residue pLDDT straight out of the predicted mmCIF."""
import json, os, re, subprocess, sys, time
from pathlib import Path

BOLTZ_VER = "__BOLTZ_VER__"
SAMPLES = __SAMPLES__
JOBS = json.loads(open("/kaggle/working/jobs425.json").read())
WORK = Path("/tmp/bzwork"); WORK.mkdir(exist_ok=True)

# ---- GATE I: the binary is the pinned version
v = subprocess.run("pip show boltz", shell=True, capture_output=True, text=True).stdout
m = re.search(r"^Version:\s*(\S+)", v, re.M)
got = m.group(1) if m else "?"
assert got == BOLTZ_VER, "GATE I: boltz is %s, not the pinned %s" % (got, BOLTZ_VER)
print("GATE I PASSED -- boltz %s" % got, flush=True)
import torch
print("torch %s | cuda %s | device %s" % (torch.__version__, torch.cuda.is_available(),
      torch.cuda.get_device_name(0) if torch.cuda.is_available() else "none"), flush=True)


def yaml_for(job, arm):
    L = ["version: 1", "sequences:", "  - protein:", "      id: A",
         "      sequence: %s" % job["seq"], "      msa: empty"]
    if arm == "PL":
        L += ["  - ligand:", "      id: B", "      ccd: %s" % job["ligand"]]
    return "\n".join(L) + "\n"


def parse_cif(path):
    """CA coordinates and per-residue pLDDT (the B-factor column) for the protein chain."""
    rows, head, inloop = [], [], False
    for ln in Path(path).read_text().splitlines():
        s = ln.strip()
        if s.startswith("_atom_site."):
            head.append(s.split(".", 1)[1]); inloop = True; continue
        if inloop and (s.startswith("ATOM") or s.startswith("HETATM")):
            rows.append(s.split())
        elif inloop and rows and (s.startswith("#") or s.startswith("loop_")):
            break
    if not rows:
        return None
    ix = {k: i for i, k in enumerate(head)}
    need = ("group_PDB", "label_atom_id", "label_asym_id", "label_seq_id",
            "Cartn_x", "Cartn_y", "Cartn_z", "B_iso_or_equiv")
    if any(k not in ix for k in need):
        return {"error": "cif columns missing: %s" % [k for k in need if k not in ix]}
    ca, pl, seqid = [], [], []
    for r in rows:
        if r[ix["group_PDB"]] != "ATOM" or r[ix["label_atom_id"]].strip('"') != "CA":
            continue
        ca.append([float(r[ix["Cartn_x"]]), float(r[ix["Cartn_y"]]), float(r[ix["Cartn_z"]])])
        pl.append(float(r[ix["B_iso_or_equiv"]]))
        seqid.append(r[ix["label_seq_id"]])
    return {"ca": ca, "plddt": pl, "n": len(ca), "asym": sorted({r[ix["label_asym_id"]] for r in rows})}


RES, t00 = {}, time.time()
for job in JOBS:
    for arm in ("P0", "PL"):
        tag = "%s_%s" % (job["key"], arm)
        d = WORK / tag
        d.mkdir(exist_ok=True)
        (d / "in.yaml").write_text(yaml_for(job, arm))
        cmd = ["boltz", "predict", str(d / "in.yaml"), "--out_dir", str(d),
               "--no_kernels", "--diffusion_samples", str(SAMPLES), "--output_format", "mmcif"]
        t0 = time.time()
        if torch.cuda.is_available():
            torch.cuda.reset_peak_memory_stats()
        r = subprocess.run(cmd, capture_output=True, text=True, timeout=7200)
        el = time.time() - t0
        peak = float(torch.cuda.max_memory_allocated() / 2 ** 30) if torch.cuda.is_available() else None
        cifs = sorted(d.rglob("*_model_*.cif"))
        ent = dict(key=job["key"], arm=arm, ligand=(job["ligand"] if arm == "PL" else None),
                   seconds=el, peak_gib=peak, n_cif=len(cifs), rc=r.returncode)
        if not cifs:
            ent["error"] = (r.stderr or r.stdout)[-600:]
            print("  %-14s FAILED rc=%d after %.1f s :: %s" % (tag, r.returncode, el,
                  ent["error"][-180:]), flush=True)
        else:
            ent["samples"] = []
            for c in cifs:
                p = parse_cif(c)
                if p and "ca" in p:
                    p["file"] = c.name
                    conf = c.parent / ("confidence_" + c.name.replace(".cif", ".json"))
                    if conf.exists():
                        try:
                            p["conf"] = json.loads(conf.read_text())
                        except Exception:
                            pass
                ent["samples"].append(p)
            ok = [s for s in ent["samples"] if s and "n" in s]
            print("  %-14s %d samples, n=%s, %.1f s, peak %.2f GiB"
                  % (tag, len(ok), sorted({s["n"] for s in ok}), el, peak or -1), flush=True)
        RES[tag] = ent
        for f in d.rglob("*.cif"):
            pass
    print("  [%s done, %.1f min total]" % (job["key"], (time.time() - t00) / 60), flush=True)

json.dump(dict(boltz=BOLTZ_VER, samples=SAMPLES, no_kernels=True, msa="empty", runs=RES),
          open("/kaggle/working/phase425a_boltz.json", "w"))
print("wrote phase425a_boltz.json (%.2f MB), total %.1f min"
      % (os.path.getsize("/kaggle/working/phase425a_boltz.json") / 1e6, (time.time() - t00) / 60),
      flush=True)
'''.replace("__BOLTZ_VER__", BOLTZ_VER).replace("__SAMPLES__", str(SAMPLES))

code("(open('/tmp/bz_driver.py','w')).write(" + repr(DRIVER) + ")\n"
     "import subprocess\n"
     "r = subprocess.run('/tmp/bin/micromamba run -p /tmp/bz python -u /tmp/bz_driver.py',\n"
     "                   shell=True, capture_output=True, text=True)\n"
     "print(r.stdout[-30000:])\n"
     "print('STDERR TAIL:', r.stderr[-5000:])")

nb = {"cells": C, "metadata": {"kernelspec": {"display_name": "Python 3", "language": "python",
                                              "name": "python3"},
                               "language_info": {"name": "python", "version": "3.11"}},
      "nbformat": 4, "nbformat_minor": 5}
NBNAME = "phase425a_boltz_probe.ipynb"
(OUT / NBNAME).write_text(json.dumps(nb, indent=1) + "\n")

import ast
ast.parse(DRIVER)
for i, c in enumerate(C):
    body = "\n".join("" if ln.startswith(("!", "%")) else ln for ln in c["source"].split("\n"))
    try:
        ast.parse(body)
    except SyntaxError as ex:
        raise SystemExit("cell %d does not compile: %s" % (i, ex))
print("driver and all %d cells compile" % len(C))

(OUT / "kernel-metadata.json").write_text(json.dumps(
    {"id": "blackpearls1/phase425a-boltz-probe", "title": "phase425a boltz probe",
     "code_file": NBNAME, "language": "python", "kernel_type": "notebook", "is_private": True,
     "enable_gpu": True, "machine_shape": "NvidiaTeslaT4", "enable_tpu": False,
     "enable_internet": True, "dataset_sources": [], "competition_sources": [],
     "kernel_sources": []}, indent=1) + "\n")
print("wrote %s (%d cells, %.1f KB)" % (NBNAME, len(C), (OUT / NBNAME).stat().st_size / 1e3))
