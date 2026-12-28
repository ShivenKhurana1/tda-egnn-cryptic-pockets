#!/usr/bin/env python3
"""Phase 425b: the Boltz-2 probe WITH MSAs, amended in prereg425.md section 8.

Differs from 425a in exactly four ways, all recorded in section 8:
  * `msa: empty` dropped and `--use_msa_server` passed -- the user authorised this egress
  * peak GPU memory sampled from nvidia-smi while each prediction runs (425a measured nothing)
  * the artifact is written after EVERY run, so a late failure cannot discard earlier work
  * 7o1i_A (726 residues, the only chain outside Boltz-2's training cutoff) runs LAST, exploratory

usage: build_nb425b.py [outdir]
"""
import json, sys
from pathlib import Path

CP = Path(__file__).resolve().parents[1]
OUT = Path(sys.argv[1] if len(sys.argv) > 1 else CP / "phase425" / "425b")
OUT.mkdir(parents=True, exist_ok=True)
SP = Path("/private/tmp/claude-502/s/015024508289/scratchpad")

INP = json.loads((CP / "phase425" / "out" / "phase425_inputs.json").read_text())
EXP = json.loads((SP / "p425_explore" / "phase425_inputs.json").read_text())
for d in (INP, EXP):
    assert d["gates"]["A"] and d["gates"]["B"] and d["gates"]["L"], d["gates"]

JOBS = [{"key": r["key"], "seq": r["seq"], "ligand": r["ligand"], "n": r["n"], "exploratory": False}
        for r in INP["rows"]]
JOBS += [{"key": r["key"], "seq": r["seq"], "ligand": r["ligand"], "n": r["n"], "exploratory": True}
         for r in EXP["rows"]]
assert len(JOBS) == 5 and all(j["ligand"] for j in JOBS)
assert [j["key"] for j in JOBS][-1] == "7o1i_A", "the exploratory chain must run last"
print("5 chains: %s" % [(j["key"], j["ligand"], j["n"], "exploratory" if j["exploratory"] else "probe")
                        for j in JOBS])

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
     '!/tmp/bin/micromamba run -p /tmp/bz pip show boltz | head -2' % BOLTZ_VER)

code("(open('/kaggle/working/jobs425b.json','w')).write(" + repr(json.dumps(JOBS)) + ")")

DRIVER = r'''
"""Runs inside the pinned env. WITH MSAs from the ColabFold server, as the user authorised."""
import json, os, re, subprocess, sys, threading, time
from pathlib import Path

BOLTZ_VER = "__BOLTZ_VER__"
SAMPLES = __SAMPLES__
JOBS = json.loads(open("/kaggle/working/jobs425b.json").read())
WORK = Path("/tmp/bzwork"); WORK.mkdir(exist_ok=True)
ART = "/kaggle/working/phase425b_boltz.json"

v = subprocess.run("pip show boltz", shell=True, capture_output=True, text=True).stdout
m = re.search(r"^Version:\s*(\S+)", v, re.M)
got = m.group(1) if m else "?"
assert got == BOLTZ_VER, "GATE I: boltz is %s, not the pinned %s" % (got, BOLTZ_VER)
print("GATE I PASSED -- boltz %s" % got, flush=True)
import torch
print("torch %s | cuda %s | device %s" % (torch.__version__, torch.cuda.is_available(),
      torch.cuda.get_device_name(0) if torch.cuda.is_available() else "none"), flush=True)


class GpuWatch(threading.Thread):
    """Peak GPU memory of the WHOLE machine while a prediction runs. 425a measured nothing, because
    boltz runs in a subprocess with its own CUDA context and the parent's counters stay at zero."""
    def __init__(self):
        super().__init__(daemon=True)
        self.peak, self.stop = 0, False

    def run(self):
        while not self.stop:
            try:
                r = subprocess.run("nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits",
                                   shell=True, capture_output=True, text=True, timeout=20)
                self.peak = max(self.peak, max(int(x) for x in r.stdout.split() if x.isdigit()))
            except Exception:
                pass
            time.sleep(2.0)


def yaml_for(job, arm):
    # no `msa:` key at all -- boltz then builds the MSA through --use_msa_server
    L = ["version: 1", "sequences:", "  - protein:", "      id: A",
         "      sequence: %s" % job["seq"]]
    if arm == "B2":
        L += ["  - ligand:", "      id: B", "      ccd: %s" % job["ligand"]]
    return "\n".join(L) + "\n"


def parse_cif(path):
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
    ca, pl = [], []
    for r in rows:
        if r[ix["group_PDB"]] != "ATOM" or r[ix["label_atom_id"]].strip('"') != "CA":
            continue
        ca.append([float(r[ix["Cartn_x"]]), float(r[ix["Cartn_y"]]), float(r[ix["Cartn_z"]])])
        pl.append(float(r[ix["B_iso_or_equiv"]]))
    return {"ca": ca, "plddt": pl, "n": len(ca),
            "asym": sorted({r[ix["label_asym_id"]] for r in rows})}


def save(res):
    json.dump(dict(boltz=BOLTZ_VER, samples=SAMPLES, no_kernels=True, msa="colabfold_server",
                   use_msa_server=True, runs=res), open(ART, "w"))


RES, t00 = {}, time.time()
for job in JOBS:
    for arm in ("B1", "B2"):
        tag = "%s_%s" % (job["key"], arm)
        d = WORK / tag
        d.mkdir(exist_ok=True)
        (d / "in.yaml").write_text(yaml_for(job, arm))
        cmd = ["boltz", "predict", str(d / "in.yaml"), "--out_dir", str(d),
               "--no_kernels", "--use_msa_server", "--diffusion_samples", str(SAMPLES),
               "--output_format", "mmcif"]
        w = GpuWatch(); w.start()
        t0 = time.time()
        try:
            r = subprocess.run(cmd, capture_output=True, text=True, timeout=10800)
            rc, err = r.returncode, (r.stderr or r.stdout)
        except subprocess.TimeoutExpired:
            rc, err = -9, "timeout after 3 h"
        el = time.time() - t0
        w.stop = True; w.join(timeout=5)
        cifs = sorted(d.rglob("*_model_*.cif"))
        ent = dict(key=job["key"], arm=arm, exploratory=job["exploratory"],
                   ligand=(job["ligand"] if arm == "B2" else None),
                   seconds=el, peak_mib=w.peak, n_cif=len(cifs), rc=rc)
        if not cifs:
            ent["error"] = err[-800:]
            print("  %-14s FAILED rc=%s after %.1f s, peak %d MiB :: %s"
                  % (tag, rc, el, w.peak, err[-200:]), flush=True)
        else:
            ent["samples"] = []
            for c in cifs:
                p = parse_cif(c)
                if p and "ca" in p:
                    p["file"] = c.name
                ent["samples"].append(p)
            ok = [s for s in ent["samples"] if s and "n" in s]
            print("  %-14s %d samples, n=%s, %.1f s, peak %d MiB"
                  % (tag, len(ok), sorted({s["n"] for s in ok}), el, w.peak), flush=True)
        RES[tag] = ent
        save(RES)                       # after EVERY run -- Phase 412's lesson, which 425a did not apply
    print("  [%s done (%s), %.1f min total]"
          % (job["key"], "exploratory" if job["exploratory"] else "probe",
             (time.time() - t00) / 60), flush=True)

print("wrote phase425b_boltz.json (%.2f MB), total %.1f min"
      % (os.path.getsize(ART) / 1e6, (time.time() - t00) / 60), flush=True)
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
NBNAME = "phase425b_boltz_msa.ipynb"
(OUT / NBNAME).write_text(json.dumps(nb, indent=1) + "\n")

import ast
ast.parse(DRIVER)
for i, c in enumerate(C):
    body = "\n".join("" if ln.startswith(("!", "%")) else ln for ln in c["source"].split("\n"))
    try:
        ast.parse(body)
    except SyntaxError as ex:
        raise SystemExit("cell %d does not compile: %s" % (i, ex))
assert "msa: empty" not in DRIVER and "--use_msa_server" in DRIVER
print("driver and all %d cells compile; msa:empty absent, --use_msa_server present" % len(C))

(OUT / "kernel-metadata.json").write_text(json.dumps(
    {"id": "blackpearls1/phase425b-boltz-msa", "title": "phase425b boltz msa",
     "code_file": NBNAME, "language": "python", "kernel_type": "notebook", "is_private": True,
     "enable_gpu": True, "machine_shape": "NvidiaTeslaT4", "enable_tpu": False,
     "enable_internet": True, "dataset_sources": [], "competition_sources": [],
     "kernel_sources": []}, indent=1) + "\n")
print("wrote %s (%d cells, %.1f KB)" % (NBNAME, len(C), (OUT / NBNAME).stat().st_size / 1e3))
