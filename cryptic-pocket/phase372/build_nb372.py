#!/usr/bin/env python3
"""Phase 372: measure, rather than argue from construction, whether the CryptoBench test chains share a >=30% identity
homolog with anything the shipped model trained on -- CryptoBench train (700 chains) or the Phase 266a pretraining pool
(7,004 chains, the pool the deployed `pretrain266_full_seed{s}.pt` checkpoints come from). Phase 371 rests on the claim
that the 16 CryptoBench strict cryptic test chains are clean by construction; this runs mmseqs2 on them. The 99
cryptic-site-benchmark entries go in as a reproduction gate: the run must recover Phase 277c's 82 leaked of 98.
mmseqs2 easy-cluster, identical settings to Phase 265/266a/277c. CPU kernel. usage: python3 build_nb372.py
"""
import json
from pathlib import Path

CP = Path(__file__).resolve().parents[1]
CB16 = ["1bzj_A", "2rfj_B", "2w8n_A", "3jzg_A", "3ly8_A", "3nx1_B", "3pbf_A", "5b0e_B",
        "5e0v_A", "5tvi_V", "5yj2_C", "6n5j_B", "6tx0_B", "7f2m_B", "7o1i_A", "7x0f_A"]
ENT = json.load(open(CP / "phase276/cryptic_benchmark.json"))
ENT = ENT if isinstance(ENT, list) else ENT.get("entries", ENT)
CSB = [[e["apo"], e["apo_chain"]] for e in ENT if e.get("label") == "cryptic"]
assert len(CSB) == 99, len(CSB)

C = []
code = lambda s: C.append({"cell_type": "code", "execution_count": None, "metadata": {}, "outputs": [], "source": s.strip("\n")})

code("!pip install -q torch-geometric==2.6.1 biopython")

code(r'''
import gzip, json, os, shutil, subprocess, urllib.request
from collections import defaultdict
from pathlib import Path
import torch

def locate(f):
    c = []
    for r in (Path("/kaggle/input"), Path("/kaggle/working"), Path(".")):
        if r.exists(): c.extend(r.rglob(f))
    if not c: raise FileNotFoundError(f)
    return max(c, key=lambda p: p.stat().st_size)

AA_ALPHABET = "ACDEFGHIKLMNPQRSTVWYX"

# --- CryptoBench, both splits, decoded from the one-hot block exactly as Phase 265/277c did ---
cb = torch.load(locate("phase48_cryptobench_graphs_esm3b.pt"), map_location="cpu", weights_only=False)["dataset"]
def cb_seq(d):
    idx = d.x[:, :21].float().argmax(1); assert bool((d.x[:, :21].float().sum(1) == 1).all())
    return "".join(AA_ALPHABET[i] for i in idx.tolist())
cbtrain, cbtest = {}, {}
for d in cb:
    k = (str(d.pdb_id).lower(), str(d.chain_id))
    (cbtrain if str(d.split) == "train" else cbtest if str(d.split) == "test" else {})[k] = cb_seq(d)
del cb
print("CryptoBench train chains:", len(cbtrain), " test chains:", len(cbtest))

# --- the pool the shipped checkpoints trained on: Phase 96 blob minus the Phase 266a exclusions ---
pb = torch.load(locate("phase96_graphs_esm3b.pt"), map_location="cpu", weights_only=False)["dataset"]
_ex = json.load(open(locate("phase266a_pool_exclusions.json"))); _drop = {(a, b) for a, b in _ex["drop"]}
pool = {(str(d.pdb_id), str(d.chain_id)): d.seq for d in pb if (str(d.pdb_id), str(d.chain_id)) not in _drop}
del pb
print("pretraining pool chains (post-266a exclusion):", len(pool))
''')

code('CB16 = %s\nCSB_APO = %s' % (json.dumps(CB16), json.dumps(CSB)))

code(r'''
# --- the 99 benchmark cryptic apo chains, fetched from RCSB: the reproduction gate against Phase 277c ---
AA3_TO_1 = {"ALA":"A","ARG":"R","ASN":"N","ASP":"D","CYS":"C","GLN":"Q","GLU":"E","GLY":"G","HIS":"H","ILE":"I",
            "LEU":"L","LYS":"K","MET":"M","PHE":"F","PRO":"P","SER":"S","THR":"T","TRP":"W","TYR":"Y","VAL":"V","MSE":"M"}
from Bio.PDB import PDBParser, MMCIFParser
RAW = Path("/tmp/raw372"); RAW.mkdir(parents=True, exist_ok=True)

def fetch_rcsb(pid):
    for ext in ("cif", "pdb"):
        p = RAW / f"{pid}.{ext}.gz"
        if p.exists() and p.stat().st_size > 500: return p
        try:
            with urllib.request.urlopen(f"https://files.rcsb.org/download/{pid}.{ext}.gz", timeout=60) as r: b = r.read()
            if len(b) > 500: p.write_bytes(b); return p
        except Exception: continue
    return None

csb = {}
for pid, chain in CSB_APO:
    ok = fetch_rcsb(pid)
    if ok is None: print("  no structure for", pid); continue
    parser = MMCIFParser(QUIET=True) if ".cif" in ok.name else PDBParser(QUIET=True, PERMISSIVE=True)
    with gzip.open(ok, "rt") as fh: model = next(parser.get_structure(pid, fh).get_models())
    if chain not in model: print("  no chain", pid, chain); continue
    res = [r for r in model[chain] if r.get_resname().strip().upper() in AA3_TO_1 and "CA" in r]
    csb[f"{pid}_{chain}"] = "".join(AA3_TO_1.get(r.get_resname().strip().upper(), "X") for r in res)
print("benchmark cryptic apo sequences:", len(csb))
''')

code(r'''
# --- mmseqs2, the settings every homology phase in this project has used ---
subprocess.run("curl -sL https://github.com/soedinglab/MMseqs2/releases/download/20-ae60e/mmseqs-linux-avx2.tar.gz -o /tmp/mm.tar.gz && tar xzf /tmp/mm.tar.gz -C /tmp",
               shell=True, check=True, timeout=600)
mm = "/tmp/mmseqs/bin/mmseqs"; os.chmod(mm, 0o755)
W = Path("/tmp/hom372"); shutil.rmtree(W, ignore_errors=True); W.mkdir()
lines  = [f">POOL__{k[0]}_{k[1]}\n{s}\n" for k, s in pool.items()]
lines += [f">CBTRAIN__{k[0]}_{k[1]}\n{s}\n" for k, s in cbtrain.items()]
lines += [f">CBTEST__{k[0]}_{k[1]}\n{s}\n" for k, s in cbtest.items()]
lines += [f">CSB__{k}\n{s}\n" for k, s in csb.items()]
(W / "all.fasta").write_text("".join(lines))
subprocess.run([mm, "easy-cluster", str(W / "all.fasta"), str(W / "res"), str(W / "tmp"),
                "--min-seq-id", "0.30", "-c", "0.8", "--cov-mode", "1", "-v", "1"], check=True, capture_output=True, timeout=7200)

rep = defaultdict(list)
for line in (W / "res_cluster.tsv").read_text().splitlines():
    a, b = line.split("\t"); rep[a].append(b)
for r_, members in rep.items():
    if r_ not in members: members.append(r_)

TRAIN = ("POOL__", "CBTRAIN__")
leaked, witness = set(), {}
for members in rep.values():
    tr = [m for m in members if m.startswith(TRAIN)]
    if tr:
        for m in members:
            if m.startswith(("CBTEST__", "CSB__")):
                leaked.add(m); witness[m] = sorted(tr)[:5]

cbtest_leak = {f"{k[0]}_{k[1]}": (f"CBTEST__{k[0]}_{k[1]}" in leaked) for k in cbtest}
csb_leak = {k: (f"CSB__{k}" in leaked) for k in csb}
print("\nCryptoBench test split: %d/%d have a >=30%% identity homolog in CryptoBench-train or the Phase 266a pool"
      % (sum(cbtest_leak.values()), len(cbtest_leak)))
sub = {k: v for k, v in cbtest_leak.items() if k in CB16}
print("  of which the 16 strict cryptic chains of the strict 114: %d/%d leaked -> %s"
      % (sum(sub.values()), len(sub), sorted(k for k, v in sub.items() if v) or "none"))
missing16 = [k for k in CB16 if k not in cbtest_leak]
print("  CB16 keys not found in the CryptoBench test split:", missing16)
print("\nREPRODUCTION GATE, benchmark cryptic subset: %d/%d leaked (Phase 277c: 82/98)"
      % (sum(csb_leak.values()), len(csb_leak)))

out = dict(cbtest_leak=cbtest_leak, csb_leak=csb_leak, cb16=CB16, cb16_leak=sub, cb16_missing=missing16,
           witness={k: v for k, v in witness.items() if k.startswith("CBTEST__")},
           n_pool=len(pool), n_cbtrain=len(cbtrain), n_cbtest=len(cbtest), n_csb=len(csb),
           gate=dict(csb_leaked=sum(csb_leak.values()), csb_n=len(csb_leak),
                     expected_leaked=82, expected_n=98,
                     passed=bool(sum(csb_leak.values()) == 82 and len(csb_leak) == 98)))
json.dump(out, open("/kaggle/working/phase372_homology.json", "w"), indent=1)
print("\ngate passed:", out["gate"]["passed"])
print("saved -> phase372_homology.json")
''')

nb = {"cells": C, "metadata": {"kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
                               "language_info": {"name": "python", "version": "3.11"}}, "nbformat": 4, "nbformat_minor": 5}
d = CP / "phase372/372"; d.mkdir(parents=True, exist_ok=True)
(d / "phase372_homology.ipynb").write_text(json.dumps(nb, indent=1) + "\n")
(d / "kernel-metadata.json").write_text(json.dumps(
    {"id": "blackpearls1/phase372-cryptobench-test-homology", "title": "Phase372 CryptoBench Test Homology",
     "code_file": "phase372_homology.ipynb", "language": "python", "kernel_type": "notebook", "is_private": True,
     "enable_gpu": False, "enable_tpu": False, "enable_internet": True, "dataset_sources": [], "competition_sources": [],
     "kernel_sources": ["blackpearls1/tda-egnn-phase48-cryptobench-esm3b",
                        "blackpearls1/tda-egnn-phase96-esm-dihedral-esm3b-v3",
                        "blackpearls1/phase266a-pool-exclusions"]}, indent=2) + "\n")
print("wrote", d)
