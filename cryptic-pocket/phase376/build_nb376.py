#!/usr/bin/env python3
"""Phase 376: re-screen the 35 PocketMiner test chains against the 7,004-chain pool the shipped
checkpoints actually trained on. pm_leak is the last flag set in the repository still carrying the
7,339-chain pool error Phase 374 found. Same single-clustering, two-reading design as Phase 374, with the
PocketMiner sequence derivation spliced from Phase 277c so the reproduction gate is meaningful.
Pre-registered in prereg376.md. CPU kernel. usage: python3 build_nb376.py
"""
import json
from pathlib import Path

CP = Path(__file__).resolve().parents[1]
ENT = json.load(open(CP / "phase276/cryptic_benchmark.json"))
ENT = ENT if isinstance(ENT, list) else ENT.get("entries", ENT)
CSB = [[e["apo"], e["apo_chain"]] for e in ENT if e.get("label") == "cryptic"]
assert len(CSB) == 99, len(CSB)
P277 = json.load(open(CP / "phase277/results/phase277c_homology.json"))
P374 = json.load(open(CP / "phase374/out/phase374_homology.json"))

C = []
code = lambda s: C.append({"cell_type": "code", "execution_count": None, "metadata": {}, "outputs": [], "source": s.strip("\n")})

code("!pip install -q torch-geometric==2.6.1 biopython")

code(r'''
import gzip, json, os, shutil, subprocess, time, urllib.request
import urllib.request as ur
from collections import defaultdict
from pathlib import Path
import numpy as np
import torch

def locate(f):
    c = []
    for r in (Path("/kaggle/input"), Path("/kaggle/working"), Path(".")):
        if r.exists(): c.extend(r.rglob(f))
    if not c: raise FileNotFoundError(f)
    return max(c, key=lambda p: p.stat().st_size)

AA_ALPHABET = "ACDEFGHIKLMNPQRSTVWYX"
AA3_TO_1 = {"ALA":"A","ARG":"R","ASN":"N","ASP":"D","CYS":"C","GLN":"Q","GLU":"E","GLY":"G",
            "HIS":"H","ILE":"I","LEU":"L","LYS":"K","MET":"M","PHE":"F","PRO":"P","SER":"S",
            "THR":"T","TRP":"W","TYR":"Y","VAL":"V","MSE":"M"}

# --- CryptoBench train, the fine-tuning set, decoded as every homology phase has decoded it ---
cb = torch.load(locate("phase48_cryptobench_graphs_esm3b.pt"), map_location="cpu", weights_only=False)["dataset"]
def cb_seq(d):
    idx = d.x[:, :21].float().argmax(1); assert bool((d.x[:, :21].float().sum(1) == 1).all())
    return "".join(AA_ALPHABET[i] for i in idx.tolist())
cbtrain = {}
for d in cb:
    if str(d.split) == "train":
        cbtrain[(str(d.pdb_id).lower(), str(d.chain_id))] = cb_seq(d)
del cb
print("CryptoBench train chains:", len(cbtrain))

# --- the two pool definitions, off one blob (identical to Phase 374) ---
pb = torch.load(locate("phase96_graphs_esm3b.pt"), map_location="cpu", weights_only=False)["dataset"]
seq = {(str(d.pdb_id), str(d.chain_id)): d.seq for d in pb}
del pb
_ex = json.load(open(locate("phase266a_pool_exclusions.json"))); _drop = {(a, b) for a, b in _ex["drop"]}
_251 = torch.load(locate("phase251_clean_centers.pt"), map_location="cpu", weights_only=False)
ORDER = [(str(a), str(b)) for a, b in _251["order_keys"]]
screened_277c = {k for k in seq if k not in _drop}
pool7004 = {k: seq[k] for k in ORDER if k not in _drop}
extra335 = {k: seq[k] for k in screened_277c if k not in pool7004}
assert set(pool7004) | set(extra335) == screened_277c and not (set(pool7004) & set(extra335))
assert len(pool7004) == 7004 and len(extra335) == 335 and len(ORDER) == 7178
print("POOL7004 %d + EXTRA335 %d = %d (Phase 277c screened %d)"
      % (len(pool7004), len(extra335), len(pool7004) + len(extra335), len(screened_277c)))
print("GATE 1 PASSED: pool partition is 7,004 trained-on + 335 never trained on")
''')

code('CSB_APO = %s\nPM_OLD = json.loads(r"""%s""")\nCSB_OLD = json.loads(r"""%s""")\nCSB_P374 = json.loads(r"""%s""")'
     % (json.dumps(CSB), json.dumps(P277["pm_leak"]), json.dumps(P277["csb_leak"]), json.dumps(P374["csb_leak"])))

code(r'''
# --- PocketMiner test sequences: Phase 277a/277c's own derivation, verbatim in behaviour ---
WORK = Path("/kaggle/working"); RAW = Path("/tmp/raw376"); RAW.mkdir(parents=True, exist_ok=True)
BASE = "https://raw.githubusercontent.com/Mickdub/gvp/187062df3c94127e991669768009141a08fd5d8b/data/pm-dataset"

def fetch_bytes(url, tries=4):
    for a in range(tries):
        try:
            with urllib.request.urlopen(url, timeout=60) as r: return r.read()
        except Exception: time.sleep(2 * (a + 1))
    raise RuntimeError("failed: " + url)

(WORK / "test_ids376.npy").write_bytes(fetch_bytes(BASE + "/test_apo_ids_with_chainids.npy"))
test_ids = [str(x) for x in np.load(WORK / "test_ids376.npy")]
api = json.loads(ur.urlopen("https://api.github.com/repos/Mickdub/gvp/contents/data/pm-dataset/apo-structures?ref=187062df3c94127e991669768009141a08fd5d8b", timeout=30).read())
files = [f["name"] for f in api]

def match_file(idc):
    pid, ch = idc[:4], idc[4:]
    cands = [f for f in files if f.lower().startswith(pid.lower())]
    exact = [f for f in cands if f[:len(pid) + len(ch)].lower() == (pid + ch).lower()]
    return exact[0] if exact else (cands[0] if len(cands) == 1 else None)

from Bio.PDB import PDBParser, MMCIFParser

def seq_of_pm(idc):
    fn = match_file(idc)
    dst = RAW / fn
    if not dst.exists(): dst.write_bytes(fetch_bytes(f"{BASE}/apo-structures/{fn}"))
    model = next(PDBParser(QUIET=True, PERMISSIVE=True).get_structure("x", str(dst)).get_models())
    chains = list(model); ch_hint = idc[4:]
    chain = next((c for c in chains if c.id == ch_hint), None) or max(
        chains, key=lambda c: sum(1 for r in c if r.get_resname().strip().upper() in AA3_TO_1 and "CA" in r))
    residues = [r for r in chain if r.get_resname().strip().upper() in AA3_TO_1 and "CA" in r]
    return "".join(AA3_TO_1.get(r.get_resname().strip().upper(), "X") for r in residues)

pm_test = {idc: seq_of_pm(idc) for idc in test_ids}
print("PocketMiner test sequences:", len(pm_test))
missing = [k for k in PM_OLD if k not in pm_test]
extra = [k for k in pm_test if k not in PM_OLD]
print("  keys in the stored pm_leak but not re-derived:", missing)
print("  keys re-derived but not in the stored pm_leak:", extra)
assert not missing and not extra, "the PocketMiner key set does not match the stored flags"
''')

code(r'''
# --- the 98 benchmark cryptic apo chains, as Phase 277c/372/374 fetched them: the second gate ---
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
W = Path("/tmp/hom376"); shutil.rmtree(W, ignore_errors=True); W.mkdir()
lines  = [f">POOL7004__{k[0]}_{k[1]}\n{s}\n" for k, s in pool7004.items()]
lines += [f">EXTRA335__{k[0]}_{k[1]}\n{s}\n" for k, s in extra335.items()]
lines += [f">CBTRAIN__{k[0]}_{k[1]}\n{s}\n" for k, s in cbtrain.items()]
lines += [f">PM__{k}\n{s}\n" for k, s in pm_test.items()]
lines += [f">CSB__{k}\n{s}\n" for k, s in csb.items()]
(W / "all.fasta").write_text("".join(lines))
print("clustering %d sequences" % len(lines))
subprocess.run([mm, "easy-cluster", str(W / "all.fasta"), str(W / "res"), str(W / "tmp"),
                "--min-seq-id", "0.30", "-c", "0.8", "--cov-mode", "1", "-v", "1"], check=True, capture_output=True, timeout=7200)

rep = defaultdict(list)
for line in (W / "res_cluster.tsv").read_text().splitlines():
    a, b = line.split("\t"); rep[a].append(b)
for r_, members in rep.items():
    if r_ not in members: members.append(r_)
print("clusters:", len(rep))

def screen(train_prefixes):
    leaked, witness = set(), {}
    for members in rep.values():
        tr = [m for m in members if m.startswith(train_prefixes)]
        if tr:
            for m in members:
                if m.startswith(("PM__", "CSB__")):
                    leaked.add(m); witness[m] = sorted(tr)[:5]
    return leaked, witness

leak_a, wit_a = screen(("POOL7004__", "EXTRA335__", "CBTRAIN__"))   # Phase 277c's definition
leak_b, wit_b = screen(("POOL7004__", "CBTRAIN__"))                 # corrected

f = lambda leak, keys, pre: {k: (pre + k in leak) for k in keys}
a_pm = f(leak_a, list(pm_test), "PM__"); a_csb = f(leak_a, list(csb), "CSB__")
b_pm = f(leak_b, list(pm_test), "PM__"); b_csb = f(leak_b, list(csb), "CSB__")

# --- gates 2 and 3 --------------------------------------------------------------------------------
mism_pm = sorted(k for k in a_pm if PM_OLD[k] != a_pm[k])
mism_csb = sorted(k for k in a_csb if CSB_OLD.get(k) != a_csb[k])
mism_374 = sorted(k for k in b_csb if CSB_P374.get(k) != b_csb[k])
print("\nGATE 2, reading (a) against the stored Phase 277c flags:")
print("  PocketMiner: %d/%d leaked (stored: %d/35), mismatching chains: %d %s"
      % (sum(a_pm.values()), len(a_pm), sum(PM_OLD.values()), len(mism_pm), mism_pm))
print("  benchmark:   %d/%d leaked (stored: %d/98), mismatching chains: %d %s"
      % (sum(a_csb.values()), len(a_csb), sum(CSB_OLD.values()), len(mism_csb), mism_csb[:10]))
gate2 = bool(not mism_pm and not mism_csb and sum(a_pm.values()) == 29 and sum(a_csb.values()) == 82)
print("  GATE 2:", "PASSED" if gate2 else "FAILED")
print("GATE 3, reading (b) against Phase 374's corrected benchmark flags:")
print("  benchmark:   %d/%d leaked (Phase 374: %d/98), mismatching chains: %d %s"
      % (sum(b_csb.values()), len(b_csb), sum(CSB_P374.values()), len(mism_374), mism_374[:10]))
gate3 = bool(not mism_374 and sum(b_csb.values()) == 73)
print("  GATE 3:", "PASSED" if gate3 else "FAILED")

# --- the corrected answer -------------------------------------------------------------------------
flip_pm = sorted(k for k in b_pm if a_pm[k] and not b_pm[k])
assert not any(b_pm[k] and not a_pm[k] for k in b_pm), "a chain got MORE leaked on a smaller pool"
print("\nCORRECTED, screening only against the 7,004 chains the checkpoints trained on:")
print("  PocketMiner: %d/%d leaked, down from %d -- %d flip to clean"
      % (sum(b_pm.values()), len(b_pm), sum(a_pm.values()), len(flip_pm)))
print("  clean group: %d chains, up from %d" % (len(b_pm) - sum(b_pm.values()), len(a_pm) - sum(a_pm.values())))
print("  flipped:", flip_pm or "none")
print("  clean under the corrected screen:", sorted(k for k in b_pm if not b_pm[k]))
cbt = sorted(k for k in b_pm if b_pm[k] and any(m.startswith("CBTRAIN__") for m in wit_b["PM__" + k]))
print("  of the still-leaked, %d have a CryptoBench-train witness" % len(cbt))

out = dict(pm_leak=b_pm, csb_leak=b_csb,
           reading_a=dict(pm_leak=a_pm, csb_leak=a_csb),
           flipped_pm=flip_pm,
           pm_clean=sorted(k for k in b_pm if not b_pm[k]),
           pm_cbtrain_witness=cbt,
           witness={k: v for k, v in wit_b.items() if k.startswith("PM__")},
           n_pool7004=len(pool7004), n_extra335=len(extra335), n_cbtrain=len(cbtrain),
           n_pm=len(pm_test), n_csb=len(csb), n_clusters=len(rep),
           gate=dict(gate1_partition=True, gate2_reproduces_277c=gate2, gate3_reproduces_374=gate3,
                     a_pm_leaked=sum(a_pm.values()), a_csb_leaked=sum(a_csb.values()),
                     b_pm_leaked=sum(b_pm.values()), b_csb_leaked=sum(b_csb.values()),
                     mismatch_pm=mism_pm, mismatch_csb=mism_csb, mismatch_374=mism_374))
json.dump(out, open("/kaggle/working/phase376_homology.json", "w"), indent=1)
print("\nsaved -> phase376_homology.json")
''')

nb = {"cells": C, "metadata": {"kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
                               "language_info": {"name": "python", "version": "3.11"}}, "nbformat": 4, "nbformat_minor": 5}
d = CP / "phase376/376"; d.mkdir(parents=True, exist_ok=True)
(d / "phase376_homology.ipynb").write_text(json.dumps(nb, indent=1) + "\n")
(d / "kernel-metadata.json").write_text(json.dumps(
    {"id": "blackpearls1/phase376-pocketminer-pool-homology", "title": "Phase376 PocketMiner Pool Homology",
     "code_file": "phase376_homology.ipynb", "language": "python", "kernel_type": "notebook", "is_private": True,
     "enable_gpu": False, "enable_tpu": False, "enable_internet": True, "dataset_sources": [], "competition_sources": [],
     "kernel_sources": ["blackpearls1/tda-egnn-phase48-cryptobench-esm3b",
                        "blackpearls1/tda-egnn-phase96-esm-dihedral-esm3b-v3",
                        "blackpearls1/phase266a-pool-exclusions",
                        "blackpearls1/phase251-clean-centers"]}, indent=2) + "\n")
print("wrote", d)
