#!/usr/bin/env python3
"""Phase 374: re-screen the homology flags against the pool the shipped checkpoints actually trained on.

Phases 277c and 372 screened against the Phase 96 blob minus the Phase 266a exclusions, 7,339 chains. The
deployed `pretrain266_full_seed{s}.pt` checkpoints were pretrained on 7,004: the Phase 251 COACH420-clean
list (7,178, saved as `order_keys` in phase251_clean_centers.pt) minus the same 174 Phase 266a drops. The
335-chain difference is chains Phase 251 removed and no checkpoint ever saw, so any leak flag resting on
one of them alone is a false positive.

One mmseqs2 easy-cluster run over exactly the sequences Phase 372 clustered, relabelled so both pool
definitions read off the same clustering: reading (a) over POOL7004+EXTRA335+CBTRAIN reproduces Phase 372,
reading (b) over POOL7004+CBTRAIN is the corrected answer. Pre-registered in prereg374.md. CPU kernel.
usage: python3 build_nb374.py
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
# Phase 372's own flags, to check reading (a) against chain for chain
P372 = json.load(open(CP / "phase372/out/phase372_homology.json"))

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

# --- CryptoBench, both splits, decoded from the one-hot block exactly as Phase 265/277c/372 did ---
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

# --- the two pool definitions, off one blob -------------------------------------------------------
pb = torch.load(locate("phase96_graphs_esm3b.pt"), map_location="cpu", weights_only=False)["dataset"]
seq = {(str(d.pdb_id), str(d.chain_id)): d.seq for d in pb}
del pb
_ex = json.load(open(locate("phase266a_pool_exclusions.json")))
_drop = {(a, b) for a, b in _ex["drop"]}
print("blob chains:", len(seq), " Phase 266a drops:", len(_drop), " its stored n_pool:", _ex.get("n_pool"))

# the Phase 251 COACH420-clean list: what Phase 266a actually ran on and what the checkpoints trained on
_251 = torch.load(locate("phase251_clean_centers.pt"), map_location="cpu", weights_only=False)
ORDER = [(str(a), str(b)) for a, b in _251["order_keys"]]
print("Phase 251 clean list:", len(ORDER), " (its n_clean field:", _251.get("n_clean"), ")")

screened_372 = {k for k in seq if k not in _drop}                 # what Phases 277c/372 used
pool7004 = {k: seq[k] for k in ORDER if k not in _drop}           # what the checkpoints saw
extra335 = {k: seq[k] for k in screened_372 if k not in pool7004}

# gate 1: the relabelling must partition Phase 372's pool exactly
assert set(pool7004) | set(extra335) == screened_372, "the two labels do not partition Phase 372's pool"
assert not (set(pool7004) & set(extra335))
print("POOL7004 %d + EXTRA335 %d = %d (Phase 372 screened %d)"
      % (len(pool7004), len(extra335), len(pool7004) + len(extra335), len(screened_372)))
assert len(pool7004) == 7004, ("expected 7,004 trained-on chains, got %d" % len(pool7004))
assert len(extra335) == 335, ("expected 335 never-trained-on chains, got %d" % len(extra335))
assert len(ORDER) == 7178 and not (set(extra335) & _drop)
print("GATE 1 PASSED: pool partition is 7,004 trained-on + 335 never trained on")
''')

# json.dumps writes true/false, which are not Python literals -- parse them at runtime instead
code('CB16 = %s\nCSB_APO = %s\nP372_CBTEST = json.loads(r"""%s""")\nP372_CSB = json.loads(r"""%s""")'
     % (json.dumps(CB16), json.dumps(CSB), json.dumps(P372["cbtest_leak"]), json.dumps(P372["csb_leak"])))

code(r'''
# --- the 99 benchmark cryptic apo chains, fetched from RCSB, as Phase 277c/372 fetched them ---
AA3_TO_1 = {"ALA":"A","ARG":"R","ASN":"N","ASP":"D","CYS":"C","GLN":"Q","GLU":"E","GLY":"G","HIS":"H","ILE":"I",
            "LEU":"L","LYS":"K","MET":"M","PHE":"F","PRO":"P","SER":"S","THR":"T","TRP":"W","TYR":"Y","VAL":"V","MSE":"M"}
from Bio.PDB import PDBParser, MMCIFParser
RAW = Path("/tmp/raw374"); RAW.mkdir(parents=True, exist_ok=True)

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
W = Path("/tmp/hom374"); shutil.rmtree(W, ignore_errors=True); W.mkdir()
lines  = [f">POOL7004__{k[0]}_{k[1]}\n{s}\n" for k, s in pool7004.items()]
lines += [f">EXTRA335__{k[0]}_{k[1]}\n{s}\n" for k, s in extra335.items()]
lines += [f">CBTRAIN__{k[0]}_{k[1]}\n{s}\n" for k, s in cbtrain.items()]
lines += [f">CBTEST__{k[0]}_{k[1]}\n{s}\n" for k, s in cbtest.items()]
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
    """Leaked queries and their witnesses, counting only train_prefixes as training side."""
    leaked, witness = set(), {}
    for members in rep.values():
        tr = [m for m in members if m.startswith(train_prefixes)]
        if tr:
            for m in members:
                if m.startswith(("CBTEST__", "CSB__")):
                    leaked.add(m); witness[m] = sorted(tr)[:5]
    return leaked, witness

# reading (a): Phase 372's definition, 7,339 pool chains + CryptoBench train
leak_a, wit_a = screen(("POOL7004__", "EXTRA335__", "CBTRAIN__"))
# reading (b): the corrected definition, only what the checkpoints trained on
leak_b, wit_b = screen(("POOL7004__", "CBTRAIN__"))

def flags(leak, keys, pre):
    return {k: (pre + k in leak) for k in keys}

cbt_keys = [f"{k[0]}_{k[1]}" for k in cbtest]
a_cbt = flags(leak_a, cbt_keys, "CBTEST__"); a_csb = flags(leak_a, list(csb), "CSB__")
b_cbt = flags(leak_b, cbt_keys, "CBTEST__"); b_csb = flags(leak_b, list(csb), "CSB__")

# --- gate 2: reading (a) must reproduce Phase 372 chain for chain ---------------------------------
mism_cbt = sorted(k for k in a_cbt if P372_CBTEST.get(k) != a_cbt[k])
mism_csb = sorted(k for k in a_csb if P372_CSB.get(k) != a_csb[k])
print("\nGATE 2, reading (a) against Phase 372's stored flags:")
print("  CryptoBench test: %d/%d leaked (Phase 372: %d/182), mismatching chains: %d %s"
      % (sum(a_cbt.values()), len(a_cbt), sum(P372_CBTEST.values()), len(mism_cbt), mism_cbt[:10]))
print("  benchmark:        %d/%d leaked (Phase 372: %d/98),  mismatching chains: %d %s"
      % (sum(a_csb.values()), len(a_csb), sum(P372_CSB.values()), len(mism_csb), mism_csb[:10]))
gate2 = bool(not mism_cbt and not mism_csb and sum(a_cbt.values()) == 49 and sum(a_csb.values()) == 82)
print("  GATE 2:", "PASSED" if gate2 else "FAILED")

# --- the corrected answer -------------------------------------------------------------------------
flip_cbt = sorted(k for k in b_cbt if a_cbt[k] and not b_cbt[k])
flip_csb = sorted(k for k in b_csb if a_csb[k] and not b_csb[k])
assert not any(b_cbt[k] and not a_cbt[k] for k in b_cbt), "a chain got MORE leaked on a smaller pool"
assert not any(b_csb[k] and not a_csb[k] for k in b_csb)
print("\nCORRECTED, screening only against the 7,004 chains the checkpoints trained on:")
print("  CryptoBench test: %d/%d leaked, down from %d -- %d flip to clean" % (sum(b_cbt.values()), len(b_cbt), sum(a_cbt.values()), len(flip_cbt)))
print("  benchmark:        %d/%d leaked, down from %d -- %d flip to clean" % (sum(b_csb.values()), len(b_csb), sum(a_csb.values()), len(flip_csb)))
print("  flipped CryptoBench test chains:", flip_cbt or "none")
print("  flipped benchmark chains:", flip_csb or "none")
sub16 = {k: b_cbt[k] for k in CB16 if k in b_cbt}
print("  the strict 16: %d/%d leaked -> %s" % (sum(sub16.values()), len(sub16), sorted(k for k, v in sub16.items() if v) or "none"))
cbtrain_witness = sorted(k for k in sub16 if sub16[k] and any(m.startswith("CBTRAIN__") for m in wit_b["CBTEST__" + k]))
print("  of those, with a CryptoBench-TRAIN witness (cannot change, the fine-tuning set is untouched):", cbtrain_witness)

out = dict(cbtest_leak=b_cbt, csb_leak=b_csb, cb16=CB16, cb16_leak=sub16,
           cb16_missing=[k for k in CB16 if k not in b_cbt],
           cb16_cbtrain_witness=cbtrain_witness,
           witness={k: v for k, v in wit_b.items() if k.startswith("CBTEST__")},
           witness_csb={k: v for k, v in wit_b.items() if k.startswith("CSB__")},
           reading_a=dict(cbtest_leak=a_cbt, csb_leak=a_csb),
           flipped=dict(cbtest=flip_cbt, csb=flip_csb),
           n_pool7004=len(pool7004), n_extra335=len(extra335), n_cbtrain=len(cbtrain),
           n_cbtest=len(cbtest), n_csb=len(csb), n_clusters=len(rep),
           gate=dict(gate1_partition=True, gate2_reproduces_372=gate2,
                     a_cbtest_leaked=sum(a_cbt.values()), a_csb_leaked=sum(a_csb.values()),
                     mismatch_cbtest=mism_cbt, mismatch_csb=mism_csb,
                     b_cbtest_leaked=sum(b_cbt.values()), b_csb_leaked=sum(b_csb.values())))
json.dump(out, open("/kaggle/working/phase374_homology.json", "w"), indent=1)
print("\nsaved -> phase374_homology.json")
''')

nb = {"cells": C, "metadata": {"kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
                               "language_info": {"name": "python", "version": "3.11"}}, "nbformat": 4, "nbformat_minor": 5}
d = CP / "phase374/374"; d.mkdir(parents=True, exist_ok=True)
(d / "phase374_homology.ipynb").write_text(json.dumps(nb, indent=1) + "\n")
(d / "kernel-metadata.json").write_text(json.dumps(
    {"id": "blackpearls1/phase374-corrected-pool-homology", "title": "Phase374 Corrected Pool Homology",
     "code_file": "phase374_homology.ipynb", "language": "python", "kernel_type": "notebook", "is_private": True,
     "enable_gpu": False, "enable_tpu": False, "enable_internet": True, "dataset_sources": [], "competition_sources": [],
     "kernel_sources": ["blackpearls1/tda-egnn-phase48-cryptobench-esm3b",
                        "blackpearls1/tda-egnn-phase96-esm-dihedral-esm3b-v3",
                        "blackpearls1/phase266a-pool-exclusions",
                        "blackpearls1/phase251-clean-centers"]}, indent=2) + "\n")
print("wrote", d)
