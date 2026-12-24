#!/usr/bin/env python3
"""Phase 386: extend the pool exclusion screen to the 98 benchmark cryptic chains.

Phase 251 screened the pool against COACH420 and Phase 266a against CryptoBench val/test. The 98
cryptic-site-benchmark chains -- 98 of the 114 chains in the primary cryptic instrument -- were never
screened, which is why 73 of them are leaked and the homology-clean cryptic set is 37 chains.

Three clusterings, all at the project's settings:
  R1  Phase 374's exact input set, so it must reproduce Phase 374 chain for chain (gate 2). Exclusion E1.
  R2  POOL7004 + the 98 protected chains only, the screen as build_nb266a.py designed it. Exclusion E2.
  V   re-cluster with E1|E2 removed, iterating to a fixpoint, and count protected chains still leaked.

Pre-registered in prereg386.md. Nothing is retrained here. CPU kernel.
usage: python3 build_nb386.py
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
# Phase 374's flags: the authoritative ones, and what R1 must reproduce
P374 = json.load(open(CP / "phase374/out/phase374_homology.json"))
# the provisional lists derived locally from Phase 374's witnesses, recorded in prereg386.md section 2
LOCAL = {"pool": 66, "cbtrain": 19, "pool_114": 68, "cbtrain_114": 25}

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

pb = torch.load(locate("phase96_graphs_esm3b.pt"), map_location="cpu", weights_only=False)["dataset"]
seq = {(str(d.pdb_id), str(d.chain_id)): d.seq for d in pb}
del pb
_ex = json.load(open(locate("phase266a_pool_exclusions.json")))
_drop = {(a, b) for a, b in _ex["drop"]}
print("blob chains:", len(seq), " Phase 266a drops:", len(_drop), " its stored n_pool:", _ex.get("n_pool"))

_251 = torch.load(locate("phase251_clean_centers.pt"), map_location="cpu", weights_only=False)
ORDER = [(str(a), str(b)) for a, b in _251["order_keys"]]
print("Phase 251 clean list:", len(ORDER))

screened_372 = {k for k in seq if k not in _drop}
pool7004 = {k: seq[k] for k in ORDER if k not in _drop}
extra335 = {k: seq[k] for k in screened_372 if k not in pool7004}

assert set(pool7004) | set(extra335) == screened_372
assert not (set(pool7004) & set(extra335))
assert len(pool7004) == 7004 and len(extra335) == 335 and len(ORDER) == 7178
print("GATE 1 PASSED: POOL7004 %d + EXTRA335 %d = %d" % (len(pool7004), len(extra335), len(pool7004) + len(extra335)))
''')

code('CB16 = %s\nCSB_APO = %s\nP374_CBTEST = json.loads(r"""%s""")\nP374_CSB = json.loads(r"""%s""")\nLOCAL = json.loads(r"""%s""")'
     % (json.dumps(CB16), json.dumps(CSB), json.dumps(P374["cbtest_leak"]),
        json.dumps(P374["csb_leak"]), json.dumps(LOCAL)))

code(r'''
AA3_TO_1 = {"ALA":"A","ARG":"R","ASN":"N","ASP":"D","CYS":"C","GLN":"Q","GLU":"E","GLY":"G","HIS":"H","ILE":"I",
            "LEU":"L","LYS":"K","MET":"M","PHE":"F","PRO":"P","SER":"S","THR":"T","TRP":"W","TYR":"Y","VAL":"V","MSE":"M"}
from Bio.PDB import PDBParser, MMCIFParser
RAW = Path("/tmp/raw386"); RAW.mkdir(parents=True, exist_ok=True)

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
assert len(csb) == 98, ("expected 98 benchmark chains, got %d" % len(csb))
''')

code(r'''
# --- mmseqs2, the settings every homology phase in this project has used -------------------------
subprocess.run("curl -sL https://github.com/soedinglab/MMseqs2/releases/download/20-ae60e/mmseqs-linux-avx2.tar.gz -o /tmp/mm.tar.gz && tar xzf /tmp/mm.tar.gz -C /tmp",
               shell=True, check=True, timeout=600)
mm = "/tmp/mmseqs/bin/mmseqs"; os.chmod(mm, 0o755)
RUNS = 0

def cluster(lines, tag):
    """One easy-cluster run. Returns {representative: [members]} with the representative included."""
    global RUNS
    RUNS += 1
    W = Path("/tmp/hom386_%s" % tag); shutil.rmtree(W, ignore_errors=True); W.mkdir()
    (W / "all.fasta").write_text("".join(lines))
    subprocess.run([mm, "easy-cluster", str(W / "all.fasta"), str(W / "res"), str(W / "tmp"),
                    "--min-seq-id", "0.30", "-c", "0.8", "--cov-mode", "1", "-v", "1"],
                   check=True, capture_output=True, timeout=7200)
    rep = defaultdict(list)
    for line in (W / "res_cluster.tsv").read_text().splitlines():
        a, b = line.split("\t"); rep[a].append(b)
    for r_, members in rep.items():
        if r_ not in members: members.append(r_)
    print("  [%s] %d sequences -> %d clusters" % (tag, len(lines), len(rep)))
    return rep

def screen(rep, train_prefixes, query_prefixes=("CBTEST__", "CSB__")):
    """Leaked queries and the full training-side membership of their cluster."""
    leaked, witness = set(), {}
    for members in rep.values():
        tr = [m for m in members if m.startswith(train_prefixes)]
        if tr:
            for m in members:
                if m.startswith(query_prefixes):
                    leaked.add(m); witness[m] = sorted(tr)      # complete, not truncated
    return leaked, witness

def fasta(pool_keys, extra_keys, cbtrain_keys, cbtest_keys, csb_keys):
    out  = [f">POOL7004__{k[0]}_{k[1]}\n{pool7004[k]}\n" for k in pool_keys]
    out += [f">EXTRA335__{k[0]}_{k[1]}\n{extra335[k]}\n" for k in extra_keys]
    out += [f">CBTRAIN__{k[0]}_{k[1]}\n{cbtrain[k]}\n" for k in cbtrain_keys]
    out += [f">CBTEST__{k[0]}_{k[1]}\n{cbtest[k]}\n" for k in cbtest_keys]
    out += [f">CSB__{k}\n{csb[k]}\n" for k in csb_keys]
    return out

ALL_POOL, ALL_EXTRA = list(pool7004), list(extra335)
ALL_CBTRAIN, ALL_CBTEST, ALL_CSB = list(cbtrain), list(cbtest), list(csb)
key_of = lambda m: m.split("__", 1)[1]
''')

code(r'''
# --- R1: Phase 374's exact input set. Same computation, so it must reproduce Phase 374 ------------
print("R1, the reference clustering")
rep1 = cluster(fasta(ALL_POOL, ALL_EXTRA, ALL_CBTRAIN, ALL_CBTEST, ALL_CSB), "r1")
leak1, wit1 = screen(rep1, ("POOL7004__", "CBTRAIN__"))

cbt_keys = [f"{k[0]}_{k[1]}" for k in cbtest]
f_cbt = {k: ("CBTEST__" + k in leak1) for k in cbt_keys}
f_csb = {k: ("CSB__" + k in leak1) for k in ALL_CSB}
mism_cbt = sorted(k for k in f_cbt if P374_CBTEST.get(k) != f_cbt[k])
mism_csb = sorted(k for k in f_csb if P374_CSB.get(k) != f_csb[k])
print("\nGATE 2, R1 against Phase 374's stored flags:")
print("  CryptoBench test: %d/%d leaked (Phase 374: %d/182), mismatching: %d %s"
      % (sum(f_cbt.values()), len(f_cbt), sum(P374_CBTEST.values()), len(mism_cbt), mism_cbt[:10]))
print("  benchmark:        %d/%d leaked (Phase 374: %d/98),  mismatching: %d %s"
      % (sum(f_csb.values()), len(f_csb), sum(P374_CSB.values()), len(mism_csb), mism_csb[:10]))
gate2 = bool(not mism_cbt and not mism_csb and sum(f_cbt.values()) == 26 and sum(f_csb.values()) == 73)
print("GATE 2", "PASSED" if gate2 else "FAILED")
assert gate2, "R1 does not reproduce Phase 374; the instrument moved and nothing else here is readable"

def exclusions(witness, queries, qpre):
    """Pool and fine-tuning-set chains to drop so that `queries` stop being leaked."""
    P, T = set(), set()
    for q in queries:
        for w in witness.get(qpre + q, []):
            (P if w.startswith("POOL7004__") else T).add(key_of(w))
    return P, T

csb_leaked1  = [k for k in ALL_CSB if f_csb[k]]
cb16_leaked1 = [k for k in CB16 if f_cbt.get(k)]
E1_P, E1_T = exclusions(wit1, csb_leaked1, "CSB__")
B1_P, B1_T = exclusions(wit1, cb16_leaked1, "CBTEST__")
print("\nE1 from R1, protecting the 98 benchmark chains:")
print("  pool chains to drop      : %d  (locally derived: %d)" % (len(E1_P), LOCAL["pool"]))
print("  CryptoBench train to drop: %d  (locally derived: %d)" % (len(E1_T), LOCAL["cbtrain"]))
print("  adding the 16 CryptoBench strict cryptic chains: pool +%d, train +%d"
      % (len(B1_P - E1_P), len(B1_T - E1_T)))
''')

code(r'''
# --- R2: the screen as build_nb266a.py designed it, pool + protected set only ---------------------
print("R2, the screen clustering (POOL7004 + the 98 protected chains only)")
rep2 = cluster(fasta(ALL_POOL, [], [], [], ALL_CSB), "r2")
leak2, wit2 = screen(rep2, ("POOL7004__",), ("CSB__",))
f_csb2 = {k: ("CSB__" + k in leak2) for k in ALL_CSB}
E2_P, _ = exclusions(wit2, [k for k in ALL_CSB if f_csb2[k]], "CSB__")
print("  benchmark chains leaked via the pool: %d/98" % sum(f_csb2.values()))
print("  pool chains to drop: %d" % len(E2_P))

# V3: do the two clusterings agree on the exclusion list?
only1, only2 = sorted(E1_P - E2_P), sorted(E2_P - E1_P)
print("\nV3, R1 against R2 on the pool exclusion list:")
print("  in both         : %d" % len(E1_P & E2_P))
print("  only from R1    : %d %s" % (len(only1), only1[:8]))
print("  only from R2    : %d %s" % (len(only2), only2[:8]))
v3 = bool(E1_P == E2_P)
print("  V3 (identical lists):", "YES" if v3 else "NO")
''')

code(r'''
# --- V: remove the exclusions, re-cluster, and iterate to a fixpoint ------------------------------
def verify(drop_pool, drop_train, label, cap=5):
    dp, dt = set(drop_pool), set(drop_train)
    rounds, added = 0, []
    while rounds < cap:
        rounds += 1
        pk = [k for k in ALL_POOL if f"{k[0]}_{k[1]}" not in dp]
        tk = [k for k in ALL_CBTRAIN if f"{k[0]}_{k[1]}" not in dt]
        rp = cluster(fasta(pk, ALL_EXTRA, tk, ALL_CBTEST, ALL_CSB), "%s_r%d" % (label, rounds))
        lk, wt = screen(rp, ("POOL7004__", "CBTRAIN__"))
        still = sorted(k for k in ALL_CSB if "CSB__" + k in lk)
        print("  [%s round %d] pool %d, train %d -> %d of 98 still leaked" % (label, rounds, len(pk), len(tk), len(still)))
        if not still:
            return {"rounds": rounds, "still_leaked": [], "drop_pool": sorted(dp), "drop_train": sorted(dt),
                    "added_after_round1": added, "n_pool": len(pk), "n_train": len(tk),
                    "cb16_still_leaked": sorted(k for k in CB16 if "CBTEST__" + k in lk)}
        np_, nt_ = exclusions(wt, still, "CSB__")
        new = sorted((np_ - dp) | {"CBTRAIN:" + x for x in (nt_ - dt)})
        if not new:
            return {"rounds": rounds, "still_leaked": still, "drop_pool": sorted(dp), "drop_train": sorted(dt),
                    "added_after_round1": added, "n_pool": len(pk), "n_train": len(tk), "stalled": True,
                    "cb16_still_leaked": sorted(k for k in CB16 if "CBTEST__" + k in lk)}
        if rounds > 1: added.extend(new)
        dp |= np_; dt |= nt_
    return {"rounds": rounds, "still_leaked": still, "drop_pool": sorted(dp), "drop_train": sorted(dt),
            "added_after_round1": added, "capped": True}

UP, UT = E1_P | E2_P, E1_T
print("\nVP, the pool-only screen (verdict V4 expects >= 10 still leaked through the fine-tuning set)")
vp = verify(UP, set(), "vp", cap=1)
print("\nVF, pool plus fine-tuning set (GATE 4 requires 0 of 98)")
vf = verify(UP, UT, "vf", cap=5)

gate4 = bool(not vf.get("still_leaked"))
print("\nGATE 4", "PASSED" if gate4 else "FAILED -- the exclusion list is insufficient")
if not gate4: print("  surviving:", vf["still_leaked"])
print("V2 (one round is a fixpoint):", "YES" if vf.get("rounds") == 1 else "NO, %d rounds" % vf.get("rounds"))
print("V4 (pool-only leaves >= 10 leaked):", "YES" if len(vp.get("still_leaked", [])) >= 10 else "NO",
      "-- %d still leaked" % len(vp.get("still_leaked", [])))
''')

code(r'''
# --- the full cryptic instrument, 98 + 16, and the deliverable ------------------------------------
FP, FT = UP | B1_P, UT | B1_T
print("\nprotecting the whole strict 114 as well: pool drop %d, train drop %d" % (len(FP), len(FT)))
vf114 = verify(FP, FT, "v114", cap=5)
gate4b = bool(not vf114.get("still_leaked") and not vf114.get("cb16_still_leaked"))
print("  all 114 clean:", "YES" if gate4b else "NO",
      "(csb %d, cb16 %d still leaked)" % (len(vf114.get("still_leaked", [])), len(vf114.get("cb16_still_leaked", []))))

V1 = len(vf["drop_pool"]) < 150
res = dict(
    gate1=True, gate2=gate2, gate4=gate4, gate4_114=gate4b,
    v1_under_150=bool(V1), v2_fixpoint=bool(vf.get("rounds") == 1), v3_r1_eq_r2=v3,
    v4_pool_only_leaves_10=bool(len(vp.get("still_leaked", [])) >= 10),
    n_pool7004=len(pool7004), n_extra335=len(extra335), n_cbtrain=len(cbtrain), n_csb=len(csb),
    r1_clusters=len(rep1), r2_clusters=len(rep2), mmseqs_runs=RUNS,
    E1_pool=sorted(E1_P), E1_train=sorted(E1_T), E2_pool=sorted(E2_P),
    only_r1=only1, only_r2=only2,
    cb16_extra_pool=sorted(B1_P - E1_P), cb16_extra_train=sorted(B1_T - E1_T),
    verify_pool_only=vp, verify_full=vf, verify_114=vf114,
    # the deliverable, in the shape phase266a_pool_exclusions.json uses
    drop=[[k.rsplit("_", 1)[0], k.rsplit("_", 1)[1]] for k in sorted(FP)],
    drop_finetune=[[k.rsplit("_", 1)[0], k.rsplit("_", 1)[1]] for k in sorted(FT)],
    n_pool_before=7004, n_pool_after=7004 - len(FP),
    n_finetune_before=len(cbtrain), n_finetune_after=len(cbtrain) - len(FT),
)
Path("/kaggle/working").mkdir(parents=True, exist_ok=True)
json.dump(res, open("/kaggle/working/phase386_exclusions.json", "w"), indent=1)
print("\n=== deliverable ===")
print("  pool     7004 -> %d  (%d dropped, %.2f%%)" % (res["n_pool_after"], len(FP), 100 * len(FP) / 7004))
print("  finetune %d -> %d  (%d dropped, %.2f%%)" % (len(cbtrain), res["n_finetune_after"], len(FT), 100 * len(FT) / len(cbtrain)))
print("  clean cryptic evaluation chains: 37 -> %d" % (98 + 16 if gate4b else 0))
print("wrote /kaggle/working/phase386_exclusions.json")
''')

nb = {"cells": C, "metadata": {"kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
      "language_info": {"name": "python", "version": "3.10"}}, "nbformat": 4, "nbformat_minor": 5}
out = CP / "phase386/386"; out.mkdir(parents=True, exist_ok=True)
(out / "phase386.ipynb").write_text(json.dumps(nb, indent=1))
json.dump({"id": "blackpearls1/phase386-benchmark-exclusion-screen",
           "title": "Phase386 Benchmark Exclusion Screen",
           "code_file": "phase386.ipynb", "language": "python", "kernel_type": "notebook",
           "is_private": True, "enable_gpu": False, "enable_tpu": False, "enable_internet": True,
           "dataset_sources": [], "competition_sources": [],
           "kernel_sources": ["blackpearls1/tda-egnn-phase48-cryptobench-esm3b",
                              "blackpearls1/tda-egnn-phase96-esm-dihedral-esm3b-v3",
                              "blackpearls1/phase266a-pool-exclusions",
                              "blackpearls1/phase251-clean-centers"]},
          open(out / "kernel-metadata.json", "w"), indent=1)
print("wrote", out / "phase386.ipynb", "cells:", len(C))
for i, c in enumerate(C):
    if not c["source"].startswith("!"):
        compile(c["source"], "<cell%d>" % i, "exec")
print("all code cells compile")
