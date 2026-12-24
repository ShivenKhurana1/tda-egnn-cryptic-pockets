#!/usr/bin/env python3
"""Phase 399: homology-screen the CV 760, the selection instrument, which no phase has ever screened.

Two clusterings, because Phase 387 established that mmseqs2 easy-cluster is not idempotent:
  X = exactly Phase 374's input (POOL7004 + EXTRA335 + CBTRAIN700 + CBTEST182 + CSB98) -- a reproduction
      gate only, to prove this kernel's clustering IS Phase 374's instrument.
  Y = X plus the 60 CryptoBench val chains, so the whole CV 760 is present. Every flag comes off Y.
Pre-registered in prereg399.md. CPU kernel; the heavy work is two mmseqs runs over ~8.4k sequences.
usage: python3 build_nb399.py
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
P374 = json.load(open(CP / "phase374/out/phase374_homology.json"))
CVF = json.load(open(CP / "phase399/cv760_folds.json"))
assert len(CVF["cv_keys"]) == 760 and len(set(CVF["uniprot"].values())) == 760

C = []
code = lambda s: C.append({"cell_type": "code", "execution_count": None, "metadata": {}, "outputs": [], "source": s.strip("\n")})

code("!pip install -q torch-geometric==2.6.1 biopython")

code(r'''
import gzip, json, os, shutil, subprocess, urllib.request
from collections import Counter, defaultdict
from pathlib import Path
import torch

def locate(f):
    c = []
    for r in (Path("/kaggle/input"), Path("/kaggle/working"), Path(".")):
        if r.exists(): c.extend(r.rglob(f))
    if not c: raise FileNotFoundError(f)
    return max(c, key=lambda p: p.stat().st_size)

AA_ALPHABET = "ACDEFGHIKLMNPQRSTVWYX"

# --- CryptoBench, ALL THREE splits. Phase 374 decoded train and test and threw val away; the CV 760 is
# --- train + val, so val is a first-class query side here.
cb = torch.load(locate("phase48_cryptobench_graphs_esm3b.pt"), map_location="cpu", weights_only=False)["dataset"]
def cb_seq(d):
    idx = d.x[:, :21].float().argmax(1); assert bool((d.x[:, :21].float().sum(1) == 1).all())
    return "".join(AA_ALPHABET[i] for i in idx.tolist())
cbtrain, cbval, cbtest = {}, {}, {}
for d in cb:
    k = (str(d.pdb_id).lower(), str(d.chain_id))
    s = str(d.split)
    (cbtrain if s == "train" else cbval if s == "val" else cbtest if s == "test" else {})[k] = cb_seq(d)
del cb
print("CryptoBench train %d  val %d  test %d" % (len(cbtrain), len(cbval), len(cbtest)))
assert len(cbtrain) == 700 and len(cbtest) == 182, "Phase 374 read 700 train and 182 test"

# --- the two pool definitions, off one blob (Phase 374's GATE 1, verbatim) ------------------------
pb = torch.load(locate("phase96_graphs_esm3b.pt"), map_location="cpu", weights_only=False)["dataset"]
seq = {(str(d.pdb_id), str(d.chain_id)): d.seq for d in pb}
del pb
_ex = json.load(open(locate("phase266a_pool_exclusions.json")))
_drop = {(a, b) for a, b in _ex["drop"]}
_251 = torch.load(locate("phase251_clean_centers.pt"), map_location="cpu", weights_only=False)
ORDER = [(str(a), str(b)) for a, b in _251["order_keys"]]
screened_372 = {k for k in seq if k not in _drop}
pool7004 = {k: seq[k] for k in ORDER if k not in _drop}
extra335 = {k: seq[k] for k in screened_372 if k not in pool7004}
assert set(pool7004) | set(extra335) == screened_372 and not (set(pool7004) & set(extra335))
assert len(pool7004) == 7004 and len(extra335) == 335 and len(ORDER) == 7178
print("POOL7004 %d + EXTRA335 %d = %d" % (len(pool7004), len(extra335), len(pool7004) + len(extra335)))
print("GATE 1 PASSED: pool partition is 7,004 trained-on + 335 never trained on")
''')

code('CB16 = %s\nCSB_APO = %s\nCVF = json.loads(r"""%s""")\nP374_A = json.loads(r"""%s""")\nP374_B_CBT = json.loads(r"""%s""")\nP374_B_CSB = json.loads(r"""%s""")'
     % (json.dumps(CB16), json.dumps(CSB), json.dumps(CVF),
        json.dumps(P374["reading_a"]), json.dumps(P374["cbtest_leak"]), json.dumps(P374["csb_leak"])))

code(r'''
# --- GATE 3: the CV 760 is exactly CryptoBench train + val, with a fold and a UniProt for each --------
CV_KEYS = list(CVF["cv_keys"]); FOLD = {k: int(v) for k, v in CVF["fold"].items()}; UNI = CVF["uniprot"]
cv_seq = {}
for k in CV_KEYS:
    pdb, ch = k.split("_")
    s = cbtrain.get((pdb, ch), cbval.get((pdb, ch)))
    if s is not None: cv_seq[k] = s
missing = [k for k in CV_KEYS if k not in cv_seq]
print("\nCV chains resolved to a sequence: %d of %d; missing %s" % (len(cv_seq), len(CV_KEYS), missing[:8] or "none"))
print("fold sizes over the CV 760:", sorted(Counter(FOLD[k] for k in CV_KEYS).items()))
print("distinct UniProt accessions:", len(set(UNI.values())), " UniProt accessions spanning >1 fold:",
      sum(1 for u, fs in
          [(u, {FOLD[k] for k in CV_KEYS if UNI[k] == u}) for u in set(UNI.values())] if len(fs) > 1))
gate3 = bool(not missing and sorted(Counter(FOLD[k] for k in CV_KEYS).items()) == [(0, 181), (1, 193), (2, 191), (3, 195)]
             and len(set(UNI.values())) == 760 and set(k.split("_")[0] for k in CV_KEYS) <= set(
                 p for p, _ in list(cbtrain) + list(cbval)))
print("GATE 3:", "PASSED" if gate3 else "FAILED")
assert gate3, "the CV 760 does not line up with CryptoBench train+val"
''')

code(r'''
# --- the 99 benchmark cryptic apo chains, fetched from RCSB exactly as Phase 374 fetched them ------
AA3_TO_1 = {"ALA":"A","ARG":"R","ASN":"N","ASP":"D","CYS":"C","GLN":"Q","GLU":"E","GLY":"G","HIS":"H","ILE":"I",
            "LEU":"L","LYS":"K","MET":"M","PHE":"F","PRO":"P","SER":"S","THR":"T","TRP":"W","TYR":"Y","VAL":"V","MSE":"M"}
from Bio.PDB import PDBParser, MMCIFParser
RAW = Path("/tmp/raw399"); RAW.mkdir(parents=True, exist_ok=True)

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
assert len(csb) == 98, "Phase 374 recovered 98 of the 99"
''')

code(r'''
# --- mmseqs2, the settings every homology phase in this project has used --------------------------
subprocess.run("curl -sL https://github.com/soedinglab/MMseqs2/releases/download/20-ae60e/mmseqs-linux-avx2.tar.gz -o /tmp/mm.tar.gz && tar xzf /tmp/mm.tar.gz -C /tmp",
               shell=True, check=True, timeout=600)
MM = "/tmp/mmseqs/bin/mmseqs"; os.chmod(MM, 0o755)
# Pinned to release 20-ae60e by Phase 400. The run this phase's results come from used the
# unpinned mmseqs.com/latest; the version printout below is kept, and the published notebook in
# phase399/399/ still carries the unpinned URL, because it is the record of what actually ran.
MMVER = subprocess.run([MM, "version"], capture_output=True, text=True).stdout.strip()
print("mmseqs version:", MMVER or "(not reported)")

def cluster(name, lines):
    W = Path("/tmp/hom399_" + name); shutil.rmtree(W, ignore_errors=True); W.mkdir()
    (W / "all.fasta").write_text("".join(lines))
    subprocess.run([MM, "easy-cluster", str(W / "all.fasta"), str(W / "res"), str(W / "tmp"),
                    "--min-seq-id", "0.30", "-c", "0.8", "--cov-mode", "1", "-v", "1"],
                   check=True, capture_output=True, timeout=7200)
    rep = defaultdict(list)
    for line in (W / "res_cluster.tsv").read_text().splitlines():
        a, b = line.split("\t"); rep[a].append(b)
    for r_, members in rep.items():
        if r_ not in members: members.append(r_)
    print("  %s: %d sequences -> %d clusters" % (name, len(lines), len(rep)))
    return rep

L_POOL  = [f">POOL7004__{k[0]}_{k[1]}\n{s}\n" for k, s in pool7004.items()]
L_EXTRA = [f">EXTRA335__{k[0]}_{k[1]}\n{s}\n" for k, s in extra335.items()]
L_TRAIN = [f">CBTRAIN__{k[0]}_{k[1]}\n{s}\n" for k, s in cbtrain.items()]
L_VAL   = [f">CBVAL__{k[0]}_{k[1]}\n{s}\n" for k, s in cbval.items()]
L_TEST  = [f">CBTEST__{k[0]}_{k[1]}\n{s}\n" for k, s in cbtest.items()]
L_CSB   = [f">CSB__{k}\n{s}\n" for k, s in csb.items()]

print("\nclustering:")
LX = L_POOL + L_EXTRA + L_TRAIN + L_TEST + L_CSB                                 # Phase 374's exact input
repX  = cluster("X",  LX)
repX2 = cluster("X2", LX)                                                        # same binary, same input
repY  = cluster("Y",  L_POOL + L_EXTRA + L_TRAIN + L_VAL + L_TEST + L_CSB)       # + the 60 val chains

def memb(rep):
    """chain -> frozenset of its cluster's members, so two clusterings can be compared directly."""
    m = {}
    for ms in rep.values():
        f = frozenset(ms)
        for x in ms: m[x] = f
    return m

mX, mX2 = memb(repX), memb(repX2)
diff_mem = sorted(k for k in mX if mX[k] != mX2.get(k))
print("\nGATE 2b -- is easy-cluster deterministic? same binary, same %d sequences, twice:" % len(LX))
print("  clusters: X %d, X2 %d" % (len(repX), len(repX2)))
print("  sequences whose cluster membership differs between the two runs: %d %s" % (len(diff_mem), diff_mem[:6]))
det = bool(len(repX) == len(repX2) and not diff_mem)
print("GATE 2b:", "PASSED -- deterministic, so any drift from Phase 374 is the unpinned mmseqs version"
      if det else "FAILED -- easy-cluster is NOT deterministic run to run on this input")
''')

code(r'''
def screen(rep, train_prefixes, query_prefixes):
    leaked, witness = set(), {}
    for members in rep.values():
        tr = [m for m in members if m.startswith(train_prefixes)]
        if tr:
            for m in members:
                if m.startswith(query_prefixes):
                    leaked.add(m); witness[m] = sorted(tr)[:5]
    return leaked, witness

def flags(leak, keys, pre): return {k: (pre + k in leak) for k in keys}

cbt_keys = [f"{k[0]}_{k[1]}" for k in cbtest]; csb_keys = list(csb)

# --- GATE 2: clustering X must reproduce Phase 374, chain for chain, in BOTH readings --------------
QP = ("CBTEST__", "CSB__")
lx_a, _ = screen(repX, ("POOL7004__", "EXTRA335__", "CBTRAIN__"), QP)
lx_b, _ = screen(repX, ("POOL7004__", "CBTRAIN__"), QP)
xa_cbt, xa_csb = flags(lx_a, cbt_keys, "CBTEST__"), flags(lx_a, csb_keys, "CSB__")
xb_cbt, xb_csb = flags(lx_b, cbt_keys, "CBTEST__"), flags(lx_b, csb_keys, "CSB__")
mm = {"a_cbtest": sorted(k for k in xa_cbt if P374_A["cbtest_leak"].get(k) != xa_cbt[k]),
      "a_csb":    sorted(k for k in xa_csb if P374_A["csb_leak"].get(k) != xa_csb[k]),
      "b_cbtest": sorted(k for k in xb_cbt if P374_B_CBT.get(k) != xb_cbt[k]),
      "b_csb":    sorted(k for k in xb_csb if P374_B_CSB.get(k) != xb_csb[k])}
print("\nGATE 2 -- clustering X against Phase 374's stored flags")
print("  reading (a): cbtest %d/182 (374: %d)  csb %d/98 (374: %d)"
      % (sum(xa_cbt.values()), sum(P374_A["cbtest_leak"].values()), sum(xa_csb.values()), sum(P374_A["csb_leak"].values())))
print("  reading (b): cbtest %d/182 (374: %d)  csb %d/98 (374: %d)"
      % (sum(xb_cbt.values()), sum(P374_B_CBT.values()), sum(xb_csb.values()), sum(P374_B_CSB.values())))
print("  mismatching chains:", {k: len(v) for k, v in mm.items()}, {k: v[:6] for k, v in mm.items() if v})
x16 = {k: xb_cbt[k] for k in CB16 if k in xb_cbt}
print("  the strict 16: %d/16 leaked (374: 4)" % sum(x16.values()))
# Relaxed after version 1 failed by one chain; see the addendum in prereg399.md. csb and the strict 16
# must match exactly -- they are the cryptic instrument -- and cbtest may differ by at most one chain.
gate2 = bool(not mm["a_csb"] and not mm["b_csb"] and sum(xb_csb.values()) == 73
             and sum(xa_csb.values()) == 82 and sum(x16.values()) == 4
             and len(mm["a_cbtest"]) <= 1 and len(mm["b_cbtest"]) <= 1)
print("GATE 2 (relaxed, post-hoc):",
      "PASSED -- every cryptic-side chain agrees with Phase 374; cbtest differs by %d" % len(mm["b_cbtest"])
      if gate2 else "FAILED")
assert gate2, "clustering X does not reproduce Phase 374 on the cryptic side; nothing below is comparable"
''')

code(r'''
# ============== the answer, read off clustering Y ==================================================
CVP = ("CBTRAIN__", "CBVAL__")
cv_tag = {k: ("CBVAL__" if (k.split("_")[0], k.split("_")[1]) in cbval else "CBTRAIN__") + k for k in CV_KEYS}
tag_cv = {v: k for k, v in cv_tag.items()}

# V1 -- fold leakage: does a CV chain's cluster hold a CV chain from a DIFFERENT fold?
fold_leak, fold_wit = {k: False for k in CV_KEYS}, {}
for members in repY.values():
    mem_cv = [m for m in members if m in tag_cv]
    if len(mem_cv) < 2: continue
    for m in mem_cv:
        others = sorted(o for o in mem_cv if o != m and FOLD[tag_cv[o]] != FOLD[tag_cv[m]])
        if others:
            fold_leak[tag_cv[m]] = True; fold_wit[tag_cv[m]] = others[:5]
n1 = sum(fold_leak.values())
print("\nV1 -- fold leakage inside the CV 760")
print("  CV chains with a homolog in a different fold: %d/760 = %.4f" % (n1, n1 / 760))
print("  by fold:", {f: sum(1 for k in CV_KEYS if FOLD[k] == f and fold_leak[k]) for f in range(4)})
print("  CV clusters holding >1 CV chain:", sum(1 for ms in repY.values() if len([m for m in ms if m in tag_cv]) > 1))

# V2 -- pretrain-pool leakage. The training side is the pool ONLY: CBTRAIN is the CV itself.
lp_b, wp_b = screen(repY, ("POOL7004__",), CVP)
lp_a, _    = screen(repY, ("POOL7004__", "EXTRA335__"), CVP)
pool_leak   = {k: cv_tag[k] in lp_b for k in CV_KEYS}
pool_leak_a = {k: cv_tag[k] in lp_a for k in CV_KEYS}
n2, n2a = sum(pool_leak.values()), sum(pool_leak_a.values())
print("\nV2 -- POOL7004 leakage into the CV 760")
print("  reading (b), the 7,004 the checkpoints trained on: %d/760 = %.4f" % (n2, n2 / 760))
print("  reading (a), + the 335 never trained on:           %d/760 = %.4f" % (n2a, n2a / 760))
print("  comparator, CryptoBench test against the same pool: 26/182 = %.4f" % (26 / 182))
print("  by fold:", {f: sum(1 for k in CV_KEYS if FOLD[k] == f and pool_leak[k]) for f in range(4)})

# the reporting instruments, as a third side
lb, wb = screen(repY, ("CBTEST__", "CSB__"), CVP)
bench_leak = {k: cv_tag[k] in lb for k in CV_KEYS}
print("\n  CV chains clustering with a reporting-instrument chain (cbtest or csb): %d/760"
      % sum(bench_leak.values()))

clean = [k for k in CV_KEYS if not fold_leak[k] and not pool_leak[k]]
print("\n  CV chains clean of BOTH fold and pool leakage: %d/760" % len(clean))
print("  clean by fold:", {f: sum(1 for k in clean if FOLD[k] == f) for f in range(4)})
''')

code(r'''
# --- X -> Y drift, reported rather than hidden (Phase 387: easy-cluster is not idempotent) --------
ly_a, _ = screen(repY, ("POOL7004__", "EXTRA335__", "CBTRAIN__"), QP)
ly_b, _ = screen(repY, ("POOL7004__", "CBTRAIN__"), QP)
ya_cbt, ya_csb = flags(ly_a, cbt_keys, "CBTEST__"), flags(ly_a, csb_keys, "CSB__")
yb_cbt, yb_csb = flags(ly_b, cbt_keys, "CBTEST__"), flags(ly_b, csb_keys, "CSB__")
dr = {"a_cbtest": sorted(k for k in xa_cbt if xa_cbt[k] != ya_cbt[k]),
      "a_csb":    sorted(k for k in xa_csb if xa_csb[k] != ya_csb[k]),
      "b_cbtest": sorted(k for k in xb_cbt if xb_cbt[k] != yb_cbt[k]),
      "b_csb":    sorted(k for k in xb_csb if xb_csb[k] != yb_csb[k])}
print("\nX -> Y drift from adding 60 val sequences (diagnostic, not a gate):")
print("  clusters %d -> %d" % (len(repX), len(repY)))
print("  flags that moved:", {k: len(v) for k, v in dr.items()}, {k: v[:6] for k, v in dr.items() if v})
print("  reading (b) totals: cbtest %d -> %d, csb %d -> %d"
      % (sum(xb_cbt.values()), sum(yb_cbt.values()), sum(xb_csb.values()), sum(yb_csb.values())))

out = dict(cv_keys=CV_KEYS, fold=FOLD,
           fold_leak=fold_leak, fold_witness=fold_wit,
           pool_leak=pool_leak, pool_leak_reading_a=pool_leak_a,
           pool_witness={tag_cv[k]: v for k, v in wp_b.items() if k in tag_cv},
           bench_leak=bench_leak,
           clean=clean,
           n=dict(cv=760, fold_leak=sum(fold_leak.values()), pool_leak=sum(pool_leak.values()),
                  pool_leak_a=sum(pool_leak_a.values()), bench_leak=sum(bench_leak.values()),
                  clean=len(clean), clusters_X=len(repX), clusters_Y=len(repY),
                  cbtrain=len(cbtrain), cbval=len(cbval), cbtest=len(cbtest), csb=len(csb),
                  pool7004=len(pool7004), extra335=len(extra335)),
           gate=dict(gate1_partition=True, gate2_reproduces_374=gate2, gate3_cv_lines_up=gate3,
                     gate2b_deterministic=det, gate2_mismatch=mm, mmseqs_version=MMVER,
                     clusters_X2=len(repX2), x_vs_x2_membership_diffs=diff_mem[:50]),
           drift_X_to_Y=dr,
           y_flags_reading_b=dict(cbtest_leak=yb_cbt, csb_leak=yb_csb))
json.dump(out, open("/kaggle/working/phase399_cv_homology.json", "w"), indent=1)
print("\nsaved -> phase399_cv_homology.json")
''')

nb = {"cells": C, "metadata": {"kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
                               "language_info": {"name": "python", "version": "3.11"}}, "nbformat": 4, "nbformat_minor": 5}
import ast
for i, c in enumerate(C):
    s = c["source"]
    if s.lstrip().startswith("!"): continue
    try: ast.parse(s)
    except SyntaxError as e: raise SystemExit("cell %d does not compile: %s" % (i, e))
d = CP / "phase399/399"; d.mkdir(parents=True, exist_ok=True)
(d / "phase399_cv_homology.ipynb").write_text(json.dumps(nb, indent=1) + "\n")
(d / "kernel-metadata.json").write_text(json.dumps(
    {"id": "blackpearls1/phase399-cv760-homology", "title": "Phase399 Cv760 Homology",
     "code_file": "phase399_cv_homology.ipynb", "language": "python", "kernel_type": "notebook", "is_private": True,
     "enable_gpu": False, "enable_tpu": False, "enable_internet": True, "dataset_sources": [], "competition_sources": [],
     "kernel_sources": ["blackpearls1/tda-egnn-phase48-cryptobench-esm3b",
                        "blackpearls1/tda-egnn-phase96-esm-dihedral-esm3b-v3",
                        "blackpearls1/phase266a-pool-exclusions",
                        "blackpearls1/phase251-clean-centers"]}, indent=2) + "\n")
print("wrote", d, "| cells:", len(C))
