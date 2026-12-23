#!/usr/bin/env python3
"""Phase 400: pin the mmseqs version, after measuring what pinning costs.

Phase 399 found that every homology phase here installs from the unpinned https://mmseqs.com/latest/,
and that Phase 374's exact input reclustered on a later day gives 7,506 clusters where Phase 374 got
7,512. easy-cluster is deterministic, so the binary is the difference. This kernel clusters ONE copy of
Phase 374's input with three binaries -- mmseqs.com/latest, release 20-ae60e and release 19-ab57c -- and
reports what each does to the published flags, so the pin is chosen by measurement, not by hope.

Cells 1-7 are lines 1-130 of phase399/build_nb399.py, byte for byte: the input must be Phase 399's input,
which Phase 399's GATE 2 tied to Phase 374's. Pre-registered in prereg400.md, decision rule in its section 3.
CPU kernel; three clusterings of ~8.3k sequences.
usage: python3 build_nb400.py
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
# --- three mmseqs binaries, ONE input: the version is the only thing allowed to vary ---------------
import hashlib
PINS = {"r20": ("20-ae60e", "170e3e73e73449c43619ef9ee3de1401bc653df9ec3fe1761d00ee042846cc9d"),
        "r19": ("19-ab57c", "f085b64d1cf72e9c559c1cbd45741665d9af1262a2a5b05e2d9d51a034667054")}
REL = "https://github.com/soedinglab/MMseqs2/releases/download/%s/mmseqs-linux-avx2.tar.gz"
BIN, SHA_OK = {}, {}

print("installing mmseqs:")
w = "/tmp/mm_latest"; os.makedirs(w, exist_ok=True)
subprocess.run("curl -sL https://mmseqs.com/latest/mmseqs-linux-avx2.tar.gz -o %s/m.tgz && tar xzf %s/m.tgz -C %s"
               % (w, w, w), shell=True, check=True, timeout=900)
BIN["latest"] = w + "/mmseqs/bin/mmseqs"
print("  latest from mmseqs.com, sha256 %s (not pinnable)"
      % hashlib.sha256(open(w + "/m.tgz", "rb").read()).hexdigest()[:16])

for lbl, (tag, sha) in PINS.items():
    w = "/tmp/mm_" + lbl; os.makedirs(w, exist_ok=True)
    subprocess.run("curl -sSL %s -o %s/m.tgz" % (REL % tag, w), shell=True, check=True, timeout=900)
    got = hashlib.sha256(open(w + "/m.tgz", "rb").read()).hexdigest()
    SHA_OK[lbl] = bool(got == sha)
    print("  %-6s release %-9s sha256 %s  %s" % (lbl, tag, got[:16], "OK" if got == sha else "MISMATCH, expected " + sha[:16]))
    subprocess.run("tar xzf %s/m.tgz -C %s" % (w, w), shell=True, check=True, timeout=900)
    BIN[lbl] = w + "/mmseqs/bin/mmseqs"

VER = {}
for lbl in ("latest", "r20", "r19"):
    os.chmod(BIN[lbl], 0o755)
    VER[lbl] = subprocess.run([BIN[lbl], "version"], capture_output=True, text=True).stdout.strip()
    print("  %-6s reports version %s" % (lbl, VER[lbl] or "(not reported)"))

# GATE 2: a pin is only a pin if the bytes are the bytes. GitHub release assets are immutable; a
# mismatch here would mean the recorded sha256 is wrong, and every builder patched to it is unpinned.
gate2 = bool(all(SHA_OK.values()) and all(VER.values()))
print("GATE 2:", "PASSED -- both pinned tarballs match their recorded sha256; all three report a version"
      if gate2 else "FAILED -- sha256 %s, versions %s" % (SHA_OK, VER))
assert gate2, "the pin is not verifiable; nothing below is a pinned measurement"
''')

code(r'''
# --- Phase 374's exact input, written ONCE so the three runs cannot differ by their input ----------
L_POOL  = [f">POOL7004__{k[0]}_{k[1]}\n{s}\n" for k, s in pool7004.items()]
L_EXTRA = [f">EXTRA335__{k[0]}_{k[1]}\n{s}\n" for k, s in extra335.items()]
L_TRAIN = [f">CBTRAIN__{k[0]}_{k[1]}\n{s}\n" for k, s in cbtrain.items()]
L_TEST  = [f">CBTEST__{k[0]}_{k[1]}\n{s}\n" for k, s in cbtest.items()]
L_CSB   = [f">CSB__{k}\n{s}\n" for k, s in csb.items()]
LX = L_POOL + L_EXTRA + L_TRAIN + L_TEST + L_CSB

W = Path("/tmp/hom400"); shutil.rmtree(W, ignore_errors=True); W.mkdir()
FA = W / "all.fasta"; FA.write_text("".join(LX))
MD5 = hashlib.md5(FA.read_bytes()).hexdigest()
print("\ninput: %d sequences, md5 %s   <- V4, recorded so a future phase can prove its input is this one"
      % (len(LX), MD5))
assert len(LX) == 8319, "Phase 374 and Phase 399 both clustered 8,319 sequences"

def cluster(lbl):
    o, t = W / ("res_" + lbl), W / ("tmp_" + lbl)
    subprocess.run([BIN[lbl], "easy-cluster", str(FA), str(o), str(t),
                    "--min-seq-id", "0.30", "-c", "0.8", "--cov-mode", "1", "-v", "1"],
                   check=True, capture_output=True, timeout=7200)
    rep = defaultdict(list)
    for line in Path(str(o) + "_cluster.tsv").read_text().splitlines():
        a, b = line.split("\t"); rep[a].append(b)
    for r_, members in rep.items():
        if r_ not in members: members.append(r_)
    print("  %-6s -> %d clusters" % (lbl, len(rep)))
    return rep

print("\nclustering the same file with each binary:")
REP = {lbl: cluster(lbl) for lbl in ("latest", "r20", "r19")}
''')

code(r'''
def screen(rep, train_prefixes, query_prefixes):
    leaked = set()
    for members in rep.values():
        if any(m.startswith(train_prefixes) for m in members):
            for m in members:
                if m.startswith(query_prefixes): leaked.add(m)
    return leaked

def flags(leak, keys, pre): return {k: (pre + k in leak) for k in keys}

cbt_keys = [f"{k[0]}_{k[1]}" for k in cbtest]; csb_keys = list(csb)
QP = ("CBTEST__", "CSB__")
TA = ("POOL7004__", "EXTRA335__", "CBTRAIN__")      # reading (a)
TB = ("POOL7004__", "CBTRAIN__")                    # reading (b), the corrected one

F = {}
for lbl, rep in REP.items():
    la, lb = screen(rep, TA, QP), screen(rep, TB, QP)
    F[lbl] = dict(clusters=len(rep),
                  a_cbtest=flags(la, cbt_keys, "CBTEST__"), a_csb=flags(la, csb_keys, "CSB__"),
                  b_cbtest=flags(lb, cbt_keys, "CBTEST__"), b_csb=flags(lb, csb_keys, "CSB__"))

# Phase 374's published counts, and Phase 399's own re-measurement of the same quantities.
P374_COUNTS = dict(clusters=7512, a_csb=82, b_csb=73, a_cbtest=sum(P374_A["cbtest_leak"].values()),
                   b_cbtest=sum(P374_B_CBT.values()), strict16=4)
print("\n%-7s %8s | %6s %6s | %8s %8s | %7s" % ("binary", "clusters", "a_csb", "b_csb", "a_cbtest", "b_cbtest", "strict16"))
print("%-7s %8d | %6d %6d | %8d %8d | %7d" % ("374", P374_COUNTS["clusters"], P374_COUNTS["a_csb"],
      P374_COUNTS["b_csb"], P374_COUNTS["a_cbtest"], P374_COUNTS["b_cbtest"], P374_COUNTS["strict16"]))
S16 = {}
for lbl in ("latest", "r20", "r19"):
    f = F[lbl]; S16[lbl] = {k: f["b_cbtest"][k] for k in CB16 if k in f["b_cbtest"]}
    print("%-7s %8d | %6d %6d | %8d %8d | %7d" % (lbl, f["clusters"], sum(f["a_csb"].values()),
          sum(f["b_csb"].values()), sum(f["a_cbtest"].values()), sum(f["b_cbtest"].values()),
          sum(S16[lbl].values())))

# chain-level disagreement with Phase 374, which is what actually decides the pin
DIFF = {}
for lbl in ("latest", "r20", "r19"):
    f = F[lbl]
    DIFF[lbl] = {"a_cbtest": sorted(k for k in f["a_cbtest"] if P374_A["cbtest_leak"].get(k) != f["a_cbtest"][k]),
                 "a_csb":    sorted(k for k in f["a_csb"]    if P374_A["csb_leak"].get(k)    != f["a_csb"][k]),
                 "b_cbtest": sorted(k for k in f["b_cbtest"] if P374_B_CBT.get(k)            != f["b_cbtest"][k]),
                 "b_csb":    sorted(k for k in f["b_csb"]    if P374_B_CSB.get(k)            != f["b_csb"][k])}
    print("\n%s vs Phase 374, chain for chain: %s" % (lbl, {k: len(v) for k, v in DIFF[lbl].items()}))
    for k, v in DIFF[lbl].items():
        if v: print("    %-9s %s" % (k, v[:8]))

# V1 control: latest ran today, as Phase 399 did, so it should still give Phase 399's answer.
v1 = bool(F["latest"]["clusters"] == 7506 and DIFF["latest"]["b_cbtest"] == ["1evy_A"])
print("\nV1 (control -- does mmseqs.com/latest still give Phase 399's answer?):",
      "HELD" if v1 else "REFUTED -- latest gave %d clusters and %s" % (F["latest"]["clusters"], DIFF["latest"]["b_cbtest"][:4]))

# The decision rule, fixed in prereg400.md section 3 before any of this ran.
def cryptic_clean(lbl):
    f = F[lbl]
    return bool(sum(f["b_csb"].values()) == 73 and sum(f["a_csb"].values()) == 82
                and sum(S16[lbl].values()) == 4 and not DIFF[lbl]["b_csb"] and not DIFF[lbl]["a_csb"])
CLEAN = {lbl: cryptic_clean(lbl) for lbl in ("latest", "r20", "r19")}
PICK = "20-ae60e" if CLEAN["r20"] else ("19-ab57c" if CLEAN["r19"] else "20-ae60e")
print("\ncryptic-side flags unchanged from Phase 374?", CLEAN)
print("PIN -> %s%s" % (PICK, "" if CLEAN.get("r20" if PICK == "20-ae60e" else "r19")
                       else "  (neither release preserves them; pinned anyway, deltas recorded)"))
''')

code(r'''
out = dict(phase=400,
           input=dict(n=len(LX), md5=MD5, order=["POOL7004", "EXTRA335", "CBTRAIN", "CBTEST", "CSB"],
                      pool7004=len(pool7004), extra335=len(extra335), cbtrain=len(cbtrain),
                      cbtest=len(cbtest), csb=len(csb)),
           gate=dict(gate1_partition=True, gate2_pins_verifiable=gate2, sha256_ok=SHA_OK, versions=VER,
                     gate3_one_input_file=True),
           phase374=P374_COUNTS,
           binaries={lbl: dict(clusters=F[lbl]["clusters"],
                               a_csb=sum(F[lbl]["a_csb"].values()), b_csb=sum(F[lbl]["b_csb"].values()),
                               a_cbtest=sum(F[lbl]["a_cbtest"].values()), b_cbtest=sum(F[lbl]["b_cbtest"].values()),
                               strict16=sum(S16[lbl].values()), diff_vs_374=DIFF[lbl],
                               cryptic_side_unchanged=CLEAN[lbl]) for lbl in ("latest", "r20", "r19")},
           v1_control_held=v1, pin=PICK,
           flags_r20_reading_b=dict(cbtest_leak=F["r20"]["b_cbtest"], csb_leak=F["r20"]["b_csb"]),
           flags_r19_reading_b=dict(cbtest_leak=F["r19"]["b_cbtest"], csb_leak=F["r19"]["b_csb"]))
json.dump(out, open("/kaggle/working/phase400_mmseqs_pin.json", "w"), indent=1)
print("\nsaved -> phase400_mmseqs_pin.json")
''')

nb = {"cells": C, "metadata": {"kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
                               "language_info": {"name": "python", "version": "3.11"}}, "nbformat": 4, "nbformat_minor": 5}
import ast
for i, c in enumerate(C):
    s = c["source"]
    if s.lstrip().startswith("!"): continue
    try: ast.parse(s)
    except SyntaxError as e: raise SystemExit("cell %d does not compile: %s" % (i, e))
# The whole comparison rests on this kernel's input being Phase 399's input, which Phase 399's GATE 2
# tied to Phase 374's. Cells 0-4 are spliced from build_nb399.py; prove they are still byte-identical.
_p399 = CP / "phase399/399/phase399_cv_homology.ipynb"
if _p399.exists():
    _a = json.loads(_p399.read_text())["cells"]
    _same = [i for i in range(5) if _a[i]["source"] == C[i]["source"]]
    assert len(_same) == 5, "cells %s differ from Phase 399's: the spliced input is no longer Phase 399's" % (
        [i for i in range(5) if i not in _same],)
    print("splice check: cells 0-4 byte-identical to phase399/399/phase399_cv_homology.ipynb")
d = CP / "phase400/400"; d.mkdir(parents=True, exist_ok=True)
(d / "phase400_mmseqs_pin.ipynb").write_text(json.dumps(nb, indent=1) + "\n")
(d / "kernel-metadata.json").write_text(json.dumps(
    {"id": "blackpearls1/phase400-mmseqs-pin", "title": "Phase400 Mmseqs Pin",
     "code_file": "phase400_mmseqs_pin.ipynb", "language": "python", "kernel_type": "notebook", "is_private": True,
     "enable_gpu": False, "enable_tpu": False, "enable_internet": True, "dataset_sources": [], "competition_sources": [],
     "kernel_sources": ["blackpearls1/tda-egnn-phase48-cryptobench-esm3b",
                        "blackpearls1/tda-egnn-phase96-esm-dihedral-esm3b-v3",
                        "blackpearls1/phase266a-pool-exclusions",
                        "blackpearls1/phase251-clean-centers"]}, indent=2) + "\n")
print("wrote", d, "| cells:", len(C))
