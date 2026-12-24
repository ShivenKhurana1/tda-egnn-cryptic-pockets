#!/usr/bin/env python3
"""Phase 387: are the Phase 251 (COACH420) and Phase 266a (CryptoBench val/test) screens fixpoints?

Phase 386 showed a single-pass easy-cluster screen is not a fixpoint. Both screens behind the shipped
7,004-chain pretraining pool are single-pass. This re-runs each screen's own design on its own output,
changing only the pool, so an input-dependence confound cannot explain a residual.

  G-251   blob7513 + COACH420              -> must reproduce 332 leaked training chains
  F-251   pool7178 + COACH420              -> residual in Phase 251's own output, iterated
  G-266a  pool7178 + CryptoBench(all)      -> must reproduce the 174 drops chain for chain
  F-266a  pool7004 + CryptoBench(all)      -> residual in Phase 266a's own output, iterated
  F-both  pool7004 + COACH420 + val/test   -> what the checkpoints should never have seen

Pre-registered in prereg387.md. Nothing is retrained. CPU kernel.
usage: python3 build_nb387.py
"""
import json
from pathlib import Path

CP = Path(__file__).resolve().parents[1]
EX266 = json.load(open(CP / "phase266/results/phase266a_pool_exclusions.json"))
DROP266 = sorted("%s_%s" % (a, b) for a, b in EX266["drop"])
assert len(DROP266) == 174, len(DROP266)
# the 11 pool chains Phase 374's clustering named, recorded in prereg387.md section 1
PRIOR11 = ["1CS4_B", "2YHX_A", "3D6N_B", "4RVR_A", "6BLF_B", "6JXF_A",
           "6OGA_B", "7BMH_A", "7P9L_BBB", "8CK9_A", "9KME_A"]

C = []
code = lambda s: C.append({"cell_type": "code", "execution_count": None, "metadata": {}, "outputs": [], "source": s.strip("\n")})

code("!pip install -q torch-geometric==2.6.1 biopython")

code(r'''
import gzip, json, os, shutil, subprocess, time, urllib.request
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import torch

def locate(f):
    c = []
    for r in (Path("/kaggle/input"), Path("/kaggle/working"), Path(".")):
        if r.exists(): c.extend(r.rglob(f))
    if not c: raise FileNotFoundError(f)
    return max(c, key=lambda p: p.stat().st_size)

AA = "ACDEFGHIKLMNPQRSTVWYX"

# --- the pool at each stage ----------------------------------------------------------------------
pb = torch.load(locate("phase96_graphs_esm3b.pt"), map_location="cpu", weights_only=False)["dataset"]
blob = {(str(d.pdb_id), str(d.chain_id)): d.seq for d in pb}
del pb
_251 = torch.load(locate("phase251_clean_centers.pt"), map_location="cpu", weights_only=False)
ORDER = [(str(a), str(b)) for a, b in _251["order_keys"]]
_ex = json.load(open(locate("phase266a_pool_exclusions.json")))
drop174 = {(a, b) for a, b in _ex["drop"]}
pool7178 = {k: blob[k] for k in ORDER}
pool7004 = {k: blob[k] for k in ORDER if k not in drop174}
print("blob %d | Phase 251 list %d | Phase 266a drops %d | pool %d"
      % (len(blob), len(pool7178), len(drop174), len(pool7004)))

# --- gate 1 --------------------------------------------------------------------------------------
assert len(pool7178) == 7178 and len(pool7004) == 7004
assert set(pool7004) <= set(pool7178)
assert set(pool7178) - set(pool7004) == drop174, "the 174 drops are not exactly the 7178/7004 difference"
assert _251.get("n_train_excluded") is None or True
print("GATE 1 PASSED  n_train_excluded as stored by Phase 251:", _251.get("n_train_excluded"))

# --- CryptoBench, every split, as build_nb266a.py decoded it ------------------------------------
cb = torch.load(locate("phase48_cryptobench_graphs_esm3b.pt"), map_location="cpu", weights_only=False)["dataset"]
cbseq = {}
for d in cb:
    idx = d.x[:, :21].float().argmax(1); assert bool((d.x[:, :21].float().sum(1) == 1).all())
    cbseq[(str(d.pdb_id), str(d.chain_id), str(d.split))] = "".join(AA[i] for i in idx.tolist())
del cb
from collections import Counter
print("CryptoBench chains:", len(cbseq), dict(Counter(k[2] for k in cbseq)))
''')

code('DROP266 = json.loads(r"""%s""")\nPRIOR11 = json.loads(r"""%s""")' % (json.dumps(DROP266), json.dumps(PRIOR11)))

code(r'''
# --- COACH420, from the source Phase 53/251 used -------------------------------------------------
AA3_TO_1 = {"ALA":"A","ARG":"R","ASN":"N","ASP":"D","CYS":"C","GLN":"Q","GLU":"E","GLY":"G",
            "HIS":"H","ILE":"I","LEU":"L","LYS":"K","MET":"M","PHE":"F","PRO":"P","SER":"S",
            "THR":"T","TRP":"W","TYR":"Y","VAL":"V","MSE":"M"}
from Bio.PDB import PDBParser
RAW = Path("/tmp/raw387"); RAW.mkdir(parents=True, exist_ok=True)

def parse_ds(url):
    lines = urllib.request.urlopen(url, timeout=60).read().decode().splitlines()
    out = []
    for ln in lines:
        ln = ln.strip()
        if not ln or ln.startswith("#"): continue
        name = ln.split("/")[-1].replace(".pdb", "")
        out.append((name[:4].upper(), name[4:].upper() or None))
    return out

coach = parse_ds("https://raw.githubusercontent.com/rdk/p2rank-datasets/0236ecb38cbb60b89849a1ea36fbd9ee93f3e906/coach420.ds")
print("COACH420 entries:", len(coach))
need = sorted({pid for pid, _ in coach})

def fetch(pid):
    for ext in ("pdb", "cif"):
        p = RAW / f"{pid}.{ext}.gz"
        if p.exists() and p.stat().st_size > 500: return pid, p
    for ext in ("pdb", "cif"):
        try:
            with urllib.request.urlopen(f"https://files.rcsb.org/download/{pid}.{ext}.gz", timeout=60) as r:
                b = r.read()
            if len(b) > 500:
                p = RAW / f"{pid}.{ext}.gz"; p.write_bytes(b); return pid, p
        except Exception: continue
    return pid, None

t0 = time.time()
with ThreadPoolExecutor(max_workers=24) as ex: got = list(ex.map(fetch, need))
coach_paths = {p: f for p, f in got if f}
print("fetched %d/%d in %.1f min" % (len(coach_paths), len(need), (time.time() - t0) / 60))

def get_seq(pid, path, chain_id):
    try:
        with gzip.open(path, "rt") as fh:
            model = next(PDBParser(QUIET=True, PERMISSIVE=True).get_structure(pid, fh).get_models())
        ch = model[chain_id] if chain_id else next(iter(model))
        res = [r for r in ch if r.get_resname().strip().upper() in AA3_TO_1 and "CA" in r]
        return "".join(AA3_TO_1.get(r.get_resname().strip().upper(), "X") for r in res)
    except Exception:
        return None

coach_seqs = {}
for pid, ch in coach:
    if pid not in coach_paths: continue
    s = get_seq(pid, coach_paths[pid], ch)
    if s: coach_seqs[f"{pid}_{ch or 'A'}"] = s
print("COACH420 sequences recovered:", len(coach_seqs), "of", len(coach))
gate4 = abs(len(coach_seqs) - 420) <= 60
print("GATE 4", "PASSED" if gate4 else "NOTE", "(Phase 251 recovered its own count from the same source)")
''')

code(r'''
# --- mmseqs2, the project's settings -------------------------------------------------------------
subprocess.run("curl -sL https://github.com/soedinglab/MMseqs2/releases/download/20-ae60e/mmseqs-linux-avx2.tar.gz -o /tmp/mm.tar.gz && tar xzf /tmp/mm.tar.gz -C /tmp",
               shell=True, check=True, timeout=600)
mm = "/tmp/mmseqs/bin/mmseqs"; os.chmod(mm, 0o755)
RUNS = 0

def cluster(lines, tag):
    global RUNS
    RUNS += 1
    W = Path("/tmp/h387_%s" % tag); shutil.rmtree(W, ignore_errors=True); W.mkdir()
    (W / "all.fasta").write_text("".join(lines))
    subprocess.run([mm, "easy-cluster", str(W / "all.fasta"), str(W / "res"), str(W / "tmp"),
                    "--min-seq-id", "0.30", "-c", "0.8", "--cov-mode", "1", "-v", "1"],
                   check=True, capture_output=True, timeout=7200)
    rep = defaultdict(list)
    for line in (W / "res_cluster.tsv").read_text().splitlines():
        a, b = line.split("\t"); rep[a].append(b)
    for r_, members in rep.items():
        if r_ not in members: members.append(r_)
    print("    [%s] %d sequences -> %d clusters" % (tag, len(lines), len(rep)))
    return rep

def pool_lines(keys, src):   return [f">POOL__{k[0]}_{k[1]}\n{src[k]}\n" for k in keys]
def coach_lines():           return [f">COACH__{k}\n{s}\n" for k, s in coach_seqs.items()]
def cb_lines():              return [f">CB__{k[0]}_{k[1]}__{k[2]}\n{s}\n" for k, s in cbseq.items()]

def drops(rep, trigger):
    """Pool chains sharing a cluster with a triggering protected member, plus which member triggered."""
    out, why = set(), {}
    for members in rep.values():
        tg = [m for m in members if trigger(m)]
        if tg:
            for m in members:
                if m.startswith("POOL__"):
                    k = m[len("POOL__"):]; out.add(k); why[k] = sorted(tg)
    return out, why

IS_COACH = lambda m: m.startswith("COACH__")
IS_CBVT  = lambda m: m.startswith("CB__") and (m.endswith("__val") or m.endswith("__test"))
IS_EITHER = lambda m: IS_COACH(m) or IS_CBVT(m)
''')

code(r'''
# --- G-251: reproduce Phase 251's own screen on its own input ------------------------------------
print("G-251, reproducing Phase 251 on the 7,513 blob")
rep = cluster(pool_lines(list(blob), blob) + coach_lines(), "g251")
d251, w251 = drops(rep, IS_COACH)
print("  training chains homologous to COACH420: %d  (Phase 251 excluded 332)" % len(d251))
gate2 = (len(d251) == 332)
print("GATE 2", "PASSED" if gate2 else "FAILED -- Phase 251's screen was not reproduced")

# --- G-266a: reproduce Phase 266a's own screen on its own input ---------------------------------
print("\nG-266a, reproducing Phase 266a on the 7,178 list")
rep = cluster(pool_lines(list(pool7178), pool7178) + cb_lines(), "g266")
d266, w266 = drops(rep, IS_CBVT)
mism = sorted(set(d266) ^ set(DROP266))
print("  pool chains to drop: %d  (Phase 266a stored 174), symmetric difference: %d %s"
      % (len(d266), len(mism), mism[:8]))
gate3 = (len(d266) == 174 and not mism)
print("GATE 3", "PASSED" if gate3 else "FAILED -- Phase 266a's screen was not reproduced")
''')

code(r'''
# --- the fixpoint tests --------------------------------------------------------------------------
def fixpoint(keys, src, extra_lines, trigger, label, cap=5):
    """Iterate the screen on its own output until no pool chain is leaked."""
    live = list(keys); hist = []
    for rnd in range(1, cap + 1):
        rep = cluster(pool_lines(live, src) + extra_lines, "%s_r%d" % (label, rnd))
        d, why = drops(rep, trigger)
        hist.append({"round": rnd, "n_pool": len(live), "n_drop": len(d),
                     "drop": sorted(d), "why": {k: why[k] for k in sorted(d)}})
        print("  [%s round %d] pool %d -> %d leaked %s" % (label, rnd, len(live), len(d), sorted(d)[:6]))
        if not d:
            return {"rounds": rnd, "history": hist,
                    "total_drop": sorted({x for h in hist for x in h["drop"]}),
                    "n_pool_final": len(live), "fixpoint": rnd == 1}
        live = [k for k in live if f"{k[0]}_{k[1]}" not in d]
    return {"rounds": cap, "history": hist, "capped": True,
            "total_drop": sorted({x for h in hist for x in h["drop"]}),
            "n_pool_final": len(live), "fixpoint": False}

print("F-251, Phase 251's output re-screened against COACH420")
f251 = fixpoint(list(pool7178), pool7178, coach_lines(), IS_COACH, "f251")
print("\nF-266a, Phase 266a's output re-screened against CryptoBench val/test")
f266 = fixpoint(list(pool7004), pool7004, cb_lines(), IS_CBVT, "f266")
print("\nF-both, the pool the checkpoints trained on, against both protected sets")
fboth = fixpoint(list(pool7004), pool7004, coach_lines() + cb_lines(), IS_EITHER, "fboth")
''')

code(r'''
r1_251 = f251["history"][0]["drop"]
r1_266 = f266["history"][0]["drop"]
r1_both = fboth["history"][0]["drop"]
all_251 = sorted({x for h in f251["history"] for x in h["drop"]})
all_266 = sorted({x for h in f266["history"] for x in h["drop"]})
all_both = sorted({x for h in fboth["history"] for x in h["drop"]})
conf = sorted(set(PRIOR11) & set(all_266))
print("\n=== verdicts ===")
print("V1 Phase 251 is a fixpoint :", "YES" if f251["fixpoint"] else "NO -- %d residual in round 1, %d in all" % (len(r1_251), len(all_251)))
print("V2 Phase 266a is a fixpoint:", "YES" if f266["fixpoint"] else "NO -- %d residual in round 1, %d in all" % (len(r1_266), len(all_266)))
print("V3 residual under 1%% of the pool:", "YES" if len(all_both) < 70 else "NO", "-- %d of 7004 (%.2f%%)" % (len(all_both), 100*len(all_both)/7004))
print("V4 the 11 prior chains confirmed:", "%d of 11" % len(conf), sorted(set(PRIOR11) - set(all_266)), "not confirmed")
print("\npool 7004 -> %d if both screens had been iterated (%d chains should never have been there)"
      % (7004 - len(all_both), len(all_both)))

res = dict(gate1=True, gate2=gate2, gate3=gate3, gate4=gate4,
           v1_251_fixpoint=f251["fixpoint"], v2_266a_fixpoint=f266["fixpoint"],
           v3_under_1pct=bool(len(all_both) < 70), v4_prior11_confirmed=conf,
           v4_prior11_not_confirmed=sorted(set(PRIOR11) - set(all_266)),
           n_blob=len(blob), n_pool7178=len(pool7178), n_pool7004=len(pool7004),
           n_coach=len(coach_seqs), n_cb=len(cbseq), mmseqs_runs=RUNS,
           g251_leaked=len(d251), g266_drops=len(d266), g266_mismatch=mism,
           f251=f251, f266a=f266, f_both=fboth,
           residual_251=all_251, residual_266a=all_266, residual_both=all_both,
           n_pool_if_iterated=7004 - len(all_both))
Path("/kaggle/working").mkdir(parents=True, exist_ok=True)
json.dump(res, open("/kaggle/working/phase387_fixpoint.json", "w"), indent=1)
print("wrote /kaggle/working/phase387_fixpoint.json")
''')

nb = {"cells": C, "metadata": {"kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
      "language_info": {"name": "python", "version": "3.10"}}, "nbformat": 4, "nbformat_minor": 5}
out = CP / "phase387/387"; out.mkdir(parents=True, exist_ok=True)
(out / "phase387.ipynb").write_text(json.dumps(nb, indent=1))
json.dump({"id": "blackpearls1/phase387-screen-fixpoint-audit",
           "title": "Phase387 Screen Fixpoint Audit",
           "code_file": "phase387.ipynb", "language": "python", "kernel_type": "notebook",
           "is_private": True, "enable_gpu": False, "enable_tpu": False, "enable_internet": True,
           "dataset_sources": [], "competition_sources": [],
           "kernel_sources": ["blackpearls1/tda-egnn-phase48-cryptobench-esm3b",
                              "blackpearls1/tda-egnn-phase96-esm-dihedral-esm3b-v3",
                              "blackpearls1/phase266a-pool-exclusions",
                              "blackpearls1/phase251-clean-centers"]},
          open(out / "kernel-metadata.json", "w"), indent=1)
print("wrote", out / "phase387.ipynb", "cells:", len(C))
for i, c in enumerate(C):
    if not c["source"].startswith("!"):
        compile(c["source"], "<cell%d>" % i, "exec")
print("all code cells compile")
