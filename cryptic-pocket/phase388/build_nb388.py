#!/usr/bin/env python3
"""Phase 388: screen HOLO4K against the modern 7,004-chain pool and the CryptoBench-train finetune set.

HOLO4K has been screened before -- Phase 15 on the benchmark side and Phase 24 on the training side,
both at these exact settings -- but only ever against the Phase 10 pool of ~2,056 chains, and Phase 24
only against a 1,000-structure sample. The pool the shipped checkpoints use has never been compared to
HOLO4K in any direction, and no holo4k_leak artifact exists anywhere in the repository.

  R   pool7004 + extra335 + CBTRAIN + CBTEST + CSB   -> must reproduce Phase 374's flags chain for chain
  C   blob7513 + COACH420                            -> must reproduce Phase 251's 332 leaked chains
  H   pool7004 + CBTRAIN + HOLO4K (all 4,009)        -> the screen, iterated to a verified fixpoint
  B   the same clustering, read the other way        -> which HOLO4K chains/structures are leaked

Pre-registered in prereg388.md, including a correction to the claim that prompted the phase.
Nothing is retrained. CPU kernel.
usage: python3 build_nb388.py
"""
import json
from pathlib import Path

CP = Path(__file__).resolve().parents[1]
EX266 = json.load(open(CP / "phase266/results/phase266a_pool_exclusions.json"))
DROP266 = sorted("%s_%s" % (a, b) for a, b in EX266["drop"])
assert len(DROP266) == 174, len(DROP266)
F374 = json.load(open(CP / "phase374/out/phase374_homology.json"))
STORED = {"cbtest_leak": F374["cbtest_leak"], "csb_leak": F374["csb_leak"]}
assert sum(STORED["cbtest_leak"].values()) == 26 and sum(STORED["csb_leak"].values()) == 73
ENT = json.load(open(CP / "phase276/cryptic_benchmark.json"))
ENT = ENT if isinstance(ENT, list) else ENT.get("entries", ENT)
CSB_APO = sorted({(e["apo"].upper(), e["apo_chain"]) for e in ENT if e.get("label") == "cryptic"})
assert len(CSB_APO) == 98, len(CSB_APO)

C = []
code = lambda s: C.append({"cell_type": "code", "execution_count": None, "metadata": {}, "outputs": [], "source": s.strip("\n")})

code("!pip install -q torch-geometric==2.6.1 biopython")

code(r'''
import gzip, json, os, shutil, subprocess, time, urllib.request
from collections import defaultdict, Counter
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

# --- the pool at each stage, exactly as Phases 374/386/387 built it -------------------------------
pb = torch.load(locate("phase96_graphs_esm3b.pt"), map_location="cpu", weights_only=False)["dataset"]
blob = {(str(d.pdb_id), str(d.chain_id)): d.seq for d in pb}
del pb
_251 = torch.load(locate("phase251_clean_centers.pt"), map_location="cpu", weights_only=False)
ORDER = [(str(a), str(b)) for a, b in _251["order_keys"]]
_ex = json.load(open(locate("phase266a_pool_exclusions.json")))
drop174 = {(a, b) for a, b in _ex["drop"]}
pool7178 = {k: blob[k] for k in ORDER}
pool7004 = {k: blob[k] for k in ORDER if k not in drop174}
# Phase 374 defines EXTRA335 as what Phases 277c/372 screened, minus what the checkpoints saw:
# blob - the 174 Phase 266a drops - the 7,004. Not blob - 7,004, which is 509.
extra335 = {k: v for k, v in blob.items() if k not in drop174 and k not in pool7004}
print("blob %d | Phase 251 list %d | Phase 266a drops %d | pool %d | extra %d"
      % (len(blob), len(pool7178), len(drop174), len(pool7004), len(extra335)))

# --- GATE 1 --------------------------------------------------------------------------------------
assert len(pool7178) == 7178 and len(pool7004) == 7004
assert set(pool7178) - set(pool7004) == drop174
assert len(pool7004) + len(extra335) == 7339
gate1 = True
print("GATE 1 PASSED  7004 + %d = %d; Phase 251 stored n_train_excluded = %s"
      % (len(extra335), len(pool7004) + len(extra335), _251.get("n_train_excluded")))

# --- CryptoBench, every split -------------------------------------------------------------------
cb = torch.load(locate("phase48_cryptobench_graphs_esm3b.pt"), map_location="cpu", weights_only=False)["dataset"]
cbseq = {}
for d in cb:
    idx = d.x[:, :21].float().argmax(1); assert bool((d.x[:, :21].float().sum(1) == 1).all())
    cbseq[(str(d.pdb_id), str(d.chain_id), str(d.split))] = "".join(AA[i] for i in idx.tolist())
del cb
cbtrain = {(a, b): s for (a, b, sp), s in cbseq.items() if sp == "train"}
cbtest  = {(a, b): s for (a, b, sp), s in cbseq.items() if sp == "test"}
print("CryptoBench chains:", len(cbseq), dict(Counter(k[2] for k in cbseq)))
''')

code('DROP266 = json.loads(r"""%s""")\nSTORED = json.loads(r"""%s""")\nCSB_APO = [tuple(x) for x in json.loads(r"""%s""")]'
     % (json.dumps(DROP266), json.dumps(STORED), json.dumps(CSB_APO)))

code(r'''
# --- structure -> sequence, the way Phase 15, Phase 24 and Phase 374 all did it ------------------
AA3_TO_1 = {"ALA":"A","ARG":"R","ASN":"N","ASP":"D","CYS":"C","GLN":"Q","GLU":"E","GLY":"G",
            "HIS":"H","ILE":"I","LEU":"L","LYS":"K","MET":"M","PHE":"F","PRO":"P","SER":"S",
            "THR":"T","TRP":"W","TYR":"Y","VAL":"V","MSE":"M"}
from Bio.PDB import PDBParser, MMCIFParser
RAW = Path("/tmp/raw388"); RAW.mkdir(parents=True, exist_ok=True)

def fetch_rcsb(pid):
    for ext in ("pdb", "cif"):
        p = RAW / f"{pid}.{ext}.gz"
        if p.exists() and p.stat().st_size > 500: return p
    for ext in ("pdb", "cif"):
        try:
            with urllib.request.urlopen(f"https://files.rcsb.org/download/{pid}.{ext}.gz", timeout=60) as r:
                b = r.read()
            if len(b) > 500:
                p = RAW / f"{pid}.{ext}.gz"; p.write_bytes(b); return p
        except Exception: continue
    return None

def model_of(pid, path):
    parser = MMCIFParser(QUIET=True) if ".cif" in path.name else PDBParser(QUIET=True, PERMISSIVE=True)
    with gzip.open(path, "rt") as fh:
        return next(parser.get_structure(pid, fh).get_models())

def seq_of(chain, minlen=10):
    res = [r for r in chain if r.get_resname().strip().upper() in AA3_TO_1 and "CA" in r]
    if len(res) < minlen: return None
    return "".join(AA3_TO_1.get(r.get_resname().strip().upper(), "X") for r in res)

def parse_ds(url):
    lines = urllib.request.urlopen(url, timeout=120).read().decode().splitlines()
    out = []
    for ln in lines:
        ln = ln.strip()
        if not ln or ln.startswith("#"): continue
        name = ln.split("/")[-1].replace(".pdb", "")
        out.append((name[:4].upper(), name[4:].upper() or None))
    return out
''')

code(r'''
# --- the benchmark cryptic apo chains, for the Phase 374 reproduction gate -----------------------
csb = {}
for pid, chain in CSB_APO:
    ok = fetch_rcsb(pid)
    if ok is None: print("  no structure for", pid); continue
    model = model_of(pid, ok)
    if chain not in model: print("  no chain", pid, chain); continue
    s = seq_of(model[chain], minlen=1)
    if s: csb[f"{pid}_{chain}"] = s
print("benchmark cryptic apo sequences:", len(csb), "of", len(CSB_APO))

# --- COACH420, from the source Phase 53/251/387 used --------------------------------------------
coach = parse_ds("https://raw.githubusercontent.com/rdk/p2rank-datasets/0236ecb38cbb60b89849a1ea36fbd9ee93f3e906/coach420.ds")
print("COACH420 entries:", len(coach))
t0 = time.time()
with ThreadPoolExecutor(max_workers=24) as ex:
    got = list(ex.map(lambda pc: (pc, fetch_rcsb(pc[0])), coach))
coach_seqs = {}
for (pid, ch), path in got:
    if path is None: continue
    try:
        model = model_of(pid, path)
        c = model[ch] if ch and ch in model else next(iter(model))
        s = seq_of(c, minlen=1)
        if s: coach_seqs[f"{pid}_{ch or 'A'}"] = s
    except Exception: continue
print("COACH420 sequences recovered: %d of %d  [%.1f min]" % (len(coach_seqs), len(coach), (time.time()-t0)/60))
''')

code(r'''
# --- HOLO4K: all 4,009 entries, every chain, no sample ------------------------------------------
holo_ds = parse_ds("https://raw.githubusercontent.com/rdk/p2rank-datasets/0236ecb38cbb60b89849a1ea36fbd9ee93f3e906/holo4k.ds")
holo_ids = sorted({pid for pid, _ in holo_ds})
print("HOLO4K entries in the .ds file: %d  (unique PDB ids: %d)" % (len(holo_ds), len(holo_ids)))

t0 = time.time()
with ThreadPoolExecutor(max_workers=24) as ex:
    paths = dict(zip(holo_ids, ex.map(fetch_rcsb, holo_ids)))
n_fetched = sum(1 for v in paths.values() if v is not None)
print("fetched %d of %d structures  [%.1f min]" % (n_fetched, len(holo_ids), (time.time()-t0)/60))

def chains_of(pid):
    p = paths.get(pid)
    if p is None: return {}
    try:
        model = model_of(pid, p)
    except Exception:
        return {}
    out = {}
    for ch in model:
        s = seq_of(ch, minlen=10)
        if s: out[str(ch.id)] = s
    return out

t0 = time.time()
with ThreadPoolExecutor(max_workers=8) as ex:
    per = dict(zip(holo_ids, ex.map(chains_of, holo_ids)))
holo_seqs, holo_struct_of = {}, {}
for pid, d in per.items():
    for cid, s in d.items():
        key = "%s_%s" % (pid, cid)
        holo_seqs[key] = s; holo_struct_of[key] = pid
n_struct_usable = sum(1 for d in per.values() if d)
print("HOLO4K: %d structures with at least one usable chain, %d chains total  [%.1f min]"
      % (n_struct_usable, len(holo_seqs), (time.time()-t0)/60))

# --- GATE 4 ---------------------------------------------------------------------------------------
gate4 = (n_fetched >= 0.95 * len(holo_ids)) and n_struct_usable > 0
print("GATE 4", "PASSED" if gate4 else "FAILED -- fetch recovery below 95%%",
      "(%.1f%% of entries fetched)" % (100.0 * n_fetched / len(holo_ids)))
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
    W = Path("/tmp/h388_%s" % tag); shutil.rmtree(W, ignore_errors=True); W.mkdir()
    (W / "all.fasta").write_text("".join(lines))
    subprocess.run([mm, "easy-cluster", str(W / "all.fasta"), str(W / "res"), str(W / "tmp"),
                    "--min-seq-id", "0.30", "-c", "0.8", "--cov-mode", "1", "-v", "1"],
                   check=True, capture_output=True, timeout=14400)
    rep = defaultdict(list)
    for line in (W / "res_cluster.tsv").read_text().splitlines():
        a, b = line.split("\t"); rep[a].append(b)
    for r_, members in rep.items():
        if r_ not in members: members.append(r_)
    print("    [%s] %d sequences -> %d clusters" % (tag, len(lines), len(rep)))
    shutil.rmtree(W, ignore_errors=True)
    return rep

def kl(keys, src, tag):      return [f">{tag}__{k[0]}_{k[1]}\n{src[k]}\n" for k in keys]
def sl(d, tag):              return [f">{tag}__{k}\n{s}\n" for k, s in d.items()]
def holo_lines():            return sl(holo_seqs, "HOLO")

def leaked_queries(rep, is_train, is_query):
    """Query members sharing a cluster with any training-side member, with every witness."""
    out = {}
    for members in rep.values():
        tr = [m for m in members if is_train(m)]
        if tr:
            for m in members:
                if is_query(m): out[m] = sorted(tr)
    return out

def drops(rep, is_query, drop_prefixes):
    """Training-side chains sharing a cluster with a query, with which query triggered."""
    out, why = {}, {}
    for members in rep.values():
        q = [m for m in members if is_query(m)]
        if q:
            for m in members:
                if m.startswith(drop_prefixes): out[m] = True; why[m] = sorted(q)[:5]
    return sorted(out), why

IS_HOLO  = lambda m: m.startswith("HOLO__")
IS_COACH = lambda m: m.startswith("COACH__")
IS_TRAIN = lambda m: m.startswith(("POOL__", "CBTRAIN__"))
''')

code(r'''
# --- R: reproduce Phase 374's flags chain for chain ----------------------------------------------
print("R, reproducing Phase 374")
repR = cluster(kl(list(pool7004), pool7004, "POOL7004") + kl(list(extra335), extra335, "EXTRA335")
               + kl(list(cbtrain), cbtrain, "CBTRAIN") + kl(list(cbtest), cbtest, "CBTEST")
               + sl(csb, "CSB"), "R")
# Phase 374's two readings, both gated. Reading (b) -- what the checkpoints actually saw -- counts
# only POOL7004 and CBTRAIN as training-side; reading (a) also counts the 335 never-trained-on
# chains, which is the error Phase 374 was built to diagnose. Version 1 of this kernel gated
# reading (a)'s output against reading (b)'s stored flags and failed; both are checked here.
def read(train_prefixes):
    lk = leaked_queries(repR, lambda m: m.startswith(train_prefixes),
                        lambda m: m.startswith(("CBTEST__", "CSB__")))
    return ({k[len("CBTEST__"):] for k in lk if k.startswith("CBTEST__")},
            {k[len("CSB__"):] for k in lk if k.startswith("CSB__")})

b_cbt, b_csb = read(("POOL7004__", "CBTRAIN__"))
a_cbt, a_csb = read(("POOL7004__", "EXTRA335__", "CBTRAIN__"))
exp_cbt = {k for k, v in STORED["cbtest_leak"].items() if v}
exp_csb = {k for k, v in STORED["csb_leak"].items() if v}
m_cbt, m_csb = sorted(b_cbt ^ exp_cbt), sorted(b_csb ^ exp_csb)
print("  reading (b) cbtest %d/%d leaked (Phase 374: %d), mismatches %d %s"
      % (len(b_cbt), len(STORED["cbtest_leak"]), len(exp_cbt), len(m_cbt), m_cbt[:6]))
print("  reading (b) csb    %d/%d leaked (Phase 374: %d), mismatches %d %s"
      % (len(b_csb), len(STORED["csb_leak"]), len(exp_csb), len(m_csb), m_csb[:6]))
print("  reading (a) cbtest %d (Phase 374 reading_a: 49) | csb %d (82)" % (len(a_cbt), len(a_csb)))
gate2 = (not m_cbt) and (not m_csb)
gate2a = (len(a_cbt) == 49 and len(a_csb) == 82)
print("GATE 2", "PASSED" if gate2 else "FAILED -- Phase 374's flags were not reproduced")
print("GATE 2a", "PASSED" if gate2a else "FAILED", "-- reading (a) against Phase 374's own reading_a")

# --- C: reproduce Phase 251's 332 ----------------------------------------------------------------
print("\nC, reproducing Phase 251 on the 7,513 blob")
repC = cluster(kl(list(blob), blob, "POOL") + sl(coach_seqs, "COACH"), "C")
dC, _ = drops(repC, IS_COACH, ("POOL__",))
print("  training chains homologous to COACH420: %d  (Phase 251 excluded 332)" % len(dC))
gate3 = (len(dC) == 332)
print("GATE 3", "PASSED" if gate3 else "FAILED -- Phase 251's screen was not reproduced")
del repC
''')

code(r'''
# --- H: the screen, iterated to a verified fixpoint ----------------------------------------------
PREREG_CAP = 6   # prereg388.md section 5: not converged within 6 rounds -> report a lower bound
def fixpoint(cap=16):
    live_p = list(pool7004); live_t = list(cbtrain); hist = []
    first_leak = None
    for rnd in range(1, cap + 1):
        rep = cluster(kl(live_p, pool7004, "POOL") + kl(live_t, cbtrain, "CBTRAIN") + holo_lines(),
                      "h_r%d" % rnd)
        if rnd == 1:
            first_leak = leaked_queries(rep, IS_TRAIN, IS_HOLO)
        d, why = drops(rep, IS_HOLO, ("POOL__", "CBTRAIN__"))
        dp = sorted(x[len("POOL__"):] for x in d if x.startswith("POOL__"))
        dt = sorted(x[len("CBTRAIN__"):] for x in d if x.startswith("CBTRAIN__"))
        still = len(leaked_queries(rep, IS_TRAIN, IS_HOLO))
        hist.append({"round": rnd, "n_pool": len(live_p), "n_train": len(live_t),
                     "n_drop_pool": len(dp), "n_drop_train": len(dt),
                     "drop_pool": dp, "drop_train": dt, "holo_chains_leaked": still,
                     "post_hoc": rnd > PREREG_CAP})
        print("  [H round %d%s] pool %d, finetune %d -> drop %d + %d; HOLO4K chains still leaked: %d"
              % (rnd, " POST-HOC" if rnd > PREREG_CAP else "", len(live_p), len(live_t), len(dp), len(dt), still))
        del rep
        if not dp and not dt:
            return {"rounds": rnd, "history": hist, "converged": True, "fixpoint": rnd == 1,
                    "converged_within_prereg_cap": rnd <= PREREG_CAP,
                    "n_pool_final": len(live_p), "n_train_final": len(live_t)}, first_leak
        live_p = [k for k in live_p if "%s_%s" % k not in set(dp)]
        live_t = [k for k in live_t if "%s_%s" % k not in set(dt)]
    return {"rounds": cap, "history": hist, "converged": False, "capped": True, "fixpoint": False,
            "converged_within_prereg_cap": False,
            "n_pool_final": len(live_p), "n_train_final": len(live_t)}, first_leak

print("\nH, screening the 7,004 pool and the 700-chain finetune set against all of HOLO4K")
fh, leakB = fixpoint()
''')

code(r'''
# --- readings ------------------------------------------------------------------------------------
all_p = sorted({x for h in fh["history"] for x in h["drop_pool"]})
all_t = sorted({x for h in fh["history"] for x in h["drop_train"]})
r1_p, r1_t = fh["history"][0]["drop_pool"], fh["history"][0]["drop_train"]

# reading B, from round 1 of the same clustering
leaked_chains = sorted(k[len("HOLO__"):] for k in leakB)
leaked_structs = sorted({k.rsplit("_", 1)[0] for k in leaked_chains})
via_train_only = sorted(k[len("HOLO__"):] for k, w in leakB.items()
                        if all(x.startswith("CBTRAIN__") for x in w))
n_holo_struct = len({holo_struct_of[k] for k in holo_seqs})

# V4, as worded in the pre-registration: the structures reading B calls leaked, against the
# structures every one of whose witnesses V2's removal list takes away.
removed = {"POOL__%s" % x for x in all_p} | {"CBTRAIN__%s" % x for x in all_t}
would_clear = {k.rsplit("_", 1)[0] for k, w in
               ((kk[len("HOLO__"):], vv) for kk, vv in leakB.items())
               if all(x in removed for x in w)}
v4_diff = sorted(set(leaked_structs) ^ would_clear)

print("\n=== verdicts ===")
print("V1 the 7,004 pool is clean w.r.t. HOLO4K:",
      "YES" if fh["fixpoint"] else "NO -- round 1 drops %d pool + %d finetune chains" % (len(r1_p), len(r1_t)))
pre_p = sorted({x for h in fh["history"] if h["round"] <= PREREG_CAP for x in h["drop_pool"]})
pre_t = sorted({x for h in fh["history"] if h["round"] <= PREREG_CAP for x in h["drop_train"]})
pre_done = fh["converged"] and fh["rounds"] <= PREREG_CAP
print("V2 as pre-registered (cap %d): %s -- >= %d pool + >= %d finetune chains"
      % (PREREG_CAP, "converged" if pre_done else "NOT converged, so a lower bound", len(pre_p), len(pre_t)))
print("V2 continued (post-hoc): %d rounds, %s -- %d pool + %d finetune chains in all; pool %d -> %d, finetune 700 -> %d"
      % (fh["rounds"], "converged" if fh["converged"] else "STILL CAPPED, a lower bound",
         len(all_p), len(all_t), 7004, 7004 - len(all_p), 700 - len(all_t)))
print("V3 HOLO4K leaked: %d of %d chains, %d of %d structures (%.1f%%); %d chains via finetune alone"
      % (len(leaked_chains), len(holo_seqs), len(leaked_structs), n_holo_struct,
         100.0 * len(leaked_structs) / max(n_holo_struct, 1), len(via_train_only)))
print("V4 every leaked structure is cleared by V2's list:", "YES" if not v4_diff else "NO -- %d differ" % len(v4_diff),
      "-- %d of %d structures cleared" % (len(would_clear), len(leaked_structs)))
print("\nverification: HOLO4K chains still leaked at the final round:",
      fh["history"][-1]["holo_chains_leaked"])

res = dict(gate1=gate1, gate2=gate2, gate2a=gate2a, gate3=gate3, gate4=gate4,
           prereg_cap=PREREG_CAP, v2_prereg=dict(n_drop_pool=len(pre_p), n_drop_train=len(pre_t), converged=pre_done),
           reading_a_cbtest=len(a_cbt), reading_a_csb=len(a_csb),
           v1_pool_clean=bool(fh["fixpoint"]), v2=dict(rounds=fh["rounds"], converged=fh["converged"],
           n_drop_pool=len(all_p), n_drop_train=len(all_t)),
           v3=dict(n_chains_leaked=len(leaked_chains), n_chains_total=len(holo_seqs),
                   n_structs_leaked=len(leaked_structs), n_structs_total=n_holo_struct,
                   n_via_finetune_only=len(via_train_only)),
           v4_struct_mismatch=v4_diff, n_structs_cleared=len(would_clear),
           n_blob=len(blob), n_pool7004=len(pool7004), n_extra335=len(extra335),
           n_cbtrain=len(cbtrain), n_cbtest=len(cbtest), n_csb=len(csb),
           n_coach=len(coach_seqs), n_holo_entries=len(holo_ds), n_holo_ids=len(holo_ids),
           n_holo_fetched=n_fetched, n_holo_struct_usable=n_struct_usable, n_holo_chains=len(holo_seqs),
           mmseqs_runs=RUNS, c_leaked=len(dC),
           r_cbtest_mismatch=m_cbt, r_csb_mismatch=m_csb,
           fixpoint=fh, drop_pool=all_p, drop_train=all_t,
           drop_pool_round1=r1_p, drop_train_round1=r1_t,
           holo_leaked_structs=leaked_structs, holo_via_finetune_only=via_train_only,
           witness={k[len("HOLO__"):]: v for k, v in sorted(leakB.items())},
           n_pool_if_screened=7004 - len(all_p), n_train_if_screened=700 - len(all_t))
Path("/kaggle/working").mkdir(parents=True, exist_ok=True)
json.dump(res, open("/kaggle/working/phase388_holo4k.json", "w"), indent=1)
print("wrote /kaggle/working/phase388_holo4k.json")
''')

nb = {"cells": C, "metadata": {"kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
      "language_info": {"name": "python", "version": "3.10"}}, "nbformat": 4, "nbformat_minor": 5}
out = CP / "phase388/388"; out.mkdir(parents=True, exist_ok=True)
(out / "phase388.ipynb").write_text(json.dumps(nb, indent=1))
json.dump({"id": "blackpearls1/phase388-holo4k-screen",
           "title": "Phase388 Holo4K Screen",
           "code_file": "phase388.ipynb", "language": "python", "kernel_type": "notebook",
           "is_private": True, "enable_gpu": False, "enable_tpu": False, "enable_internet": True,
           "dataset_sources": [], "competition_sources": [],
           "kernel_sources": ["blackpearls1/tda-egnn-phase48-cryptobench-esm3b",
                              "blackpearls1/tda-egnn-phase96-esm-dihedral-esm3b-v3",
                              "blackpearls1/phase266a-pool-exclusions",
                              "blackpearls1/phase251-clean-centers"]},
          open(out / "kernel-metadata.json", "w"), indent=1)
print("wrote", out / "phase388.ipynb", "cells:", len(C))
for i, c in enumerate(C):
    if not c["source"].startswith("!"):
        compile(c["source"], "<cell%d>" % i, "exec")
print("all code cells compile")
