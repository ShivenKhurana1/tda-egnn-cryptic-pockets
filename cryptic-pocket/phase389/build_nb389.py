#!/usr/bin/env python3
"""Phase 389: produce the COACH420 leak flags this repository has never had.

Phase 387 found that COACH420 is the one reported benchmark whose figures cannot be corrected --
no artifact records which of its 420 entries have a training-side homolog. Phase 254 scored all 420
with checkpoints trained on Phase 251's 7,178-chain clean list, and Phase 387 showed that list is not
a fixpoint, so some entries are leaked against the very pool meant to be clean for them.

  P   blob7513 + CryptoBench(all) + COACH420   -> the flags, read four ways by training side
  R   pool7004 + extra335 + CBTRAIN + CBTEST + CSB -> must reproduce Phase 374's flags, both readings

Pre-registered in prereg389.md. Nothing is retrained, nothing is iterated: these are flags against
each pool as it actually is. CPU kernel.
usage: python3 build_nb389.py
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
# Phase 387's recorded COACH420 residual in Phase 251's own output, for V4
RES251 = sorted(json.load(open(CP / "phase387/out/phase387_fixpoint.json"))["residual_251"])
assert len(RES251) == 50, len(RES251)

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

pb = torch.load(locate("phase96_graphs_esm3b.pt"), map_location="cpu", weights_only=False)["dataset"]
blob = {(str(d.pdb_id), str(d.chain_id)): d.seq for d in pb}
del pb
_251 = torch.load(locate("phase251_clean_centers.pt"), map_location="cpu", weights_only=False)
ORDER = [(str(a), str(b)) for a, b in _251["order_keys"]]
_ex = json.load(open(locate("phase266a_pool_exclusions.json")))
drop174 = {(a, b) for a, b in _ex["drop"]}
pool7178 = {k: blob[k] for k in ORDER}
pool7004 = {k: blob[k] for k in ORDER if k not in drop174}
extra335 = {k: v for k, v in blob.items() if k not in drop174 and k not in pool7004}
print("blob %d | Phase 251 list %d | Phase 266a drops %d | pool %d | extra %d"
      % (len(blob), len(pool7178), len(drop174), len(pool7004), len(extra335)))

assert len(pool7178) == 7178 and len(pool7004) == 7004
assert set(pool7178) - set(pool7004) == drop174
assert len(pool7004) + len(extra335) == 7339
gate1 = True
print("GATE 1 PASSED  7004 + %d = 7339; Phase 251 stored n_train_excluded = %s"
      % (len(extra335), _251.get("n_train_excluded")))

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

code('DROP266 = json.loads(r"""%s""")\nSTORED = json.loads(r"""%s""")\nCSB_APO = [tuple(x) for x in json.loads(r"""%s""")]\nRES251 = json.loads(r"""%s""")'
     % (json.dumps(DROP266), json.dumps(STORED), json.dumps(CSB_APO), json.dumps(RES251)))

code(r'''
AA3_TO_1 = {"ALA":"A","ARG":"R","ASN":"N","ASP":"D","CYS":"C","GLN":"Q","GLU":"E","GLY":"G",
            "HIS":"H","ILE":"I","LEU":"L","LYS":"K","MET":"M","PHE":"F","PRO":"P","SER":"S",
            "THR":"T","TRP":"W","TYR":"Y","VAL":"V","MSE":"M"}
from Bio.PDB import PDBParser, MMCIFParser
RAW = Path("/tmp/raw389"); RAW.mkdir(parents=True, exist_ok=True)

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

def seq_of(chain, minlen=1):
    res = [r for r in chain if r.get_resname().strip().upper() in AA3_TO_1 and "CA" in r]
    if len(res) < minlen: return None
    return "".join(AA3_TO_1.get(r.get_resname().strip().upper(), "X") for r in res)

# --- COACH420: the .ds names carry an explicit chain letter, so keys are unambiguous -------------
raw = urllib.request.urlopen("https://raw.githubusercontent.com/rdk/p2rank-datasets/0236ecb38cbb60b89849a1ea36fbd9ee93f3e906/coach420.ds",
                             timeout=120).read().decode().splitlines()
coach = []
for ln in raw:
    ln = ln.strip()
    if not ln or ln.startswith("#"): continue
    name = ln.split("/")[-1].replace(".pdb", "")
    coach.append((name[:4].upper(), name[4:] or None))
print("COACH420 entries: %d | unique PDB ids: %d | entries with no chain letter: %d"
      % (len(coach), len({p for p, _ in coach}), sum(1 for _, c in coach if c is None)))

t0 = time.time()
with ThreadPoolExecutor(max_workers=24) as ex:
    got = list(ex.map(lambda pc: (pc, fetch_rcsb(pc[0])), coach))
coach_seqs, missing_chain = {}, []
for (pid, ch), path in got:
    if path is None: continue
    try:
        model = model_of(pid, path)
    except Exception:
        continue
    c = None
    if ch is not None:
        for cand in (ch, ch.upper(), ch.lower()):
            if cand in model: c = model[cand]; break
    if c is None:
        missing_chain.append("%s_%s" % (pid, ch)); c = next(iter(model))
    s = seq_of(c)
    if s: coach_seqs["%s_%s" % (pid, ch if ch else c.id)] = s
print("COACH420 sequences recovered: %d of %d  [%.1f min]; named chain absent for %d"
      % (len(coach_seqs), len(coach), (time.time() - t0) / 60, len(missing_chain)))

gate4 = (len(coach_seqs) == 420) and all("_" in k and k.split("_", 1)[1] for k in coach_seqs)
print("GATE 4", "PASSED" if gate4 else "FAILED",
      "-- 420 of 420 recovered and every key carries a chain letter")
''')

code(r'''
csb = {}
for pid, chain in CSB_APO:
    ok = fetch_rcsb(pid)
    if ok is None: print("  no structure for", pid); continue
    model = model_of(pid, ok)
    if chain not in model: print("  no chain", pid, chain); continue
    s = seq_of(model[chain])
    if s: csb[f"{pid}_{chain}"] = s
print("benchmark cryptic apo sequences:", len(csb), "of", len(CSB_APO))

subprocess.run("curl -sL https://github.com/soedinglab/MMseqs2/releases/download/20-ae60e/mmseqs-linux-avx2.tar.gz -o /tmp/mm.tar.gz && tar xzf /tmp/mm.tar.gz -C /tmp",
               shell=True, check=True, timeout=600)
mm = "/tmp/mmseqs/bin/mmseqs"; os.chmod(mm, 0o755)
RUNS = 0

def cluster(lines, tag):
    global RUNS
    RUNS += 1
    W = Path("/tmp/h389_%s" % tag); shutil.rmtree(W, ignore_errors=True); W.mkdir()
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

def kl(keys, src, tag): return [f">{tag}__{k[0]}_{k[1]}\n{src[k]}\n" for k in keys]
def sl(d, tag):         return [f">{tag}__{k}\n{s}\n" for k, s in d.items()]

def leaked_queries(rep, is_train, is_query):
    out = {}
    for members in rep.values():
        tr = [m for m in members if is_train(m)]
        if tr:
            for m in members:
                if is_query(m): out[m] = sorted(tr)
    return out
''')

code(r'''
# --- R: the Phase 374 reproduction, both readings -------------------------------------------------
print("R, reproducing Phase 374")
repR = cluster(kl(list(pool7004), pool7004, "POOL7004") + kl(list(extra335), extra335, "EXTRA335")
               + kl(list(cbtrain), cbtrain, "CBTRAIN") + kl(list(cbtest), cbtest, "CBTEST")
               + sl(csb, "CSB"), "R")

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
print("  reading (b) cbtest %d (Phase 374: %d), mismatches %d %s | csb %d (%d), mismatches %d %s"
      % (len(b_cbt), len(exp_cbt), len(m_cbt), m_cbt[:4], len(b_csb), len(exp_csb), len(m_csb), m_csb[:4]))
print("  reading (a) cbtest %d (Phase 374 reading_a: 49) | csb %d (82)" % (len(a_cbt), len(a_csb)))
gate3 = (not m_cbt) and (not m_csb) and len(a_cbt) == 49 and len(a_csb) == 82
print("GATE 3", "PASSED" if gate3 else "FAILED -- Phase 374's flags were not reproduced")
del repR
''')

code(r'''
# --- the flag clusterings: one per training side, each holding that side and COACH420 only ------
# A flag answers "does this COACH420 entry have a >=30%-identity homolog in training set X". Phase 387
# showed easy-cluster membership is not invariant to what else is in the input, so each training side
# gets its own clustering containing exactly that side plus COACH420 -- the way Phase 251 ran its own
# screen -- rather than one pooled clustering read four ways. The blob clustering doubles as GATE 2.
IS_COACH = lambda m: m.startswith("COACH__")

SIDES = [("blob_leak", "BLOB", blob, list(blob)),
         ("pool7178_leak", "P7178", pool7178, list(pool7178)),
         ("pool7004_leak", "P7004", pool7004, list(pool7004)),
         ("cbtrain_leak", "CBTRAIN", cbtrain, list(cbtrain))]

flags, witness, train_side = {}, {}, {}
for name, tag, src, keys in SIDES:
    print("\n%s, %d training chains + %d COACH420 entries" % (name, len(keys), len(coach_seqs)))
    rep = cluster(kl(keys, src, tag) + sl(coach_seqs, "COACH"), name)
    lk = leaked_queries(rep, lambda m, t=tag: m.startswith(t + "__"), IS_COACH)
    hit = {k[len("COACH__"):] for k in lk}
    flags[name] = {k: (k in hit) for k in sorted(coach_seqs)}
    witness[name] = {k[len("COACH__"):]: v for k, v in sorted(lk.items())}
    # the same clustering read the other way: training chains homologous to COACH420
    th = set()
    for members in rep.values():
        if any(IS_COACH(m) for m in members):
            for m in members:
                if m.startswith(tag + "__"): th.add(m[len(tag) + 2:])
    train_side[name] = sorted(th)
    print("  %d of %d COACH420 entries leaked (%.1f%%); %d training chains homologous to COACH420"
          % (len(hit), len(coach_seqs), 100.0 * len(hit) / len(coach_seqs), len(th)))
    del rep

# --- GATE 2: the blob clustering, read on the training side, is Phase 251's own screen -----------
n332 = len(train_side["blob_leak"])
print("\n  blob chains homologous to COACH420: %d  (Phase 251 excluded 332)" % n332)
gate2 = (n332 == 332)
print("GATE 2", "PASSED" if gate2 else "FAILED -- Phase 251's screen was not reproduced")

any_leak = {k for k in coach_seqs if any(flags[n][k] for n, _, _, _ in SIDES)}
none_leak = sorted(set(coach_seqs) - any_leak)
print("  entries with no homolog on any training side: %d of %d" % (len(none_leak), len(coach_seqs)))

# The clusterings are the expensive part; save the flags before computing anything derived from them,
# so a bug in V3 or V4 cannot cost them (the Phase 386 lesson about artifacts).
Path("/kaggle/working").mkdir(parents=True, exist_ok=True)
json.dump(dict(partial=True, **{k: v for k, v in flags.items()}),
          open("/kaggle/working/phase389_flags_partial.json", "w"), indent=1)
print("  wrote /kaggle/working/phase389_flags_partial.json")

# --- V3: direct inclusion, the 1QWY_A case -------------------------------------------------------
direct = {}
for name in witness:
    for q, ws in witness[name].items():
        pid = q.split("_")[0].upper()
        same = [w for w in ws if w.split("__", 1)[1].split("_")[0].upper() == pid]
        if same: direct.setdefault(q, {})[name] = sorted(same)
print("\nV3 COACH420 entries present in a training set as the same PDB entry: %d" % len(direct))
for q in sorted(direct)[:10]:
    print("   ", q, "->", json.dumps(direct[q])[:160])

# --- V4: does Phase 387's residual explain the 7,178 leak? ---------------------------------------
w78 = witness["pool7178_leak"]
wit_chains = sorted({w[len("P7178__"):] for ws in w78.values() for w in ws})
inside = sorted(set(wit_chains) & set(RES251))
outside = sorted(set(wit_chains) - set(RES251))
print("\nV4 witnesses of the 7,178 leak: %d chains; inside Phase 387's 50-chain residual: %d; outside: %d"
      % (len(wit_chains), len(inside), len(outside)))
print("   outside:", outside[:12])

print("\n=== verdicts ===")
n78 = sum(flags["pool7178_leak"].values())
print("V1 COACH420 entries leaked against the 7,178 pool Phase 254's checkpoints trained on: %d of 420 (%.1f%%)"
      % (n78, 100.0 * n78 / 420))
print("V2 blob %d | 7178 %d | 7004 %d | CBTRAIN %d | clean on every side %d"
      % (sum(flags["blob_leak"].values()), n78, sum(flags["pool7004_leak"].values()),
         sum(flags["cbtrain_leak"].values()), len(none_leak)))
print("V3 direct inclusion:", "NONE" if not direct else "%d entries" % len(direct))
print("V4 Phase 387's residual explains %d of %d witness chains" % (len(inside), len(wit_chains)))

res = dict(gate1=gate1, gate2=gate2, gate3=gate3, gate4=gate4,
           criterion="mmseqs2 easy-cluster --min-seq-id 0.30 -c 0.8 --cov-mode 1; a COACH420 entry is "
                     "flagged leaked for a training side if it shares a cluster with any member of it",
           n_coach=len(coach_seqs), n_blob=len(blob), n_pool7178=len(pool7178), n_pool7004=len(pool7004),
           n_cbtrain=len(cbtrain), n_cbtest=len(cbtest), n_csb=len(csb), mmseqs_runs=RUNS,
           coach_named_chain_absent=missing_chain,
           train_side_332=n332, train_side_chains=train_side,
           reading_b_cbtest=len(b_cbt), reading_b_csb=len(b_csb),
           reading_a_cbtest=len(a_cbt), reading_a_csb=len(a_csb),
           r_cbtest_mismatch=m_cbt, r_csb_mismatch=m_csb,
           clean_every_side=none_leak, direct_inclusion=direct,
           v4_witness_chains=wit_chains, v4_inside_res251=inside, v4_outside_res251=outside,
           **{k: v for k, v in flags.items()},
           **{"witness_" + k.replace("_leak", ""): v for k, v in witness.items()})
Path("/kaggle/working").mkdir(parents=True, exist_ok=True)
json.dump(res, open("/kaggle/working/phase389_coach420.json", "w"), indent=1)
print("wrote /kaggle/working/phase389_coach420.json")
''')

nb = {"cells": C, "metadata": {"kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
      "language_info": {"name": "python", "version": "3.10"}}, "nbformat": 4, "nbformat_minor": 5}
out = CP / "phase389/389"; out.mkdir(parents=True, exist_ok=True)
(out / "phase389.ipynb").write_text(json.dumps(nb, indent=1))
json.dump({"id": "blackpearls1/phase389-coach420-leak-flags",
           "title": "Phase389 Coach420 Leak Flags",
           "code_file": "phase389.ipynb", "language": "python", "kernel_type": "notebook",
           "is_private": True, "enable_gpu": False, "enable_tpu": False, "enable_internet": True,
           "dataset_sources": [], "competition_sources": [],
           "kernel_sources": ["blackpearls1/tda-egnn-phase48-cryptobench-esm3b",
                              "blackpearls1/tda-egnn-phase96-esm-dihedral-esm3b-v3",
                              "blackpearls1/phase266a-pool-exclusions",
                              "blackpearls1/phase251-clean-centers"]},
          open(out / "kernel-metadata.json", "w"), indent=1)
print("wrote", out / "phase389.ipynb", "cells:", len(C))
for i, c in enumerate(C):
    if not c["source"].startswith("!"):
        compile(c["source"], "<cell%d>" % i, "exec")
print("all code cells compile")
