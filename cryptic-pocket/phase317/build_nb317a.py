#!/usr/bin/env python3
"""Phase 317a: candidate chains for a bigger pretraining pool. The current pool (Phase 49) is one representative per 30%-identity
cluster of a random 60,000 of the RCSB entries passing its quality query; here the query runs over ALL entries released before
2024-05-08 (CryptoBench's newest entry, so the Phase 313 prospective set stays prospective), with resolution relaxed to 3.0 A and the
1,500-deposited-residue entry cap dropped (per-chain limits and ligand rules are unchanged; 2.5 A membership is saved for an ablation).
Clusters grow roughly with the square root of entries (Phase 49: 30,000 -> 60,000 entries gave 5,339 -> 7,513), so this is about the most
the PDB offers at this redundancy level.
Selection (sequence level, from the wwPDB seqres file): protein chains of those entries, 50-1500 residues, clustered together with every
Phase 96 pool chain (all 7,513), every CryptoBench chain (train, val, test) and the Phase 313 prospective chains (MMseqs2 easy-cluster,
30% identity, 80% coverage, cov-mode 1, as in Phase 49). Kept: clusters with no member from any of those three sets, and no member with
an MMseqs2 easy-search hit (sens 7.5, e < 1e-3) to a CryptoBench or prospective chain. New chains are therefore non-redundant with the old
pool at the old pool's own threshold and carry no homolog of any CryptoBench or prospective protein (stricter than the old pool, which was
cleaned against CryptoBench val/test only), so any Phase 317 gain cannot come from CV leakage.
Each kept cluster lists its members longest first (seqres length, then id); Phase 317b downloads them in that order and keeps the first
that passes Phase 49's structure predicates. CPU kernel.
usage: build_nb317a.py <output_root>"""
import json, sys
from pathlib import Path
ROOT_OUT = Path(sys.argv[1]).resolve(); SLUG = "317a"

CELLS = [
"# Phase 317a - candidate chains for a bigger pretraining pool (all RCSB entries before 2024-05-08, new 30% clusters only)\n",
"!pip install -q torch-geometric==2.6.1\n",
r'''import json, time, subprocess, os, gzip, urllib.request
from collections import defaultdict
from pathlib import Path
import numpy as np, torch
def locate(f):
    c = []
    for r in (Path("/kaggle/input"), Path("/kaggle/working"), Path(".")):
        if r.exists(): c.extend(r.rglob(f))
    if not c: raise FileNotFoundError(f)
    return max(c, key=lambda p: p.stat().st_size)
WORK = Path("/kaggle/working"); TMP = Path("/kaggle/tmp"); TMP.mkdir(exist_ok=True)
CUTOFF = "2024-05-08"
def query(extra, res=3.0):
    nodes = [
        {"type": "terminal", "service": "text", "parameters": {"attribute": "rcsb_entry_info.resolution_combined", "operator": "less_or_equal", "value": res}},
        {"type": "terminal", "service": "text", "parameters": {"attribute": "rcsb_entry_info.nonpolymer_entity_count", "operator": "greater_or_equal", "value": 1}},
        {"type": "terminal", "service": "text", "parameters": {"attribute": "rcsb_entry_info.polymer_entity_count_protein", "operator": "greater_or_equal", "value": 1}},
    ] + extra
    q = {"query": {"type": "group", "logical_operator": "and", "nodes": nodes}, "return_type": "entry",
         "request_options": {"return_all_hits": True, "results_content_type": ["experimental"]}}
    req = urllib.request.Request("https://search.rcsb.org/rcsbsearch/v2/query", data=json.dumps(q).encode(), headers={"Content-Type": "application/json"})
    return [h["identifier"] for h in json.load(urllib.request.urlopen(req, timeout=600))["result_set"]]
DATE = [{"type": "terminal", "service": "text", "parameters": {"attribute": "rcsb_accession_info.initial_release_date", "operator": "less", "value": CUTOFF}}]
n_all = len(query([]))
IDS = set(i.lower() for i in query(DATE)); HI = set(i.lower() for i in query(DATE, res=2.5))
print(f"entries (resolution <= 3.0 A, >= 1 ligand, no entry-size cap): {n_all:,} today, {len(IDS):,} released before {CUTOFF}, "
      f"{len(HI):,} of them at <= 2.5 A (Phase 49 sampled 60,000 at <= 2.5 A with <= 1,500 deposited residues)")
''',
r'''t = time.time()
subprocess.run(f"curl -sfL https://files.wwpdb.org/pub/pdb/derived_data/pdb_seqres.txt.gz -o {TMP}/seqres.gz", shell=True, check=True)
CAND = {}
with gzip.open(TMP / "seqres.gz", "rt") as fh:
    hdr = None
    for l in fh:
        if l.startswith(">"): hdr = l[1:].split(); continue
        if hdr is None: continue
        pid, ch = hdr[0].split("_", 1); s = l.strip(); h, hdr = hdr, None
        if pid.lower() in IDS and h[1] == "mol:protein" and 50 <= len(s) <= 1500: CAND[(pid.lower(), ch)] = s
U = defaultdict(list)
for k, s in CAND.items(): U[s].append(k)
print(f"protein chains 50-1500 aa in those entries: {len(CAND):,}; unique sequences {len(U):,} [{time.time()-t:.0f}s]")
b96 = torch.load(locate("phase96_graphs_esm3b.pt"), map_location="cpu", weights_only=False)
OLD = {f"{d.pdb_id}_{d.chain_id}": str(d.seq) for d in b96["dataset"]}; del b96
blob = torch.load(locate("phase48_cryptobench_graphs_esm3b.pt"), map_location="cpu", weights_only=False)
AAB = blob["aa_alphabet"]; onehot_seq = lambda d: "".join(AAB[j] for j in d.x[:, :21].argmax(1).tolist())
CB = {f"{d.pdb_id}_{d.chain_id}": onehot_seq(d) for d in blob["dataset"]}; del blob
PRO = {f"{d.cb_key}": onehot_seq(d) for d in torch.load(locate("phase313b_prospective_graphs.pt"), map_location="cpu", weights_only=False)["dataset"]}
import gc; gc.collect()
OLD_E = {k.split("_")[0].lower() for k in OLD}
print(f"old pool chains {len(OLD):,} ({len(OLD_E):,} entries, {sum(e in IDS for e in OLD_E):,} of them in the new entry set); CryptoBench {len(CB)}; prospective {len(PRO)}")
''',
r'''MMD = TMP / "mm"; MMD.mkdir(exist_ok=True)
subprocess.run(f"wget -q https://github.com/soedinglab/MMseqs2/releases/download/20-ae60e/mmseqs-linux-avx2.tar.gz -O {MMD}/m.tgz && tar xzf {MMD}/m.tgz -C {MMD}", shell=True, check=True)
MM = str(MMD / "mmseqs/bin/mmseqs"); TH = str(os.cpu_count())
UID = {s: f"N{i}" for i, s in enumerate(sorted(U))}; SEQ_OF = {v: k for k, v in UID.items()}
with open(MMD / "all.fa", "w") as f:
    for s, u in UID.items(): f.write(f">{u}\n{s}\n")
    for tag, D in (("OLD", OLD), ("CB", CB), ("PRO", PRO)):
        for k, s in D.items(): f.write(f">{tag}__{k}\n{s}\n")
t = time.time()
subprocess.run([MM, "easy-cluster", str(MMD / "all.fa"), str(MMD / "clu"), str(MMD / "tmpc"), "--min-seq-id", "0.30", "-c", "0.8", "--cov-mode", "1",
                "--threads", TH, "-v", "1"], check=True)
rep = defaultdict(list)
for l in open(MMD / "clu_cluster.tsv"):
    a, b = l.rstrip("\n").split("\t"); rep[a].append(b)
for r_, m in rep.items():
    if r_ not in m: m.append(r_)
covered = {"OLD": 0, "CB": 0, "PRO": 0}; NEW = []
for m in rep.values():
    tags = {x.split("__")[0] for x in m if "__" in x}
    for tg in tags: covered[tg] += 1
    if not tags: NEW.append(sorted(m))
print(f"clusters {len(rep):,} [{(time.time()-t)/60:.1f}m]; containing old-pool {covered['OLD']:,}, CryptoBench {covered['CB']:,}, prospective {covered['PRO']:,}; "
      f"new clusters {len(NEW):,} ({sum(map(len, NEW)):,} unique sequences)")
with open(MMD / "ref.fa", "w") as f:
    for tag, D in (("CB", CB), ("PRO", PRO)):
        for k, s in D.items(): f.write(f">{tag}__{k}\n{s}\n")
with open(MMD / "q.fa", "w") as f:
    for m in NEW:
        for u in m: f.write(f">{u}\n{SEQ_OF[u]}\n")
t = time.time()
subprocess.run([MM, "easy-search", str(MMD / "q.fa"), str(MMD / "ref.fa"), str(MMD / "hits.m8"), str(MMD / "tmps"), "-s", "7.5", "-e", "1e-3",
                "--max-seqs", "300", "--threads", TH, "-v", "1"], check=True)
HIT = {l.split("\t")[0] for l in open(MMD / "hits.m8")}
KEEP = [m for m in NEW if not any(u in HIT for u in m)]
print(f"e < 1e-3 hits to CryptoBench/prospective: {len(HIT):,} sequences; new clusters dropped {len(NEW) - len(KEEP):,}; kept {len(KEEP):,} [{(time.time()-t)/60:.1f}m]")
''',
r'''CL = []
for m in KEEP:
    chains = sorted(((len(SEQ_OF[u]), k) for u in m for k in U[SEQ_OF[u]]), key=lambda x: (-x[0], x[1]))
    CL.append([[k[0], k[1]] for _, k in chains])
CL.sort(key=lambda c: (c[0][0], c[0][1]))
sz = np.array([len(c) for c in CL]); ent = {c_[0] for c in CL for c_ in c}
first_len = np.array([len(CAND[tuple(c[0])]) for c in CL])
print(f"kept clusters {len(CL):,}: chains per cluster median {np.median(sz):.0f}, max {sz.max()}, singletons {(sz == 1).sum():,}; entries {len(ent):,}")
print(f"longest member seqres length: median {np.median(first_len):.0f}, <= 1000 for {(first_len <= 1000).mean():.1%}")
print(f"expected new pool chains if Phase 49's pass rate holds (7,513 reps from 60,000 sampled entries): see 317b; candidate clusters are {len(CL)/7004:.2f}x the current 7,004")
json.dump(dict(cutoff=CUTOFF, n_entries=len(IDS), n_entries_today=n_all, hires=sorted(HI), clusters=CL, seqres={f"{k[0]}_{k[1]}": CAND[k] for c in CL for k in map(tuple, c)}),
          gzip.open(WORK / "phase317a_candidates.json.gz", "wt"))
print("saved phase317a_candidates.json.gz")
''',
]
nb = {"cells": [{"cell_type": "markdown" if i == 0 else "code", "metadata": {}, "source": c, **({} if i == 0 else {"outputs": [], "execution_count": None})}
                for i, c in enumerate(CELLS)],
      "metadata": {"kernelspec": {"name": "python3", "display_name": "Python 3", "language": "python"}}, "nbformat": 4, "nbformat_minor": 5}
d = ROOT_OUT / SLUG; d.mkdir(parents=True, exist_ok=True)
o = d / "phase317a_pool_candidates.ipynb"; o.write_text(json.dumps(nb, indent=1) + "\n")
meta = dict(id="blackpearls1/phase317a-pool-candidates", title="Phase317a Pool Candidates", code_file=o.name, language="python", kernel_type="notebook",
            is_private=True, enable_gpu=False, enable_tpu=False, enable_internet=True, dataset_sources=[], competition_sources=[],
            kernel_sources=["blackpearls1/tda-egnn-phase96-esm-dihedral-esm3b-v3", "blackpearls1/tda-egnn-phase48-cryptobench-esm3b",
                            "blackpearls1/phase313b-prospective-graphs"])
(d / "kernel-metadata.json").write_text(json.dumps(meta, indent=2) + "\n"); print("wrote", o)
