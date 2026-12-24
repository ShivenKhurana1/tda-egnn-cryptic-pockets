#!/usr/bin/env python3
"""Phase 333b: the homology audit of the 65 strictly cryptic prospective chains, and screen 2 of the Phase 333 stage 3 pre-registration
(prereg333.md). CPU kernel, no model, no structure parsing: the apo chain sequences are carried in the notebook exactly as the featurizer
reads them (standard residue or MSE with an alpha carbon), so this kernel and Phase 333a are independent.
Pre-registered flags, Phase 313b's rule unchanged (MMseqs2 easy-search, sensitivity 7.5, e < 1e-3, no identity floor, per chain):
  pool_late  a hit to a Phase 266b pretraining-pool chain released on or after 2024-05-08, CryptoBench's newest entry. A chain with this
             flag is not prospective and leaves the primary set.
  pool_any   a hit to any pretraining-pool chain. Older pool chains carry only pre-cutoff knowledge, which a prospective test may use.
  cb_any     a hit to any CryptoBench chain, any split, with the best identity recorded.
Also reported, not part of the pre-registration: the project's standard 30% identity, 80% coverage easy-cluster leak test against the
pretraining pool and the CryptoBench train split (Phases 265, 266a and 277c), so this set's homology accounting is directly comparable to
the existing evaluation sets, and the Phase 326 homolog effect can be read against it.
The pretraining pool is Phase 313b's: the Phase 251 clean centres, minus the Phase 266a exclusions, intersected with the chains that have
a sequence in the Phase 96 blob. Output phase333b_homology.json. usage: build_nb333b.py <output_root>"""
import json, sys
from pathlib import Path
ROOT_OUT = Path(sys.argv[1]).resolve(); SLUG = "333b"
HERE = Path(__file__).resolve().parent
SEQ = json.loads(Path(sys.argv[2] if len(sys.argv) > 2 else HERE / "seq333.json").read_text())   # written by seq333.py
M = {f"{m['apo']}_{m['apo_chain']}": m for m in json.load(open(HERE / "final333_strict.json"))}
assert set(SEQ) == set(M) and len(SEQ) == 65, (len(SEQ), len(M))
assert all(s and set(s) <= set("ACDEFGHIKLMNPQRSTVWYX") for s in SEQ.values())

C = []
md = lambda s: C.append({"cell_type": "markdown", "metadata": {}, "source": s.strip("\n")})
code = lambda s: C.append({"cell_type": "code", "execution_count": None, "metadata": {}, "outputs": [], "source": s.strip("\n")})

md('''
# Phase 333b - homology audit of the 65 prospective chains, and pre-registered screen 2

Two questions, both answered without a model. First, the pre-registered one: does any of these chains have a homolog among the
pretraining-pool chains released on or after 2024-05-08? Those are the only training structures newer than CryptoBench, so a hit there is
the one way a site in this set could have been seen already, and such a chain leaves the primary set. Second, the descriptive one: at the
project's standard 30% identity and 80% coverage, how many of these chains have a homolog anywhere in training? Phase 326 measured 0.875
against 0.760 on exactly that split, so this number says which end of that range to expect.
''')
md("## Cell 1 - Install")
code("!pip install -q torch-geometric==2.6.1")
md("## Cell 2 - The 65 query sequences, as the featurizer reads them")
code("QUERIES_JSON = %s" % repr(json.dumps(SEQ)))
code("MANIFEST_JSON = %s" % repr(json.dumps({k: {f: v[f] for f in ("accession", "holo", "holo_date", "apo_date", "ligand",
                                                                   "ambiguous_ligand", "n_site_residues")} for k, v in M.items()})))
md("## Cell 3 - Training sequences: the CryptoBench chains and the pretraining pool as actually used")
code(r'''
import json, os, shutil, subprocess, time, urllib.request
from collections import defaultdict
from pathlib import Path
import numpy as np
import torch

WORK = Path("/kaggle/working")
def locate(f):
    c = []
    for r in (Path("/kaggle/input"), Path("/kaggle/working"), Path(".")):
        if r.exists(): c.extend(r.rglob(f))
    if not c: raise FileNotFoundError(f)
    return max(c, key=lambda p: p.stat().st_size)

AA_ALPHABET = "ACDEFGHIKLMNPQRSTVWYX"
Q = json.loads(QUERIES_JSON); MAN = json.loads(MANIFEST_JSON)
assert len(Q) == 65 and set(Q) == set(MAN)
print(f"queries {len(Q)} chains, {sum(len(s) for s in Q.values()):,} residues; "
      f"holo dates {min(m['holo_date'] for m in MAN.values())} .. {max(m['holo_date'] for m in MAN.values())}")

# CryptoBench: every chain in the Phase 48 blob, any split, decoded from the one-hot block (Phase 265's method)
cb = torch.load(locate("phase48_cryptobench_graphs_esm3b.pt"), map_location="cpu", weights_only=False)["dataset"]
def cb_seq(d):
    idx = d.x[:, :21].float().argmax(1); assert bool((d.x[:, :21].float().sum(1) == 1).all())
    return "".join(AA_ALPHABET[i] for i in idx.tolist())
CBSEQ = {f"{str(d.pdb_id).lower()}_{d.chain_id}": cb_seq(d) for d in cb}
CBSPLIT = {f"{str(d.pdb_id).lower()}_{d.chain_id}": str(d.split) for d in cb}
del cb
print(f"CryptoBench chains {len(CBSEQ)} ({ {s: sum(v == s for v in CBSPLIT.values()) for s in ('train', 'val', 'test')} })")

# pretraining pool, Phase 313b's definition: Phase 251 clean centres minus the Phase 266a exclusions
clean = torch.load(locate("phase251_clean_centers.pt"), map_location="cpu", weights_only=False)
drop = {(a, b) for a, b in json.load(open(locate("phase266a_pool_exclusions.json")))["drop"]}
pkeys = {(str(k[0]), str(k[1])) for k in clean["order_keys"]} - drop; del clean
blob96 = torch.load(locate("phase96_graphs_esm3b.pt"), map_location="cpu", weights_only=False)["dataset"]
POOL = {f"{d.pdb_id}_{d.chain_id}": str(d.seq) for d in blob96 if (str(d.pdb_id), str(d.chain_id)) in pkeys}
del blob96
import gc; gc.collect()
print(f"pretraining pool chains with a sequence: {len(POOL)} of {len(pkeys)} clean centres after the Phase 266a exclusions "
      f"({len(drop)} dropped)")
''')
md("## Cell 4 - MMseqs2 easy-search (Phase 313b settings) and the pre-registered flags")
code(r'''
MMD = Path("/tmp/mm"); MMD.mkdir(exist_ok=True)
subprocess.run(f"curl -sL https://github.com/soedinglab/MMseqs2/releases/download/20-ae60e/mmseqs-linux-avx2.tar.gz -o {MMD}/m.tgz && tar xzf {MMD}/m.tgz -C {MMD}",
               shell=True, check=True, timeout=900)
MM = str(MMD / "mmseqs/bin/mmseqs"); os.chmod(MM, 0o755)
(MMD / "q.fa").write_text("".join(f">{k}\n{s}\n" for k, s in Q.items()))

def search(name, targets):
    (MMD / f"{name}.fa").write_text("".join(f">{k}\n{s}\n" for k, s in targets.items()))
    t0 = time.time()
    subprocess.run([MM, "easy-search", str(MMD / "q.fa"), str(MMD / f"{name}.fa"), str(MMD / f"{name}.m8"), str(MMD / f"tmp_{name}"),
                    "-s", "7.5", "-e", "1e-3", "--max-seqs", "300", "--threads", str(os.cpu_count()), "-v", "1"],
                   check=True, timeout=7200)
    H = {}
    for l in open(MMD / f"{name}.m8"):
        f_ = l.split("\t"); H.setdefault(f_[0], []).append((f_[1], float(f_[2])))
    print(f"easy-search vs {name}: {len(H)}/{len(Q)} queries with a hit, {sum(len(v) for v in H.values())} hits "
          f"[{time.time()-t0:.0f}s]")
    return H

H_pool, H_cb = search("pool", POOL), search("cb", CBSEQ)

# release dates of the pool entries that were hit, so "released on or after 2024-05-08" can be evaluated
hit_ids = sorted({t.split("_")[0].upper() for hs in H_pool.values() for t, _ in hs})
REL = {}
for j in range(0, len(hit_ids), 300):
    q = '{entries(entry_ids:%s){rcsb_id rcsb_accession_info{initial_release_date}}}' % json.dumps(hit_ids[j:j + 300])
    req = urllib.request.Request("https://data.rcsb.org/graphql", data=json.dumps({"query": q}).encode(),
                                 headers={"Content-Type": "application/json", "User-Agent": "phase333b; python-urllib"})
    r = json.loads(urllib.request.urlopen(req, timeout=180).read())
    for e in r["data"]["entries"]: REL[e["rcsb_id"]] = e["rcsb_accession_info"]["initial_release_date"][:10]
assert len(REL) == len(hit_ids), (len(REL), len(hit_ids))
CUTOFF = "2024-05-08"
late = lambda t: REL[t.split("_")[0].upper()] >= CUTOFF
print(f"pool entries hit {len(hit_ids)}; released on or after {CUTOFF}: {sum(late(t) for t in hit_ids)}")

TIER = {}
for k in Q:
    hp, hc = H_pool.get(k, []), H_cb.get(k, [])
    TIER[k] = dict(pool_late=any(late(t) for t, _ in hp), pool_any=bool(hp), cb_any=bool(hc),
                   pool_late_hits=sorted({t for t, _ in hp if late(t)})[:10],
                   pool_best_ident=max([f for _, f in hp], default=0.0),
                   cb_best_ident=max([f for _, f in hc], default=0.0),
                   cb_best_hit=max(hc, key=lambda x: x[1])[0] if hc else None,
                   cb_best_split=CBSPLIT.get(max(hc, key=lambda x: x[1])[0]) if hc else None,
                   n_pool_hits=len(hp), n_cb_hits=len(hc))
print(f"pool_late {sum(t['pool_late'] for t in TIER.values())}, pool_any {sum(t['pool_any'] for t in TIER.values())}, "
      f"cb_any {sum(t['cb_any'] for t in TIER.values())} of {len(Q)}")
''')
md("## Cell 5 - The project's standard 30% identity, 80% coverage leak test (Phases 265, 266a, 277c), reported not pre-registered")
code(r'''
W = Path("/tmp/hom"); shutil.rmtree(W, ignore_errors=True); W.mkdir()
lines = [f">POOL__{k}\n{s}\n" for k, s in POOL.items()]
lines += [f">CBTRAIN__{k}\n{s}\n" for k, s in CBSEQ.items() if CBSPLIT[k] == "train"]
lines += [f">P333__{k}\n{s}\n" for k, s in Q.items()]
(W / "all.fasta").write_text("".join(lines))
t0 = time.time()
subprocess.run([MM, "easy-cluster", str(W / "all.fasta"), str(W / "res"), str(W / "tmp"),
                "--min-seq-id", "0.30", "-c", "0.8", "--cov-mode", "1", "-v", "1"], check=True, capture_output=True, timeout=7200)
rep = defaultdict(list)
for line in (W / "res_cluster.tsv").read_text().splitlines():
    a, b = line.split("\t"); rep[a].append(b)
for r_, members in rep.items():
    if r_ not in members: members.append(r_)
leaked = set()
for members in rep.values():
    if any(m.startswith(("POOL__", "CBTRAIN__")) for m in members):
        leaked.update(m for m in members if m.startswith("P333__"))
LEAK = {k: (f"P333__{k}" in leaked) for k in Q}
print(f"30% identity leak test [{time.time()-t0:.0f}s]: {sum(LEAK.values())}/{len(LEAK)} of the 65 share a cluster with the "
      f"pretraining pool or the CryptoBench train split")
print("  for comparison, Phase 277c measured this on the earlier external sets, and Phase 326 measured per-protein scores of "
      "0.875 with a training homolog against 0.760 without")
''')
md("## Cell 6 - Freeze the primary set and save")
code(r'''
primary = sorted(k for k in Q if not TIER[k]["pool_late"])
out = dict(cutoff=CUTOFF, n_queries=len(Q), tier=TIER, leak30=LEAK,
           n_pool=len(POOL), n_cb=len(CBSEQ), primary=primary,
           rule=("MMseqs2 easy-search, sensitivity 7.5, e < 1e-3, no identity floor; pool_late means a hit to a pretraining-pool chain "
                 f"released on or after {CUTOFF}; Phase 313b's rule unchanged"),
           leak30_rule="MMseqs2 easy-cluster, min-seq-id 0.30, -c 0.8, --cov-mode 1, against the pool and the CryptoBench train split")
json.dump(out, open(WORK / "phase333b_homology.json", "w"), indent=1)
print(f"PRE-REGISTERED SCREEN 2: primary set = {len(primary)} of {len(Q)} chains "
      f"({len(Q) - len(primary)} excluded for a post-{CUTOFF} pretraining-pool homolog)")
for k in sorted(Q):
    t = TIER[k]
    print(f"  {k:9s} {MAN[k]['accession']:11s} holo {MAN[k]['holo_date']} | pool {t['n_pool_hits']:3d} hits "
          f"(best ident {t['pool_best_ident']:.2f}){' LATE' if t['pool_late'] else '':5s} | cb {t['n_cb_hits']:3d} hits "
          f"(best {t['cb_best_ident']:.2f} {str(t['cb_best_split']):5s}) | leak30 {int(LEAK[k])}"
          f"{'' if not t['pool_late'] else '  [EXCLUDED FROM PRIMARY]'}")
print("saved -> phase333b_homology.json")
''')
nb = {"cells": C, "metadata": {"kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
      "language_info": {"name": "python", "version": "3.11"}}, "nbformat": 4, "nbformat_minor": 5}
d = ROOT_OUT / SLUG; d.mkdir(parents=True, exist_ok=True)
o = d / "phase333b_homology.ipynb"; o.write_text(json.dumps(nb, indent=1) + "\n")
(d / "kernel-metadata.json").write_text(json.dumps({
    "id": "blackpearls1/phase333b-prospective-homology", "title": "Phase333b Prospective Homology",
    "code_file": o.name, "language": "python", "kernel_type": "notebook", "is_private": True,
    "enable_gpu": False, "enable_tpu": False, "enable_internet": True, "dataset_sources": [], "competition_sources": [],
    "kernel_sources": ["blackpearls1/tda-egnn-phase48-cryptobench-esm3b", "blackpearls1/tda-egnn-phase96-esm-dihedral-esm3b-v3",
                       "blackpearls1/phase251-clean-centers", "blackpearls1/phase266a-pool-exclusions"]}, indent=2) + "\n")
print("wrote", o)
