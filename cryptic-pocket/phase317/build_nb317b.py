#!/usr/bin/env python3
"""Phase 317b: structures, labels and features for the Phase 317a candidate clusters, in the exact pool format (Phase 96 node layout
without the ESM block, Phase 251 true centres). Per cluster, members are tried longest first (at most MAX_TRY entries) and the first chain
passing Phase 49's predicates is kept (50-1000 observed residues, >= 3 residues within 4.5 A of a ligand of >= 6 heavy atoms or a
catalytic metal, buffer/additive list excluded), so each new cluster contributes one chain, like the old pool.
All featurisation code is spliced verbatim from the notebooks that built the pool: Phase 49 (parse, label, graph), Phase 96 (dihedrals),
Phase 51 (persistent-homology features, standardised with Phase 51's own mean/std and pruned columns) and Phase 53 (true centre).
Reproduction gate (chunk 0): the same code re-featurises 40 random old-pool chains and must match the stored Phase 96 blob (sequence,
labels, one-hot exactly; positions, dihedrals, topology to fp16 precision) and the Phase 251 centres, or the kernel stops.
CPU kernel, run as K chunks (cluster index mod K).
usage: build_nb317b.py <output_root> <chunk> <n_chunks>"""
import json, sys
from pathlib import Path
ROOT_OUT = Path(sys.argv[1]).resolve(); CHUNK, K = int(sys.argv[2]), int(sys.argv[3]); SLUG = f"317b{CHUNK}"
ARCH = Path(__file__).resolve().parents[2] / "archived scripts"
cell = lambda f, i: "".join(json.load(open(ARCH / f))["cells"][i]["source"])
def cut(s, a, b=None, incl_b=False):
    assert s.count(a) == 1, a; i = s.index(a)
    if b is None: return s[i:]
    assert s.count(b) >= 1, b; j = s.index(b, i)
    return s[i:j + (len(b) if incl_b else 0)]
c49_4, c49_10, c49_14 = (cell("phase49_scaleup3_ingestion.ipynb", i) for i in (4, 10, 14))
c96_6 = cell("phase96_esm_dihedral_esm3b_v3.ipynb", 6)
c51_6, c51_8 = (cell("phase51_topology_scale3.ipynb", i) for i in (6, 8))
c53_9 = cell("phase53_scaled3_coach420.ipynb", 9)
P49_CFG = cut(c49_4, "@dataclass", "CFG = Cfg()", incl_b=True)
P49_PARSE = cut(c49_10, "from Bio.PDB import MMCIFParser, PDBParser", "from joblib import")
P49_BUILD = cut(c49_14, "AA_ALPHABET = ", "t0 = time.time()")
P96_DIH = cut(c96_6, "def dihedrals_for", "from joblib import")
P51_AA3 = cut(c51_6, "AA3 = {", "}", incl_b=True)
P51_ATOMS = cut(c51_6, "def atoms_for", "\n\n\nt0 = time.time()")
P53_LIG = cut(c53_9, "def ligands_and_ca", "t0=time.time(); n_ok=0")
P53_CENTRE = cut(c53_9, "    offset = raw_ca.mean(axis=0)", "    n_ok += 1")
for s_ in (P49_PARSE, P49_BUILD, P96_DIH, P51_ATOMS, P53_LIG): assert "dataset[" not in s_ and "in dataset" not in s_
CENTRE_FN = "def centre_for(d, raw_ca, ligs):\n" + P53_CENTRE + "    return d.true_center\n"

CELLS = [
f"# Phase 317b (chunk {CHUNK} of {K}) - structures, labels and pool-format features for the Phase 317a candidate clusters\n",
"!pip install -q torch-geometric==2.6.1 biopython==1.84 gudhi\n",
r'''import gzip, json, os, time, urllib.request, warnings
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from pathlib import Path
import numpy as np, torch, gudhi
from scipy.spatial import cKDTree
from Bio.PDB import MMCIFParser, PDBParser, PPBuilder
from joblib import Parallel, delayed
warnings.filterwarnings("ignore")
def locate(f):
    c = []
    for r in (Path("/kaggle/input"), Path("/kaggle/working"), Path(".")):
        if r.exists(): c.extend(r.rglob(f))
    if not c: raise FileNotFoundError(f)
    return max(c, key=lambda p: p.stat().st_size)
WORK = Path("/kaggle/working"); RAW = Path("/kaggle/tmp/pdb_raw"); RAW.mkdir(parents=True, exist_ok=True)
CHUNK, K, MAX_TRY = %d, %d, 4
''' % (CHUNK, K) + P49_CFG + "\n" + r'''
def fetch(pid):
    for ext in ("pdb", "cif"):
        p = RAW / f"{pid}.{ext}.gz"
        if p.exists() and p.stat().st_size > 500: return pid, p
    for ext in ("pdb", "cif"):
        try:
            with urllib.request.urlopen(f"https://files.rcsb.org/download/{pid}.{ext}.gz", timeout=60) as r: b = r.read()
            if len(b) > 500: p = RAW / f"{pid}.{ext}.gz"; p.write_bytes(b); return pid, p
        except Exception: continue
    return pid, None
''',
"# ---- Phase 49 parse + label (verbatim) ----\n" + P49_PARSE,
"# ---- Phase 49 graph build (verbatim) ----\nfrom torch_geometric.data import Data\n" + P49_BUILD,
"# ---- Phase 96 dihedrals (verbatim) ----\n" + P51_AA3 + "\n" + P96_DIH,
"# ---- Phase 51 heavy atoms + persistent-homology featuriser (verbatim) ----\n" + P51_ATOMS + "\n" + c51_8,
"# ---- Phase 53 ligands + true centre (verbatim; its residue and ligand sets equal Phase 49's) ----\nMIN_LIG_ATOMS = 6\n" + P53_LIG + "\n" + CENTRE_FN,
r'''b51 = torch.load(locate("phase51_graphs.pt"), map_location="cpu", weights_only=False)
KEEP = np.array([n not in set(b51["dropped_names"]) for n in TOPO_NAMES]); T_MU, T_SD = np.asarray(b51["topo_mean"]), np.asarray(b51["topo_std"])
assert [n for n, k in zip(TOPO_NAMES, KEEP) if k] == list(b51["topo_names"]) and KEEP.sum() == 34 == len(T_MU), (KEEP.sum(), len(T_MU))
del b51

def featurize(pid, path, cid, cluster_id):
    """Phase 49/96/51/53 pipeline for one chain -> Data in pool format (no ESM block), or a failure reason."""
    recs = [r for r in parse_one(pid, path) if r["chain_id"] == cid]
    if not recs: return "predicate"
    d = build(recs[0], cluster_id); n = int(d.num_nodes)
    dh = dihedrals_for(pid, path, cid, n)
    if dh is None or dh.shape[0] != n: return "dihedral"
    at = atoms_for(pid, path, [(0, cid, n)])
    if not at: return "atoms"
    _, per_res, ca = at[0]
    lc = ligands_and_ca(pid, path, cid, n)
    if lc is None or not lc[1]: return "ligand"
    raw_ca, ligs = lc
    if float(np.abs(raw_ca - ca).max()) > 1e-4: return "ca"
    t = topo_for_chain(ca, per_res)[:, KEEP]
    d.x = torch.cat([d.x[:, :21], dh, torch.from_numpy(((t - T_MU) / T_SD).astype(np.float32))], dim=1)
    d.x_topo = torch.from_numpy(t.astype(np.float32))
    centre_for(d, raw_ca, ligs); d.split = "train"
    return d
''',
r'''if CHUNK == 0:
    b96 = torch.load(locate("phase96_graphs_esm3b.pt"), map_location="cpu", weights_only=False)
    cen = torch.load(locate("phase251_clean_centers.pt"), map_location="cpu", weights_only=False)["centers"]
    N_PRE = int(b96["n_pre_topo"]); rs = np.random.RandomState(0)
    ref = [b96["dataset"][i] for i in rs.permutation(len(b96["dataset"]))[:200]]
    ref = [d for d in ref if (str(d.pdb_id), str(d.chain_id)) in cen][:40]; del b96
    got = dict(ThreadPoolExecutor(16).map(fetch, sorted({str(d.pdb_id) for d in ref})))
    out = Parallel(n_jobs=os.cpu_count())(delayed(featurize)(str(d.pdb_id), got[str(d.pdb_id)], str(d.chain_id), d.cluster) for d in ref)
    worst = dict(pos=0.0, dih=0.0, topo=0.0, centre=0.0); fails = [(d.pdb_id, d.chain_id, e) for d, e in zip(ref, out) if isinstance(e, str)]
    assert len(fails) <= 2, fails
    for d, e in zip(ref, out):
        if isinstance(e, str): continue
        x = d.x.float()
        assert e.seq == d.seq and torch.equal(e.y, d.y) and torch.equal(e.edge_index, d.edge_index), (d.pdb_id, d.chain_id)
        assert torch.equal(e.x[:, :21], x[:, :21])
        worst["pos"] = max(worst["pos"], float((e.pos - d.pos.float()).abs().max()))
        worst["dih"] = max(worst["dih"], float((e.x[:, 21:27] - x[:, 21:27]).abs().max()))
        worst["topo"] = max(worst["topo"], float(((e.x[:, 27:] - x[:, N_PRE:]).abs() / (1 + x[:, N_PRE:].abs())).max()))
        worst["centre"] = max(worst["centre"], float((e.true_center - torch.from_numpy(cen[(str(d.pdb_id), str(d.chain_id))])).abs().max()))
    print(f"reproduction gate on {len(ref)} old-pool chains ({len(fails)} not re-featurised: {fails}): worst abs diff {worst}", flush=True)
    assert worst["pos"] < 1e-3 and worst["dih"] < 2e-3 and worst["topo"] < 2e-3 and worst["centre"] < 1e-3, worst
    del ref, out
''',
r'''Z = json.load(gzip.open(locate("phase317a_candidates.json.gz"), "rt"))
CL = [(i, c) for i, c in enumerate(Z["clusters"]) if i % K == CHUNK]
print(f"chunk {CHUNK}/{K}: {len(CL):,} of {len(Z['clusters']):,} candidate clusters", flush=True)
DONE, WHY = {}, {}; t0 = time.time()
for r in range(MAX_TRY):
    todo = [(i, c[r]) for i, c in CL if i not in DONE and r < len(c)]
    tried_pids = {t[0] for _, t in todo}
    if not todo: break
    with ThreadPoolExecutor(16) as ex: paths = dict(ex.map(fetch, sorted(tried_pids)))
    res = Parallel(n_jobs=os.cpu_count(), batch_size=4)(delayed(featurize)(pid, paths[pid], cid, f"N{i:05d}")
                                                      for i, (pid, cid) in todo if paths.get(pid) is not None)
    ok = 0
    for (i, _), e in zip([t for t in todo if paths.get(t[1][0]) is not None], res):
        if isinstance(e, str): WHY[e] = WHY.get(e, 0) + 1
        else: DONE[i] = e; ok += 1
    WHY["download"] = WHY.get("download", 0) + sum(paths.get(t[1][0]) is None for t in todo)
    for p in RAW.glob("*.gz"): p.unlink()
    print(f"  try {r}: {len(todo):,} chains, accepted {ok:,}; total {len(DONE):,}/{len(CL):,}; failures so far {WHY} [{(time.time()-t0)/60:.1f}m]", flush=True)
ds = [DONE[i] for i in sorted(DONE)]
n = np.array([d.num_nodes for d in ds]); p_ = np.array([int(d.y.sum()) for d in ds])
print(f"new pool chains {len(ds):,}: residues {n.sum():,} (median {np.median(n):.0f}), positives {p_.sum() / n.sum():.2%}; "
      f"<= 2.5 A entries {sum(str(d.pdb_id).lower() in set(Z['hires']) for d in ds):,}")
for d in ds: assert torch.isfinite(d.x).all() and d.x.size(1) == 61 and torch.isfinite(d.true_center).all()
torch.save(dict(dataset=ds, failures=WHY, chunk=CHUNK, n_chunks=K), WORK / f"phase317b_graphs_chunk{CHUNK}.pt")
print("saved", f"phase317b_graphs_chunk{CHUNK}.pt")
''',
]
nb = {"cells": [{"cell_type": "markdown" if i == 0 else "code", "metadata": {}, "source": c, **({} if i == 0 else {"outputs": [], "execution_count": None})}
                for i, c in enumerate(CELLS)],
      "metadata": {"kernelspec": {"name": "python3", "display_name": "Python 3", "language": "python"}}, "nbformat": 4, "nbformat_minor": 5}
d = ROOT_OUT / SLUG; d.mkdir(parents=True, exist_ok=True)
o = d / f"phase317b_pool_graphs_{CHUNK}.ipynb"; o.write_text(json.dumps(nb, indent=1) + "\n")
src = ["blackpearls1/phase317a-pool-candidates", "blackpearls1/tda-egnn-phase51-topology-scale3"]
if CHUNK == 0: src += ["blackpearls1/tda-egnn-phase96-esm-dihedral-esm3b-v3", "blackpearls1/phase251-clean-centers"]
meta = dict(id=f"blackpearls1/phase317b-pool-graphs-{CHUNK}", title=f"Phase317b Pool Graphs {CHUNK}", code_file=o.name, language="python",
            kernel_type="notebook", is_private=True, enable_gpu=False, enable_tpu=False, enable_internet=True, dataset_sources=[],
            competition_sources=[], kernel_sources=src)
(d / "kernel-metadata.json").write_text(json.dumps(meta, indent=2) + "\n"); print("wrote", o)
