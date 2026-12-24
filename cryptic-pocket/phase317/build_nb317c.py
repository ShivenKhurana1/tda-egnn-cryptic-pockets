#!/usr/bin/env python3
"""Phase 317c: Phase 315a's branch pretraining (arm br) on the bigger pool = the 7,004-chain pool plus the Phase 317b chains.
The old pool, its 92/8 split (RandomState 42 over the old pool order) and therefore the pool-val set are exactly Phase 315a's; the new
chains join the TRAINING side only (after dropping any with an e < 1e-3 hit to a val chain or >= 30%/0.8 identity to an old chain), so val PR compares directly with Phase 315a br (same environment, same recipe, same val chains).
New chains get ESM2-3B embeddings with Phase 96's code (fp16, BOS/EOS stripped), the Phase 96 node layout
[one-hot 21 | dihedrals 6 | ESM2-3B 2560 | topology 34], and zero geometry columns (geometry is masked to zero for every chain anyway).
The branch embeddings (ESM2-650M, ProtT5, SaProt + Foldseek 3Di) are then computed for old and new chains together by Phase 315a's cell.
One arm, seeds 0-3 first. STAGE GATE (fixed before the run): continue to seeds 4-7 and the CV gate only if pool-val PR beats Phase 315a br
on all four paired seeds (0.5796/0.5849/0.5798/0.5805) with a mean gain >= 0.005. Necessary, not sufficient: Phase 315 showed pool-val
gains need not reach CryptoBench; checkpoints pretrain317_big_seed{s}.pt load into the stack3 fine-tune exactly like pretrain315_br.
Seeds 4-7 (after the gate passed on seeds 0-3): build_nb317c.py <output_root> s47 gives kernel phase317c2-pretrain-big-s47, which rebuilds
the identical pool (asserted: 3,679 new chains) and writes pretrain317_big_seed{4..7}.pt and phase317_train_log_s47.json.
usage: build_nb317c.py <output_root> [s47]"""
import json, subprocess, sys, tempfile
from pathlib import Path
ROOT_OUT = Path(sys.argv[1]).resolve(); S47 = sys.argv[2:] == ["s47"]; SLUG = "317c2" if S47 else "317c"
HERE = Path(__file__).resolve().parent; CP = HERE.parent
ARCH = CP.parent / "archived scripts"
def rep(s, old, new):
    assert s.count(old) == 1, old
    return s.replace(old, new)
tmp = Path(tempfile.mkdtemp())
subprocess.run([sys.executable, str(CP / "phase315" / "build_nb315a.py"), str(tmp)], check=True, capture_output=True)
nb = json.load(open(tmp / "315a" / "phase315a_pretrain_branches.ipynb")); cells = nb["cells"]
src = lambda i: cells[i]["source"] if isinstance(cells[i]["source"], str) else "".join(cells[i]["source"])
find = lambda key: next(i for i in range(len(cells)) if key in src(i))
md = lambda s: {"cell_type": "markdown", "metadata": {}, "source": s}
code = lambda s: {"cell_type": "code", "execution_count": None, "metadata": {}, "outputs": [], "source": s}
c96_8 = "".join(json.load(open(ARCH / "phase96_esm_dihedral_esm3b_v3.ipynb"))["cells"][8]["source"])
ESM_FN = c96_8[c96_8.index("from transformers import AutoTokenizer, AutoModel"):c96_8.index("order = sorted(")]

cells[0]["source"] = "# Phase 317c - branch pretraining (Phase 315a arm br) on the bigger pool: 7,004 old chains + the Phase 317b chains (training side only)\n"
i = find("splits = {\"val\":"); s = src(i)
assert s.rstrip().endswith("assert dataset[0].x.size(1) == N_PRE + SIDE_DIM"), s[-200:]
NEW = r'''
# ---- Phase 317: append the new chains to the training side ----
N_OLD = len(dataset); VAL_KEYS = sorted((str(d.pdb_id), str(d.chain_id)) for d in splits["val"])
NEW = []
for c in range(3):
    z = torch.load(locate(f"phase317b_graphs_chunk{c}.pt"), map_location="cpu", weights_only=False); NEW += z["dataset"]
    print(f"Phase 317b chunk {c}: {len(z['dataset']):,} chains, failures {z['failures']}")
del z
old_keys = {(str(d.pdb_id).lower(), str(d.chain_id)) for d in dataset}
dup = [d for d in NEW if (str(d.pdb_id).lower(), str(d.chain_id)) in old_keys]
print(f"new chains whose (pdb, chain) is already in the old pool: {len(dup)}")
# Phase 317a clustered seqres sequences against the old pool's observed sequences; with cov-mode 1 an old chain missing > 20% of its
# seqres can fall outside its own seqres cluster, so redundancy with the old pool is re-checked here on observed sequences:
# dropped = any e < 1e-3 hit to a pool-val chain (keeps the val comparison with Phase 315a conservative), or >= 30% identity over
# >= 80% of either sequence to any old chain (the old pool's own redundancy threshold)
import subprocess, os
MMD = Path("/kaggle/tmp/mm"); MMD.mkdir(parents=True, exist_ok=True)
subprocess.run(f"wget -q https://github.com/soedinglab/MMseqs2/releases/download/20-ae60e/mmseqs-linux-avx2.tar.gz -O {MMD}/m.tgz && tar xzf {MMD}/m.tgz -C {MMD}", shell=True, check=True)
MM = str(MMD / "mmseqs/bin/mmseqs")
VALK = set(VAL_KEYS); assert all(isinstance(d.seq, str) and len(d.seq) == d.num_nodes for d in dataset + NEW)
with open(MMD / "new.fa", "w") as f:
    for j, d in enumerate(NEW): f.write(f">N{j}\n{d.seq}\n")
with open(MMD / "old.fa", "w") as f:
    for j, d in enumerate(dataset): f.write(f">{'V' if (str(d.pdb_id), str(d.chain_id)) in VALK else 'T'}{j}\n{d.seq}\n")
subprocess.run([MM, "easy-search", str(MMD / "new.fa"), str(MMD / "old.fa"), str(MMD / "hits.m8"), str(MMD / "tmps"), "-s", "7.5", "-e", "1e-3",
                "--max-seqs", "1000", "--format-output", "query,target,fident,qcov,tcov,evalue", "--threads", str(os.cpu_count()), "-v", "1"], check=True)
drop_val, drop_red = set(), set()
for l in open(MMD / "hits.m8"):
    q, t_, fi, qc, tc, ev = l.split("\t")
    if t_.startswith("V"): drop_val.add(q)
    if float(fi) >= 0.30 and max(float(qc), float(tc)) >= 0.80: drop_red.add(q)
drop_dup = {f"N{j}" for j, d in enumerate(NEW) if (str(d.pdb_id).lower(), str(d.chain_id)) in old_keys}
DROP = drop_val | drop_red | drop_dup
print(f"dropped: e < 1e-3 to pool-val {len(drop_val):,}; >= 30%/0.8 to old pool {len(drop_red):,}; key duplicates {len(drop_dup)} "
      f"(duplicates also redundant: {len(drop_dup - drop_red)} not); total {len(DROP):,} of {len(NEW):,}")
NEW = [d for j, d in enumerate(NEW) if f"N{j}" not in DROP]
assert not any((str(d.pdb_id).lower(), str(d.chain_id)) in old_keys for d in NEW)
# training reads x/pos/edges/y/true_center and the embedding cell reads pdb_id/chain_id/seq; every other attribute is dropped from old and
# new chains alike so the two batch together (dropping unused attributes does not change any computation)
USE = {"x", "pos", "edge_index", "edge_attr", "y", "true_center", "pdb_id", "chain_id", "seq", "num_nodes"}
for d in dataset + NEW:
    miss = USE - set(d.keys()); assert not miss, (d.pdb_id, miss)
    for k in set(d.keys()) - USE: delattr(d, k)
print("attributes kept:", sorted(dataset[0].keys()), flush=True)
''' + ESM_FN + r'''t_ = time.time()
for d in sorted(NEW, key=lambda d: d.num_nodes):
    e = embed_batch([d.seq])[0]; assert e.shape[0] == d.num_nodes
    d.x = torch.cat([d.x[:, :27], e.float(), d.x[:, 27:], torch.zeros(d.num_nodes, GEOM_DIM)], dim=1).half()
del esm; torch.cuda.empty_cache(); gc.collect()
print(f"ESM2-3B embeddings for {len(NEW):,} new chains [{(time.time()-t_)/60:.1f}m]", flush=True)
for d in NEW:
    assert set(d.keys()) == set(dataset[0].keys())
    assert d.x.size(1) == N_PRE + SIDE_DIM and d.x.dtype == dataset[0].x.dtype and torch.isfinite(d.x.float()).all()
dataset += NEW; splits["train"] += NEW
assert sorted((str(d.pdb_id), str(d.chain_id)) for d in splits["val"]) == VAL_KEYS
print(f"pool: {N_OLD:,} old + {len(NEW):,} new = {len(dataset):,} chains; train {len(splits['train']):,} / val {len(splits['val'])} (val unchanged)")
'''
if S47: NEW = NEW.replace("dataset += NEW; splits[\"train\"] += NEW", "assert len(NEW) == 3679, len(NEW)\ndataset += NEW; splits[\"train\"] += NEW")
cells[i]["source"] = s.rstrip() + "\nimport gc\n" + NEW
i = find("ARMS = [(\"br\""); s = src(i)
s = rep(s, 'ARMS = [("br", dict(plm_dim=1280, plm2_dim=1024, plm4_dim=1280)), ("nob", {})]', 'ARMS = [("big", dict(plm_dim=1280, plm2_dim=1024, plm4_dim=1280))]')
s = rep(s, 'if time.time() - t0 > 9.5 * 3600:', 'if time.time() - t0 > 8.0 * 3600:')
s = rep(s, '    for seed in range(8):', '    for seed in range(N_SEEDS):')
s = 'N_SEEDS = 4\n' + s
if S47: s = rep(s, '    for seed in range(N_SEEDS):', '    for seed in range(4, 8):')
s = rep(s, 'f"cache/pretrain315_{ARM}_seed{seed}.pt"', 'f"cache/pretrain317_{ARM}_seed{seed}.pt"')
s = rep(s, 'WORK / "phase315_train_log.json"', 'WORK / "phase317_train_log_s47.json"' if S47 else 'WORK / "phase317_train_log.json"')
cells[i]["source"] = s; cells[i - 1]["source"] = "## Cell 5: Pretrain arm big (stack3 branches, bigger pool) x 4 seeds"
i = find('WORK / "phase315_geom_stats.pt"'); cells[i]["source"] = rep(src(i), 'WORK / "phase315_geom_stats.pt"', 'WORK / "phase317_geom_stats.pt"')
d = ROOT_OUT / SLUG; d.mkdir(parents=True, exist_ok=True)
o = d / "phase317c_pretrain_big.ipynb"; o.write_text(json.dumps(nb, indent=1) + "\n")
meta = json.load(open(tmp / "315a" / "kernel-metadata.json"))
meta.update(id="blackpearls1/phase317c-pretrain-big", title="Phase317c Pretrain Big", code_file=o.name)
if S47: meta.update(id="blackpearls1/phase317c2-pretrain-big-s47", title="Phase317c2 Pretrain Big S47")
meta["kernel_sources"] = meta["kernel_sources"] + [f"blackpearls1/phase317b-pool-graphs-{c}" for c in range(3)]
(d / "kernel-metadata.json").write_text(json.dumps(meta, indent=2) + "\n"); print("wrote", o)
