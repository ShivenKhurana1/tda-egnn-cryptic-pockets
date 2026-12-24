#!/usr/bin/env python3
"""Phase 315a: pretrain the language-model branches. Until now pretraining (Phase 266b) used only the ESM2-3B input; the ESM2-650M,
ProtT5 and SaProt branches of stack3 start at zero and learn from ~700 CryptoBench chains. SaProt was the largest single gain (Phase 298),
so give the branches the 7,004-chain homology-clean pool as well.
Recipe = Phase 266b exactly (pool, 92/8 split RandomState 42, lambda 0.1, up to 40 epochs, patience 8 on pool-val PR, batch 16, seeds 0-7,
topology-only side channel), with the stack3 branches (zero-initialised Linear into the first hidden state) switched on. Embeddings are
computed exactly as in Phases 297-299: ESM2-650M and ProtT5 on the graph sequence, SaProt-650M-PDB on amino acid + Foldseek 3Di of the
chain (structures from RCSB, PDB format first as in Phase 96). The ~13 GB of fp16 embeddings live in disk-backed memmaps.
Arms (8 seeds each): br (stack3 branches) and nob (no branches, a same-environment re-run of Phase 266b as a control for the Python 3.13
image). Checkpoints pretrain315_{arm}_seed{s}.pt load into the stack3 fine-tune with no missing keys (br).
usage: build_nb315a.py <output_root>
CORRECTION (Phase 387): this claim about the pool is false as written. The screen is a single easy-cluster pass,
which is not idempotent; re-running it on its own output finds residual homologs -- 25 chains for Phase 266a
(converged) and at least 50 for Phase 251 (not converged). The leak FLAGS are unaffected: they are measured against
the pool as it actually is. See phase387/RESULTS387.md.
"""
import json, subprocess, sys, tempfile
from pathlib import Path
ROOT_OUT = Path(sys.argv[1]).resolve(); SLUG = "315a"
HERE = Path(__file__).resolve().parent; CP = HERE.parent
nb = json.load(open(CP / "phase266" / "266b" / "phase266b_pretrain_3b_clean.ipynb")); cells = nb["cells"]
src = lambda i: cells[i]["source"] if isinstance(cells[i]["source"], str) else "".join(cells[i]["source"])
def rep(s, old, new):
    assert s.count(old) == 1, old
    return s.replace(old, new)
tmp = Path(tempfile.mkdtemp())
subprocess.run([sys.executable, str(CP / "phase307" / "build_nb307.py"), str(tmp)], check=True, capture_output=True)
n307 = json.load(open(tmp / "307" / "phase307_prostt5_cv.ipynb"))["cells"]
s307 = lambda key: next((c["source"] if isinstance(c["source"], str) else "".join(c["source"])) for c in n307 if key in "".join(c["source"]))
md = lambda s: {"cell_type": "markdown", "metadata": {}, "source": s}
code = lambda s: {"cell_type": "code", "execution_count": None, "metadata": {}, "outputs": [], "source": s}

cells[0]["source"] = "# Phase 315a - pretraining with the stack3 language-model branches on the 7,004-chain homology-clean pool (8 seeds), plus a no-branch control\n"
cells[2]["source"] = "!pip install -q torch-geometric==2.6.1 biopython==1.84 sentencepiece\n"
cells[4]["source"] = rep(src(4), 'WORK / "phase266_geom_stats.pt"', 'WORK / "phase315_geom_stats.pt"')

c10 = s307("# ---- Foldseek 3Di + SaProt ----")
emb_fns = c10[c10.index("from transformers import AutoTokenizer, EsmModel"):c10.index("t_ = time.time()\nfor d in dataset:\n    s = seq_of")]
t5_fns = c10[c10.index("from transformers import T5EncoderModel"):c10.index("t_ = time.time()\nfor d in dataset:\n    d.plm2_emb")]
sap_fns = c10[c10.index('sap_tok = AutoTokenizer'):c10.index("t_ = time.time()\nfor d in dataset:\n    d.plm4_emb")]
sap_fns = rep(sap_fns, "        assert ids[\"input_ids\"].shape[1] == len(part) // 2 + 2 and sap_tok.unk_token_id not in ids[\"input_ids\"][0].tolist()\n",
              "        assert ids[\"input_ids\"].shape[1] == len(part) // 2 + 2; UNK[0] += ids[\"input_ids\"][0].tolist().count(sap_tok.unk_token_id)\n")
EMB = r'''import subprocess, urllib.request, gc
from concurrent.futures import ThreadPoolExecutor, ProcessPoolExecutor
from Bio.PDB import MMCIFParser, PDBParser, PDBIO, Select
from Bio import Align
print(subprocess.run("df -h /kaggle/tmp /kaggle/working /tmp; free -g", shell=True, capture_output=True, text=True).stdout)
TMP = Path("/kaggle/tmp"); TMP.mkdir(exist_ok=True)
AA1 = {"ALA":"A","ARG":"R","ASN":"N","ASP":"D","CYS":"C","GLN":"Q","GLU":"E","GLY":"G","HIS":"H","ILE":"I","LEU":"L","LYS":"K",
       "MET":"M","PHE":"F","PRO":"P","SER":"S","THR":"T","TRP":"W","TYR":"Y","VAL":"V","MSE":"M"}
RAW = Path("/tmp/pdb_raw"); RAW.mkdir(parents=True, exist_ok=True)
def fetch(pid):                                   # Phase 96 order: pdb first, then cif
    for ext in ("pdb", "cif"):
        p = RAW / f"{pid}.{ext}.gz"
        if p.exists() and p.stat().st_size > 500: return pid, p
    for ext in ("pdb", "cif"):
        for attempt in range(3):
            try:
                with urllib.request.urlopen(f"https://files.rcsb.org/download/{pid}.{ext}.gz", timeout=60) as r: b = r.read()
                if len(b) > 500: p = RAW / f"{pid}.{ext}.gz"; p.write_bytes(b); return pid, p
                break
            except Exception: time.sleep(2 * (attempt + 1))
    return pid, None
t_ = time.time(); need = sorted({str(d.pdb_id) for d in dataset})
with ThreadPoolExecutor(max_workers=16) as ex: paths = {p: f for p, f in ex.map(fetch, need) if f}
print(f"fetched {len(paths)}/{len(need)} structures [{(time.time()-t_)/60:.1f}m]", flush=True)

STD = set("ACDEFGHIKLMNPQRSTVWY")
SEQS = []
for d in dataset:
    s = "".join(c if c in STD else "X" for c in str(d.seq).upper()); assert len(s) == d.num_nodes, (d.pdb_id, d.chain_id, len(s), d.num_nodes); SEQS.append(s)
print(f"graph sequences: {len(SEQS)} chains, {sum(map(len, SEQS)):,} residues, non-standard {sum(s.count('X') for s in SEQS)}")

FSD = Path("/tmp/fs"); FSD.mkdir(exist_ok=True); FSIN = FSD / "in"; FSIN.mkdir(exist_ok=True)
CH = {}
for d in dataset: CH.setdefault(str(d.pdb_id), []).append(str(d.chain_id))
def write_chains(pid):
    path = paths.get(pid); bad = 0
    if path is None: return len(CH[pid])
    parser = MMCIFParser(QUIET=True) if ".cif" in path.name else PDBParser(QUIET=True, PERMISSIVE=True)
    try:
        with gzip.open(path, "rt") as fh: st = parser.get_structure(pid, fh)
    except Exception: return len(CH[pid])
    m0 = next(st.get_models())
    for cid in CH[pid]:
        try:
            keep = {id(r) for r in m0[cid] if r.get_resname().strip().upper() in AA1 and "CA" in r}
            class Sel(Select):
                def accept_model(self, mo): return mo is m0
                def accept_chain(self, ch): return ch.id == cid
                def accept_residue(self, r): return id(r) in keep
            io = PDBIO(); io.set_structure(st); io.save(str(FSIN / f"{pid}_{cid}.pdb"), Sel())
        except Exception: bad += 1
    return bad
t_ = time.time()
with ProcessPoolExecutor(max_workers=4) as ex: n_bad = sum(ex.map(write_chains, sorted(CH), chunksize=16))
print(f"chain PDB files written, failures {n_bad} [{(time.time()-t_)/60:.1f}m]", flush=True)
FS = None
for flavour in ("avx2", "sse41"):   # release 11-b853a93 ships sse41, not sse2
    subprocess.run(f"wget -q https://github.com/steineggerlab/foldseek/releases/download/11-b853a93/foldseek-linux-{flavour}.tar.gz -O {FSD}/fs.tgz && tar xzf {FSD}/fs.tgz -C {FSD}", shell=True)
    if subprocess.run([str(FSD / "foldseek/bin/foldseek"), "version"], capture_output=True).returncode == 0: FS = str(FSD / "foldseek/bin/foldseek"); break
assert FS, "foldseek unavailable"
subprocess.run([FS, "structureto3didescriptor", "-v", "0", "--threads", "4", "--chain-name-mode", "1", str(FSIN), str(FSD / "out.tsv")], check=True)
F3 = {}
for line in open(FSD / "out.tsv"):
    f = line.rstrip("\n").split("\t"); F3[f[0].split(".pdb")[0]] = (f[1], f[2])
al = Align.PairwiseAligner(); al.mode = "global"; al.match_score = 2; al.mismatch_score = -1; al.open_gap_score = -6; al.extend_gap_score = -1
SA = []; n_exact = n_hash = 0
for d, seq in zip(dataset, SEQS):
    key = f"{d.pdb_id}_{d.chain_id}"; tdi = ["#"] * len(seq)
    if key in F3:
        aa, t3 = F3[key]
        if aa == seq: tdi = list(t3.lower()); n_exact += 1
        else:
            a = al.align(seq, aa)[0]
            for (s0, s1), (q0, q1) in zip(*a.aligned):
                for i_, j_ in zip(range(s0, s1), range(q0, q1)):
                    if seq[i_] == aa[j_]: tdi[i_] = t3[j_].lower()
    SA.append("".join(("#" if x == "X" else x) + y for x, y in zip(seq, tdi))); n_hash += tdi.count("#")
print(f"3Di: {n_exact}/{len(dataset)} chains exact, residues without structure token {n_hash:,}/{sum(map(len, SEQS)):,}", flush=True)

OFF = np.cumsum([0] + [d.num_nodes for d in dataset]); NRES = int(OFF[-1])
MM = {k: np.memmap(TMP / f"{k}.f16", dtype=np.float16, mode="w+", shape=(NRES, dim)) for k, dim in (("plm_emb", 1280), ("plm2_emb", 1024), ("plm4_emb", 1280))}
print(f"memmaps: {NRES:,} residues, {sum(m.nbytes for m in MM.values())/1e9:.1f} GB on disk", flush=True)
''' + emb_fns + r'''t_ = time.time()
for i, s in enumerate(SEQS): MM["plm_emb"][OFF[i]:OFF[i + 1]] = plm_embed(s).half().cpu().numpy()
del plm0; torch.cuda.empty_cache(); print(f"frozen 650M embeddings [{(time.time()-t_)/60:.1f}m]", flush=True)
''' + t5_fns + r'''t_ = time.time()
for i, s in enumerate(SEQS): MM["plm2_emb"][OFF[i]:OFF[i + 1]] = t5_embed(s).half().cpu().numpy()
del t5; torch.cuda.empty_cache(); print(f"ProtT5 embeddings [{(time.time()-t_)/60:.1f}m]", flush=True)
UNK = [0]
''' + sap_fns + r'''t_ = time.time()
for i, s in enumerate(SA): MM["plm4_emb"][OFF[i]:OFF[i + 1]] = saprot_embed(s).half().cpu().numpy()
del sap; torch.cuda.empty_cache(); print(f"SaProt embeddings [{(time.time()-t_)/60:.1f}m], <unk> tokens {UNK[0]}", flush=True)
for m in MM.values(): m.flush()
for k, m in MM.items():
    for i, d in enumerate(dataset): setattr(d, k, torch.from_numpy(m[OFF[i]:OFF[i + 1]]))
    assert np.isfinite(np.asarray(m[:: max(1, NRES // 20000)], dtype=np.float32)).all(), k
for d in dataset:
    if hasattr(d, "seq"): del d.seq
gc.collect(); print(subprocess.run("free -g", shell=True, capture_output=True, text=True).stdout)
'''
cells.insert(5, md("## Cell 2b: Foldseek 3Di + frozen ESM2-650M / ProtT5 / SaProt embeddings of the pool (Phases 297-299 code), disk-backed"))
cells.insert(6, code(EMB))

i = next(i for i in range(len(cells)) if "class LocalizingEGNN" in src(i))
cells[i]["source"] = s307("class LocalizingEGNN"); cells[i - 1]["source"] = "## Cell 3: Model (Phase 97 + the zero-initialised branches of Phases 293-307)"
i = next(i for i in range(len(cells)) if "def fit(" in src(i))
cells[i]["source"] = rep(src(i), "LocalizingEGNN(N_PRE, SIDE_DIM, use_loc_head=use_loc_head)", "LocalizingEGNN(N_PRE, SIDE_DIM, use_loc_head=use_loc_head, **BR)")
cells[-2]["source"] = "## Cell 5: Pretrain arms br (stack3 branches) and nob (control) x 8 seeds"
cells[-1]["source"] = r'''KEEP_SIDE = list(range(TOPO_DIM))
m_ = torch.zeros(SIDE_DIM, dtype=torch.float16); m_[KEEP_SIDE] = 1.0
for d in dataset: d.x[:, N_PRE:] = d.x[:, N_PRE:] * m_

BEST_LAMBDA = 0.1
ARMS = [("br", dict(plm_dim=1280, plm2_dim=1024, plm4_dim=1280)), ("nob", {})]
train_log = []; t0 = time.time()
for ARM, BR in ARMS:
    for seed in range(8):
        if time.time() - t0 > 9.5 * 3600: print(f"budget reached before {ARM} seed {seed}"); break
        m, val_pr = fit(use_loc_head=True, lam=BEST_LAMBDA, seed=seed)
        v = run_epoch(m, DataLoader(splits["val"], batch_size=16), lam=BEST_LAMBDA)
        torch.save(m.state_dict(), WORK / f"cache/pretrain315_{ARM}_seed{seed}.pt")
        train_log.append({"arm": ARM, "seed": seed, "val_pr": float(val_pr), "val_dcc": float(v.get("dcc", float("nan")))})
        json.dump(train_log, open(WORK / "phase315_train_log.json", "w"), indent=2)
        print(f"  [{ARM}] seed {seed}: val PR {val_pr:.4f}  val DCC {v.get('dcc', float('nan')):.4f}  [{(time.time()-t0)/60:.1f}m]", flush=True)
print("done; checkpoints in cache/")
'''
d = ROOT_OUT / SLUG; d.mkdir(parents=True, exist_ok=True)
o = d / "phase315a_pretrain_branches.ipynb"; o.write_text(json.dumps(nb, indent=1) + "\n")
meta = json.load(open(CP / "phase266" / "266b" / "kernel-metadata.json"))
meta.update(id="blackpearls1/phase315a-pretrain-branches", title="Phase315a Pretrain Branches", code_file=o.name)
(d / "kernel-metadata.json").write_text(json.dumps(meta, indent=2) + "\n"); print("wrote", o)
