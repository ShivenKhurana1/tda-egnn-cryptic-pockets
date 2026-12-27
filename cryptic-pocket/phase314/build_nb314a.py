#!/usr/bin/env python3
"""Phase 314a: evolutionary conservation for every CryptoBench chain (train, val, test) and the Phase 313 prospective chains.
Conservation was never used in this project; CryptoSite (Cimermancic et al. 2016) found it among the most useful cryptic-site features,
and every current input (four language models, topology) only sees it implicitly.
MSA: MMseqs2 search of the graph's own sequence (one-hot order, so features align with nodes by construction) against UniRef50
(UniProt release 2026_03, pinned by Phase 418, streamed into the database), sensitivity 7.5, e < 1e-3, up to 2000 hits, query included as row 0.
Per residue, 27 features: 20 Henikoff-weighted amino-acid frequencies; normalised Shannon entropy; Jensen-Shannon divergence against
the BLOSUM62 background, gap-penalised (Capra & Singh 2007); the same averaged over a +-3 window (0.5 own + 0.5 window); weighted gap
fraction; log1p(hits covering the column); frequency of the wild-type residue; log1p(total hits) per chain.
Saves conservation_feats.npz keyed "pdb_chain" (CryptoBench) and "pro:<key>" (prospective), float32 (L, 27), and per-chain hit counts.
usage: build_nb314a.py <output_root>"""
import json, sys
from pathlib import Path
ROOT_OUT = Path(sys.argv[1]).resolve(); SLUG = "314a"

CELLS = [
"# Phase 314a - evolutionary conservation (MMseqs2 vs UniRef50) for CryptoBench and the prospective chains\n",
"!pip install -q torch-geometric==2.6.1\n",
r'''import json, time, subprocess, shutil, os
from pathlib import Path
import numpy as np, torch
def locate(f):
    c = []
    for r in (Path("/kaggle/input"), Path("/kaggle/working"), Path(".")):
        if r.exists(): c.extend(r.rglob(f))
    if not c: raise FileNotFoundError(f)
    return max(c, key=lambda p: p.stat().st_size)
WORK = Path("/kaggle/working"); TMP = Path("/kaggle/tmp"); TMP.mkdir(exist_ok=True)
print(subprocess.run("df -h /kaggle/tmp /kaggle/working /tmp; nproc; free -g", shell=True, capture_output=True, text=True).stdout)
blob = torch.load(locate("phase48_cryptobench_graphs_esm3b.pt"), map_location="cpu", weights_only=False)
AAB = blob["aa_alphabet"]; assert len(AAB) == 21, AAB
onehot_seq = lambda d: "".join(AAB[j] for j in d.x[:, :21].argmax(1).tolist())
SEQ = {f"{d.pdb_id}_{d.chain_id}": onehot_seq(d) for d in blob["dataset"]}
print("CryptoBench chains", len(SEQ), {s: sum(d.split == s for d in blob["dataset"]) for s in ("train", "val", "test")}); del blob
PRO = torch.load(locate("phase313b_prospective_graphs.pt"), map_location="cpu", weights_only=False)["dataset"]
for d in PRO: SEQ[f"pro:{d.cb_key}"] = onehot_seq(d)
del PRO; import gc; gc.collect()
UNI = sorted(set(SEQ.values())); QID = {s: f"q{i}" for i, s in enumerate(UNI)}
with open(TMP / "q.fa", "w") as f:
    for s, q in QID.items(): f.write(f">{q}\n{s}\n")
print(f"chains {len(SEQ)}, unique sequences {len(UNI)}, residues {sum(map(len, UNI)):,}; non-standard letters {sum(c not in 'ACDEFGHIKLMNPQRSTVWY' for s in UNI for c in s)}")
''',
r'''MMD = TMP / "mm"; MMD.mkdir(exist_ok=True)
subprocess.run(f"wget -q https://github.com/soedinglab/MMseqs2/releases/download/20-ae60e/mmseqs-linux-avx2.tar.gz -O {MMD}/m.tgz && tar xzf {MMD}/m.tgz -C {MMD}", shell=True, check=True)
MM = str(MMD / "mmseqs/bin/mmseqs"); print(subprocess.run([MM, "version"], capture_output=True, text=True).stdout)
URL = "https://ftp.uniprot.org/pub/databases/uniprot/uniref/uniref50/uniref50.fasta.gz"
# Phase 418: UniRef50 is a rolling release. It has no revision parameter and no published hash of the file as it
# was used, so this is a version assertion, not a content pin. The constants are the release Phase 314a actually
# ran against, derived from phase314/conservation_stats.json's uniref50_n and matched against UniProt's own
# archived release note. The live URL always serves whatever is current, so when the source has moved this gate
# fails instead of letting a different release pass as the same one. An exact rerun would need
# previous_releases/release-2026_03/uniref/uniref2026_03.tar.gz (136 GB); the standalone FASTA is not archived.
UNIREF_RELEASE = "2026_03"
UNIREF_CLUSTERS = 38840027
import re as _re418
def _note418(u):
    t = subprocess.run(["curl", "-sfL", "--max-time", "60", u], capture_output=True, text=True).stdout
    a = _re418.search(r"Release:\s*([0-9]{4}_[0-9]{2})", t); b = _re418.search(r"Number of clusters:\s*([0-9,]+)", t)
    return (a.group(1) if a else None), (int(b.group(1).replace(",", "")) if b else None)
_ar, _ac = _note418("https://ftp.uniprot.org/pub/databases/uniprot/previous_releases/release-" + UNIREF_RELEASE + "/uniref/uniref50.release_note")
assert (_ar, _ac) == (UNIREF_RELEASE, UNIREF_CLUSTERS), f"archived note for {UNIREF_RELEASE} reads {_ar}/{_ac}, recorded {UNIREF_CLUSTERS}"
_lr, _lc = _note418("https://ftp.uniprot.org/pub/databases/uniprot/uniref/uniref50/uniref50.release_note")
assert _lr == UNIREF_RELEASE, f"UniRef50 has moved: the live URL serves {_lr} ({_lc} clusters), Phase 314a used {UNIREF_RELEASE} ({UNIREF_CLUSTERS}). The published conservation features cannot be reproduced from the live URL."
print(f"UniRef50 release gate: live {_lr} == recorded {UNIREF_RELEASE}, {_lc:,} clusters", flush=True)
DB = TMP / "db"; DB.mkdir(exist_ok=True); t = time.time()
# stream: download | gunzip | short headers | createdb stdin (no 8.8 GB file and no long headers on disk)
r = subprocess.run(f"set -o pipefail; curl -sfL {URL} | gunzip -c | awk '/^>/{{print \">u\" (++n); next}} {{print}}' | {MM} createdb stdin {DB}/u50 -v 1",
                   shell=True, executable="/bin/bash")
if r.returncode != 0 or not (DB / "u50.dbtype").exists():
    print("stdin createdb failed; falling back to the gz file", flush=True)
    for p in DB.glob("u50*"): p.unlink()
    subprocess.run(f"curl -sfL {URL} -o {TMP}/u50.fasta.gz && {MM} createdb {TMP}/u50.fasta.gz {DB}/u50 -v 1 && rm {TMP}/u50.fasta.gz", shell=True, check=True)
n_db = int(subprocess.run(f"wc -l < {DB}/u50.index", shell=True, capture_output=True, text=True).stdout)
assert n_db == UNIREF_CLUSTERS, f"the database has {n_db} entries, release {UNIREF_RELEASE} has {UNIREF_CLUSTERS} clusters"
print(f"UniRef50 database: {n_db:,} sequences [{(time.time()-t)/60:.1f}m]", flush=True)
print(subprocess.run("df -h /kaggle/tmp; free -g", shell=True, capture_output=True, text=True).stdout)
t = time.time()
subprocess.run([MM, "createdb", str(TMP / "q.fa"), str(MMD / "q"), "-v", "1"], check=True)
subprocess.run([MM, "search", str(MMD / "q"), str(DB / "u50"), str(MMD / "res"), str(TMP / "mmtmp"), "-s", "7.5", "-e", "1e-3", "--max-seqs", "2000",
                "-a", "--split-memory-limit", "20G", "--threads", str(os.cpu_count()), "-v", "1"], check=True)
subprocess.run([MM, "convertalis", str(MMD / "q"), str(DB / "u50"), str(MMD / "res"), str(TMP / "res.m8"), "--format-output",
                "query,target,qstart,qend,qaln,taln,fident,evalue", "--threads", str(os.cpu_count()), "-v", "1"], check=True)
print(f"search + convertalis [{(time.time()-t)/60:.1f}m]", flush=True)
''',
r'''AA20 = "ARNDCQEGHILKMFPSTWYV"; IDX = {c: i for i, c in enumerate(AA20)}
BG = np.array([.074, .052, .045, .054, .025, .034, .054, .074, .026, .068, .099, .058, .025, .047, .039, .057, .051, .013, .032, .073]); BG = BG / BG.sum()
HITS = {}
with open(TMP / "res.m8") as fh:
    for l in fh:
        q, tg, qs, qe, qa, ta, fi, ev = l.rstrip("\n").split("\t")
        HITS.setdefault(q, []).append((int(qs), qa, ta))
def feats(seq, hits):
    L = len(seq); M = np.full((len(hits) + 1, L), 21, np.int8)
    M[0] = [IDX.get(c, 20) for c in seq]
    for r, (qs, qa, ta) in enumerate(hits, 1):
        qi = qs - 1
        for a, b in zip(qa, ta):
            if a == "-": continue
            M[r, qi] = IDX.get(b, 20) if b != "-" else 20; qi += 1
        assert qi <= L
    O = (M[:, :, None] == np.arange(20)).astype(np.float32)
    cnt = O.sum(0); kinds = (cnt > 0).sum(1)
    per = np.where(cnt > 0, 1.0 / (np.maximum(kinds, 1)[:, None] * np.maximum(cnt, 1)), 0.0)
    w = (O * per[None]).sum((1, 2)) / np.maximum((M < 20).sum(1), 1); w = w / w.sum()
    f = np.einsum("i,ilk->lk", w, O); res_w = f.sum(1)
    freq = (f + 1e-6 * BG) / (res_w[:, None] + 1e-6)
    gap = 1.0 - res_w
    ent = -(freq * np.log(freq)).sum(1) / np.log(20)
    m = 0.5 * (freq + BG); jsd = 0.5 * (freq * np.log2(freq / m)).sum(1) + 0.5 * (BG * np.log2(BG / m)).sum(1); jsd = jsd * (1 - gap)
    k = np.ones(7); k[3] = 0; nb = np.convolve(jsd, k, "same") / np.maximum(np.convolve(np.ones(L), k, "same"), 1)
    jsdw = 0.5 * jsd + 0.5 * nb
    cov = np.log1p((M[1:] < 20).sum(0)) if len(hits) else np.zeros(L)
    wt = np.array([freq[j, M[0, j]] if M[0, j] < 20 else 0.0 for j in range(L)])
    F = np.column_stack([freq, ent, jsd, jsdw, gap, cov, wt, np.full(L, np.log1p(len(hits)))]).astype(np.float32)
    assert F.shape == (L, 27) and np.isfinite(F).all(); return F
t = time.time(); FE = {s: feats(s, HITS.get(q, [])) for s, q in QID.items()}
OUT = {k: FE[s] for k, s in SEQ.items()}
np.savez_compressed(WORK / "conservation_feats.npz", **OUT)
NH = {k: len(HITS.get(QID[s], [])) for k, s in SEQ.items()}
json.dump(dict(names=[f"freq_{a}" for a in AA20] + ["entropy", "jsd", "jsd_win3", "gap", "log_cov", "wt_freq", "log_hits"], n_hits=NH,
               uniref50_n=n_db), open(WORK / "conservation_stats.json", "w"))
h = np.array(list(NH.values()))
print(f"features for {len(OUT)} chains [{time.time()-t:.0f}s]; hits per chain median {np.median(h):.0f}, zero-hit chains {(h == 0).sum()}, <50 hits {(h < 50).sum()}")
''',
]
nb = {"cells": [{"cell_type": "markdown" if i == 0 else "code", "metadata": {}, "source": c, **({} if i == 0 else {"outputs": [], "execution_count": None})}
                for i, c in enumerate(CELLS)],
      "metadata": {"kernelspec": {"name": "python3", "display_name": "Python 3", "language": "python"}}, "nbformat": 4, "nbformat_minor": 5}
d = ROOT_OUT / SLUG; d.mkdir(parents=True, exist_ok=True)
o = d / "phase314a_conservation.ipynb"; o.write_text(json.dumps(nb, indent=1) + "\n")
meta = dict(id="blackpearls1/phase314a-conservation", title="Phase314a Conservation", code_file=o.name, language="python", kernel_type="notebook",
            is_private=True, enable_gpu=False, enable_tpu=False, enable_internet=True, dataset_sources=[], competition_sources=[],
            kernel_sources=["blackpearls1/tda-egnn-phase48-cryptobench-esm3b", "blackpearls1/phase313b-prospective-graphs"])
(d / "kernel-metadata.json").write_text(json.dumps(meta, indent=2) + "\n"); print("wrote", o)
