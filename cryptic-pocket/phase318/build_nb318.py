#!/usr/bin/env python3
"""Phase 318: spatial smoothing of the current model's held-out residue probabilities (no retraining).
The model scores residues one at a time although pocket labels come in spatial patches. Each held-out probability from Phase 315b's stack3
arm (the current model, 8 seeds, Phase 306 deployment-matched CV, 760 chains) is blended with a Gaussian-weighted mean of the other residues
of the same chain:  p'_i = a p_i + (1 - a) sum_{j != i} w_ij p_j / sum_{j != i} w_ij,  w_ij = exp(-d_ij^2 / 2 s^2) for d_ij <= 3 s (CA-CA),
grid s in {2, 3, 4, 5, 6, 8} A, a in {0, 0.1, ..., 1} (a = 1 is the raw model, so selection may refuse to smooth).
Nested over CryptoBench's own 4 folds: (s, a) is chosen on the other three folds' held-out chains (max pooled PR) and applied to the fourth,
so no chain's evaluation sees its own labels. Done for the 8-seed ensemble (mean probability) and, separately, for each seed.
PRE-REGISTERED (analyze318.py): PRIMARY = ensemble pooled PR-AUC over the 760 chains, smoothed vs raw, paired 95% chain bootstrap (2000)
excluding zero. Secondary: per-seed pooled PR t/Wilcoxon; per-protein AUC/AP/P@20 overall, cryptic-enriched (Phase 300) and rest.
CPU kernel; output phase318_smoothed.pt.
usage: build_nb318.py <output_root>"""
import json, sys
from pathlib import Path
ROOT_OUT = Path(sys.argv[1]).resolve(); SLUG = "318"

CELLS = [
"# Phase 318 - spatial smoothing of held-out residue probabilities (nested over CryptoBench folds)\n",
"!pip install -q torch-geometric==2.6.1\n",
r'''import time
from pathlib import Path
import numpy as np, torch
from sklearn.metrics import average_precision_score
def locate(f):
    c = []
    for r in (Path("/kaggle/input"), Path("/kaggle/working"), Path(".")):
        if r.exists(): c.extend(r.rglob(f))
    if not c: raise FileNotFoundError(f)
    return max(c, key=lambda p: p.stat().st_size)
WORK = Path("/kaggle/working")
A = torch.load(locate("phase315b_cv_preds.pt"), map_location="cpu", weights_only=False)["preds"]["stack3"]
SEEDS = sorted(A); K = sorted(A[SEEDS[0]])
blob = torch.load(locate("phase48_cryptobench_graphs_esm3b.pt"), map_location="cpu", weights_only=False)
POS = {(str(d.pdb_id), str(d.chain_id)): d.pos.double().numpy() for d in blob["dataset"]}; del blob
assert all(k in POS for k in K), [k for k in K if k not in POS][:5]
for s in SEEDS:
    assert sorted(A[s]) == K
    for k in K: assert len(A[s][k]["p"]) == len(POS[k]) and (A[s][k]["y"] == A[SEEDS[0]][k]["y"]).all() and A[s][k]["fold"] == A[SEEDS[0]][k]["fold"]
Y = {k: A[SEEDS[0]][k]["y"].astype(int) for k in K}; FOLD = {k: A[SEEDS[0]][k]["fold"] for k in K}
FOLDS = sorted(set(FOLD.values()))
print(f"seeds {SEEDS}; chains {len(K)}, residues {sum(len(Y[k]) for k in K):,}; folds " + ", ".join(f"{f}: {sum(FOLD[k] == f for k in K)}" for f in FOLDS))
TAGS = ["ens"] + SEEDS
P = {"ens": {k: np.mean([A[s][k]["p"] for s in SEEDS], 0).astype(np.float64) for k in K}}
for s in SEEDS: P[s] = {k: A[s][k]["p"].astype(np.float64) for k in K}
''',
r'''SIG = [2.0, 3.0, 4.0, 5.0, 6.0, 8.0]; ALPHA = [round(0.1 * i, 1) for i in range(11)]
t = time.time(); NB = {}   # NB[tag][sigma][k] = normalised neighbour mean of p (self excluded)
for tag in TAGS: NB[tag] = {sg: {} for sg in SIG}
for k in K:
    x = POS[k]; D = np.sqrt(((x[:, None] - x[None]) ** 2).sum(-1))
    for sg in SIG:
        W = np.exp(-D ** 2 / (2 * sg * sg)) * (D <= 3 * sg); np.fill_diagonal(W, 0.0)
        den = W.sum(1); iso = den == 0; den[iso] = 1.0
        for tag in TAGS:
            m = W @ P[tag][k] / den; m[iso] = P[tag][k][iso]; NB[tag][sg][k] = m
print(f"neighbour means [{time.time()-t:.0f}s]")
def smooth(tag, sg, a, k): return a * P[tag][k] + (1 - a) * NB[tag][sg][k]
def pooled(tag, sg, a, ks): return average_precision_score(np.concatenate([Y[k] for k in ks]), np.concatenate([smooth(tag, sg, a, k) for k in ks]))
t = time.time(); OUT = dict(sigma=SIG, alpha=ALPHA, folds=FOLDS, params={}, grid={}, preds={})
for tag in TAGS:
    OUT["params"][tag] = {}; OUT["grid"][tag] = {}; OUT["preds"][tag] = {}
    for f in FOLDS:
        inner = [k for k in K if FOLD[k] != f]
        G = np.array([[pooled(tag, sg, a, inner) for a in ALPHA] for sg in SIG])
        i, j = np.unravel_index(G.argmax(), G.shape); sg, a = SIG[i], ALPHA[j]
        OUT["grid"][tag][f] = G; OUT["params"][tag][f] = (sg, a)
        for k in K:
            if FOLD[k] == f: OUT["preds"][tag][k] = smooth(tag, sg, a, k).astype(np.float32)
    print(f"{str(tag):>4s}: chosen (sigma, alpha) per fold {OUT['params'][tag]}; inner gain over raw "
          + ", ".join(f"{OUT['grid'][tag][f].max() - OUT['grid'][tag][f][0, -1]:+.4f}" for f in FOLDS) + f" [{time.time()-t:.0f}s]", flush=True)
torch.save(OUT, WORK / "phase318_smoothed.pt"); print("saved phase318_smoothed.pt")
''',
]
nb = {"cells": [{"cell_type": "markdown" if i == 0 else "code", "metadata": {}, "source": c, **({} if i == 0 else {"outputs": [], "execution_count": None})}
                for i, c in enumerate(CELLS)],
      "metadata": {"kernelspec": {"name": "python3", "display_name": "Python 3", "language": "python"}}, "nbformat": 4, "nbformat_minor": 5}
d = ROOT_OUT / SLUG; d.mkdir(parents=True, exist_ok=True)
o = d / "phase318_spatial_smoothing.ipynb"; o.write_text(json.dumps(nb, indent=1) + "\n")
meta = dict(id="blackpearls1/phase318-spatial-smoothing", title="Phase318 Spatial Smoothing", code_file=o.name, language="python", kernel_type="notebook",
            is_private=True, enable_gpu=False, enable_tpu=False, enable_internet=True, dataset_sources=[], competition_sources=[],
            kernel_sources=["blackpearls1/tda-egnn-phase48-cryptobench-esm3b", "blackpearls1/phase315b-branch-pretrain-cv"])
(d / "kernel-metadata.json").write_text(json.dumps(meta, indent=2) + "\n"); print("wrote", o)
