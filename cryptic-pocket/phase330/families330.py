#!/usr/bin/env python3
"""Phase 330a: sequence families of the 760 CryptoBench train+val chains (the CV pool). Pairs whose lengths are within a factor 0.8 are
aligned locally (BLOSUM62, gap open -10, extend -0.5); a pair is homologous when identity over aligned columns is >= MIN_ID and the
alignment covers >= 80% of BOTH chains (MMseqs2 -c 0.8 --cov-mode 0). MIN_ID = 0.40: at 0.30 (the MMseqs2 default, here without its
e-value filter) 107 families crossed CryptoBench's folds, but those cross-fold pairs are remote (median identity 0.32, 92% below 0.40,
no shared UniProt accession; foldcheck330.py), so 0.40 is the level at which the benchmark itself separates its folds.
Families are formed MMseqs2-style (greedy set cover): the chain with the most unassigned homologs becomes a representative and takes
them; repeat. Version 1 (coverage of the shorter chain only, single linkage) chained 583 chains into one family and split 16 families
across CryptoBench's homology-separated folds, so it was replaced before any training used it. Output: family id and size
per chain, plus how the families sit in the four CryptoBench folds (a family split across folds means the folds are not fully
homology-separated). usage: families330.py <p327_records.pkl> <out.json>"""
import json, pickle, sys, warnings
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import numpy as np
warnings.filterwarnings("ignore")
CP = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(CP.parent / "tool"))
from Bio import Align  # noqa: E402
from Bio.Align import substitution_matrices  # noqa: E402

AL = Align.PairwiseAligner(mode="local", substitution_matrix=substitution_matrices.load("BLOSUM62"), open_gap_score=-10, extend_gap_score=-0.5)


def seq(key):
    from crypticpocket.structure import chain_parse
    pdb, ch = key.split("_"); return key, chain_parse(CP / f"phase325/stage/{pdb}.cif", ch)["seq"]


def pair(args):
    i, j, a, b = args
    if min(len(a), len(b)) / max(len(a), len(b)) < 0.8: return None   # 80% coverage of both is impossible
    aln = AL.align(a, b)[0]; c = aln.counts(); cols = c.identities + c.mismatches
    co = aln.coordinates; cov = min((co[0, -1] - co[0, 0]) / len(a), (co[1, -1] - co[1, 0]) / len(b))
    return (i, j, c.identities / cols, cov) if cols and c.identities / cols >= 0.30 and cov >= 0.80 else None


if __name__ == "__main__":
    keys = sorted(r["key"] for r in pickle.load(open(sys.argv[1], "rb")) if r["group"] == "cv")
    with ProcessPoolExecutor(8) as ex: S = dict(ex.map(seq, keys, chunksize=8))
    jobs = [(i, j, S[keys[i]], S[keys[j]]) for i in range(len(keys)) for j in range(i + 1, len(keys))]
    with ProcessPoolExecutor(8) as ex: allh = [h for h in ex.map(pair, jobs, chunksize=500) if h]
    MIN_ID = 0.40; hits = [(i, j) for i, j, idn, cv in allh if idn >= MIN_ID]
    json.dump([[keys[i], keys[j], round(idn, 4), round(cv, 4)] for i, j, idn, cv in allh], open(sys.argv[2].replace(".json", "_pairs.json"), "w"))
    n = len(keys); nb = [set() for _ in range(n)]
    for i, j in hits: nb[i].add(j); nb[j].add(i)
    lab = -np.ones(n, int); f = 0
    while (lab < 0).any():
        free = np.where(lab < 0)[0]; r = max(free, key=lambda i: (sum(lab[j] < 0 for j in nb[i]), -i))
        lab[[r] + [j for j in nb[r] if lab[j] < 0]] = f; f += 1
    size = np.bincount(lab)
    D = json.load(open(CP / "phase276/cryptobench_folds.json")); fold = {p: int(k.split("-")[1]) for k, v in D.items() if k.startswith("train-") for p in v}
    fam = {k: dict(family=int(lab[i]), size=int(size[lab[i]]), fold=fold.get(k.split("_")[0])) for i, k in enumerate(keys)}
    json.dump(dict(rule="local BLOSUM62, identity >= 0.40 over aligned columns, coverage >= 0.80 of both chains, greedy set cover",
                   n_pairs=len(hits), chains=fam), open(sys.argv[2], "w"), indent=1)
    sz = np.array([v["size"] for v in fam.values()])
    print(f"chains {n} | homologous pairs {len(hits)} | families {len(size)} | singletons {np.sum(size == 1)}")
    print(f"chains by family size: 1: {np.mean(sz == 1):.2f}, 2-3: {np.mean((sz >= 2) & (sz <= 3)):.2f}, 4-9: {np.mean((sz >= 4) & (sz <= 9)):.2f}, >=10: {np.mean(sz >= 10):.2f}; largest {size.max()}")
    split = [f for f in range(len(size)) if len({v["fold"] for v in fam.values() if v["family"] == f}) > 1]
    print(f"families spanning more than one fold: {len(split)} ({sum(size[f] for f in split)} chains)")
    w = 1 / sz; print(f"1/size weights: effective sample size {w.sum() ** 2 / (w ** 2).sum():.0f} of {n}; 1/sqrt {(1 / np.sqrt(sz)).sum() ** 2 / (1 / sz).sum():.0f}")
