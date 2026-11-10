#!/usr/bin/env python3
"""Phase 330a: where the benchmark set's homology advantage comes from. For each of the 98 benchmark cryptic chains, a CryptoBench homolog
= a CV-pool chain (CryptoBench train+val) with identity >= 0.30 over an alignment covering >= 80% of either chain (Phase 277c used
MMseqs2 --cov-mode 1 at 0.30, against the pretraining pool and CryptoBench train together). Per-protein AUC (Phase 326 rows) split into:
CryptoBench homolog / pretraining-pool homolog only (Phase 277c flag set, no CryptoBench hit) / clean. usage: source330.py"""
import json, sys, warnings
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import numpy as np
warnings.filterwarnings("ignore")
sys.path.insert(0, str(Path(__file__).resolve().parent))
import families330 as F  # noqa: E402
CP = F.CP


def seq_csb(key):
    from crypticpocket.structure import chain_parse
    pdb, ch = key.split("_"); return key, chain_parse(CP / f"phase326/stage/{pdb.lower()}.cif", ch)["seq"]


def best(args):
    q, s, pool = args; top = 0.0
    for k, t in pool:
        if min(len(s), len(t)) / max(len(s), len(t)) < 0.3: continue
        aln = F.AL.align(s, t)[0]; c = aln.counts(); cols = c.identities + c.mismatches; co = aln.coordinates
        cov = max((co[0, -1] - co[0, 0]) / len(s), (co[1, -1] - co[1, 0]) / len(t))
        if cols and cov >= 0.8: top = max(top, c.identities / cols)
    return q, top


if __name__ == "__main__":
    rows = [r for r in json.load(open(CP / "phase326/p326_rows.json")) if r["source"] == "benchmark set"]
    cvk = sorted(json.load(open(Path(__file__).with_name("families330.json")))["chains"])
    with ProcessPoolExecutor(8) as ex: CV = dict(ex.map(F.seq, cvk, chunksize=8)); Q = dict(ex.map(seq_csb, [r["key"] for r in rows]))
    pool = list(CV.items())
    with ProcessPoolExecutor(8) as ex: B = dict(ex.map(best, [(k, s, pool) for k, s in Q.items()]))
    groups = {"CryptoBench homolog": [], "pool homolog only": [], "clean": []}
    for r in rows:
        g = "CryptoBench homolog" if B[r["key"]] >= 0.30 else ("clean" if r["clean"] else "pool homolog only"); groups[g].append(r["auc"])
    for g, a in groups.items(): print(f"  {g:20s} n={len(a):3d}  per-protein AUC {np.mean(a):.3f}" if a else f"  {g}: none")
    ids = np.array(list(B.values())); print(f"  best identity to a CryptoBench chain: median {np.median(ids):.2f}; >= 0.4 {np.sum(ids >= .4)}, >= 0.3 {np.sum(ids >= .3)}")
    json.dump(B, open(Path(__file__).with_name("source330.json"), "w"), indent=1)
