"""Phase 368: verify the released stack3 weights reproduce their stored reference predictions.

The full csb98 re-run needs four protein language models (~16 GB of downloads against 12 GB free)
so it cannot run on this machine. This verifies the part that CAN run offline: tool_reference.pt
ships the training-time features AND embeddings for three chains, so the featuriser and the
language models can be bypassed and the network plus the 8 released checkpoints checked directly
against the stored 8-model mean.

usage: python3 -I verify368.py <release_dir> <tool_reference.pt>
"""
import sys, os, json
RELEASE, REFPATH = sys.argv[1], sys.argv[2]
sys.path.insert(0, os.path.join(RELEASE, "code"))
import numpy as np
import torch
from crypticpocket.model import load_seed
from crypticpocket.weights import load_assets

dev = torch.device("cpu")
A = load_assets(RELEASE)
REF = torch.load(REFPATH, map_location="cpu", weights_only=False)
models = [load_seed(os.path.join(RELEASE, "stack3_seed%d.pt" % s), A, dev) for s in range(8)]
print("loaded %d seed checkpoints; n_pre=%s topo_dim=%s" % (len(models), A["n_pre"], A["topo_dim"]))

rows = []
for key, r in REF.items():
    with torch.no_grad():
        ps = []
        for m in models:
            lg, _ = m(r["x"].float(), r["pos"].float(), r["edge_index"], r["edge_attr"].float(),
                      r["plm_emb"], r["plm2_emb"], r["plm4_emb"])
            ps.append(torch.sigmoid(lg.squeeze(-1)).numpy())
        mine = np.mean(ps, axis=0)
    # preds is keyed by seed (0..7), each {'p': per-residue probability on the input structure}
    per_seed = [np.asarray(r["preds"][s]["p"], float).ravel() for s in range(8)]
    stored = np.mean(per_seed, axis=0)
    n = min(len(mine), len(stored))
    seed_dmax = max(float(np.abs(np.asarray(mp, float)[:n] - st[:n]).max())
                    for mp, st in zip(ps, per_seed))
    dmax = float(np.abs(mine[:n] - stored[:n]).max())
    dmean = float(np.abs(mine[:n] - stored[:n]).mean())
    y = np.asarray(r["y"], float).ravel()[:n]
    from scipy.stats import rankdata
    n1 = y.sum(); n0 = n - n1
    auc = float((rankdata(mine[:n])[y == 1].sum() - n1 * (n1 + 1) / 2) / (n1 * n0)) if n1 and n0 else float("nan")
    rows.append(dict(chain=key, n_res=int(n), max_abs_diff=dmax, mean_abs_diff=dmean,
                     worst_single_seed_diff=seed_dmax, auc_recomputed=auc, n_pos=int(n1)))
    print("  %-8s n=%4d  ens max|diff|=%.2e  mean=%.2e  worst single seed=%.2e  AUC=%.4f (%d pos)"
          % (key, n, dmax, dmean, seed_dmax, auc, n1))

worst = max(r["max_abs_diff"] for r in rows)
# the release README states the 8-model mean reproduces to within 0.004 in probability
GATE = worst <= 0.004
print("\nworst max|diff| across chains: %.2e   gate (<=0.004, the README's own figure): %s"
      % (worst, "PASSED" if GATE else "FAILED"))
json.dump(dict(rows=rows, worst_max_abs_diff=worst, gate_passed=bool(GATE)),
          open(os.path.join(os.path.dirname(os.path.abspath(__file__)), "p368_verify.json"), "w"),
          indent=1)
print("wrote p368_verify.json")
