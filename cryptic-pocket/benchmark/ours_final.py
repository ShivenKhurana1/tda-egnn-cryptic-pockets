"""Residue-level metrics of the final model (stack3: ESM2-3B input + ESM2-650M, ProtT5 and SaProt branches, 8 seeds; Phase 322e run with structure-averaged inference over the apo chain, its ligand-free PDB siblings and its AlphaFold DB model, converted by phase322/allavg_preds.py; the same run's apo-only arm gives ours_final_apo.json)
on CryptoBench's official union-of-pockets labels, with the same protocol as pocket_level/official_labels.py: threshold tuned for MCC on
the 60 val chains, pooled over all test residues and per-protein (macro, chains with both classes). Writes ours_final.json.
usage: python3 ours_final.py <stack3 test preds .pt>  (writes ours_final.json; rename for the apo arm)"""
import json, sys
import numpy as np, torch
from sklearn.metrics import roc_auc_score, average_precision_score, matthews_corrcoef, f1_score
S = torch.load(sys.argv[1], map_location="cpu", weights_only=False)["stack3"]["seeds"]
KV, KT = sorted(S[0]["val"]), sorted(S[0]["test"])
yv = {k: S[0]["val"][k]["y"].astype(int) for k in KV}; yt = {k: S[0]["test"][k]["y"].astype(int) for k in KT}

def metrics(pv, pt):
    pvc, yvc = np.concatenate([pv[k] for k in KV]), np.concatenate([yv[k] for k in KV])
    ts = np.quantile(pvc, np.linspace(.5, .999, 200)); thr = ts[int(np.argmax([matthews_corrcoef(yvc, pvc >= t) for t in ts]))]
    ptc, ytc = np.concatenate([pt[k] for k in KT]), np.concatenate([yt[k] for k in KT])
    pooled = dict(roc=roc_auc_score(ytc, ptc), pr=average_precision_score(ytc, ptc), mcc=matthews_corrcoef(ytc, ptc >= thr), f1=f1_score(ytc, ptc >= thr))
    ks = [k for k in KT if 0 < yt[k].sum() < len(yt[k])]
    macro = dict(roc=np.mean([roc_auc_score(yt[k], pt[k]) for k in ks]), pr=np.mean([average_precision_score(yt[k], pt[k]) for k in ks]),
                 mcc=np.mean([matthews_corrcoef(yt[k], pt[k] >= thr) for k in ks]), f1=np.mean([f1_score(yt[k], pt[k] >= thr, zero_division=0) for k in ks]))
    return dict(pooled=pooled, macro=macro, thr=float(thr), n_macro=len(ks))

ens = metrics(*({k: np.mean([S[s][sp][k]["p"] for s in S], 0) for k in (KV if sp == "val" else KT)} for sp in ("val", "test")))
singles = [metrics({k: S[s]["val"][k]["p"] for k in KV}, {k: S[s]["test"][k]["p"] for k in KT}) for s in S]
mean_single = {lvl: {m: float(np.mean([r[lvl][m] for r in singles])) for m in ("roc", "pr", "mcc", "f1")} for lvl in ("pooled", "macro")}
ytc = np.concatenate([yt[k] for k in KT])
out = dict(n_chains=len(KT), n_res=int(len(ytc)), pos=float(ytc.mean()), thr=ens["thr"], n_macro=ens["n_macro"], pooled=ens["pooled"], macro=ens["macro"], mean_single=mean_single)
for tag, r in (("8-seed ensemble", ens), ("mean single seed", mean_single)):
    for lvl in ("pooled", "macro"):
        x = r[lvl]; print(f"{tag:16s} {lvl:6s} ROC {x['roc']:.4f} PR {x['pr']:.4f} MCC {x['mcc']:.4f} F1 {x['f1']:.4f}")
json.dump(out, open("ours_final.json", "w"), indent=1, default=float)
