#!/usr/bin/env python3
"""Phase 359 stage 2, oracle bound (not pre-registered; added to price the fix).

Upper bound on what any occupancy feature could recover: suppress the residues lining a buried
stripped hetero group, then recompute the ranking metrics. This is the ceiling, not an estimate --
a real feature would have to learn the suppression rather than be handed it, and the oracle also
suppresses any true positive that happens to line the group.

usage: python3 -I oracle359.py <out.json>
"""
import json, sys
from pathlib import Path
import numpy as np
from scipy.spatial import cKDTree
from sklearn.metrics import average_precision_score, roc_auc_score

HERE = Path(__file__).resolve().parent
CP = HERE.parent
sys.path.insert(0, str(HERE)); sys.path.insert(0, str(CP.parent / "tool"))
from crypticpocket.structure import AA1, chain_parse
from cofactors359 import STAGE, BURIED_ENCLOSURE, ENCLOSURE_R, NEAR_CHAIN, stripped_groups
from stage2_359 import NEAR_GROUP, TOP_K, load_arms, boot

def p_at_k(y, p, k=TOP_K):
    return float(y[np.argsort(-p)[:k]].mean())

def main():
    out_path = Path(sys.argv[1])
    arms, y_ref, keys = load_arms()
    cons = {k: np.mean(np.stack([arms[n][k] for n in arms]), 0) for k in keys}

    lining_of, stats = {}, []
    for pdb, chain in keys:
        path = STAGE / f"{pdb}.cif"
        ch = chain_parse(str(path), chain); per = ch["per"]
        tree = cKDTree(np.concatenate(per))
        dmins = []
        for g in stripped_groups(str(path), set(AA1)):
            if g["cls"] != "cofactor" or float(tree.query(g["xyz"])[0].min()) > NEAR_CHAIN:
                continue
            if float(np.mean([len(tree.query_ball_point(a, ENCLOSURE_R)) for a in g["xyz"]])) < BURIED_ENCLOSURE:
                continue
            gt = cKDTree(g["xyz"])
            dmins.append(np.asarray([gt.query(q)[0].min() for q in per]))
        lin = (np.minimum.reduce(dmins) <= NEAR_GROUP) if dmins else np.zeros(len(per), bool)
        lining_of[(pdb, chain)] = lin
        y, p = y_ref[(pdb, chain)], cons[(pdb, chain)]
        q = p.copy(); q[lin] = -1.0
        stats.append(dict(key=f"{pdb}_{chain}", affected=bool(lin.any()),
                          n_lining=int(lin.sum()), n_lining_pos=int((lin & (y == 1)).sum()),
                          p20=p_at_k(y, p), p20_oracle=p_at_k(y, q),
                          ap=average_precision_score(y, p) if 0 < y.sum() < len(y) else None,
                          ap_oracle=average_precision_score(y, q) if 0 < y.sum() < len(y) else None,
                          auc=roc_auc_score(y, p) if 0 < y.sum() < len(y) else None,
                          auc_oracle=roc_auc_score(y, q) if 0 < y.sum() < len(y) else None))

    def blk(rows, label):
        d = {}
        for m in ("p20", "ap", "auc"):
            a = [r[m] for r in rows if r[m] is not None]
            b = [r[m + "_oracle"] for r in rows if r[m] is not None]
            diff = [y - x for x, y in zip(a, b)]
            d[m] = dict(n=len(a), base=float(np.mean(a)), oracle=float(np.mean(b)),
                        delta=float(np.mean(diff)), ci_delta=boot(diff, np.random.default_rng(7)))
        d["label"] = label; d["n_chains"] = len(rows)
        return d

    res = dict(all=blk(stats, "all 182 test chains"),
               affected=blk([r for r in stats if r["affected"]], "chains with a buried stripped group"),
               unaffected=blk([r for r in stats if not r["affected"]], "chains without one"),
               n_lining_pos_total=int(sum(r["n_lining_pos"] for r in stats)),
               n_lining_total=int(sum(r["n_lining"] for r in stats)),
               rows=stats)
    out_path.write_text(json.dumps(res, indent=1))
    print(f"wrote {out_path}\n")
    print(f"true positives the oracle also suppresses: {res['n_lining_pos_total']} of {res['n_lining_total']} lining residues\n")
    for g in ("all", "affected", "unaffected"):
        d = res[g]
        print(f"{d['label']} (n={d['n_chains']})")
        for m in ("p20", "ap", "auc"):
            x = d[m]
            print(f"   {m:4s} {x['base']:.4f} -> {x['oracle']:.4f}   delta {x['delta']:+.4f} "
                  f"95% CI [{x['ci_delta'][0]:+.4f}, {x['ci_delta'][1]:+.4f}]")
        print()

if __name__ == "__main__":
    main()
