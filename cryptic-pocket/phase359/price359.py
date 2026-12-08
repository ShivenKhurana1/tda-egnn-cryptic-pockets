#!/usr/bin/env python3
"""Phase 359 stage 3: what the modified-residue defect costs the reported test metrics.

A residue dropped by residue map v1 has no score, so its true contribution is unknowable without a
re-ingest and a retrain. What IS computable is a bracket: rank every restored residue as favourably
as possible, then as unfavourably as possible, and see whether the reported numbers can move. A
neighbour-imputed point estimate sits between the two (predictions are spatially smooth).

usage: python3 -I price359.py <out.json>
"""
import json, sys
from pathlib import Path
import numpy as np
from scipy.spatial import cKDTree
from sklearn.metrics import average_precision_score, roc_auc_score

HERE = Path(__file__).resolve().parent
CP = HERE.parent
sys.path.insert(0, str(HERE)); sys.path.insert(0, str(CP.parent / "tool"))
from crypticpocket import structure as S
from cofactors359 import STAGE, DATASET
from stage2_359 import TOP_K, load_arms, boot

IMPUTE_R = 10.0


def p_at_k(y, p, k=TOP_K):
    return float(y[np.argsort(-p)[:k]].mean())


def metrics(y, p):
    return dict(p20=p_at_k(y, p),
                ap=float(average_precision_score(y, p)) if 0 < y.sum() < len(y) else None,
                auc=float(roc_auc_score(y, p)) if 0 < y.sum() < len(y) else None)


def main():
    out_path = Path(sys.argv[1])
    ds = json.load(open(DATASET))
    arms, y_ref, keys = load_arms()
    cons = {k: np.mean(np.stack([arms[n][k] for n in arms]), 0) for k in keys}

    rows = []
    for pdb, chain in keys:
        path = str(STAGE / f"{pdb}.cif")
        S.set_residue_map(1); v1 = S.chain_parse(path, chain)
        S.set_residue_map(2); v2 = S.chain_parse(path, chain)
        y1, p1 = y_ref[(pdb, chain)], cons[(pdb, chain)]
        assert len(v1["ids"]) == len(y1), f"{pdb}_{chain}: v1 parse {len(v1['ids'])} vs y {len(y1)}"

        # The ingestion labels one record per chain, not the union: on all 182 test chains `y`
        # reproduces exactly one record's apo_pocket_selection. Recover that record and reuse its
        # selection for the restored residues, so the v2 label vector is the same rule as v1's.
        rn1 = [str(i["resnum"]) for i in v1["ids"]]
        recs = [r for r in ds.get(pdb, []) if r.get("apo_chain") == chain]
        lab = None
        for r in recs:
            s = {str(x).split("_")[-1] for x in r.get("apo_pocket_selection", [])}
            if np.array_equal(np.asarray([x in s for x in rn1]), np.asarray(y_ref[(pdb, chain)], bool)):
                lab = s
                break
        assert lab is not None, f"no record reproduces y for {pdb}_{chain}"
        keep1 = {(i["resnum"], i["icode"]) for i in v1["ids"]}
        new_idx = [j for j, i in enumerate(v2["ids"]) if (i["resnum"], i["icode"]) not in keep1]
        if not new_idx:
            rows.append(dict(key=f"{pdb}_{chain}", n_new=0, n_new_label=0,
                             base=metrics(y1, p1), best=metrics(y1, p1),
                             worst=metrics(y1, p1), imputed=metrics(y1, p1)))
            continue

        # v2 label vector, and the v1 score lifted into v2 order
        y2 = np.asarray([str(i["resnum"]) in lab for i in v2["ids"]], np.int8)
        old_pos = {(i["resnum"], i["icode"]): t for (i, t) in zip(v1["ids"], range(len(y1)))}
        p2 = np.zeros(len(v2["ids"])); known = np.zeros(len(v2["ids"]), bool)
        for j, i in enumerate(v2["ids"]):
            k = (i["resnum"], i["icode"])
            if k in old_pos:
                p2[j] = p1[old_pos[k]]; known[j] = True
        assert int(known.sum()) == len(y1)
        # the restored residues' labels must agree with v1 where both exist
        assert np.array_equal(y2[known].astype(bool), y1.astype(bool)), f"label mismatch {pdb}_{chain}"

        lo, hi = float(p1.min()) - 1.0, float(p1.max()) + 1.0
        best = p2.copy(); worst = p2.copy()
        for j in new_idx:
            best[j] = hi if y2[j] else lo
            worst[j] = lo if y2[j] else hi

        # neighbour imputation from the scored residues, on CA distance
        ca2 = v2["ca"]; kn = np.flatnonzero(known)
        tree = cKDTree(ca2[kn])
        imp = p2.copy()
        for j in new_idx:
            nb = tree.query_ball_point(ca2[j], IMPUTE_R)
            imp[j] = float(p2[kn[nb]].mean()) if nb else float(p1.mean())

        rows.append(dict(key=f"{pdb}_{chain}", n_new=len(new_idx),
                         n_new_label=int(y2[new_idx].sum()),
                         n_res_v1=len(y1), n_res_v2=len(y2),
                         resnames=sorted({v2["ids"][j]["resname"] for j in new_idx}),
                         base=metrics(y1, p1), best=metrics(y2, best),
                         worst=metrics(y2, worst), imputed=metrics(y2, imp)))

    aff = [r for r in rows if r["n_new"]]
    affl = [r for r in rows if r["n_new_label"]]
    res = dict(n_test_chains=len(rows), n_chains_with_restored=len(aff),
               n_chains_losing_a_label=len(affl),
               total_restored=int(sum(r["n_new"] for r in rows)),
               total_restored_labels=int(sum(r["n_new_label"] for r in rows)),
               chains_losing_a_label=[dict(key=r["key"], n_new=r["n_new"],
                                           n_new_label=r["n_new_label"],
                                           resnames=r["resnames"]) for r in affl],
               rows=rows)

    def agg(sub, label):
        d = {"label": label, "n": len(sub)}
        for m in ("p20", "ap", "auc"):
            b = [r["base"][m] for r in sub if r["base"][m] is not None]
            for v in ("best", "worst", "imputed"):
                x = [r[v][m] for r in sub if r["base"][m] is not None]
                diff = [q - w for w, q in zip(b, x)]
                d[f"{m}_{v}"] = dict(mean=float(np.mean(x)), delta=float(np.mean(diff)),
                                     ci=boot(diff, np.random.default_rng(11)))
            d[f"{m}_base"] = float(np.mean(b))
        return d

    res["all"] = agg(rows, "all 182 test chains")
    res["restored"] = agg(aff, "chains with a restored residue")
    res["label_loss"] = agg(affl, "chains losing a labelled residue")
    out_path.write_text(json.dumps(res, indent=1))
    print(f"wrote {out_path}\n")
    print(f"test chains with a residue restored by v2: {res['n_chains_with_restored']}/182")
    print(f"test chains losing a LABELLED residue to v1: {res['n_chains_losing_a_label']}")
    print(f"residues restored in total: {res['total_restored']}, of which labelled: {res['total_restored_labels']}\n")
    for c in res["chains_losing_a_label"]:
        print(f"  {c['key']:9s} +{c['n_new']:3d} residues, {c['n_new_label']:2d} labelled   {','.join(c['resnames'])}")
    for g in ("all", "restored", "label_loss"):
        d = res[g]
        print(f"\n{d['label']} (n={d['n']})")
        for m in ("p20", "ap", "auc"):
            print(f"   {m:4s} reported {d[m+'_base']:.4f} | best {d[m+'_best']['mean']:.4f} "
                  f"({d[m+'_best']['delta']:+.4f}) | imputed {d[m+'_imputed']['mean']:.4f} "
                  f"({d[m+'_imputed']['delta']:+.4f}) | worst {d[m+'_worst']['mean']:.4f} "
                  f"({d[m+'_worst']['delta']:+.4f})")


if __name__ == "__main__":
    main()
