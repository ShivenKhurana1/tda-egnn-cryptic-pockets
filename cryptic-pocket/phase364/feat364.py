#!/usr/bin/env python3
"""Phase 364 diagnostic, VAL ONLY: which features separate hitting candidates from missing ones?

Decides a design question before any model is written: lacuna's candidates carry features ECLIPSE's
grown pockets do not have (druggability, persistence, crypticity, volume, appears_in_conformers).
Using them means either a source-specific model (two fits on 60 chains) or imputation. Worth it only
if those features actually discriminate. Measured here as per-candidate AUC on the val split.

usage: python3 -I feat364.py <lacuna_val_dir>
"""
import json, sys
from pathlib import Path
import numpy as np

HERE = Path(__file__).resolve().parent
CP = HERE.parent
sys.path.insert(0, str(CP / "phase361")); sys.path.insert(0, str(CP / "phase359")); sys.path.insert(0, str(CP.parent / "tool"))
from extract361 import load, grow, DCC_T
from crypticpocket import structure as S
from cofactors359 import STAGE

ECL_R, ECL_N = 14.0, 10
# appears_in_conformers is a list of conformer indices -> use its length (how many of the 21
# conformers the pocket survives in), which is the quantity lacuna's own crypticity story rests on.
LAC_FEATS = ("druggability", "max_druggability", "persistence", "crypticity",
             "volume_A3", "apo_volume_A3", "n_conformers_seen", "cryptic")


def auc(y, x):
    y = np.asarray(y, bool); x = np.asarray(x, float)
    if y.all() or not y.any(): return float("nan")
    r = np.argsort(np.argsort(x)) + 1.0
    n1, n0 = y.sum(), (~y).sum()
    return float((r[y].sum() - n1 * (n1 + 1) / 2) / (n1 * n0))


def main():
    lac_dir = Path(sys.argv[1])
    val = load("val")
    S.set_residue_map(1)
    rows = []
    for (pdb, chain), (p, y, c, tc_centred) in sorted(val.items()):
        rep = lac_dir / f"{pdb}_{chain}" / "pocket_report.json"
        if not rep.exists(): raise SystemExit(f"missing {pdb}_{chain}")
        parsed = S.chain_parse(str(STAGE / f"{pdb}.cif"), chain)
        ca = parsed["ca"].astype(float)
        assert len(ca) == len(p), f"{pdb}_{chain}: {len(ca)} CA vs {len(p)}"
        num_to_i = {}
        for i, idd in enumerate(parsed["ids"]):
            num_to_i.setdefault(idd["resnum"], i)
        yb = y.astype(bool); tc = ca[yb].mean(0)
        assert np.linalg.norm((tc - ca.mean(0)) - tc_centred) < 1e-3, f"{pdb}_{chain}: frame"

        def add(mem, src, extra):
            if not mem: return
            idx = np.fromiter(mem, int, len(mem)); q = p[idx]
            ctr = (q[:, None] * ca[idx]).sum(0) / max(q.sum(), 1e-9)
            r = dict(key=f"{pdb}_{chain}", src=src, n=len(mem),
                     mean_p=float(q.mean()), max_p=float(q.max()), sum_p=float(q.sum()),
                     hit=bool(np.linalg.norm(ctr - tc) <= DCC_T))
            r.update(extra); rows.append(r)

        for mem in grow(p, ca, ECL_R):
            if len(mem) > ECL_N: mem = mem[np.argsort(-p[mem])[:ECL_N]]
            add(set(mem.tolist()), "ecl", {f: np.nan for f in LAC_FEATS} | {"lac_rank": np.nan})
        for q_ in json.load(open(rep)).get("pockets", []):
            mem = set()
            for tag in q_.get("lining_residues", []):
                try: num = int("".join(ch for ch in tag.split(":")[0][3:] if ch.isdigit() or ch == "-"))
                except ValueError: continue
                if num in num_to_i: mem.add(num_to_i[num])
            ex = {}
            for f in LAC_FEATS:
                if f == "n_conformers_seen":
                    v = q_.get("appears_in_conformers")
                    ex[f] = float(len(v)) if isinstance(v, list) else np.nan
                elif f == "cryptic":
                    ex[f] = float(bool(q_.get("cryptic")))
                else:
                    v = q_.get(f)
                    ex[f] = float(v) if isinstance(v, (int, float)) and not isinstance(v, bool) else np.nan
            ex["lac_rank"] = float(q_.get("rank", np.nan))
            add(mem, "lac", ex)

    E = [r for r in rows if r["src"] == "ecl"]
    L = [r for r in rows if r["src"] == "lac"]
    print(f"val candidates: {len(rows)}  (ECLIPSE {len(E)}, lacuna {len(L)})")
    print(f"hit rate: overall {np.mean([r['hit'] for r in rows]):.3f}  "
          f"ECLIPSE {np.mean([r['hit'] for r in E]):.3f}  lacuna {np.mean([r['hit'] for r in L]):.3f}")

    print("\n=== shared features, AUC for 'is a DCC hit' ===")
    for f in ("mean_p", "max_p", "sum_p", "n"):
        print(f"  {f:22s} all {auc([r['hit'] for r in rows], [r[f] for r in rows]):.3f}   "
              f"ECLIPSE {auc([r['hit'] for r in E], [r[f] for r in E]):.3f}   "
              f"lacuna {auc([r['hit'] for r in L], [r[f] for r in L]):.3f}")

    print("\n=== lacuna-only features, AUC within lacuna candidates ===")
    print("  (this is the fork: if these are near 0.5, shared-features-only wins on parsimony)")
    for f in LAC_FEATS + ("lac_rank",):
        v = [r[f] for r in L]
        ok = ~np.isnan(np.asarray(v, float))
        if ok.sum() < 20: print(f"  {f:22s} too few values ({ok.sum()})"); continue
        a = auc(np.asarray([r['hit'] for r in L])[ok], np.asarray(v, float)[ok])
        print(f"  {f:22s} {a:.3f}   (n={ok.sum()})")

    print("\n=== source indicator ===")
    print(f"  src=lacuna as a predictor: AUC {auc([r['hit'] for r in rows], [r['src']=='lac' for r in rows]):.3f}")
    json.dump(rows, open(HERE / "p364_val_feats.json", "w"),
              default=lambda o: None if (isinstance(o, float) and np.isnan(o)) else o)
    print(f"\nwrote {HERE/'p364_val_feats.json'}")


if __name__ == "__main__":
    main()
