"""Phase 334 tier 1 screen readout, as prereg334.md defines it: per arm, CV pocket success@3 (Phase 327 grouping, 8 A), candidate
existence at K = 100 any rank, pooled held-out PR, and the pocket-term counts. Ranking only; nothing is adopted from this.
Scores the deployed combination (apo + ligand-free PDB siblings + AlphaFold model), which is what the instrument predicts.
Residue heavy-atom centroids come from the Phase 325 staged apo structures already on disk.
usage: python3 succ334.py <out.json> <phase334_cv_preds_seed0.pt> [more seed files ...]
"""
import json, sys, warnings
from pathlib import Path
import numpy as np, torch
from sklearn.metrics import average_precision_score
CP = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(CP.parent / "tool"))
from crypticpocket.structure import chain_parse            # noqa: E402
# pockets327.py is a script: importing it would run its two top-level lines, which read a records pickle from sys.argv[1].
# Execute the source with exactly those two lines dropped, so the grouping and the hit rule stay the Phase 327 code verbatim.
_src = (CP / "phase327/pockets327.py").read_text().splitlines()
_keep = [l for l in _src if not l.startswith("R = pickle.load(") and not l.startswith("G = {g:")]
assert len(_src) - len(_keep) == 2, len(_src) - len(_keep)
_ns = {}
exec(compile("\n".join(_keep), "pockets327.py", "exec"), _ns)    # noqa: S102
pockets, judge = _ns["pockets"], _ns["judge"]
warnings.filterwarnings("ignore")

OUT = sys.argv[1]; FILES = sys.argv[2:]
CEN = {}
def cen_of(key):
    if key not in CEN:
        pdb, ch = key
        c = chain_parse(CP / f"phase325/stage/{pdb}.cif", ch)
        CEN[key] = np.stack([a.mean(0) for a in c["per"]]).astype(np.float32)
    return CEN[key]

all_mean = lambda v: np.concatenate([v["p"][None], v["ps"].astype(np.float32), v["pa"].astype(np.float32)]).mean(0)
rows = {}; STATS = {}
for f in FILES:
    D = torch.load(f, map_location="cpu", weights_only=False)
    STATS.update({f"{a}": D.get("pocket_stats", {}).get(a) for a in D.get("pocket_stats", {})})
    for arm, by_seed in D["preds"].items():
        if arm.endswith("_sib"): continue
        for seed, preds in by_seed.items():
            succ3, succ1, exists, pp, yy, miss = [], [], [], [], [], 0
            for k, v in preds.items():
                p = all_mean(v); y = np.asarray(v["y"], bool)
                if not 0 < y.sum() < len(y): continue
                try: cen = cen_of(k)
                except Exception: miss += 1; continue
                if len(cen) != len(y): miss += 1; continue
                J = judge(dict(y=y, cen=cen, p=p), pockets(p, cen, "grow", 30, 12.0))
                succ3.append(float(any(j["dcc"] <= 8.0 for j in J[:3]))); succ1.append(float(any(j["dcc"] <= 8.0 for j in J[:1])))
                J100 = judge(dict(y=y, cen=cen, p=p), pockets(p, cen, "grow", 100, 12.0))
                exists.append(float(any(j["dcc"] <= 8.0 for j in J100)))
                pp.append(p); yy.append(y)
            rows.setdefault(arm, {})[int(seed)] = dict(
                n=len(succ3), skipped=miss, success3=float(np.mean(succ3)), success1=float(np.mean(succ1)),
                exists100=float(np.mean(exists)), pooled_pr=float(average_precision_score(np.concatenate(yy), np.concatenate(pp))))
            r = rows[arm][int(seed)]
            print(f"{arm:5s} seed {seed}: n {r['n']:4d} success@3 {r['success3']:.3f} @1 {r['success1']:.3f} "
                  f"exists@K100 {r['exists100']:.3f} pooled PR {r['pooled_pr']:.4f}" + (f"  skipped {miss}" if miss else ""))

print("\nmean over seeds (the screen's ranking statistic):")
base = np.mean([v["success3"] for v in rows.get("base", {}).values()]) if "base" in rows else None
summary = {}
for arm, by_seed in sorted(rows.items()):
    s3 = np.mean([v["success3"] for v in by_seed.values()]); ex = np.mean([v["exists100"] for v in by_seed.values()])
    pr = np.mean([v["pooled_pr"] for v in by_seed.values()])
    summary[arm] = dict(seeds=sorted(by_seed), success3=float(s3), exists100=float(ex), pooled_pr=float(pr),
                        delta_vs_base=(float(s3 - base) if base is not None else None))
    d = f" ({s3 - base:+.3f} vs base)" if base is not None else ""
    print(f"  {arm:5s} seeds {sorted(by_seed)}: success@3 {s3:.3f}{d}, exists@K100 {ex:.3f}, pooled PR {pr:.4f}")
print("\nPhase 332c stored baselines on this instrument: success@3 0.704, cryptic-enriched per-protein AUC 0.7759")
print("screen bar (prereg334.md): an arm needs +0.02 success@3 over base, or a fall in no_site_group, to reach tier 2")
json.dump(dict(per_seed=rows, summary=summary, pocket_stats=STATS), open(OUT, "w"), indent=1); print("wrote", OUT)
