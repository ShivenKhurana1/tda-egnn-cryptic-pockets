"""Phase 365c: paired chain-level bootstrap of the cross-arm fusion gain.

The fusion rule was selected on val (fuse365.py). This puts an honest interval on its TEST gain.
It is a PAIRED comparison -- same chains, same labels, same residues -- so resampling chains
removes most of the clustering penalty that wrecks the unpaired competitor comparisons. That
asymmetry is the point: internal comparisons can be paired, external ones cannot.

Three seeds; a gain is claimed only if all three exclude zero.
usage: python3 -I fuseci365.py
"""
import json
from pathlib import Path
import numpy as np, torch
from scipy.stats import rankdata

CP = Path(__file__).resolve().parent.parent
ARMS = [("284w1", "phase284/results/phase284w1_full_preds.pt"),
        ("284w2", "phase284/results/phase284w2_full_preds.pt"),
        ("286",   "phase286/results/phase286_full_preds.pt"),
        ("287base", "phase287/results/phase287_base_preds.pt"),
        ("287gattn", "phase287/results/phase287_global_attn_preds.pt")]
REPS, SEEDS = 2000, (365, 1365, 2365)
BEST_ARM = "284w1"          # selected on val by fuse365.py, fixed here

COORDS = json.load(open(CP / "site/coords.json"))
DS = json.load(open(CP / "cryptobench_dataset.json"))


def official_y(pdb, chain, resi, n):
    idx = {r: i for i, r in enumerate(resi)}
    y = np.zeros(n, int)
    for e in DS.get(pdb, []):
        if e.get("apo_chain") != chain:
            continue
        for t in e["apo_pocket_selection"]:
            c, _, num = t.partition("_")
            if c != chain:
                continue
            try:
                num = int(num)
            except ValueError:
                continue
            if num in idx:
                y[idx[num]] = 1
    return y


def auc(p, y):
    npos = int(y.sum()); nneg = len(y) - npos
    if npos == 0 or nneg == 0:
        return np.nan
    r = rankdata(p)
    return (r[y == 1].sum() - npos * (npos + 1) / 2.0) / (npos * nneg)


def ap(p, y):
    o = np.argsort(-p, kind="mergesort"); yt = y[o]
    tp = np.cumsum(yt); fp = np.cumsum(1 - yt)
    return float(np.sum(np.diff(np.r_[0.0, tp / yt.sum()]) * (tp / (tp + fp))))


def logit(x):
    x = np.clip(x, 1e-6, 1 - 1e-6)
    return np.log(x / (1 - x))


P = {}
for name, rel in ARMS:
    S = torch.load(CP / rel, map_location="cpu", weights_only=False)["seeds"]
    for k in sorted(S[0]["test"]):
        key = f"{k[0]}_{k[1]}"
        if key not in COORDS:
            continue
        p = np.mean([S[s]["test"][k]["p"] for s in S], 0).astype(np.float64)
        if len(COORDS[key]["resi"]) != len(p):
            continue
        P.setdefault(name, {})[key] = p

names = [n for n, _ in ARMS]
KEYS = sorted(set.intersection(*[set(P[n]) for n in names]))
Y = {}
for key in KEYS:
    pdb, ch = key.split("_")
    Y[key] = official_y(pdb, ch, COORDS[key]["resi"], len(P[names[0]][key]))

base = np.concatenate([P[BEST_ARM][k] for k in KEYS])
fuse = np.concatenate([np.mean([logit(P[n][k]) for n in names], 0) for k in KEYS])
yall = np.concatenate([Y[k] for k in KEYS])
lens = np.array([len(Y[k]) for k in KEYS]); starts = np.r_[0, np.cumsum(lens)[:-1]]

pt = dict(base_roc=auc(base, yall), fuse_roc=auc(fuse, yall),
          base_pr=ap(base, yall), fuse_pr=ap(fuse, yall))
print(f"point estimates on {len(KEYS)} chains / {len(yall)} residues / {int(yall.sum())} positives")
print(f"  best single arm ({BEST_ARM}): roc {pt['base_roc']:.4f}  pr {pt['base_pr']:.4f}")
print(f"  cross-arm logit fusion:       roc {pt['fuse_roc']:.4f}  pr {pt['fuse_pr']:.4f}")
print(f"  delta:                        roc {pt['fuse_roc']-pt['base_roc']:+.4f}  "
      f"pr {pt['fuse_pr']-pt['base_pr']:+.4f}\n")

out = []
for sd in SEEDS:
    rng = np.random.default_rng(sd)
    droc = np.empty(REPS); dpr = np.empty(REPS); froc = np.empty(REPS)
    for b in range(REPS):
        pick = rng.integers(0, len(KEYS), len(KEYS))
        idx = np.concatenate([np.arange(starts[i], starts[i] + lens[i]) for i in pick])
        yb = yall[idx]
        ab, af = auc(base[idx], yb), auc(fuse[idx], yb)
        droc[b] = af - ab; froc[b] = af
        dpr[b] = ap(fuse[idx], yb) - ap(base[idx], yb)
    r = dict(seed=sd,
             droc=[float(np.percentile(droc, 2.5)), float(np.percentile(droc, 97.5))],
             dpr=[float(np.percentile(dpr, 2.5)), float(np.percentile(dpr, 97.5))],
             se_droc=float(droc.std(ddof=1)), se_fuse_abs=float(froc.std(ddof=1)))
    out.append(r)
    print(f"seed {sd}: d_roc {pt['fuse_roc']-pt['base_roc']:+.4f} "
          f"[{r['droc'][0]:+.4f}, {r['droc'][1]:+.4f}]   "
          f"d_pr {pt['fuse_pr']-pt['base_pr']:+.4f} [{r['dpr'][0]:+.4f}, {r['dpr'][1]:+.4f}]")

allpos = all(r["droc"][0] > 0 for r in out)
allpos_pr = all(r["dpr"][0] > 0 for r in out)
se_paired = float(np.mean([r["se_droc"] for r in out]))
se_abs = float(np.mean([r["se_fuse_abs"] for r in out]))
print(f"\nall three seeds exclude zero -- ROC: {allpos}   PR: {allpos_pr}")
print(f"paired SE of the delta:        {se_paired:.5f}")
print(f"unpaired SE of one AUC:        {se_abs:.5f}   ratio {se_abs/se_paired:.1f}x")
json.dump(dict(point=pt, best_arm=BEST_ARM, n_chains=len(KEYS), seeds=out,
               all_seeds_positive_roc=allpos, all_seeds_positive_pr=allpos_pr,
               se_paired=se_paired, se_unpaired_abs=se_abs),
          open(Path(__file__).resolve().parent / "p365_fuse_ci.json", "w"), indent=1, default=float)
print("wrote p365_fuse_ci.json")
