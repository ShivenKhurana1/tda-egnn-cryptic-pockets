"""Phase 365b: does cross-arm fusion beat the best single arm?

ECLIPSE's headline is one 8-seed ensemble of one architecture. Five 8-seed runs of DIFFERENT arms
sit on disk for the same 182 test chains and 60 val chains. Architectural diversity usually buys
more than seed diversity, and PR-AUC -- the metric where the comparator field is closest -- is
where ensembling tends to pay. This tests that, with the fusion rule chosen on VAL and reported
once on TEST.

Selection is on val only. Every rule is printed for both splits so the selection is auditable.
usage: python3 -I fuse365.py     (run from phase365/)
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


# per-arm, per-split, per-chain ensemble probability; labels from the official union
P = {}; Y = {}
for name, rel in ARMS:
    S = torch.load(CP / rel, map_location="cpu", weights_only=False)["seeds"]
    for split in ("val", "test"):
        for k in sorted(S[0][split]):
            key = f"{k[0]}_{k[1]}"
            if key not in COORDS:
                continue
            p = np.mean([S[s][split][k]["p"] for s in S], 0).astype(np.float64)
            if len(COORDS[key]["resi"]) != len(p):
                continue
            P.setdefault((split, name), {})[key] = p
            if (split, key) not in Y:
                Y[(split, key)] = official_y(k[0], k[1], COORDS[key]["resi"], len(p))

names = [n for n, _ in ARMS]
KEYS = {sp: sorted(set.intersection(*[set(P[(sp, n)]) for n in names])) for sp in ("val", "test")}
print("chains in common:", {sp: len(KEYS[sp]) for sp in KEYS})


def pooled(sp, per_chain):
    p = np.concatenate([per_chain[k] for k in KEYS[sp]])
    y = np.concatenate([Y[(sp, k)] for k in KEYS[sp]])
    return auc(p, y), ap(p, y), len(y), int(y.sum())


def rules(sp):
    out = {}
    for n in names:
        out["arm " + n] = {k: P[(sp, n)][k] for k in KEYS[sp]}
    out["fuse prob-mean"] = {k: np.mean([P[(sp, n)][k] for n in names], 0) for k in KEYS[sp]}
    # rank-mean must be computed within chain, so chain length cannot bias the average
    out["fuse rank-mean"] = {k: np.mean([rankdata(P[(sp, n)][k]) / len(P[(sp, n)][k])
                                         for n in names], 0) for k in KEYS[sp]}
    out["fuse logit-mean"] = {k: np.mean([np.log(np.clip(P[(sp, n)][k], 1e-6, 1 - 1e-6) /
                                                 (1 - np.clip(P[(sp, n)][k], 1e-6, 1 - 1e-6)))
                                          for n in names], 0) for k in KEYS[sp]}
    out["fuse max"] = {k: np.max([P[(sp, n)][k] for n in names], 0) for k in KEYS[sp]}
    return out


res = {}
for sp in ("val", "test"):
    R = rules(sp)
    res[sp] = {}
    for tag, pc in R.items():
        a, p, nres, npos = pooled(sp, pc)
        res[sp][tag] = dict(roc=float(a), pr=float(p), n_res=nres, n_pos=npos)

hdr = f"{'rule':20s} {'VAL roc':>8s} {'VAL pr':>7s} | {'TEST roc':>8s} {'TEST pr':>7s}"
print("\n" + hdr); print("-" * len(hdr))
for tag in res["val"]:
    v, t = res["val"][tag], res["test"][tag]
    print(f"{tag:20s} {v['roc']:8.4f} {v['pr']:7.4f} | {t['roc']:8.4f} {t['pr']:7.4f}")

best_arm_val = max((n for n in res["val"] if n.startswith("arm ")), key=lambda n: res["val"][n]["roc"])
best_rule_val = max(res["val"], key=lambda n: res["val"][n]["roc"])
print(f"\nselected on VAL roc:  best single arm = {best_arm_val}   best rule overall = {best_rule_val}")
ba, br = res["test"][best_arm_val], res["test"][best_rule_val]
print(f"TEST, best single arm ({best_arm_val}):   roc {ba['roc']:.4f}  pr {ba['pr']:.4f}")
print(f"TEST, val-selected rule ({best_rule_val}): roc {br['roc']:.4f}  pr {br['pr']:.4f}")
print(f"delta from fusion:                      roc {br['roc'] - ba['roc']:+.4f}  pr {br['pr'] - ba['pr']:+.4f}")

json.dump(dict(arms=names, keys={k: len(v) for k, v in KEYS.items()}, results=res,
               best_arm_val=best_arm_val, best_rule_val=best_rule_val),
          open(Path(__file__).resolve().parent / "p365_fuse.json", "w"), indent=1, default=float)
print("wrote p365_fuse.json")
