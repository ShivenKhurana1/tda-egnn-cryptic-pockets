"""Phase 366b: is the cryptic-subset failure a model failure or a label-coverage artifact?

The external crypticity benchmark scores with MAIN-SITE labels (one pocket per chain). CryptoBench's
released labels are the UNION of every holo pairing's pocket. If the model is finding a real pocket
that main-site labelling does not mark, the cryptic AUCs should rise sharply under union labels --
and specifically on the chains where the holo pocket is large but the main-site label set is tiny.

usage: python3 -I labels366.py
"""
import json
from pathlib import Path
import numpy as np, torch
from scipy.stats import rankdata, spearmanr

CP = Path(__file__).resolve().parent.parent
L = json.load(open(CP / "phase276/phase276a_crypticity_labels.json"))
COORDS = json.load(open(CP / "site/coords.json"))
DS = json.load(open(CP / "cryptobench_dataset.json"))
ARMS = [("284w1", "phase284/results/phase284w1_full_preds.pt"),
        ("284w2", "phase284/results/phase284w2_full_preds.pt"),
        ("286", "phase286/results/phase286_full_preds.pt"),
        ("287base", "phase287/results/phase287_base_preds.pt"),
        ("287gattn", "phase287/results/phase287_global_attn_preds.pt")]


def auc(p, y):
    npos = int(y.sum()); nneg = len(y) - npos
    if npos == 0 or nneg == 0: return np.nan
    r = rankdata(p)
    return (r[y == 1].sum() - npos * (npos + 1) / 2.0) / (npos * nneg)


def logit(x):
    x = np.clip(x, 1e-6, 1 - 1e-6); return np.log(x / (1 - x))


def union_y(pdb, chain, resi, n):
    idx = {r: i for i, r in enumerate(resi)}
    y = np.zeros(n, int)
    for e in DS.get(pdb, []):
        if e.get("apo_chain") != chain: continue
        for t in e["apo_pocket_selection"]:
            c, _, num = t.partition("_")
            if c != chain: continue
            try: num = int(num)
            except ValueError: continue
            if num in idx: y[idx[num]] = 1
    return y


P, YM, YU = {}, {}, {}
for name, rel in ARMS:
    S = torch.load(CP / rel, map_location="cpu", weights_only=False)["seeds"]
    for k in sorted(S[0]["test"]):
        key = f"{k[0]}_{k[1]}"
        if key not in COORDS: continue
        p = np.mean([S[s]["test"][k]["p"] for s in S], 0).astype(float)
        if len(COORDS[key]["resi"]) != len(p): continue
        P.setdefault(name, {})[key] = p
        YM[key] = S[0]["test"][k]["y"].astype(int)
        YU[key] = union_y(k[0], k[1], COORDS[key]["resi"], len(p))
names = [n for n, _ in ARMS]
KEYS = sorted(set.intersection(*[set(P[n]) for n in names]))
P["fusion"] = {k: np.mean([logit(P[n][k]) for n in names], 0) for k in KEYS}
MODELS = names + ["fusion"]
CR = [k for k in KEYS if L.get(k, {}).get("label") == "cryptic"]
PF = [k for k in KEYS if L.get(k, {}).get("label") == "preformed"]


def both(ks, mn, Y):
    ok = [k for k in ks if 0 < Y[k].sum() < len(Y[k])]
    macro = float(np.nanmean([auc(P[mn][k], Y[k]) for k in ok]))
    pooled = float(auc(np.concatenate([P[mn][k] for k in ok]),
                       np.concatenate([Y[k] for k in ok])))
    return macro, pooled, len(ok)


print("positives on the cryptic chains:")
print(f"  main-site  {sum(int(YM[k].sum()) for k in CR):4d}")
print(f"  union      {sum(int(YU[k].sum()) for k in CR):4d}")
print(f"\n{'model':10s}{'CRYPTIC main':>22s}{'CRYPTIC union':>22s}{'  PREFORMED union':>22s}")
print(f"{'':10s}{'macro':>11s}{'pooled':>11s}{'macro':>11s}{'pooled':>11s}{'macro':>11s}{'pooled':>11s}")
rows = []
for mn in MODELS:
    cm, cp, n1 = both(CR, mn, YM)
    um, up, n2 = both(CR, mn, YU)
    pm, pp, n3 = both(PF, mn, YU)
    rows.append(dict(model=mn, cryptic_main_macro=cm, cryptic_main_pooled=cp,
                     cryptic_union_macro=um, cryptic_union_pooled=up,
                     preformed_union_macro=pm, preformed_union_pooled=pp,
                     gap_union=pm - um))
    print(f"{mn:10s}{cm:11.4f}{cp:11.4f}{um:11.4f}{up:11.4f}{pm:11.4f}{pp:11.4f}")

print("\n--- per cryptic chain, fusion, main vs union ---")
print(f"{'chain':9s}{'apo':>5s}{'holo':>6s}{'pos_m':>7s}{'pos_u':>7s}{'AUC_main':>10s}{'AUC_union':>11s}{'delta':>9s}")
deltas = []
for k in sorted(CR, key=lambda x: L[x]["apo_vox"]):
    am = auc(P["fusion"][k], YM[k]); au = auc(P["fusion"][k], YU[k])
    deltas.append((k, am, au, L[k]["holo_vox"], int(YM[k].sum()), int(YU[k].sum())))
    print(f"{k:9s}{L[k]['apo_vox']:5d}{L[k]['holo_vox']:6d}{int(YM[k].sum()):7d}"
          f"{int(YU[k].sum()):7d}{am:10.4f}{au:11.4f}{au-am:+9.4f}")

d = np.array([x[2] - x[1] for x in deltas])
hv = np.array([float(x[3]) for x in deltas])
ratio = np.array([x[3] / max(x[4], 1) for x in deltas], float)
print(f"\nmean delta from union labels: {d.mean():+.4f}  (improved on {int((d>0.01).sum())}/"
      f"{len(d)} chains, worsened on {int((d<-0.01).sum())})")
r1, p1 = spearmanr(hv, [x[1] for x in deltas])
r2, p2 = spearmanr(ratio, [x[1] for x in deltas])
print(f"Spearman(holo_vox, AUC_main)              = {r1:+.3f}  p={p1:.4f}")
print(f"Spearman(holo_vox/n_main_positives, main) = {r2:+.3f}  p={p2:.4f}")
json.dump(dict(models=rows, per_chain=[dict(chain=x[0], auc_main=x[1], auc_union=x[2],
                                            holo_vox=x[3], pos_main=x[4], pos_union=x[5])
                                       for x in deltas],
               mean_delta=float(d.mean())),
          open(Path(__file__).resolve().parent / "p366_labels.json", "w"), indent=1, default=float)
print("wrote p366_labels.json")
