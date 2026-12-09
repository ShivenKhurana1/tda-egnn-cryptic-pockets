"""Phase 365e: match the released-checkpoint (s2p) per-residue scores to our 182 test chains and
run the paired comparison. Source: PAM's Zenodo archive, build/s2p_scores_keyed.parquet, which
PAM's README describes as "Skrhak et al.'s released checkpoint scored on every chain".

usage: python3 -I s2p365.py <pam_extract_dir> <project_root> [--boot]
"""
import sys, json, os
import numpy as np, torch
import pyarrow.parquet as pq
from scipy.stats import rankdata, norm

PAMD, CP = sys.argv[1], sys.argv[2]
DO_BOOT = "--boot" in sys.argv
HERE = os.path.dirname(os.path.abspath(__file__))
REPS, SEEDS = 4000, (365, 1365, 2365)

t = pq.read_table(os.path.join(PAMD, "build/s2p_scores_keyed.parquet")).to_pydict()
S2P, splits = {}, {}
for pdb, ch, seq, ic, sp, cry, sc in zip(t["pdb_id"], t["chain"], t["seq_id"], t["icode"],
                                         t["split"], t["is_cryptic"], t["s2p_score"]):
    S2P[(pdb.lower(), ch, int(seq), (ic or "").strip())] = (float(sc), int(cry))
    splits[sp] = splits.get(sp, 0) + 1
print("rows:", len(t["pdb_id"]), " splits:", splits)

COORDS = json.load(open(os.path.join(CP, "site/coords.json")))
DS = json.load(open(os.path.join(CP, "cryptobench_dataset.json")))


def official_y(pdb, chain, resi, n):
    idx = {r: i for i, r in enumerate(resi)}
    y = np.zeros(n, int)
    for e in DS.get(pdb, []):
        if e.get("apo_chain") != chain: continue
        for tok in e["apo_pocket_selection"]:
            c, _, num = tok.partition("_")
            if c != chain: continue
            try: num = int(num)
            except ValueError: continue
            if num in idx: y[idx[num]] = 1
    return y


def auc(p, y):
    npos = int(y.sum()); nneg = len(y) - npos
    if npos == 0 or nneg == 0: return np.nan
    r = rankdata(p)
    return (r[y == 1].sum() - npos * (npos + 1) / 2.0) / (npos * nneg)


def ap(p, y):
    o = np.argsort(-p, kind="mergesort"); yt = y[o]
    tp = np.cumsum(yt); fp = np.cumsum(1 - yt)
    return float(np.sum(np.diff(np.r_[0.0, tp / yt.sum()]) * (tp / (tp + fp))))


ARMS = [("284w1", "phase284/results/phase284w1_full_preds.pt"),
        ("284w2", "phase284/results/phase284w2_full_preds.pt"),
        ("286", "phase286/results/phase286_full_preds.pt"),
        ("287base", "phase287/results/phase287_base_preds.pt"),
        ("287gattn", "phase287/results/phase287_global_attn_preds.pt")]
OURS = {}
for name, rel in ARMS:
    Sd = torch.load(os.path.join(CP, rel), map_location="cpu", weights_only=False)["seeds"]
    for k in sorted(Sd[0]["test"]):
        key = f"{k[0]}_{k[1]}"
        if key not in COORDS: continue
        p = np.mean([Sd[s]["test"][k]["p"] for s in Sd], 0).astype(np.float64)
        if len(COORDS[key]["resi"]) != len(p): continue
        OURS.setdefault(name, {})[key] = p
names = [n for n, _ in ARMS]
KEYS = sorted(set.intersection(*[set(OURS[n]) for n in names]))


def logit(x):
    x = np.clip(x, 1e-6, 1 - 1e-6); return np.log(x / (1 - x))


rows, miss, lab_bad = [], 0, 0
for key in KEYS:
    pdb, ch = key.split("_")
    resi = COORDS[key]["resi"]
    fuse = np.mean([logit(OURS[n][key]) for n in names], 0)
    y_us = official_y(pdb, ch, resi, len(resi))
    for i, r in enumerate(resi):
        hit = S2P.get((pdb, ch, int(r), ""))
        if hit is None:
            miss += 1; continue
        sc, cry = hit
        if cry != y_us[i]: lab_bad += 1
        rows.append((key, sc, cry, y_us[i], fuse[i]))

ch_of = np.array([r[0] for r in rows]); s2p = np.array([r[1] for r in rows])
cryl = np.array([r[2] for r in rows]); yus = np.array([r[3] for r in rows])
fus = np.array([r[4] for r in rows])
print(f"\nmatched residues: {len(rows)}   unmatched: {miss}")
print(f"label disagreements (s2p is_cryptic vs our official union): {lab_bad}")
print(f"positives: s2p {int(cryl.sum())}   ours {int(yus.sum())}")
print(f"\non the {len(yus)} matched residues of our 182 chains:")
print(f"   released checkpoint (s2p)  AUC {auc(s2p, yus):.5f}  AUPRC {ap(s2p, yus):.5f}")
print(f"   our cross-arm fusion       AUC {auc(fus, yus):.5f}  AUPRC {ap(fus, yus):.5f}")
print(f"   (stack3 headline)          AUC 0.91408  AUPRC 0.49549")
print(f"   stack3 - s2p               AUC {0.9140847 - auc(s2p, yus):+.5f}")
print(f"\nSpearman rank corr s2p vs our fusion: "
      f"{np.corrcoef(rankdata(s2p), rankdata(fus))[0,1]:.4f}")

out = dict(n_res=len(rows), n_unmatched=miss, label_disagreements=lab_bad,
           s2p_auc=float(auc(s2p, yus)), s2p_ap=float(ap(s2p, yus)),
           fuse_auc=float(auc(fus, yus)), fuse_ap=float(ap(fus, yus)),
           n_chains=int(len(set(ch_of))))

if DO_BOOT:
    uch, inv = np.unique(ch_of, return_inverse=True)
    groups = [np.where(inv == i)[0] for i in range(len(uch))]
    seedres = []
    for sd in SEEDS:
        rng = np.random.default_rng(sd)
        dif = np.empty(REPS); a1 = np.empty(REPS); a2 = np.empty(REPS)
        for b in range(REPS):
            pick = rng.integers(0, len(uch), len(uch))
            idx = np.concatenate([groups[i] for i in pick])
            yy = yus[idx]
            x1, x2 = auc(s2p[idx], yy), auc(fus[idx], yy)
            a1[b], a2[b], dif[b] = x1, x2, x2 - x1
        r = dict(seed=sd, se_diff=float(dif.std(ddof=1)), se_s2p=float(a1.std(ddof=1)),
                 se_ours=float(a2.std(ddof=1)), corr=float(np.corrcoef(a1, a2)[0, 1]),
                 ci=[float(np.percentile(dif, 2.5)), float(np.percentile(dif, 97.5))])
        seedres.append(r)
        print(f"seed {sd}: paired SE {r['se_diff']:.5f}  CI [{r['ci'][0]:+.5f}, {r['ci'][1]:+.5f}]"
              f"  AUC corr {r['corr']:.4f}")
    se_d = float(np.mean([r["se_diff"] for r in seedres]))
    print(f"\nPAIRED SE (released checkpoint vs ours): {se_d:.5f}")
    print(f"smallest margin reaching p<0.05:         {1.96*se_d:.4f}")
    m = 0.9140847 - out["s2p_auc"]; z = m / se_d
    print(f"stack3 margin {m:+.4f}  z {z:.2f}  p {2*(1-norm.cdf(abs(z))):.6f}  "
          f"CI [{m-1.96*se_d:+.4f}, {m+1.96*se_d:+.4f}]  "
          f"{'SIGNIFICANT' if abs(z)>1.96 else 'not significant'}")
    out.update(seeds=seedres, se_paired=se_d, stack3_margin=float(m), z=float(z),
               p=float(2*(1-norm.cdf(abs(z)))), significant=bool(abs(z) > 1.96))

json.dump(out, open(os.path.join(HERE, "p365_s2p.json"), "w"), indent=1, default=float)
print("wrote p365_s2p.json")
