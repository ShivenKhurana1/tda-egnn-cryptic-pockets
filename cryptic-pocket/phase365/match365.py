"""Match PAM's per-residue test scores to our 182 CryptoBench test chains, residue by residue.
Checks PAM's labels against our rebuilt official-union labels, then measures the true correlation
between PAM and our scorers. PAM data dir is argv[1]; our project root argv[2]."""
import sys, json, os
import numpy as np, torch
from scipy.stats import rankdata
PAMD, CP = sys.argv[1], sys.argv[2]
SCR = "/private/tmp/claude-502/s/015024508289/scratchpad/p365"

pam_s = np.load(f"{SCR}/pam_score.npy"); pam_y = np.load(f"{SCR}/pam_y.npy")
pam_key = json.load(open(f"{SCR}/pam_key.json"))
PAM = {}
for kk, s, yy in zip(pam_key, pam_s, pam_y):
    apo, ch, seq, ic = kk.split("|")
    PAM[(apo[:4].lower(), ch, seq.strip(), ic.strip())] = (float(s), int(yy))
print(f"PAM residues indexed: {len(PAM)}  (chains: {len({(a,c) for a,c,_,_ in PAM})})")

COORDS = json.load(open(os.path.join(CP, "site/coords.json")))
DS = json.load(open(os.path.join(CP, "cryptobench_dataset.json")))

def official_y(pdb, chain, resi, n):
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

ARMS = [("284w1","phase284/results/phase284w1_full_preds.pt"),
        ("284w2","phase284/results/phase284w2_full_preds.pt"),
        ("286","phase286/results/phase286_full_preds.pt"),
        ("287base","phase287/results/phase287_base_preds.pt"),
        ("287gattn","phase287/results/phase287_global_attn_preds.pt")]
OURS = {}
for name, rel in ARMS:
    S = torch.load(os.path.join(CP, rel), map_location="cpu", weights_only=False)["seeds"]
    for k in sorted(S[0]["test"]):
        key = f"{k[0]}_{k[1]}"
        if key not in COORDS: continue
        p = np.mean([S[s]["test"][k]["p"] for s in S], 0).astype(np.float64)
        if len(COORDS[key]["resi"]) != len(p): continue
        OURS.setdefault(name, {})[key] = p
names = [n for n,_ in ARMS]
KEYS = sorted(set.intersection(*[set(OURS[n]) for n in names]))
print(f"our chains: {len(KEYS)}")

def logit(x):
    x = np.clip(x, 1e-6, 1-1e-6); return np.log(x/(1-x))

rows = []
miss_chain, miss_res, lab_mismatch, matched = [], 0, 0, 0
for key in KEYS:
    pdb, ch = key.split("_")
    resi = COORDS[key]["resi"]
    if not any((pdb, ch, str(r).strip(), "") in PAM or (pdb, ch, str(r).strip()) == None for r in resi[:5]):
        # try: is this chain present in PAM at all?
        if not any(a == pdb and c == ch for a, c, _, _ in PAM):
            miss_chain.append(key); continue
    fuse = np.mean([logit(OURS[n][key]) for n in names], 0)
    best = OURS["284w1"][key]
    y_us = official_y(pdb, ch, resi, len(resi))
    for i, r in enumerate(resi):
        hit = PAM.get((pdb, ch, str(r).strip(), ""))
        if hit is None:
            miss_res += 1; continue
        ps, py = hit
        if py != y_us[i]: lab_mismatch += 1
        rows.append((key, ps, py, y_us[i], fuse[i], best[i])); matched += 1

print(f"\nchains absent from PAM: {len(miss_chain)} {miss_chain[:8]}")
print(f"residues matched: {matched}   residues not found in PAM: {miss_res}")
print(f"LABEL DISAGREEMENTS (PAM y vs our rebuilt official union): {lab_mismatch} "
      f"({lab_mismatch/max(matched,1)*100:.3f}%)")

ch_of = np.array([r[0] for r in rows])
pam = np.array([r[1] for r in rows]); pyl = np.array([r[2] for r in rows])
yus = np.array([r[3] for r in rows]); fus = np.array([r[4] for r in rows])
bst = np.array([r[5] for r in rows])
print(f"\npositives: PAM labels {int(pyl.sum())}   our labels {int(yus.sum())}")
np.savez(f"{SCR}/matched.npz", ch=ch_of, pam=pam, pam_y=pyl, y=yus, fuse=fus, best=bst)

def auc(p, y):
    npos = int(y.sum()); nneg = len(y)-npos
    r = rankdata(p)
    return (r[y==1].sum() - npos*(npos+1)/2.0)/(npos*nneg)

for lab, yy in (("PAM's labels", pyl), ("our official-union labels", yus)):
    print(f"\non {len(yy)} matched residues, {lab} ({int(yy.sum())} pos):")
    print(f"   PAM            AUC {auc(pam, yy):.5f}")
    print(f"   our fusion     AUC {auc(fus, yy):.5f}")
    print(f"   our best arm   AUC {auc(bst, yy):.5f}")

# true correlation between scorers, on ranks (what the AUC bootstrap actually depends on)
rp, rf = rankdata(pam)/len(pam), rankdata(fus)/len(fus)
print(f"\nSpearman rank correlation PAM vs our fusion: {np.corrcoef(rp, rf)[0,1]:.4f}")
print(f"Pearson on logits:  {np.corrcoef(logit(np.clip(pam,1e-6,1-1e-6)), fus)[0,1]:.4f}")
print("saved matched.npz")
