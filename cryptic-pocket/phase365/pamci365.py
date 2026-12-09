"""Phase 365d: the paired comparison against PAM, on 54,981 residues PAM and ECLIPSE both score.

PAM's per-residue test predictions were published (Zenodo 10.5281/zenodo.23882678, CC BY 4.0),
which makes the paired test the SOTA report called for actually runnable. Our side is the on-disk
cross-arm fusion, not the blocked stack3 checkpoint, so this measures the PAIRED STANDARD ERROR
of a PAM-vs-ECLIPSE comparison -- the quantity that decides whether any margin is defensible.

usage: python3 -I pamci365.py   (reads matched.npz built by the matcher; writes p365_pam_ci.json)
"""
import json
from pathlib import Path
import numpy as np
from scipy.stats import rankdata, norm

SCR = "/private/tmp/claude-502/s/015024508289/scratchpad/p365"
HERE = Path(__file__).resolve().parent
REPS, SEEDS = 4000, (365, 1365, 2365)

d = np.load(f"{SCR}/matched.npz", allow_pickle=True)
ch, pam, fuse, best, y = d["ch"], d["pam"], d["fuse"], d["best"], d["y"]
uch, inv = np.unique(ch, return_inverse=True)
groups = [np.where(inv == i)[0] for i in range(len(uch))]
print(f"{len(y)} residues, {len(uch)} chains, {int(y.sum())} positives ({y.mean()*100:.2f}%)")


def auc(p, yy):
    npos = int(yy.sum()); nneg = len(yy) - npos
    if npos == 0 or nneg == 0: return np.nan
    r = rankdata(p)
    return (r[yy == 1].sum() - npos * (npos + 1) / 2.0) / (npos * nneg)


pt = dict(pam=auc(pam, y), fuse=auc(fuse, y), best=auc(best, y))
print(f"PAM {pt['pam']:.5f}   our fusion {pt['fuse']:.5f}   our best arm {pt['best']:.5f}")
print(f"fusion - PAM = {pt['fuse']-pt['pam']:+.5f}\n")

out = []
for sd in SEEDS:
    rng = np.random.default_rng(sd)
    dif = np.empty(REPS); a_pam = np.empty(REPS); a_fus = np.empty(REPS)
    for b in range(REPS):
        pick = rng.integers(0, len(uch), len(uch))
        idx = np.concatenate([groups[i] for i in pick])
        yy = y[idx]
        ap_, af_ = auc(pam[idx], yy), auc(fuse[idx], yy)
        a_pam[b], a_fus[b], dif[b] = ap_, af_, af_ - ap_
    r = dict(seed=sd, se_diff=float(dif.std(ddof=1)),
             se_pam=float(a_pam.std(ddof=1)), se_fuse=float(a_fus.std(ddof=1)),
             ci=[float(np.percentile(dif, 2.5)), float(np.percentile(dif, 97.5))],
             corr=float(np.corrcoef(a_pam, a_fus)[0, 1]))
    out.append(r)
    print(f"seed {sd}: paired SE {r['se_diff']:.5f}  CI [{r['ci'][0]:+.5f}, {r['ci'][1]:+.5f}]  "
          f"SE_PAM {r['se_pam']:.5f}  SE_ours {r['se_fuse']:.5f}  bootstrap corr {r['corr']:.4f}")

se_d = float(np.mean([r["se_diff"] for r in out]))
se_1 = float(np.mean([r["se_pam"] for r in out]))
se_2 = float(np.mean([r["se_fuse"] for r in out]))
rho = float(np.mean([r["corr"] for r in out]))
print(f"\nPAIRED SE of the AUC difference, measured:  {se_d:.5f}")
print(f"unpaired sqrt(SE_pam^2+SE_ours^2):          {np.sqrt(se_1**2+se_2**2):.5f}")
print(f"pairing gain:                               {np.sqrt(se_1**2+se_2**2)/se_d:.2f}x")
print(f"bootstrap correlation of the two AUCs:      {rho:.4f}")
print(f"MDE at 80% power, paired:                   {2.802*se_d:.4f}")
print(f"smallest margin reaching p<0.05, paired:    {1.96*se_d:.4f}\n")

# what the headline model would need
STACK3, PAM_MATCHED = 0.9140847, pt["pam"]
head = STACK3 - PAM_MATCHED
print(f"stack3 headline pooled AUC (ours_final.json):        {STACK3:.4f}")
print(f"PAM on the same 182 chains:                          {PAM_MATCHED:.4f}")
print(f"implied headline margin:                             {head:+.4f}")
z = head / se_d
print(f"  z = {z:.2f}   p = {2*(1-norm.cdf(abs(z))):.4f}   "
      f"95% CI [{head-1.96*se_d:+.4f}, {head+1.96*se_d:+.4f}]")
print(f"  significant at 0.05? {'YES' if abs(z) > 1.96 else 'NO'}")
withfuse = head + 0.0077
print(f"with the +0.0077 fusion gain added ({withfuse:+.4f}): z = {withfuse/se_d:.2f}  "
      f"p = {2*(1-norm.cdf(abs(withfuse/se_d))):.4f}  "
      f"{'YES' if withfuse/se_d > 1.96 else 'NO'}")

json.dump(dict(point=pt, n_res=int(len(y)), n_chains=int(len(uch)), seeds=out,
               se_paired=se_d, se_pam=se_1, se_ours=se_2, pairing_gain=float(np.sqrt(se_1**2+se_2**2)/se_d),
               boot_corr=rho, mde80_paired=float(2.802*se_d),
               headline=dict(stack3=STACK3, pam=PAM_MATCHED, margin=float(head), z=float(z),
                             p=float(2*(1-norm.cdf(abs(z)))), significant=bool(abs(z) > 1.96),
                             with_fusion=float(withfuse), z_with_fusion=float(withfuse/se_d))),
          open(HERE / "p365_pam_ci.json", "w"), indent=1, default=float)
print("wrote p365_pam_ci.json")
