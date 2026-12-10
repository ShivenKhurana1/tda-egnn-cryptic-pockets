"""Phase 370b: does label density explain the cryptic AUC gap, or does crypticity?

cmp370.py found CryptoBench's 16 strict cryptic chains differ from csb98 on label density, not on
crypticity: positive rate 3.4% vs 7.8% (p=0.004), labelled site 10.5 vs 15 residues (p=0.002),
chains longer (301 vs 188, p=0.051), and 7 of 16 carry more than one annotated ligand site where
the csb benchmark annotates exactly one.

These hypotheses were generated from the data, so this is exploratory and reported as such. The
question it answers is quantitative: how much of the +0.213 gap survives once the cohorts are put
on equal footing?

Two independent routes, both reported whatever they say:
  A. matching  - for each cb16 chain take the csb98 chains nearest in positive rate and length,
                 and compare only those;
  B. regression - AUC on log chain length, positive rate and a cohort indicator; does the cohort
                 term survive, with a bootstrap interval?

usage: python3 -I explain370.py
"""
import json, os, sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np
import torch
from scipy.stats import rankdata, mannwhitneyu

CP = "/Users/shivenkhurana/bioproj/cryptic-pocket"
J = json.load(open(CP + "/phase369/p369_csb98.json"))
CSB = {k: v for k, v in J["chains"].items() if v.get("auc") is not None}
L = json.load(open(CP + "/phase276/phase276a_crypticity_labels.json"))
CB16 = {k for k, v in L.items() if v.get("label") == "cryptic"}
d = torch.load(CP + "/phase284/results/phase284w1_full_preds.pt", map_location="cpu",
               weights_only=False)
acc = {}
for s in d["seeds"]:
    for kt, e in d["seeds"][s]["test"].items():
        k = "%s_%s" % (kt[0], kt[1])
        pr = np.asarray(e["p"], float).ravel()
        if k not in acc:
            acc[k] = [np.zeros_like(pr), np.asarray(e["y"], float).ravel(), 0]
        acc[k][0] += pr; acc[k][2] += 1


def auc_of(y, p):
    y = np.asarray(y, float); p = np.asarray(p, float)
    n1 = y.sum(); n0 = len(y) - n1
    return None if (n1 == 0 or n0 == 0) else \
        float((rankdata(p)[y == 1].sum() - n1 * (n1 + 1) / 2) / (n1 * n0))


A = [(v["auc"], v["n_res"], v["n_pos"] / v["n_res"], 0) for v in CSB.values()]
Bc = []
for k in sorted(CB16):
    if k not in acc: continue
    ps, yv, n = acc[k]
    a = auc_of(yv, ps / n)
    if a is not None:
        Bc.append((a, len(yv), float(yv.sum() / len(yv)), 1))
ALL = A + Bc
auc = np.array([r[0] for r in ALL]); nres = np.array([r[1] for r in ALL], float)
rate = np.array([r[2] for r in ALL]); coh = np.array([r[3] for r in ALL], float)
print("csb98 n=%d  cb16 n=%d" % (len(A), len(Bc)))
raw = auc[coh == 0].mean() - auc[coh == 1].mean()
print("raw gap (csb98 - cb16): %+.4f" % raw)

# ---- A. matching on positive rate and length ----
print("\n--- A. matched comparison ---")
ca = auc[coh == 0]; cr = rate[coh == 0]; cn = nres[coh == 0]
ba = auc[coh == 1]; br = rate[coh == 1]; bn = nres[coh == 1]
rs, ns = cr.std(), np.log(cn).std()
matched, used = [], set()
for i in range(len(ba)):
    dist = ((cr - br[i]) / rs) ** 2 + ((np.log(cn) - np.log(bn[i])) / ns) ** 2
    order = np.argsort(dist)
    picks = [j for j in order if j not in used][:3]      # 3 nearest, without replacement
    used.update(picks)
    matched.append(ca[picks].mean())
matched = np.array(matched)
print("each cb16 chain matched to its 3 nearest csb98 chains on (rate, log length)")
print("  matched csb98 mean AUC %.4f  vs  cb16 mean AUC %.4f   gap %+.4f"
      % (matched.mean(), ba.mean(), matched.mean() - ba.mean()))
print("  (unmatched gap was %+.4f, so matching removes %.0f%% of it)"
      % (raw, 100 * (1 - (matched.mean() - ba.mean()) / raw) if raw else 0))
rng = np.random.default_rng(370)
bd = np.array([(matched[i] - ba[i]) for i in range(len(ba))])
boot = [bd[rng.integers(0, len(bd), len(bd))].mean() for _ in range(20000)]
mlo, mhi = np.percentile(boot, [2.5, 97.5])
print("  paired matched gap %+.4f, 95%% CI [%+.4f, %+.4f] -> %s"
      % (bd.mean(), mlo, mhi, "still differs" if (mlo > 0 or mhi < 0) else "NOT established"))

# ---- B. regression ----
print("\n--- B. linear model: auc ~ log(len) + rate + cohort ---")
X = np.column_stack([np.ones(len(auc)), np.log(nres), rate, coh])
beta, *_ = np.linalg.lstsq(X, auc, rcond=None)
names = ["intercept", "log(len)", "rate", "cohort(cb16=1)"]
bb = []
for _ in range(20000):
    i = rng.integers(0, len(auc), len(auc))
    try:
        b, *_ = np.linalg.lstsq(X[i], auc[i], rcond=None); bb.append(b)
    except Exception:
        pass
bb = np.array(bb)
for j, nm in enumerate(names):
    lo, hi = np.percentile(bb[:, j], [2.5, 97.5])
    star = "" if (lo < 0 < hi) else "  <- interval excludes zero"
    print("  %-16s %+.4f  95%% CI [%+.4f, %+.4f]%s" % (nm, beta[j], lo, hi, star))
jc = names.index("cohort(cb16=1)")
clo, chi = np.percentile(bb[:, jc], [2.5, 97.5])
print("\n  cohort effect after adjusting for length and label density: %+.4f [%+.4f, %+.4f]"
      % (beta[jc], clo, chi))
print("  -> %s" % ("a cohort difference remains beyond label density"
                   if not (clo < 0 < chi) else
                   "the cohort term is no longer distinguishable from zero: label density and "
                   "length account for the gap"))
json.dump(dict(raw_gap=float(raw), matched_gap=float(bd.mean()),
               matched_ci=[float(mlo), float(mhi)],
               beta={names[j]: float(beta[j]) for j in range(len(names))},
               cohort_ci=[float(clo), float(chi)]),
          open(CP + "/phase370/p370_explain.json", "w"), indent=1, default=float)
print("\nwrote p370_explain.json")
