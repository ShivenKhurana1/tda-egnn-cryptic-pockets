"""Phase 277: score the headline model (Phase 266c's exact recipe, verified node-format match: 2638 = 2587 + 34 + 17 on both sides) on two
external test sets never seen in any form -- PocketMiner's 35-protein held-out set (Meller et al. 2023, Nat Commun; MD-simulation-derived
labels) and 99 genuinely-cryptic entries from an independent, adversarially-designed benchmark (pmfran4252-afk/cryptic-site-benchmark).
Stratifies by a homology check: a chain is leaked if it shares a >=30%-identity homolog with the pretraining pool or the CryptoBench train
split. Results are reported for the full set AND the homology-clean subset.

The flags this originally used (Phase 277c) screened against 7,339 pool chains where the shipped checkpoints trained on 7,004, so 21% of its
leak calls were false positives; Phases 374 and 376 re-screened. The current counts are 26/35 PocketMiner (9 clean) and 73/98
cryptic-site-benchmark (25 clean), against the 29/35 and 82/98 this script was first run with. The join itself was also wrong -- see
phase377/homflags.py -- and is now done there.

usage: python3 analyze277.py <phase277d_full_preds.pt> <flags> <out_prefix>
  <flags>  "auto" for the authoritative Phase 374/376 files, "legacy" for the superseded Phase 277c file
           (which reproduces this script's published numbers), or a comma-separated list of paths.

IMPORTANT design note, discovered from the data itself (not assumed): PocketMiner's label scheme leaves ZERO of its 34 usable proteins with
BOTH classes present among evaluated (non-masked) residues -- 24 proteins are "positive-only" annotated (their known cryptic-pocket residues
are labelled 1, everything else is masked as unconfirmed) and 10 are pure "negative example" proteins (fully labelled 0). This matches their
own evaluation script (src/test_performance_on_xtal_residues.py), which pools every evaluated residue from every protein into one array
before computing AUC/PR-AUC -- a per-protein score is undefined for this dataset. So PocketMiner is scored POOLED ONLY, exactly as they do.
cryptic-site-benchmark's site/non-site labelling is a standard single-chain label (both classes present per protein), so it is scored both
ways: pooled AND per-protein.

Pre-specified primary metric: pooled ROC-AUC and PR-AUC on each set's homology-CLEAN subset (full-set numbers are secondary/context, since a
training-pool homolog is a real advantage, not a fair test of generalization). Per-seed (8 seeds) mean and an 8-seed ensemble are both given."""
import json, os, sys
import numpy as np, pandas as pd, torch
from sklearn.metrics import average_precision_score, roc_auc_score

sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "phase377"))
from homflags import load_flags, make_lookup, describe

d277d, hom_arg, OUT = sys.argv[1], sys.argv[2], sys.argv[3]
P = torch.load(d277d, map_location="cpu", weights_only=False)
seeds = sorted(P["seeds"])

# The join used to be `hom["pm_leak"].get(key, True)`: a failed key match became a leak call, and 5 of
# the 34 usable PocketMiner chains never matched because the flag map keys 6 of them with no chain
# letter. homflags resolves the key explicitly and raises rather than guessing. See phase377/homflags.py.
hom = load_flags(*([] if hom_arg in ("auto", "-") else hom_arg.split(",")))
describe(hom)
pm_key = lambda k: k[0] + k[1]
csb_key = lambda k: f"{k[0]}_{k[1]}"
pm_leaked = make_lookup(hom["pm_leak"], label="pm_leak")
csb_leaked = make_lookup(hom["csb_leak"], label="csb_leak")
pm_clean = lambda k: not pm_leaked(k)
csb_clean = lambda k: not csb_leaked(k)


def pooled_by_seed(name, key_fn, clean_fn, use_mask):
    rows = []
    for s in seeds:
        ext = P["seeds"][s][name]
        for subset, keep in [("all", lambda k: True), ("clean", lambda k: clean_fn(key_fn(k)))]:
            ks = [k for k in ext if keep(k)]
            m = [ext[k].get("eval_mask", np.ones_like(ext[k]["y"], dtype=bool)) if use_mask else np.ones_like(ext[k]["y"], dtype=bool) for k in ks]
            y = np.concatenate([ext[k]["y"][mm] for k, mm in zip(ks, m)])
            p = np.concatenate([ext[k]["p"][mm] for k, mm in zip(ks, m)])
            rows.append(dict(seed=s, subset=subset, n_proteins=len(ks), n_res=len(y), n_pos=int(y.sum()),
                              pr=average_precision_score(y, p), roc=roc_auc_score(y, p)))
    return pd.DataFrame(rows)


def protein_level_by_seed(name, key_fn, clean_fn):
    rows = []
    for s in seeds:
        ext = P["seeds"][s][name]
        for k, rec in ext.items():
            y, p = rec["y"], rec["p"]
            if y.sum() == 0 or y.sum() == len(y): continue
            rows.append(dict(seed=s, key=key_fn(k), clean=clean_fn(key_fn(k)), pr=average_precision_score(y, p), roc=roc_auc_score(y, p)))
    return pd.DataFrame(rows)


print("########## PocketMiner (34 usable of 35; MD-simulation-derived labels; POOLED evaluation only -- see docstring) ##########")
print("  NOTE: one clean chain, 4apeA, carries 102 evaluated residues and ZERO positives, so it moves pooled ROC and PR in opposite")
print("  directions. It is in the clean group because the flags say so; see phase377/RESULTS377.md section 1.")
pm_pooled = pooled_by_seed("pocketminer", pm_key, pm_clean, True)
pm_pooled.to_csv(OUT + "_pocketminer_pooled_per_seed.csv", index=False)
for subset in ("all", "clean"):
    s = pm_pooled[pm_pooled.subset == subset]
    print(f"  [{subset:4s}] {int(s.n_proteins.iloc[0])} proteins, {int(s.n_res.iloc[0])} evaluated residues, {int(s.n_pos.iloc[0])} positive | "
          f"per-seed mean over 8 seeds: pooled PR-AUC {s.pr.mean():.4f} +- {s.pr.std(ddof=0):.4f}  ROC-AUC {s.roc.mean():.4f} +- {s.roc.std(ddof=0):.4f}")

print("\n########## cryptic-site-benchmark cryptic subset (99 chains; standard per-chain site/non-site labels) ##########")
csb_pooled = pooled_by_seed("csb_cryptic", csb_key, csb_clean, False)
csb_pooled.to_csv(OUT + "_csb_pooled_per_seed.csv", index=False)
csb_protein = protein_level_by_seed("csb_cryptic", csb_key, csb_clean)
csb_protein.to_csv(OUT + "_csb_protein_per_seed.csv", index=False)
for subset in ("all", "clean"):
    sp = pm_pooled  # placeholder to keep structure; overwritten below
    s = csb_pooled[csb_pooled.subset == subset]
    pr_prot = csb_protein[csb_protein.clean if subset == "clean" else csb_protein.key.notna()]
    prot_by_seed = pr_prot.groupby("seed").agg(pr=("pr", "mean"), roc=("roc", "mean")) if len(pr_prot) else None
    print(f"  [{subset:4s}] {int(s.n_proteins.iloc[0])} proteins, {int(s.n_res.iloc[0])} residues, {int(s.n_pos.iloc[0])} positive | "
          f"pooled PR-AUC {s.pr.mean():.4f} +- {s.pr.std(ddof=0):.4f}  ROC-AUC {s.roc.mean():.4f} +- {s.roc.std(ddof=0):.4f}"
          + (f"  |  protein-level PR-AUC {prot_by_seed.pr.mean():.4f}  ROC-AUC {prot_by_seed.roc.mean():.4f}" if prot_by_seed is not None else ""))

pm_leaked.report(); csb_leaked.report()

print("\n8-seed ENSEMBLE (mean probability across seeds)")
for name, key_fn, clean_fn, use_mask in [("pocketminer", pm_key, pm_clean, True), ("csb_cryptic", csb_key, csb_clean, False)]:
    ext0 = P["seeds"][seeds[0]][name]
    for subset, keep in [("all", lambda k: True), ("clean", lambda k: clean_fn(key_fn(k)))]:
        ks = [k for k in ext0 if keep(k)]
        m = [ext0[k].get("eval_mask", np.ones_like(ext0[k]["y"], dtype=bool)) if use_mask else np.ones_like(ext0[k]["y"], dtype=bool) for k in ks]
        y = np.concatenate([ext0[k]["y"][mm] for k, mm in zip(ks, m)])
        p = np.concatenate([np.mean([P["seeds"][s][name][k]["p"][mm] for s in seeds], axis=0) for k, mm in zip(ks, m)])
        print(f"  {name:12s} [{subset:4s}] n={len(ks):3d} proteins  pooled PR {average_precision_score(y,p):.4f}  ROC {roc_auc_score(y,p):.4f}")
