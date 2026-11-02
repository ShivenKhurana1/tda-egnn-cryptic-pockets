"""Phase 312: holo-structure oracle. Per-protein ROC-AUC on the 16 strictly cryptic test proteins (main-site labels) and on the other
test proteins (official labels), for the stored apo inputs, the recomputed apo inputs and the three holo variants; 8-model ensemble,
per-seed paired tests and a protein bootstrap for the pre-registered primary (holo_all minus apo_re on the cryptic proteins).
usage: python3 analyze312.py <phase312_holo_preds.pt> <out.json>"""
import json, sys
from pathlib import Path
import numpy as np, torch
from scipy.stats import ttest_rel, wilcoxon
from sklearn.metrics import average_precision_score, roc_auc_score
CP = Path(__file__).resolve().parents[1]
ALL = torch.load(sys.argv[1], map_location="cpu", weights_only=False); A = ALL["stack3"]["seeds"]; HS = ALL["holo_stats"]
seeds = sorted(A); assert seeds == list(range(8)), seeds
L276 = json.load(open(CP / "phase276" / "phase276a_crypticity_labels.json"))
T = A[0]["test"]; K = sorted(k for k in T if k in A[0]["holo"]["holo_all"])
print(f"test chains with a mapped holo structure: {len(K)}/{len(T)}")
V = ["apo", "apo_re", "holo_struct", "holo_3di", "holo_all"]
P = lambda s, v, k: A[s]["test"][k]["p"] if v == "apo" else A[s]["holo"][v][k]
dmax = max(float(np.abs(P(s, "apo_re", k) - P(s, "apo", k)).max()) for s in seeds for k in K)
print(f"apo_re vs stored apo: max |p| difference {dmax:.2e}")
ok = lambda y: 0 < y.sum() < len(y)
CR = [k for k in K if L276.get(f"{k[0]}_{k[1]}", {}).get("label") == "cryptic" and ok(T[k]["y_main"])]
RS = [k for k in K if k not in CR and ok(T[k]["y"])]
groups = {"cryptic16": (CR, "y_main"), "rest": (RS, "y")}
ens = lambda v, k: np.mean([P(s, v, k) for s in seeds], 0)
out = {"n_chains": len(K), "apo_re_vs_apo_max_dp": dmax, "groups": {}}
for g, (ks, lab) in groups.items():
    r = {"n": len(ks)}
    for v in V:
        per_seed = [np.mean([roc_auc_score(T[k][lab], P(s, v, k)) for k in ks]) for s in seeds]
        y = np.concatenate([T[k][lab] for k in ks]); p = np.concatenate([ens(v, k) for k in ks])
        r[v] = dict(protein_auc_ens=float(np.mean([roc_auc_score(T[k][lab], ens(v, k)) for k in ks])), protein_auc_seed=[float(x) for x in per_seed],
                    pooled_roc=float(roc_auc_score(y, p)), pooled_pr=float(average_precision_score(y, p)))
    out["groups"][g] = r
    print(f"\n{g} ({len(ks)} proteins, {lab} labels)   per-protein AUC ens | seed mean | pooled ROC | pooled PR")
    for v in V:
        x = r[v]; print(f"  {v:12s} {x['protein_auc_ens']:.4f} | {np.mean(x['protein_auc_seed']):.4f} | {x['pooled_roc']:.4f} | {x['pooled_pr']:.4f}")
    for v in ("holo_struct", "holo_3di", "holo_all"):
        a, b = np.array(r[v]["protein_auc_seed"]), np.array(r["apo_re"]["protein_auc_seed"]); dd = a - b
        rng = np.random.default_rng(0); pa = {k: roc_auc_score(T[k][lab], ens(v, k)) for k in ks}; pb = {k: roc_auc_score(T[k][lab], ens("apo_re", k)) for k in ks}
        dk = np.array([pa[k] - pb[k] for k in ks]); bs = [dk[rng.integers(0, len(dk), len(dk))].mean() for _ in range(2000)]
        r[f"{v}_minus_apo_re"] = dict(ens=float(dk.mean()), ci=[float(np.percentile(bs, 2.5)), float(np.percentile(bs, 97.5))], seed_mean=float(dd.mean()),
                                      wins=int((dd > 0).sum()), t_p=float(ttest_rel(a, b).pvalue), w_p=float(wilcoxon(a, b).pvalue), proteins_up=int((dk > 0).sum()))
        x = r[f"{v}_minus_apo_re"]
        print(f"  {v} - apo_re: ens {x['ens']:+.4f} (95% protein CI {x['ci'][0]:+.4f}..{x['ci'][1]:+.4f}), proteins up {x['proteins_up']}/{len(ks)}; "
              f"per seed {x['seed_mean']:+.4f}, {x['wins']}/8, t p={x['t_p']:.2g}, W p={x['w_p']:.2g}")
print("\ncryptic16 per protein (ensemble AUC, main-site labels):")
rows = []
for k in CR:
    h = HS[k]; a0, a1 = roc_auc_score(T[k]["y_main"], ens("apo_re", k)), roc_auc_score(T[k]["y_main"], ens("holo_all", k))
    rows.append(dict(chain=f"{k[0]}_{k[1]}", holo=h["holo"], n=h["n"], n_map=h["n_map"], rmsd_all=h["rmsd_all"], rmsd_site=h["rmsd_site"], apo=a0, holo_all=a1))
    print(f"  {k[0]}_{k[1]:2s} holo {h['holo']:8s} mapped {h['n_map']:4d}/{h['n']:4d} RMSD all {h['rmsd_all']:.2f} site {h['rmsd_site']:.2f} A | "
          f"apo {a0:.3f} -> holo {a1:.3f} ({a1-a0:+.3f})")
out["cryptic16_rows"] = rows
x = out["groups"]["cryptic16"]["holo_all_minus_apo_re"]["ens"]
print(f"\nPRE-REGISTERED PRIMARY: holo_all - apo_re on cryptic16 = {x:+.4f} -> "
      + ("conformational sampling has real headroom" if x >= 0.10 else "conformational route closed" if x <= 0.03 else "in between: inspect per protein"))
json.dump(out, open(sys.argv[2], "w"), indent=1); print("wrote", sys.argv[2])
