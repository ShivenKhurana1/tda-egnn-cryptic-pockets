#!/usr/bin/env python3
"""Phase 377: rescore every published [clean] figure on the corrected homology membership of Phases
374-376. Loads the two frozen 8-seed prediction dumps (phase277d_full_preds.pt, phase311_ext_preds.pt)
as kernel inputs; no model is run and nothing is refitted. Scoring mirrors analyze277.py and
analyze311.py exactly, and each dump must first reproduce its published [all] and old-[clean] figures
before any corrected figure is reported. Pre-registered in prereg377.md. CPU kernel.
usage: python3 build_nb377.py
"""
import json
from pathlib import Path

CP = Path(__file__).resolve().parents[1]
OLD = json.load(open(CP / "phase277/results/phase277c_homology.json"))
N374 = json.load(open(CP / "phase374/out/phase374_homology.json"))
N376 = json.load(open(CP / "phase376/out/phase376_homology.json"))
L276 = json.load(open(CP / "phase276/phase276a_crypticity_labels.json"))
CRYPTIC = sorted(k for k, v in L276.items() if v.get("label") == "cryptic")
PUB277 = json.load(open(CP / "phase377/published277.json")) if (CP / "phase377/published277.json").exists() else None
PUB311 = json.load(open(CP / "phase311/phase311_summary.json"))

# the Phase 277d figures, transcribed from phase277_analysis.txt, as gate targets
PUB277 = {
    "pocketminer_all":   dict(n_proteins=34, n_res=1735, n_pos=563, pr_seed_mean=0.8968, roc_seed_mean=0.9252,
                              pr_ens=0.9205, roc_ens=0.9418),
    "pocketminer_clean": dict(n_proteins=6, n_res=365, n_pos=104, pr_seed_mean=0.8870, roc_seed_mean=0.9198,
                              pr_ens=0.9093, roc_ens=0.9367),
    "csb_cryptic_all":   dict(n_proteins=98, n_res=21666, n_pos=1523, pr_seed_mean=0.3633, roc_seed_mean=0.8326,
                              pr_prot_seed=0.4763, roc_prot_seed=0.8249, pr_ens=0.4077, roc_ens=0.8570),
    "csb_cryptic_clean": dict(n_proteins=16, n_res=3143, n_pos=270, pr_seed_mean=0.3105, roc_seed_mean=0.7573,
                              pr_prot_seed=0.3744, roc_prot_seed=0.7403, pr_ens=0.3391, roc_ens=0.7813),
}

C = []
code = lambda s: C.append({"cell_type": "code", "execution_count": None, "metadata": {}, "outputs": [], "source": s.strip("\n")})

code("!pip install -q scikit-learn")

code(r'''
import json, os
from pathlib import Path
import numpy as np
import torch
from sklearn.metrics import average_precision_score, roc_auc_score

def locate(f):
    c = []
    for r in (Path("/kaggle/input"), Path("/kaggle/working"), Path(".")):
        if r.exists(): c.extend(r.rglob(f))
    if not c: raise FileNotFoundError(f)
    return max(c, key=lambda p: p.stat().st_size)
print("inputs:", sorted(p.name for p in Path("/kaggle/input").rglob("*.pt")))
''')

code('FLAGS = json.loads(r"""%s""")' % json.dumps({
    "pm_old": OLD["pm_leak"], "csb_old": OLD["csb_leak"],
    "pm_new": N376["pm_leak"], "csb_new": N374["csb_leak"], "cbtest_new": N374["cbtest_leak"],
    "cryptic_labels": CRYPTIC, "pub277": PUB277, "pub311": PUB311}))

code(r'''
TOL = 1e-3
PM_OLD, CSB_OLD = FLAGS["pm_old"], FLAGS["csb_old"]
PM_NEW, CSB_NEW, CBT_NEW = FLAGS["pm_new"], FLAGS["csb_new"], FLAGS["cbtest_new"]
CRYPTIC = set(FLAGS["cryptic_labels"])

def pm_key(k):   return k[0] + k[1] if isinstance(k, (tuple, list)) else str(k)
def csb_key(k):  return "%s_%s" % (k[0], k[1]) if isinstance(k, (tuple, list)) else str(k)

def pm_lookup(flags, key, normalise=False):
    """The published path is flags.get(key, True): an absent key counts as leaked. 6 of the 35 flag
    keys carry no chain letter (PocketMiner's own id list), so 5 dump chains never join and have been
    counted as leaked in every published PocketMiner [clean] figure. normalise=True also tries the
    4-character id, and returns None when the chain genuinely has no flag."""
    if key in flags:
        return flags[key]
    if normalise and key[:4] in flags:
        return flags[key[:4]]
    return True if not normalise else None

def pooled(d, keys, p_of):
    """ROC, PR, n, npos over the evaluated residues only -- analyze277/analyze311's rule."""
    ms = [d[k].get("eval_mask", np.ones(len(d[k]["y"]), bool)) for k in keys]
    y = np.concatenate([np.asarray(d[k]["y"])[m] for k, m in zip(keys, ms)])
    p = np.concatenate([np.asarray(p_of(k))[m] for k, m in zip(keys, ms)])
    return float(roc_auc_score(y, p)), float(average_precision_score(y, p)), int(len(y)), int(y.sum())

def score(byseed, name, keys, seeds, want_protein=False):
    d0 = byseed[seeds[0]][name]
    per = np.array([pooled(byseed[s][name], keys, lambda k, s=s: byseed[s][name][k]["p"])[:2] for s in seeds])
    ens = lambda k: np.mean([byseed[s][name][k]["p"] for s in seeds], 0)
    roc_e, pr_e, n, npos = pooled(d0, keys, ens)
    r = dict(n_proteins=len(keys), n_res=n, n_pos=npos,
             roc_seed_mean=float(per[:, 0].mean()), pr_seed_mean=float(per[:, 1].mean()),
             roc_seed_sd=float(per[:, 0].std(ddof=1)), pr_seed_sd=float(per[:, 1].std(ddof=1)),
             roc_ens=roc_e, pr_ens=pr_e)
    if want_protein:
        kp = [k for k in keys if 0 < np.asarray(d0[k]["y"]).sum() < len(d0[k]["y"])]
        # analyze277.py's protein-level figure is the mean over seeds of the mean over chains of the
        # per-chain AUC; analyze311.py's protein_roc_ens is the per-chain AUC of the ENSEMBLE
        # probability. They are different estimators and differ by ~0.026 here, so both are reported
        # and each is gated against the phase that published it.
        r["roc_prot_seed"] = float(np.mean([[roc_auc_score(np.asarray(byseed[s][name][k]["y"]),
                                                           byseed[s][name][k]["p"]) for k in kp] for s in seeds]))
        r["pr_prot_seed"] = float(np.mean([[average_precision_score(np.asarray(byseed[s][name][k]["y"]),
                                                                    byseed[s][name][k]["p"]) for k in kp] for s in seeds]))
        r["roc_prot_ens"] = float(np.mean([roc_auc_score(np.asarray(d0[k]["y"]), ens(k)) for k in kp]))
        r["pr_prot_ens"] = float(np.mean([average_precision_score(np.asarray(d0[k]["y"]), ens(k)) for k in kp]))
        r["n_prot_scored"] = len(kp)
    return r

def gate(label, got, want, fields):
    bad = []
    for f in fields:
        if f not in want: continue
        if abs(got[f] - want[f]) > (0 if isinstance(want[f], int) else TOL):
            bad.append("%s %.4f vs published %.4f" % (f, got[f], want[f]))
    print("    GATE %-26s %s%s" % (label, "PASSED" if not bad else "FAILED", "" if not bad else "  " + "; ".join(bad)))
    return not bad

OUT = {}
''')

code(r'''
# ================= Phase 277d =================
print("\n########## Phase 277d (phase277d_full_preds.pt) ##########")
A = torch.load(locate("phase277d_full_preds.pt"), map_location="cpu", weights_only=False)
A = A["seeds"] if "seeds" in A else A
seeds = sorted(A)
print("seeds:", seeds, " splits:", sorted(A[seeds[0]]))
res277 = {}
for name, keyf, old, new, prot in (("pocketminer", pm_key, PM_OLD, PM_NEW, False),
                                   ("csb_cryptic", csb_key, CSB_OLD, CSB_NEW, True)):
    if name not in A[seeds[0]]:
        print("  %s not in this dump, skipped" % name); continue
    allk = sorted(A[seeds[0]][name])
    kk = {k: keyf(k) for k in allk}
    print("\n  %s: %d chains in the dump" % (name, len(allk)))
    miss_old = [kk[k] for k in allk if kk[k] not in old]
    if miss_old: print("    keys absent from the old flag map:", miss_old)
    isPM = name == "pocketminer"
    L = (lambda f, k: pm_lookup(f, kk[k])) if isPM else (lambda f, k: f.get(kk[k], True))
    LN = (lambda f, k: pm_lookup(f, kk[k], normalise=True)) if isPM else L
    groups = dict(all=allk,
                  clean_old=[k for k in allk if not L(old, k)],
                  clean_new=[k for k in allk if not L(new, k)],
                  leaked_new=[k for k in allk if L(new, k)])
    if isPM:
        groups["clean_new_keyfix"] = [k for k in allk if LN(new, k) is False]
        groups["unflagged"] = [k for k in allk if LN(new, k) is None]
    for g, ks in groups.items():
        if not ks:
            print("    %s: empty, skipped" % g); continue
        r = score(A, name, ks, seeds, want_protein=prot)
        res277["%s_%s" % (name, g)] = r
        print("    %-10s n=%3d  res=%6d  pos=%5d | per-seed ROC %.4f+-%.4f PR %.4f+-%.4f | ens ROC %.4f PR %.4f%s"
              % (g, r["n_proteins"], r["n_res"], r["n_pos"], r["roc_seed_mean"], r["roc_seed_sd"],
                 r["pr_seed_mean"], r["pr_seed_sd"], r["roc_ens"], r["pr_ens"],
                 ("  | protein(seed) ROC %.4f PR %.4f  protein(ens) ROC %.4f" %
                  (r["roc_prot_seed"], r["pr_prot_seed"], r["roc_prot_ens"])) if prot else ""))
    f = ["n_proteins", "n_res", "n_pos", "roc_seed_mean", "pr_seed_mean", "roc_ens", "pr_ens"] + (["roc_prot_seed", "pr_prot_seed"] if prot else [])
    g1 = gate(name + " [all]", res277["%s_all" % name], FLAGS["pub277"]["%s_all" % name], f)
    g2 = gate(name + " [clean, old flags]", res277["%s_clean_old" % name], FLAGS["pub277"]["%s_clean" % name], f)
    res277["%s_gates" % name] = dict(all_reproduced=bool(g1), clean_old_reproduced=bool(g2))
    # the 34-of-35 question: which PocketMiner chains are actually in the dump
    if name == "pocketminer":
        res277["pm_keys_in_dump"] = sorted(kk[k] for k in allk)
        res277["pm_keys_not_in_dump"] = sorted(set(PM_NEW) - set(res277["pm_keys_in_dump"]))
        res277["pm_newly_clean_in_dump"] = sorted(kk[k] for k in allk
                                                  if old.get(kk[k], True) and not new.get(kk[k], True))
        print("    chains in the flag map but NOT in the dump:", res277["pm_keys_not_in_dump"])
        print("    newly clean chains present in the dump:", res277["pm_newly_clean_in_dump"])
OUT["phase277d"] = res277
''')

code(r'''
# ================= Phase 311 =================
print("\n########## Phase 311 stack3 (phase311_ext_preds.pt) ##########")
B = torch.load(locate("phase311_ext_preds.pt"), map_location="cpu", weights_only=False)
B = B["stack3"]["seeds"] if "stack3" in B else (B["seeds"] if "seeds" in B else B)
seeds = sorted(B)
print("seeds:", seeds, " splits:", sorted(B[seeds[0]]))
res311 = {}
for name, keyf, old, new, prot in (("pocketminer", pm_key, PM_OLD, PM_NEW, False),
                                   ("csb_cryptic", csb_key, CSB_OLD, CSB_NEW, True)):
    allk = sorted(B[seeds[0]][name])
    kk = {k: keyf(k) for k in allk}
    print("\n  %s: %d chains in the dump" % (name, len(allk)))
    isPM = name == "pocketminer"
    L = (lambda f, k: pm_lookup(f, kk[k])) if isPM else (lambda f, k: f.get(kk[k], True))
    LN = (lambda f, k: pm_lookup(f, kk[k], normalise=True)) if isPM else L
    groups = dict(all=allk,
                  clean_old=[k for k in allk if not L(old, k)],
                  clean_new=[k for k in allk if not L(new, k)],
                  leaked_new=[k for k in allk if L(new, k)])
    if isPM:
        groups["clean_new_keyfix"] = [k for k in allk if LN(new, k) is False]
    for g, ks in groups.items():
        if not ks: continue
        r = score(B, name, ks, seeds, want_protein=prot)
        res311["%s_%s" % (name, g)] = r
        print("    %-10s n=%3d  res=%6d  pos=%5d | per-seed ROC %.4f PR %.4f | ens ROC %.4f PR %.4f%s"
              % (g, r["n_proteins"], r["n_res"], r["n_pos"], r["roc_seed_mean"], r["pr_seed_mean"],
                 r["roc_ens"], r["pr_ens"],
                 ("  | protein(ens) ROC %.4f" % r["roc_prot_ens"]) if prot else ""))
    f = ["n_proteins", "n_res", "n_pos", "roc_seed_mean", "pr_seed_mean", "roc_ens", "pr_ens"] + (["protein_roc_ens"] if prot else [])
    for d_ in (res311["%s_all" % name], res311["%s_clean_old" % name]):
        d_["protein_roc_ens"] = d_.get("roc_prot_ens")
    g1 = gate(name + " _all", res311["%s_all" % name], FLAGS["pub311"]["%s_all" % name], f)
    g2 = gate(name + " _clean (old flags)", res311["%s_clean_old" % name], FLAGS["pub311"]["%s_clean" % name], f)
    res311["%s_gates" % name] = dict(all_reproduced=bool(g1), clean_old_reproduced=bool(g2))

# --- the two figures that never had a clean split -------------------------------------------------
print("\n  CryptoBench test and the strict cryptic subset, split by corrected cbtest_leak")
T0 = B[seeds[0]]["test"]; KT = sorted(T0)
ens_t = lambda k: np.mean([B[s]["test"][k]["p"] for s in seeds], 0)
def cb_split(keys, ylab):
    y = np.concatenate([np.asarray(T0[k][ylab]) for k in keys])
    p = np.concatenate([ens_t(k) for k in keys])
    ps = [roc_auc_score(np.concatenate([np.asarray(T0[k][ylab]) for k in keys]),
                        np.concatenate([B[s]["test"][k]["p"] for k in keys])) for s in seeds]
    return dict(n_proteins=len(keys), roc_ens=float(roc_auc_score(y, p)),
                pr_ens=float(average_precision_score(y, p)), roc_seed_mean=float(np.mean(ps)))
CR = [k for k in KT if csb_key(k) in CRYPTIC and 0 < np.asarray(T0[k]["y_main"]).sum() < len(T0[k]["y_main"])]
for g, ks in (("all", CR), ("clean_new", [k for k in CR if not CBT_NEW.get(csb_key(k), True)]),
              ("leaked_new", [k for k in CR if CBT_NEW.get(csb_key(k), True)])):
    if not ks: continue
    res311["cryptobench_strict_" + g] = cb_split(ks, "y_main")
    r = res311["cryptobench_strict_" + g]
    print("    strict cryptic %-11s n=%2d  ens ROC %.4f  per-seed %.4f  ens PR %.4f"
          % (g, r["n_proteins"], r["roc_ens"], r["roc_seed_mean"], r["pr_ens"]))
res311["cryptobench_strict_gate"] = bool(abs(res311["cryptobench_strict_all"]["roc_ens"]
                                             - FLAGS["pub311"]["cryptobench_strict"]["roc_ens"]) < TOL)
print("    GATE strict cryptic [all] ens ROC %.4f vs published %.4f -> %s"
      % (res311["cryptobench_strict_all"]["roc_ens"], FLAGS["pub311"]["cryptobench_strict"]["roc_ens"],
         "PASSED" if res311["cryptobench_strict_gate"] else "FAILED"))
for g, ks in (("all", KT), ("clean_new", [k for k in KT if not CBT_NEW.get(csb_key(k), True)]),
              ("leaked_new", [k for k in KT if CBT_NEW.get(csb_key(k), True)])):
    if not ks: continue
    res311["cryptobench_test_" + g] = cb_split(ks, "y")
    r = res311["cryptobench_test_" + g]
    print("    test %-21s n=%3d  ens ROC %.4f  per-seed %.4f  ens PR %.4f"
          % (g, r["n_proteins"], r["roc_ens"], r["roc_seed_mean"], r["pr_ens"]))
res311["cryptobench_test_gate"] = bool(abs(res311["cryptobench_test_all"]["roc_ens"]
                                           - FLAGS["pub311"]["cryptobench_test"]["roc_ens"]) < TOL)
print("    GATE test [all] ens ROC %.4f vs published %.4f -> %s"
      % (res311["cryptobench_test_all"]["roc_ens"], FLAGS["pub311"]["cryptobench_test"]["roc_ens"],
         "PASSED" if res311["cryptobench_test_gate"] else "FAILED"))
OUT["phase311"] = res311
json.dump(OUT, open("/kaggle/working/phase377_rescored.json", "w"), indent=1)
print("\nsaved -> phase377_rescored.json")
''')

nb = {"cells": C, "metadata": {"kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
                               "language_info": {"name": "python", "version": "3.11"}}, "nbformat": 4, "nbformat_minor": 5}
d = CP / "phase377/377"; d.mkdir(parents=True, exist_ok=True)
(d / "phase377_rescore.ipynb").write_text(json.dumps(nb, indent=1) + "\n")
(d / "kernel-metadata.json").write_text(json.dumps(
    {"id": "blackpearls1/phase377-rescore-clean-figures", "title": "Phase377 Rescore Clean Figures",
     "code_file": "phase377_rescore.ipynb", "language": "python", "kernel_type": "notebook", "is_private": True,
     "enable_gpu": False, "enable_tpu": False, "enable_internet": True, "dataset_sources": [], "competition_sources": [],
     "kernel_sources": ["blackpearls1/phase277d-external-validation",
                        "blackpearls1/phase311-stack3-external"]}, indent=2) + "\n")
print("wrote", d)
