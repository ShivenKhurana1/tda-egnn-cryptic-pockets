#!/usr/bin/env python3
"""Phase 384 arm A: re-read Phase 312's conformation-sampling ceiling on homology-clean chains.

The estimator is `phase312/analyze312.py`'s, not a reimplementation of it: per-protein AUC is the ROC-AUC of
the seed-mean probability, averaged over chains; `cryptic16` uses `y_main` labels and `rest` uses `y`; group
membership comes from phase276a's crypticity labels. Gates G1 and G2 check that against the published
aggregates before any clean/leaked figure is computed.

usage: recheck384a.py <phase312_holo_preds.pt> <out.json>
"""
import json
import sys
from pathlib import Path

import numpy as np
import torch
from sklearn.metrics import average_precision_score, roc_auc_score

CP = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(CP / "phase377"))
from homflags import load_flags, make_lookup, describe  # noqa: E402

DUMP, OUT = sys.argv[1], sys.argv[2]
B = 10000
SEED = 0

HOM = load_flags()
describe(HOM)
cbtest_leaked = make_lookup(HOM["cbtest_leak"], label="cbtest_leak")

ALL = torch.load(DUMP, map_location="cpu", weights_only=False)
A = ALL["stack3"]["seeds"]
HS = ALL["holo_stats"]
seeds = sorted(A)
assert seeds == list(range(8)), seeds

L276 = json.load(open(CP / "phase276" / "phase276a_crypticity_labels.json"))
T = A[0]["test"]
K = sorted(k for k in T if k in A[0]["holo"]["holo_all"])
V = ["apo", "apo_re", "holo_struct", "holo_3di", "holo_all"]
P = lambda s, v, k: A[s]["test"][k]["p"] if v == "apo" else A[s]["holo"][v][k]
ok = lambda y: 0 < y.sum() < len(y)
CR = [k for k in K if L276.get(f"{k[0]}_{k[1]}", {}).get("label") == "cryptic" and ok(T[k]["y_main"])]
RS = [k for k in K if k not in CR and ok(T[k]["y"])]
ens = lambda v, k: np.mean([P(s, v, k) for s in seeds], 0)
print(f"test chains with a mapped holo structure: {len(K)}/{len(T)}; cryptic {len(CR)}, rest {len(RS)}")

# ---- per-chain AUC for every state, computed once ----
LAB = {}
for k in CR:
    LAB[k] = "y_main"
for k in RS:
    LAB[k] = "y"
AUC = {v: {k: float(roc_auc_score(T[k][LAB[k]], ens(v, k))) for k in CR + RS} for v in V}
SEED_AUC = {v: {s: {k: float(roc_auc_score(T[k][LAB[k]], P(s, v, k))) for k in CR + RS} for s in seeds} for v in V}
dmax = max(float(np.abs(P(s, "apo_re", k) - P(s, "apo", k)).max()) for s in seeds for k in K)

res = {"n_chains": len(K), "apo_re_vs_apo_max_dp": dmax, "flag_sources": HOM.get("_sources", "?"), "gates": {}}


def agg(ks, v):
    return float(np.mean([AUC[v][k] for k in ks]))


def pooled(ks, v):
    y = np.concatenate([T[k][LAB[k]] for k in ks])
    p = np.concatenate([ens(v, k) for k in ks])
    return float(roc_auc_score(y, p)), float(average_precision_score(y, p))


def boot_idx(n):
    rng = np.random.default_rng(SEED)
    return rng.integers(0, n, (B, n))


def diff_ci(ks, v, base="apo_re"):
    """Paired chain bootstrap of the per-chain AUC difference, 10,000 draws, shared index."""
    d = np.array([AUC[v][k] - AUC[base][k] for k in ks])
    if len(d) == 0:
        return None
    I = boot_idx(len(d))
    bs = d[I].mean(1)
    return dict(ens=float(d.mean()), ci=[float(np.percentile(bs, 2.5)), float(np.percentile(bs, 97.5))],
                chains_up=int((d > 0).sum()), n=len(d),
                seed_mean=float(np.mean([np.mean([SEED_AUC[v][s][k] for k in ks]) - np.mean([SEED_AUC[base][s][k] for k in ks]) for s in seeds])),
                seed_wins=int(sum(1 for s in seeds if np.mean([SEED_AUC[v][s][k] for k in ks]) > np.mean([SEED_AUC[base][s][k] for k in ks]))))


# ---------------- GATE 1: reproduce the published aggregates ----------------
PUB = {"cryptic16": {"n": 16, "apo": 0.6496, "holo_struct": 0.6920, "holo_all": 0.7007, "diff": 0.0424},
       "rest": {"n": 164, "apo": 0.8931, "holo_struct": 0.8995, "diff": 0.0064}}
g1 = []
for g, ks in (("cryptic16", CR), ("rest", RS)):
    p = PUB[g]
    g1.append(("n", g, len(ks), p["n"], abs(len(ks) - p["n"]) == 0))
    for v in ("apo", "holo_struct", "holo_all"):
        if v not in p:
            continue
        got = agg(ks, v)
        g1.append((v, g, round(got, 6), p[v], abs(got - p[v]) < 1e-3))
    dd = diff_ci(ks, "holo_struct")["ens"]
    g1.append(("holo_struct-apo_re", g, round(dd, 6), p["diff"], abs(dd - p["diff"]) < 1e-3))
G1 = all(x[-1] for x in g1)
print("\nGATE 1 reproduce Phase 312's published aggregates (1e-3):")
for f, g, got, pub, okk in g1:
    print(f"  {g:10s} {f:20s} computed {got!s:>10}  published {pub!s:>8}  {'ok' if okk else 'MISMATCH'}")
print(f"  GATE 1 {'PASSED' if G1 else 'FAILED'}")
res["gates"]["G1"] = dict(passed=bool(G1), rows=[list(map(str, x)) for x in g1])

# ---------------- GATE 2: apo_re == apo ----------------
same = max(abs(AUC["apo"][k] - AUC["apo_re"][k]) for k in CR + RS)
G2 = dmax < 1e-5 and same < 1e-9
print(f"\nGATE 2 apo_re reproduces apo: max |p| diff {dmax:.2e} (published 8.6e-07), max |AUC| diff {same:.2e}")
print(f"  GATE 2 {'PASSED' if G2 else 'FAILED'}")
res["gates"]["G2"] = dict(passed=bool(G2), max_dp=dmax, max_dauc=same)

if not (G1 and G2):
    json.dump(res, open(OUT, "w"), indent=1)
    sys.exit("hard gate failed; no oracle figure reported")

# ---------------- the re-read ----------------
SPLIT = {}
for g, ks in (("cryptic16", CR), ("rest", RS)):
    cl = [k for k in ks if not cbtest_leaked(f"{k[0]}_{k[1]}")]
    lk = [k for k in ks if cbtest_leaked(f"{k[0]}_{k[1]}")]
    SPLIT[g] = (ks, cl, lk)
    print(f"\n{g}: {len(ks)} chains = {len(cl)} clean + {len(lk)} leaked")
    if g == "cryptic16":
        print("  leaked:", ", ".join(f"{k[0]}_{k[1]}" for k in lk))

res["groups"] = {}
for g, (ks, cl, lk) in SPLIT.items():
    r = {}
    for nm, kk in (("all", ks), ("clean", cl), ("leaked", lk)):
        if not kk:
            continue
        e = {"n": len(kk)}
        for v in V:
            pr, pp = pooled(kk, v)
            e[v] = dict(protein_auc_ens=agg(kk, v), pooled_roc=pr, pooled_pr=pp)
        for v in ("holo_struct", "holo_3di", "holo_all"):
            e[f"{v}_minus_apo_re"] = diff_ci(kk, v)
        r[nm] = e
    # clean minus leaked on the ceiling itself (unpaired; chains differ)
    if r.get("clean") and r.get("leaked"):
        for v in ("holo_struct", "holo_all"):
            a = np.array([AUC[v][k] - AUC["apo_re"][k] for k in cl])
            b = np.array([AUC[v][k] - AUC["apo_re"][k] for k in lk])
            rng = np.random.default_rng(SEED)
            bs = rng.choice(a, (B, len(a))).mean(1) - rng.choice(b, (B, len(b))).mean(1)
            r[f"clean_minus_leaked_{v}"] = dict(diff=float(a.mean() - b.mean()),
                                                ci=[float(np.percentile(bs, 2.5)), float(np.percentile(bs, 97.5))])
    res["groups"][g] = r

print("\n" + "=" * 100)
print("THE CEILING FOR CONFORMATION SAMPLING, re-read on homology-clean chains")
print("=" * 100)
for g in ("cryptic16", "rest"):
    print(f"\n{g}")
    print(f"  {'cohort':8s} {'n':>3s}  {'apo':>7s} {'holo_st':>8s} {'holo_all':>9s}   holo_struct - apo_re [95% paired chain CI]")
    for nm in ("all", "clean", "leaked"):
        e = res["groups"][g].get(nm)
        if not e:
            continue
        d = e["holo_struct_minus_apo_re"]
        print(f"  {nm:8s} {e['n']:3d}  {e['apo']['protein_auc_ens']:7.4f} {e['holo_struct']['protein_auc_ens']:8.4f} "
              f"{e['holo_all']['protein_auc_ens']:9.4f}   {d['ens']:+.4f} [{d['ci'][0]:+.4f}, {d['ci'][1]:+.4f}] "
              f"chains up {d['chains_up']}/{d['n']}, seeds {d['seed_wins']}/8")
    for v in ("holo_struct", "holo_all"):
        c = res["groups"][g].get(f"clean_minus_leaked_{v}")
        if c:
            print(f"  clean - leaked on {v}: {c['diff']:+.4f} [{c['ci'][0]:+.4f}, {c['ci'][1]:+.4f}]")

# ---------------- pre-registered verdicts ----------------
cc = res["groups"]["cryptic16"]["clean"]["holo_struct_minus_apo_re"]
v1 = cc["ens"] >= 0.0424 - 0.010
cl_lk = res["groups"]["cryptic16"].get("clean_minus_leaked_holo_struct")
v3 = bool(cl_lk and (cl_lk["ci"][0] > 0 or cl_lk["ci"][1] < 0))
v4 = cc["ens"] >= 0.08 and cc["ci"][0] > 0
res["verdicts"] = {
    "V1_ceiling_survives_on_clean": dict(answer=bool(v1), value=cc["ens"], threshold=0.0324),
    "V3_leakage_inflated_the_ceiling": dict(answer=v3, value=(cl_lk["diff"] if cl_lk else None),
                                            ci=(cl_lk["ci"] if cl_lk else None)),
    "V4_overturns_phase383": dict(answer=bool(v4), value=cc["ens"], ci=cc["ci"], threshold=0.08),
}
print("\nPRE-REGISTERED VERDICTS (arm A)")
for k, v in res["verdicts"].items():
    print(f"  {k}: {'YES' if v['answer'] else 'no'}   {json.dumps({a: b for a, b in v.items() if a != 'answer'})}")

res["cryptic16_rows"] = [dict(chain=f"{k[0]}_{k[1]}", holo=HS[k]["holo"], n=HS[k]["n"], n_map=HS[k]["n_map"],
                              rmsd_all=HS[k]["rmsd_all"], rmsd_site=HS[k]["rmsd_site"],
                              clean=not cbtest_leaked(f"{k[0]}_{k[1]}"),
                              apo=AUC["apo_re"][k], holo_struct=AUC["holo_struct"][k], holo_all=AUC["holo_all"][k])
                         for k in CR]
print("\ncryptic16 per chain (ensemble AUC, main-site labels, apo_re -> holo_struct):")
for r_ in res["cryptic16_rows"]:
    print(f"  {r_['chain']:8s} {'clean ' if r_['clean'] else 'LEAKED'} holo {r_['holo']:8s} RMSD site {r_['rmsd_site']:.2f} "
          f"| apo {r_['apo']:.3f} -> {r_['holo_struct']:.3f} ({r_['holo_struct']-r_['apo']:+.3f})")

json.dump(res, open(OUT, "w"), indent=1)
print("\nwrote", OUT)
