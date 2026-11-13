"""Phase 333 stage 3: prospective validation on 65 strictly cryptic proteins whose holo structures were released between 2024-05-15 and
2026-10-28, scored on apo structures by the released model (8 seeds, deployed inference over apo + ligand-free PDB siblings +
AlphaFold DB model). PRE-REGISTERED in prereg333.md before any prediction existed, including the two screens, the comparator and the
power note; the screen results were recorded there before this script was first run.
PRIMARY: mean per-protein ROC-AUC on the primary set (screen 1 survivors without a pool_late homology hit, n = 28), 95% bootstrap CI
over proteins (5000 draws, seed 0). Comparator: P2Rank 2.5.1 on the same apo structures, paired per-protein difference; declared
underpowered in advance below a true difference of about 0.06. Secondary: the all-65 figure with its pool_late count attached, AP,
pooled ROC/PR, top-10 hit, Phase 327 pocket success@3 at 8 A, the unambiguous-53 and ambiguous-12 subsets, and the pooled analysis with
Phase 313's 22 proteins.
usage: python3 analyze333.py <phase333d_preds_allavg.pt> <phase333a_manifest.json> <phase333b_homology.json> <p2rank333.json> <out.json>
                             [--apodir DIR] [--p313 phase313_summary.json]
Pass --apodir to add the pocket success@3 secondary: a directory of apo structure files named <pdbid>.cif.gz or <pdbid>.pdb.gz.
"""
import json, sys
from pathlib import Path
import numpy as np, torch
from sklearn.metrics import average_precision_score, roc_auc_score

args = [a for a in sys.argv[1:] if not a.startswith("--")]
opt = {sys.argv[i]: sys.argv[i + 1] for i in range(1, len(sys.argv) - 1) if sys.argv[i].startswith("--")}
A = torch.load(args[0], map_location="cpu", weights_only=False)["stack3"]["seeds"]
seeds = sorted(A); assert seeds == list(range(8)), seeds
M = {m["key"]: m for m in json.load(open(args[1]))}
H = json.load(open(args[2])); TIER = H["tier"]; LEAK = H["leak30"]
P2 = json.load(open(args[3]))
X = A[0]["prospective"]; keys = sorted(X)
print(f"chains scored {len(keys)} (manifest {len(M)}); pool_late {sum(TIER[k]['pool_late'] for k in keys)}")
ens = {k: np.mean([A[s]["prospective"][k]["p"] for s in seeds], 0) for k in keys}

def p2(k):
    d = P2.get(k, {}); r = X[k]["resnums"]
    return np.array([d.get(str(x), d.get(x, 0.0)) for x in r]), float(np.mean([str(x) in d for x in r]))
cov = [p2(k)[1] for k in keys]
print(f"P2Rank residue coverage: median {np.median(cov):.3f}, min {np.min(cov):.3f}")

def per_protein(ks, score):
    rows = []
    for k in ks:
        y = X[k]["y"]; p = score(k)
        if 0 < y.sum() < len(y):
            top = np.argsort(-p)[:10]
            rows.append((k, roc_auc_score(y, p), average_precision_score(y, p), float(y[top].any()), y, p))
    return rows

def agg(rows):
    auc = np.array([r[1] for r in rows]); ap = np.array([r[2] for r in rows]); hit = np.array([r[3] for r in rows])
    y = np.concatenate([r[4] for r in rows]); p = np.concatenate([r[5] for r in rows])
    return dict(n=len(rows), auc=auc, ap=ap, hit10=hit, pooled_roc=float(roc_auc_score(y, p)),
                pooled_pr=float(average_precision_score(y, p)), chance_pr=float(y.mean()))
rng = np.random.default_rng(0)
boot = lambda v: [float(np.percentile([np.asarray(v)[rng.integers(0, len(v), len(v))].mean() for _ in range(5000)], q)) for q in (2.5, 97.5)]

PRIMARY = [k for k in keys if not TIER[k]["pool_late"]]
SETS = {"primary_pool_late_clean": PRIMARY,
        "all65": keys,
        "pool_late_excluded": [k for k in keys if TIER[k]["pool_late"]],
        "primary_cb_clean": [k for k in PRIMARY if not TIER[k]["cb_any"]],
        "primary_leak30_clean": [k for k in PRIMARY if not LEAK[k]],
        "unambiguous_ligand": [k for k in keys if not M[k]["ambiguous_ligand"]],
        "ambiguous_ligand": [k for k in keys if M[k]["ambiguous_ligand"]]}
out = {"sets": {k: len(v) for k, v in SETS.items()}, "prereg": "cryptic-pocket/phase333/prereg333.md"}
AUCS = {}
for name, ks in SETS.items():
    if not ks: continue
    a = agg(per_protein(ks, lambda k: ens[k])); b = agg(per_protein(ks, lambda k: p2(k)[0]))
    assert a["n"] == b["n"]; d = a["auc"] - b["auc"]
    per_seed = [agg(per_protein(ks, lambda k, s=s: A[s]["prospective"][k]["p"]))["auc"].mean() for s in seeds]
    AUCS[name] = a["auc"]
    r = dict(n=a["n"], auc=float(a["auc"].mean()), auc_ci=boot(a["auc"]), auc_seed_mean=float(np.mean(per_seed)),
             ap=float(a["ap"].mean()), hit10=float(a["hit10"].mean()), pooled_roc=a["pooled_roc"], pooled_pr=a["pooled_pr"],
             chance_pr=a["chance_pr"], p2rank_auc=float(b["auc"].mean()), p2rank_ap=float(b["ap"].mean()),
             p2rank_hit10=float(b["hit10"].mean()), p2rank_pooled_roc=b["pooled_roc"], p2rank_pooled_pr=b["pooled_pr"],
             diff_auc=float(d.mean()), diff_ci=boot(d), wins=int((d > 0).sum()))
    out[name] = r
    print(f"\n{name}: {r['n']} proteins")
    print(f"  ours    per-protein AUC {r['auc']:.3f} (95% CI {r['auc_ci'][0]:.3f}-{r['auc_ci'][1]:.3f}; per-seed mean {r['auc_seed_mean']:.3f}), "
          f"AP {r['ap']:.3f}, top-10 hit {r['hit10']:.2f}, pooled ROC {r['pooled_roc']:.3f} PR {r['pooled_pr']:.3f} (chance {r['chance_pr']:.3f})")
    print(f"  P2Rank  per-protein AUC {r['p2rank_auc']:.3f}, AP {r['p2rank_ap']:.3f}, top-10 hit {r['p2rank_hit10']:.2f}, "
          f"pooled ROC {r['p2rank_pooled_roc']:.3f} PR {r['p2rank_pooled_pr']:.3f}")
    print(f"  ours - P2Rank {r['diff_auc']:+.3f} (95% CI {r['diff_ci'][0]:+.3f} to {r['diff_ci'][1]:+.3f}), ours better on {r['wins']}/{r['n']}")

# headline guard, pre-registered: a gap over 0.10 between the ligand subsets moves the headline to the unambiguous set
gap = abs(out["unambiguous_ligand"]["auc"] - out["ambiguous_ligand"]["auc"]) if "ambiguous_ligand" in out else 0.0
out["headline_guard"] = dict(gap=float(gap), triggered=bool(gap > 0.10),
                             headline="unambiguous_ligand" if gap > 0.10 else "primary_pool_late_clean")
print(f"\nheadline guard: unambiguous minus ambiguous {out['unambiguous_ligand']['auc'] - out['ambiguous_ligand']['auc']:+.3f} "
      f"-> headline {out['headline_guard']['headline']}")

# pooled with Phase 313's 22 prospective proteins (pre-registered secondary; their run used the Phase 322e GPU weights)
if "--p313" in opt:
    S3 = json.load(open(opt["--p313"]))
    a3 = np.array([r["auc"] for r in S3["rows"]]); b3 = np.array([r["p2rank"] for r in S3["rows"]])
    a = np.concatenate([AUCS["primary_pool_late_clean"], a3])
    b = np.concatenate([np.array([r[1] for r in per_protein(PRIMARY, lambda k: p2(k)[0])]), b3])
    d = a - b
    out["pooled_with_313"] = dict(n=len(a), n_313=len(a3), auc=float(a.mean()), auc_ci=boot(a), p2rank_auc=float(b.mean()),
                                  diff_auc=float(d.mean()), diff_ci=boot(d), wins=int((d > 0).sum()),
                                  note="Phase 313's 22 were scored with the Phase 322e GPU weights, this set with the released CPU weights")
    r = out["pooled_with_313"]
    print(f"\npooled with Phase 313 ({r['n_313']} + {len(AUCS['primary_pool_late_clean'])} = {r['n']} proteins): "
          f"AUC {r['auc']:.3f} (CI {r['auc_ci'][0]:.3f}-{r['auc_ci'][1]:.3f}), P2Rank {r['p2rank_auc']:.3f}, "
          f"diff {r['diff_auc']:+.3f} (CI {r['diff_ci'][0]:+.3f} to {r['diff_ci'][1]:+.3f}), ours better on {r['wins']}/{r['n']}")

# Phase 327 pocket success@3 at 8 A (secondary). Residue heavy-atom centroids come from the apo structures; the grouping is the
# released configuration (crypticpocket.pockets.group_pockets: 30 candidates, 12 A, >= 3 residues).
if "--apodir" in opt:
    sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "tool"))
    from crypticpocket.pockets import group_pockets
    from crypticpocket.structure import chain_parse
    D = Path(opt["--apodir"]); succ = {}
    for name in ("primary_pool_late_clean", "all65"):
        hits = []
        for k in SETS[name]:
            pid, cid = M[k]["pdb_id"].lower(), M[k]["chain"]
            f = next((p for p in (D / f"{pid}.cif.gz", D / f"{pid}.pdb.gz", D / f"{pid}.cif", D / f"{pid}.pdb") if p.exists()), None)
            if f is None: continue
            a = chain_parse(f, cid)
            if len(a["seq"]) != len(X[k]["y"]): continue
            cen = np.stack([x.mean(0) for x in a["per"]]); y = X[k]["y"].astype(bool)
            sc = cen[y].mean(0)
            pk = group_pockets(ens[k], cen)[:3]
            hits.append(float(any(np.linalg.norm(q["centre"] - sc) < 8.0 for q in pk)))
        if hits:
            succ[name] = dict(n=len(hits), success3=float(np.mean(hits)), ci=boot(np.array(hits)))
            print(f"\npocket success@3 (8 A), {name}: {succ[name]['success3']:.3f} "
                  f"(CI {succ[name]['ci'][0]:.3f}-{succ[name]['ci'][1]:.3f}) on {succ[name]['n']} proteins")
    out["success3"] = succ
else:
    print("\npocket success@3 skipped (pass --apodir with the apo structure files)")

rows = []
for k, auc, ap, hit, y, p in per_protein(PRIMARY, lambda k: ens[k]):
    rows.append(dict(key=k, uniprot=M[k]["uniprot"], n=int(len(y)), site=int(y.sum()), apo_release=M[k]["apo_release"],
                     first_holo=M[k]["first_post_release"], ligand=M[k]["ligand"], ambiguous=bool(M[k]["ambiguous_ligand"]),
                     cb_any=TIER[k]["cb_any"], leak30=bool(LEAK[k]), auc=float(auc),
                     p2rank=float(roc_auc_score(y, p2(k)[0]))))
out["rows"] = sorted(rows, key=lambda r: -r["auc"])
print("\nper protein (primary set):")
for r in out["rows"]:
    print(f"  {r['key']:9s} {r['uniprot']:11s} {r['n']:4d} aa, site {r['site']:3d} | apo {r['apo_release']} holo {r['first_holo']} "
          f"{r['ligand']:5s} | ours {r['auc']:.3f} P2Rank {r['p2rank']:.3f}"
          f"{'  [amb]' if r['ambiguous'] else ''}{'' if r['cb_any'] else '  [new family]'}")
json.dump(out, open(args[4], "w"), indent=1); print("\nwrote", args[4])
