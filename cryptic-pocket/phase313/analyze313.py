"""Phase 313: prospective validation. Cryptic sites first seen in holo structures released on or after 2024-07-01 (CryptoBench's newest
entry: 2024-05-08), scored on apo structures released before CryptoBench was built, by the final model (8-model stack3 ensemble).
PRE-REGISTERED (before any Phase 313c output): PRIMARY = mean per-protein ROC-AUC on the prospective set (Phase 313b representatives
without a pool_late hit), 95% bootstrap CI over proteins. Comparator: P2Rank 2.5.1 on the same apo structures, paired per-protein
difference with a bootstrap CI. Secondary: the CryptoBench-clean subset (new protein family), per-protein AP, pooled ROC/PR, the share of
proteins with a site residue in the top 10, and the same with residues already known to touch a pre-cutoff ligand removed from scoring
(they are real binding sites, so counting them as negatives is the conservative primary). Chains with a pool_late hit are reported
separately, not pooled in.
usage: python3 analyze313.py <phase313c_prospective_preds.pt> <phase313b_manifest.json> <p2rank313.json> <out.json>"""
import json, sys
import numpy as np, torch
from sklearn.metrics import average_precision_score, roc_auc_score
A = torch.load(sys.argv[1], map_location="cpu", weights_only=False)["stack3"]["seeds"]; seeds = sorted(A); assert seeds == list(range(8)), seeds
M = {m["key"]: m for m in json.load(open(sys.argv[2]))}; P2 = json.load(open(sys.argv[3]))
X = A[0]["prospective"]; keys = sorted(X); print(f"prospective chains scored: {len(keys)} (manifest {len(M)})")
ens = {k: np.mean([A[s]["prospective"][k]["p"] for s in seeds], 0) for k in keys}
def p2(k):
    d = P2.get(k, {}); return np.array([d.get(r, 0.0) for r in X[k]["resnums"]]), np.mean([r in d for r in X[k]["resnums"]])
cov = [p2(k)[1] for k in keys]; print(f"P2Rank residue coverage: median {np.median(cov):.3f}, min {np.min(cov):.3f}")
def mask(k, drop_known):
    kn = set(M[k]["known"]) if drop_known else set(); return np.array([r not in kn for r in X[k]["resnums"]])
def metrics(ks, score, drop_known=False):
    rows = []
    for k in ks:
        m = mask(k, drop_known); y = X[k]["y"][m]; p = score(k)[m]
        if 0 < y.sum() < len(y):
            top = np.argsort(-p)[:10]; rows.append((roc_auc_score(y, p), average_precision_score(y, p), float(y[top].any()), y, p))
    auc = np.array([r[0] for r in rows]); ap = np.array([r[1] for r in rows]); hit = np.array([r[2] for r in rows])
    y = np.concatenate([r[3] for r in rows]); p = np.concatenate([r[4] for r in rows])
    return dict(n=len(rows), auc=auc, ap=ap, hit10=hit, pooled_roc=float(roc_auc_score(y, p)), pooled_pr=float(average_precision_score(y, p)), chance_pr=float(y.mean()))
rng = np.random.default_rng(0)
boot = lambda v: [float(np.percentile([v[rng.integers(0, len(v), len(v))].mean() for _ in range(5000)], q)) for q in (2.5, 97.5)]
SETS = {"prospective": [k for k in keys if not M[k]["pool_late"]],
        "prospective_cb_clean": [k for k in keys if not M[k]["pool_late"] and not M[k]["cb_any"]],
        "pool_late_excluded": [k for k in keys if M[k]["pool_late"]]}
out = {}
for name, ks in SETS.items():
    for dk in (False, True):
        tag = f"{name}{'_knownmasked' if dk else ''}"
        if not ks: continue
        a, b = metrics(ks, lambda k: ens[k], dk), metrics(ks, lambda k: p2(k)[0], dk)
        per_seed = [metrics(ks, lambda k, s=s: A[s]["prospective"][k]["p"], dk)["auc"].mean() for s in seeds]
        assert a["n"] == b["n"]; d = a["auc"] - b["auc"]
        r = dict(n=a["n"], auc=float(a["auc"].mean()), auc_ci=boot(a["auc"]), auc_seed_mean=float(np.mean(per_seed)), ap=float(a["ap"].mean()),
                 hit10=float(a["hit10"].mean()), pooled_roc=a["pooled_roc"], pooled_pr=a["pooled_pr"], chance_pr=a["chance_pr"],
                 p2rank_auc=float(b["auc"].mean()), p2rank_ap=float(b["ap"].mean()), p2rank_hit10=float(b["hit10"].mean()),
                 p2rank_pooled_roc=b["pooled_roc"], p2rank_pooled_pr=b["pooled_pr"], diff_auc=float(d.mean()), diff_ci=boot(d), wins=int((d > 0).sum()))
        out[tag] = r
        print(f"\n{tag}: {r['n']} proteins")
        print(f"  ours    per-protein AUC {r['auc']:.3f} (95% CI {r['auc_ci'][0]:.3f}-{r['auc_ci'][1]:.3f}; per-seed mean {r['auc_seed_mean']:.3f}), AP {r['ap']:.3f}, "
              f"top-10 hit {r['hit10']:.2f}, pooled ROC {r['pooled_roc']:.3f} PR {r['pooled_pr']:.3f} (chance {r['chance_pr']:.3f})")
        print(f"  P2Rank  per-protein AUC {r['p2rank_auc']:.3f}, AP {r['p2rank_ap']:.3f}, top-10 hit {r['p2rank_hit10']:.2f}, pooled ROC {r['p2rank_pooled_roc']:.3f} PR {r['p2rank_pooled_pr']:.3f}")
        print(f"  ours - P2Rank per-protein AUC {r['diff_auc']:+.3f} (95% CI {r['diff_ci'][0]:+.3f} to {r['diff_ci'][1]:+.3f}), ours better on {r['wins']}/{r['n']}")
rows = []
for k in SETS["prospective"]:
    y = X[k]["y"]
    if 0 < y.sum() < len(y):
        rows.append(dict(key=k, uniprot=M[k]["uniprot"], n=int(len(y)), site=int(y.sum()), apo_release=M[k]["apo_release"], first_holo=M[k]["first_post_release"],
                         holos=M[k]["holos"][:3], ligands=M[k]["ligands"][:3], cb_any=M[k]["cb_any"], auc=float(roc_auc_score(y, ens[k])), p2rank=float(roc_auc_score(y, p2(k)[0]))))
out["rows"] = sorted(rows, key=lambda r: -r["auc"])
print("\nper protein (prospective set):")
for r in out["rows"]:
    print(f"  {r['key']:8s} {r['uniprot']:11s} {r['n']:4d} aa, site {r['site']:3d} | apo {r['apo_release']} holo {r['first_holo']} {','.join(r['ligands'])[:20]:20s} | "
          f"ours {r['auc']:.3f} P2Rank {r['p2rank']:.3f}{'' if r['cb_any'] else '  [new family]'}")
# POST HOC (added after seeing the per-protein table): CryptoBank's exclusion_list removed no rows, and 8 of the 22 sites are defined
# only by crystallisation additives or buffers. Split them out; not part of the pre-registered analysis.
ADD = {"PEG", "PGE", "PG4", "1PE", "P6G", "MES", "EDO", "GOL", "SO4", "PO4", "ACT", "DMS", "TRS", "EPE", "FMT", "CL", "NA", "IMD", "MPD", "BME"}
print("\nPOST HOC split by ligand type (prospective set):")
for name, g in (("druglike", [x for x in out["rows"] if not set(M[x["key"]]["ligands"]) <= ADD]), ("additive_only", [x for x in out["rows"] if set(M[x["key"]]["ligands"]) <= ADD])):
    a = np.array([x["auc"] for x in g]); b = np.array([x["p2rank"] for x in g]); d = a - b
    out[f"posthoc_{name}"] = dict(n=len(g), auc=float(a.mean()), auc_ci=boot(a), p2rank_auc=float(b.mean()), diff_auc=float(d.mean()), diff_ci=boot(d), wins=int((d > 0).sum()))
    x = out[f"posthoc_{name}"]
    print(f"  {name:13s} n={x['n']:2d}: ours {x['auc']:.3f} (CI {x['auc_ci'][0]:.3f}-{x['auc_ci'][1]:.3f}), P2Rank {x['p2rank_auc']:.3f}, "
          f"diff {x['diff_auc']:+.3f} (CI {x['diff_ci'][0]:+.3f} to {x['diff_ci'][1]:+.3f}), ours better on {x['wins']}/{x['n']}")
json.dump(out, open(sys.argv[4], "w"), indent=1); print("wrote", sys.argv[4])
