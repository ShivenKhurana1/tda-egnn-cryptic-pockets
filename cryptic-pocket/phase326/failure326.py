#!/usr/bin/env python3
"""Phase 326: why the model misses strictly cryptic sites (descriptive; no training). Set: the 114 proteins the external benchmark labels
strictly cryptic with its own rule (16 CryptoBench test proteins, main-site labels; 98 chains of its independent cryptic set, its site
labels). Contrast: the 166 other test proteins (main-site labels) and the 749 CV chains (held-out Phase 322b predictions, main-site
labels). Scores are the deployed 8-seed ensemble (apo + ligand-free PDB siblings + AlphaFold model; Phase 322e / 322b).

Questions fixed before running:
  Q1 what the model's top-20 residues are, in priority order: site / rim (CA within 6 A of a site CA) / known non-cryptic binding site
     (CryptoBench noncryptic-pockets.json; CryptoBench chains only) / site pocket (inside a P2Rank apo pocket that contains a site
     residue) / decoy pocket (inside a P2Rank apo pocket with no site residue, i.e. a pre-formed pocket elsewhere) / none. Chance
     rates = the same categories over all residues of the chain.
  Q2 for misses (no site residue in the top 20): the dominant category, and how far down the first site residue sits.
  Q3 which site properties go with per-protein AUC across the 114 (Spearman): the site's apo P2Rank probability, site size, chain length,
     homology to training (benchmark set), and whether P2Rank's own top apo pocket is the site.
  Q4 how closely the model tracks P2Rank within each protein (Spearman over residues), strict vs other.
Exploratory, flagged as such: a "cryptic mode" re-ranking that suppresses residues already in a P2Rank apo pocket, p * (1 - P2Rank prob).
usage: failure326.py <phase322e_all_preds.pt> <phase322b_cv_preds.pt> <out_prefix>"""
import csv, json, sys
from pathlib import Path
import numpy as np, torch
from scipy.spatial import cKDTree
from scipy.stats import spearmanr, mannwhitneyu
from sklearn.metrics import roc_auc_score
CP = Path(__file__).resolve().parents[1]; HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(CP.parent / "tool"))
from crypticpocket.structure import chain_parse  # noqa: E402
E = torch.load(sys.argv[1], map_location="cpu", weights_only=False)["stack3"]["seeds"]
V = torch.load(sys.argv[2], map_location="cpu", weights_only=False)["preds"]["stack3"]; OUT = sys.argv[3]
LAB = json.load(open(CP / "phase276/phase276a_crypticity_labels.json")); D = json.load(open(CP / "phase276/cryptobench_dataset.json"))
NC = json.load(open(CP / "phase294/noncryptic-pockets.json")); HOM = json.load(open(CP / "phase277/results/phase277c_homology.json"))["csb_leak"]
CSB = {(c["apo"].upper(), c["apo_chain"]): c for c in json.load(open(CP / "phase277/cryptic_entries.json"))}


def dep(v): return np.concatenate([v["p"][None]] + [np.asarray(v[f], np.float32) for f in ("ps", "pa") if f in v and len(v[f])]).mean(0)


def p2rank(path_csv, chain):
    R = {}
    for r in csv.DictReader(open(path_csv), skipinitialspace=True):
        r = {k.strip(): v.strip() for k, v in r.items()}
        if r["chain"] == chain: R[r["residue_label"]] = (float(r["probability"]), int(r["pocket"]))
    return R


def build(group, key, p, y, cif, chain, p2csv, nc_sel=None, extra=None):
    c = chain_parse(cif, chain); ids = [f"{i['resnum']}{i['icode']}" for i in c["ids"]]
    if len(ids) != len(y): return None
    if y is None or not 0 < y.sum() < len(y): return None
    R = p2rank(p2csv, chain); pr = np.array([R.get(i, (0.0, 0))[0] for i in ids]); pk = np.array([R.get(i, (0.0, 0))[1] for i in ids])
    site = y.astype(bool); ca = c["ca"]
    rim = ~site & np.isfinite(cKDTree(ca[site]).query(ca, distance_upper_bound=6.0)[0])
    site_pk = set(pk[site & (pk > 0)].tolist())
    nc = np.array([i in nc_sel for i in ids]) if nc_sel is not None else np.zeros(len(ids), bool)
    cat = np.full(len(ids), "none", dtype=object)
    for m, name in ((pk > 0) & ~np.isin(pk, list(site_pk)), "decoy pocket"), ((pk > 0) & np.isin(pk, list(site_pk)), "site pocket"), (nc, "non-cryptic site"), (rim, "rim"), (site, "site"):
        cat[m] = name   # later assignments win: priority site > rim > non-cryptic > site pocket > decoy > none
    order = np.argsort(-p); top = order[:20]; first = int(np.argmax(site[order])) + 1
    top_pocket = pk == 1
    return dict(group=group, key=key, n=len(y), n_site=int(site.sum()), auc=roc_auc_score(site, p), p20=float(site[top].mean()),
                hit20=int(site[top].any()), first_hit=first, site_p2r=float(pr[site].mean()), p2r_top_is_site=int(bool((top_pocket & site).any())),
                top_cats={k: int((cat[top] == k).sum()) for k in ("site", "rim", "non-cryptic site", "site pocket", "decoy pocket", "none")},
                base_cats={k: float((cat == k).mean()) for k in ("site", "rim", "non-cryptic site", "site pocket", "decoy pocket", "none")},
                rho_p2r=float(spearmanr(p, pr)[0]) if pr.std() > 0 else 0.0,
                auc_cmode=roc_auc_score(site, p * (1 - pr)), auc_p2r=roc_auc_score(site, pr), **(extra or {}))


rows = []
for k in sorted(E[0]["test"]):
    p = np.mean([dep(E[s]["test"][k]) for s in E], 0); y = E[0]["test"][k]["y_main"].astype(int); key = f"{k[0]}_{k[1]}"
    lab = LAB.get(key, {}).get("label"); sel = {s.split("_", 1)[1] for e in NC.get(k[0], []) if e["apo_chain"] == k[1] for s in e["apo_pocket_selection"] if s.split("_", 1)[0] == k[1]}
    r = build("strict" if lab == "cryptic" else "test other", key, p, y, CP / f"phase325/stage/{k[0]}.cif", k[1], CP / f"phase325/p2rank_out/{k[0]}.cif_residues.csv", sel,
              dict(source="CryptoBench test", clean=None))
    if r: rows.append(r)
for k in sorted(E[0]["csb_cryptic"]):
    v0 = E[0]["csb_cryptic"][k]; p = np.mean([dep(E[s]["csb_cryptic"][k]) for s in E], 0); y = v0["y"].astype(int)
    r = build("strict", f"{k[0]}_{k[1]}", p, y, HERE / f"stage/{k[0].lower()}.cif", k[1], HERE / f"p2rank_out/{k[0].lower()}.cif_residues.csv", None,
              dict(source="benchmark set", clean=not HOM.get(f"{k[0]}_{k[1]}", True)))
    if r: rows.append(r)
for k in sorted(V[0]):
    pdb, ch = k; e = next(x for x in D[pdb] if x["is_main_holo_structure"] and x["apo_chain"] == ch)
    sel = {s.split("_", 1)[1] for s in e["apo_pocket_selection"] if s.split("_", 1)[0] == ch}
    c = chain_parse(CP / f"phase325/stage/{pdb}.cif", ch); y = np.array([f"{i['resnum']}{i['icode']}" in sel for i in c["ids"]], int)
    if len(y) != len(V[0][k]["y"]): continue
    p = np.mean([np.concatenate([V[s][k]["p"][None], V[s][k]["ps"].astype(np.float32), V[s][k]["pa"].astype(np.float32)]).mean(0) for s in range(8)], 0)
    nsel = {s.split("_", 1)[1] for e2 in NC.get(pdb, []) if e2["apo_chain"] == ch for s in e2["apo_pocket_selection"] if s.split("_", 1)[0] == ch}
    r = build("cv", f"{pdb}_{ch}", p, y, CP / f"phase325/stage/{pdb}.cif", ch, CP / f"phase325/p2rank_out/{pdb}.cif_residues.csv", nsel, dict(source="CV", clean=None))
    if r: rows.append(r)
json.dump(rows, open(f"{OUT}_rows.json", "w"), indent=1)
G = {g: [r for r in rows if r["group"] == g] for g in ("strict", "test other", "cv")}
print("proteins:", {g: len(v) for g, v in G.items()}, "| strict by source:", {s: sum(r["source"] == s for r in G["strict"]) for s in ("CryptoBench test", "benchmark set")})
CATS = ("site", "rim", "non-cryptic site", "site pocket", "decoy pocket", "none")
print("\nQ1 top-20 composition (share of top-20 residues; chance in brackets)")
for g, R in G.items():
    tot = {c: np.mean([r["top_cats"][c] / 20 for r in R]) for c in CATS}; base = {c: np.mean([r["base_cats"][c] for r in R]) for c in CATS}
    print(f"  {g:10s} " + " | ".join(f"{c} {tot[c]:.3f} [{base[c]:.3f}]" for c in CATS))
for g in ("strict", "test other", "cv"):
    R = G[g]; miss = [r for r in R if not r["hit20"]]
    print(f"\nQ2 {g}: misses {len(miss)}/{len(R)} ({len(miss) / len(R):.0%})")
    if not miss: continue
    dom = {}
    for r in miss:
        c = max(CATS, key=lambda c: r["top_cats"][c]); dom[c] = dom.get(c, 0) + 1
    print("  dominant top-20 category of misses:", dict(sorted(dom.items(), key=lambda x: -x[1])))
    print("  composition of misses:", " | ".join(f"{c} {np.mean([r['top_cats'][c] / 20 for r in miss]):.3f}" for c in CATS))
    fh = np.array([r["first_hit"] for r in miss]); fr = np.array([r["first_hit"] / r["n"] for r in miss])
    print(f"  first site residue rank: median {np.median(fh):.0f} (median {np.median(fr):.0%} down the chain); within top 50: {np.mean(fh <= 50):.0%}")
R = G["strict"]; auc = np.array([r["auc"] for r in R])
print(f"\nQ3 strict ({len(R)}): per-protein AUC mean {auc.mean():.3f}; Spearman with")
for f in ("site_p2r", "n_site", "n", "p2r_top_is_site"):
    x = np.array([r[f] for r in R], float); rho, pv = spearmanr(x, auc); print(f"  {f:16s} rho {rho:+.3f} (p {pv:.3g})")
bs = [r for r in R if r["source"] == "benchmark set"]
cl = np.array([r["auc"] for r in bs if r["clean"]]); lk = np.array([r["auc"] for r in bs if not r["clean"]])
print(f"  benchmark set, homology-clean {cl.mean():.3f} (n={len(cl)}) vs with a training homolog {lk.mean():.3f} (n={len(lk)}), Mann-Whitney p {mannwhitneyu(cl, lk)[1]:.3g}")
for g in ("strict", "test other", "cv"):
    x = np.array([r["p2r_top_is_site"] for r in G[g]]); a = np.array([r["auc"] for r in G[g]])
    print(f"  {g:10s} P2Rank top apo pocket is the site: {x.mean():.0%}; model AUC when it is {a[x == 1].mean():.3f} vs not {a[x == 0].mean():.3f}")
print("\nQ4 within-protein Spearman of model vs P2Rank probability:", {g: round(float(np.median([r["rho_p2r"] for r in R])), 3) for g, R in G.items()})
print("   P2Rank alone, per-protein AUC:", {g: round(float(np.mean([r["auc_p2r"] for r in R])), 3) for g, R in G.items()})
print("\nEXPLORATORY cryptic mode p*(1-P2Rank): per-protein AUC", {g: f"{np.mean([r['auc'] for r in R]):.3f} -> {np.mean([r['auc_cmode'] for r in R]):.3f}" for g, R in G.items()})
