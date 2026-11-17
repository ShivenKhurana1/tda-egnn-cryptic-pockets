"""Phase 339: case studies on the Phase 333 prospective set. Applies the selection rule of scope339.md mechanically, then reports,
for each selected chain, the facts listed there: timeline, crypticity, per-protein AUC against P2Rank, the rank of every site
residue, the shipped tool's candidate pockets with their distance to the site centre and their calibrated confidence, and the
homology flags. Nothing is fitted here and no number in the project depends on this file.

The named-compound annotation comes from the holo entry titles fetched from RCSB (printed by the script, stored in the output), not
from the author's memory: a chain qualifies for rule 2 only if its holo title names the compound.

usage: python3 case339.py <preds_allavg.pt> <apodir> <out.json> [<figdir>]
  preds_allavg.pt  Phase 333d predictions converted by phase322/allavg_preds.py (provenance in scope339.md)
  apodir           directory of apo structures named <pdbid>.cif.gz, as downloaded with the kernel output
"""
import json
import sys
import urllib.request
from pathlib import Path

import numpy as np
import torch
from sklearn.metrics import roc_auc_score

HERE = Path(__file__).resolve().parent
P333 = HERE.parent / "phase333"
sys.path.insert(0, str(HERE.parents[1] / "tool"))
from crypticpocket.pockets import calibrate, group_pockets          # noqa: E402  the shipped grouping, Phase 327 config
from crypticpocket.structure import chain_parse                     # noqa: E402

PREDS, APODIR, OUT = sys.argv[1], Path(sys.argv[2]), sys.argv[3]
FIGDIR = Path(sys.argv[4]) if len(sys.argv) > 4 else None
P2RANK_CRYPTIC = 0.06255        # Phase 327b: a site is strictly cryptic when its apo mean P2Rank probability is below this
HIT = 8.0                       # Phase 327 pocket hit radius

A = torch.load(PREDS, map_location="cpu", weights_only=False)["stack3"]["seeds"]
seeds = sorted(A)
assert seeds == list(range(8)), seeds
X = A[0]["prospective"]
ens = {k: np.mean([A[s]["prospective"][k]["p"] for s in seeds], 0) for k in X}
M = {m["key"]: m for m in json.load(open(P333 / "phase333a_manifest.json"))}
S = {f["apo"] + "_" + f["apo_chain"]: f for f in json.load(open(P333 / "final333_strict.json"))}
H = json.load(open(P333 / "phase333b_homology.json")); TIER = H["tier"]; LEAK = H["leak30"]
P2 = json.load(open(P333 / "p2rank333.json"))
ROWS = {r["key"]: r for r in json.load(open(P333 / "phase333_summary.json"))["rows"]}

p2res = lambda k: np.array([P2.get(k, {}).get(str(x), 0.0) for x in X[k]["resnums"]])
ranks = lambda p: np.argsort(np.argsort(-np.asarray(p), kind="stable"), kind="stable") + 1


def title(pdb_id):
    with urllib.request.urlopen(f"https://data.rcsb.org/rest/v1/core/entry/{pdb_id}") as r:
        return json.load(r)["struct"]["title"]


# ---- selection, rule by rule (scope339.md) --------------------------------------------------------------------------------
PRIMARY = sorted(ROWS, key=lambda k: -(ROWS[k]["auc"] - ROWS[k]["p2rank"]))
assert len(PRIMARY) == 28, len(PRIMARY)
margin = {k: ROWS[k]["auc"] - ROWS[k]["p2rank"] for k in PRIMARY}
clean = [k for k in PRIMARY if not (TIER[k]["pool_any"] or TIER[k]["cb_any"] or LEAK[k])]
TITLES = {k: title(S[k]["holo"]) for k in PRIMARY}

# rule 2 needs the compound's name to appear in the holo title; the tokens below are the drug-name words in those 28 titles
NAMED = {k: w for k, w in ((k, next((w for w in ("radiprodil", "rupintrivir", "AM2928", "PPSC-002", "Congo Red", "MCX-128",
                                                "gentamicin c1a", "KL861", "ADEP 19", "RAPTA-C")
                                     if w.lower() in TITLES[k].lower()), None)) for k in PRIMARY) if w}
wins = clean[:3]
drug = [k for k in PRIMARY if k in NAMED and k not in wins][:1]
runner = [k for k in PRIMARY if k in NAMED and k not in wins + drug][:1]
org = {}
for k in PRIMARY:                                                               # organism for rule 4, from UniProt
    with urllib.request.urlopen(f"https://rest.uniprot.org/uniprotkb/{M[k]['uniprot']}.json?fields=organism_name") as r:
        org[k] = json.load(r).get("organism", {}).get("scientificName", "?")
top_auc = [max(PRIMARY, key=lambda k: ROWS[k]["auc"])]
human = [k for k in PRIMARY if org[k] == "Homo sapiens" and k not in wins + drug + runner + top_auc][:1]
breadth = [k for k in top_auc + human if k not in wins + drug + runner]
miss = [PRIMARY[-1]]                                                            # largest negative margin
miss += [k for k in sorted(PRIMARY, key=lambda k: ROWS[k]["auc"]) if k not in miss][:1]   # lowest model AUC
SEL = [("clean win", k) for k in wins] + [("named drug", k) for k in drug] + [("named drug, runner-up", k) for k in runner] \
    + [("breadth", k) for k in breadth] + [("miss", k) for k in miss]
print(f"clean chains (no homolog anywhere in training): {len(clean)} of 28")
print("rule 4 organisms:", {k: org[k] for k in top_auc + human})
print("selected:", ", ".join(f"{k} [{tag}]" for tag, k in SEL))

# ---- per-case facts ------------------------------------------------------------------------------------------------------
cases = []
for tag, k in SEL:
    f, m, r = S[k], M[k], ROWS[k]
    y = X[k]["y"].astype(bool); p = ens[k]; q = p2res(k); rn = np.asarray(X[k]["resnums"])
    rp, rq = ranks(p), ranks(q)
    site = np.where(y)[0]
    pid, cid = m["pdb_id"].lower(), m["chain"]
    a = chain_parse(next(x for x in (APODIR / f"{pid}.cif.gz", APODIR / f"{pid}.pdb.gz") if x.exists()), cid)
    assert len(a["per"]) == len(y), (k, len(a["per"]), len(y))
    cen = np.stack([x.mean(0) for x in a["per"]])
    sc = cen[y].mean(0)
    pk = group_pockets(p, cen)[:3]
    pockets = [dict(rank=i + 1, size=len(z["idx"]), summed_probability=round(z["score"], 3),
                    confidence=round(float(calibrate(z["score"], "pocket")), 3),
                    distance_to_site=round(float(np.linalg.norm(z["centre"] - sc)), 1),
                    hit=bool(np.linalg.norm(z["centre"] - sc) < HIT),
                    residues=[int(rn[j]) for j in z["idx"]]) for i, z in enumerate(pk)]
    c = dict(key=k, tag=tag, uniprot=m["uniprot"], organism=org[k], apo=f"{f['apo']}_{f['apo_chain']}", holo=f"{f['holo']}_{f['holo_chain']}",
             apo_date=f["apo_date"], holo_date=f["holo_date"], apo_title=title(f["apo"]), holo_title=TITLES[k],
             gap_years=round((np.datetime64(f["holo_date"]) - np.datetime64(f["apo_date"])).astype(int) / 365.25, 1),
             named_compound=NAMED.get(k), ligand=f["ligand"], ligand_name=f["ligand_name"], ligand_mw=f["ligand_mw"],
             n_residues=int(len(y)), n_site=int(y.sum()), site_residues=[int(x) for x in rn[site]],
             apo_mean_p2rank=f["apo_mean_p"], cryptic_threshold=P2RANK_CRYPTIC,
             auc=round(float(roc_auc_score(y, p)), 3), p2rank_auc=round(float(roc_auc_score(y, q)), 3),
             margin=round(margin[k], 3),
             site_ranks=sorted(int(x) for x in rp[site]), p2rank_site_ranks=sorted(int(x) for x in rq[site]),
             site_in_top20=int(y[np.argsort(-p, kind="stable")[:20]].sum()),
             p2rank_site_in_top20=int(y[np.argsort(-q, kind="stable")[:20]].sum()),
             best_site_probability=round(float(p[site].max()), 3),
             best_site_calibrated=round(float(calibrate(p[site].max(), "residue")), 3),
             pockets=pockets, pocket_hit_at3=any(z["hit"] for z in pockets),
             homology=dict(pool_any=TIER[k]["pool_any"], pool_best_identity=TIER[k]["pool_best_ident"],
                           cb_any=TIER[k]["cb_any"], cb_best_identity=TIER[k]["cb_best_ident"], leak30=LEAK[k]))
    cases.append(c)
    print(f"\n{k} [{tag}] {c['holo_title'][:72]}")
    print(f"  apo {c['apo']} {c['apo_date']} -> holo {c['holo']} {c['holo_date']} ({c['gap_years']} y), ligand {c['ligand']}"
          f" ({c['named_compound'] or 'unnamed'}) {c['ligand_mw']} Da")
    print(f"  {c['n_residues']} residues, site {c['n_site']}, apo mean P2Rank {c['apo_mean_p2rank']:.4f} < {P2RANK_CRYPTIC}")
    print(f"  AUC {c['auc']:.3f} vs P2Rank {c['p2rank_auc']:.3f} ({c['margin']:+.3f}); site in top 20: {c['site_in_top20']}"
          f" vs {c['p2rank_site_in_top20']}; best site rank {min(c['site_ranks'])} vs {min(c['p2rank_site_ranks'])}")
    print(f"  site ranks {c['site_ranks'][:12]}{' ...' if len(c['site_ranks']) > 12 else ''}")
    for z in pockets:
        print(f"  pocket {z['rank']}: {z['size']} residues, {z['distance_to_site']} A from the site centre,"
              f" confidence {z['confidence']:.2f}{'  HIT' if z['hit'] else ''}")
    print(f"  homology: pool_any {TIER[k]['pool_any']} (best identity {TIER[k]['pool_best_ident']:.3f}),"
          f" cb_any {TIER[k]['cb_any']}, leak30 {LEAK[k]}")

json.dump(dict(rule="scope339.md", selected=[[t, k] for t, k in SEL], n_clean=len(clean), cases=cases,
               titles=TITLES), open(OUT, "w"), indent=1)
print("\nwrote", OUT)

# ---- figure ---------------------------------------------------------------------------------------------------------------
if FIGDIR:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    plt.rcParams.update({"font.size": 9, "axes.spines.top": False, "axes.spines.right": False,
                         "figure.dpi": 150, "savefig.dpi": 200, "font.family": "DejaVu Sans"})
    C_OURS, C_P2, C_SITE = "#4C72B0", "#8C8C8C", "#C44E52"
    def panels(sel, out):
        fig, axes = plt.subplots(len(sel), 1, figsize=(7.4, 1.45 * len(sel)), sharex=False)
        for ax, c in zip(np.atleast_1d(axes), sel):
            k = c["key"]; y = X[k]["y"].astype(bool); n = len(y); xs = np.arange(n)
            for j in np.where(y)[0]:
                ax.axvspan(j - 0.5, j + 0.5, color=C_SITE, alpha=0.30, lw=0)
            ax.plot(xs, p2res(k), color=C_P2, lw=0.8, label="P2Rank")
            ax.plot(xs, ens[k], color=C_OURS, lw=1.2, label="ECLIPSE")
            ax.set_xlim(0, n - 1); ax.set_ylim(0, 1.02); ax.set_yticks([0, 0.5, 1])
            ax.set_ylabel("probability", fontsize=7.5)
            ax.set_title(f"{c['apo']} {c['uniprot']}  {c['tag']}:  AUC {c['auc']:.2f} vs P2Rank {c['p2rank_auc']:.2f}"
                         f"   ({c['named_compound'] or c['ligand']}, {c['holo']}, {c['holo_date'][:4]})",
                         fontsize=8.5, loc="left")
            ax.tick_params(labelsize=7)
        np.atleast_1d(axes)[0].legend(fontsize=7.5, loc="upper right", frameon=False, ncol=2)
        np.atleast_1d(axes)[-1].set_xlabel("residue index in the apo chain (shaded: the ligand site found later)", fontsize=8)
        fig.tight_layout()
        for ext in ("png", "svg"):
            fig.savefig(Path(FIGDIR) / f"{out}.{ext}", bbox_inches="tight")
        print("wrote", Path(FIGDIR) / f"{out}.png")
        return fig

    panels(cases, "fig_case_studies")
    # halves at a larger size, for the explainer document where a nine-panel page is too small to read
    panels(cases[:5], "fig_case_studies_a")
    panels(cases[5:], "fig_case_studies_b")

    # hero panel: the clean win with the highest AUC, in three dimensions, as the tool would colour it
    h = max((c for c in cases if c["tag"] == "clean win"), key=lambda c: c["auc"])
    k = h["key"]; y = X[k]["y"].astype(bool); p = ens[k]
    pid, cid = M[k]["pdb_id"].lower(), M[k]["chain"]
    a = chain_parse(next(x for x in (APODIR / f"{pid}.cif.gz", APODIR / f"{pid}.pdb.gz") if x.exists()), cid)
    ca = np.stack([x.mean(0) for x in a["per"]])
    cal = calibrate(p, "residue")
    fig = plt.figure(figsize=(9.0, 3.9))
    for i, (az, el) in enumerate(((-60, 20), (120, 20))):
        ax = fig.add_subplot(1, 2, i + 1, projection="3d")
        ax.plot(*ca.T, color="#BBBBBB", lw=0.8, zorder=1)
        s = ax.scatter(*ca.T, c=cal, cmap="coolwarm", vmin=0, vmax=1, s=20 + 150 * cal, depthshade=False, zorder=2)
        ax.scatter(*ca[y].T, facecolors="none", edgecolors="black", s=20 + 150 * cal[y] + 110, lw=1.2, depthshade=False, zorder=3)
        ax.view_init(elev=el, azim=az); ax.set_axis_off()
        ax.set_box_aspect([np.ptp(v) if np.ptp(v) else 1 for v in ca.T])
    fig.suptitle(f"{h['apo']} {h['uniprot']}: calibrated probability on the unbound structure, "
                 f"circles = the {h['n_site']} residues that bind {h['named_compound'] or h['ligand']} in {h['holo']} "
                 f"({h['gap_years']} years later)", fontsize=9)
    fig.subplots_adjust(left=0.0, right=0.93, top=1.06, bottom=-0.10, wspace=0.0)
    cb = fig.colorbar(s, ax=fig.axes, fraction=0.018, pad=0.0, shrink=0.65)
    cb.set_label("calibrated probability", fontsize=8); cb.ax.tick_params(labelsize=7)
    for ext in ("png", "svg"):
        fig.savefig(Path(FIGDIR) / f"fig_case_hero.{ext}", bbox_inches="tight")
    print("wrote", Path(FIGDIR) / "fig_case_hero.png")
