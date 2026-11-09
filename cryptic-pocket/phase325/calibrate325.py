#!/usr/bin/env python3
"""Phase 325b: a powered strictly-cryptic instrument. The external benchmark (Phase 276) labels a CryptoBench site cryptic when it is
absent from the apo structure and present in holo (cavity voxels: apo <= 30, holo >= 30), but only for the test split (16 usable
proteins). Here the same two-sided rule is rebuilt on P2Rank's per-residue pocket probability averaged over the site residues
(phase 325a): strict-cryptic iff apo score <= t_apo and holo score >= t_holo.

Pre-registered before any output of this script was seen:
  * Calibration: on the test chains the benchmark labelled (cryptic / pre-formed / unlabelled, all three kept, binary target cryptic vs
    rest), (t_apo, t_holo) maximise Cohen's kappa over the grid of observed values; the honest agreement estimate is 5-fold CV repeated
    20 times (thresholds refit inside each training fold). GATE: CV kappa >= 0.40 and CV precision >= 0.50, else the relabel is not used.
  * The final thresholds (fit on all labelled test chains) relabel the 760 CV chains. Instrument = CV chains called strict-cryptic.
  * Scored with the held-out deployed-inference CV predictions (Phase 322b: mean over apo, ligand-free PDB siblings and AlphaFold model,
    8 seeds), main-site labels (the main holo entry's apo pocket residues), per-protein ROC-AUC mean with a 2000x protein bootstrap 95% CI;
    also P@20 and hit@20 (the Phase 276 head-to-head protocol), union labels, and the apo-only arm. Non-strict CV chains as the contrast.
Second attempt (Phase 325c, pre-registered after the P2Rank holo side failed the gate, same gate and CV): holo score = cavity voxels
within 4 A of the ligand in holo (holo_voxels.py), the benchmark's own holo quantity; apo side unchanged.
usage: calibrate325.py <p325a_sites.json> <out_prefix> [p325c_holo_vox.json]"""
import json, sys
from pathlib import Path
import numpy as np, torch
from sklearn.metrics import cohen_kappa_score, roc_auc_score
CP = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(CP.parents[0] / "tool"))
from crypticpocket.structure import chain_parse  # noqa: E402

S = json.load(open(sys.argv[1])); OUT = sys.argv[2]
if len(sys.argv) > 3:   # holo side from the voxel counts
    HV = json.load(open(sys.argv[3]))
    for k, v in S.items():
        v["holo_site"] = dict(mean_p=float(HV[k]["holo_vox"])) if "holo_vox" in HV.get(k, {}) else None
    print("holo side: cavity voxels within 4 A of the ligand")
LAB = json.load(open(CP / "phase276/phase276a_crypticity_labels.json"))
ok = {k: v for k, v in S.items() if v["apo"] is not None and v["holo_site"] is not None}
print("scored chains", len(ok), "of", len(S), {s: sum(v["split"] == s for v in ok.values()) for s in ("cv", "test")})
T = [k for k, v in ok.items() if v["split"] == "test" and k in LAB]
a = np.array([ok[k]["apo"]["mean_p"] for k in T]); h = np.array([ok[k]["holo_site"]["mean_p"] for k in T])
y = np.array([LAB[k]["label"] == "cryptic" for k in T], int)
lab3 = [str(LAB[k]["label"]) for k in T]
print(f"calibration chains {len(T)}: cryptic {y.sum()}, preformed {lab3.count('preformed')}, unlabelled {lab3.count('None')}")
for name, v in (("apo", a), ("holo", h)):
    print(f"  {name} score by label:", {l: f"median {np.median(v[[x == l for x in lab3]]):.3f}" for l in ("cryptic", "preformed", "None")})
print(f"  AUC cryptic vs pre-formed, apo score (low = cryptic): {roc_auc_score(y[[l != 'None' for l in lab3]], -a[[l != 'None' for l in lab3]]):.3f}")


def kappa(y, p):
    """Cohen's kappa of binary arrays; p may be 2-D (one call vector per row)."""
    n = y.size; po = ((p == y).sum(-1)) / n
    pe = (p.mean(-1) * y.mean()) + ((1 - p.mean(-1)) * (1 - y.mean()))
    return np.where(pe < 1, (po - pe) / np.maximum(1 - pe, 1e-12), 0.0)


def fit(a, h, y):
    """Thresholds maximising kappa over every observed (t_apo, t_holo) pair, vectorised (same grid as an exhaustive loop)."""
    TA = np.unique(a); TH = np.unique(np.r_[0.0, h])
    C = (a[None, None, :] <= TA[:, None, None]) & (h[None, None, :] >= TH[None, :, None])
    K = kappa(y[None, None, :].astype(int), C.astype(int)); K[C.sum(-1) == 0] = -2
    i, j = np.unravel_index(np.argmax(K), K.shape)
    return TA[i], TH[j]


def call(a, h, t): return ((a <= t[0]) & (h >= t[1])).astype(int)


rng = np.random.default_rng(0); P = np.zeros((20, len(y)), int)
for r in range(20):
    f = rng.permutation(len(y)) % 5
    for i in range(5):
        tr, te = f != i, f == i
        P[r, te] = call(a[te], h[te], fit(a[tr], h[tr], y[tr]))
kap = np.mean([cohen_kappa_score(y, p) for p in P]); prec = np.mean([y[p == 1].mean() if p.sum() else 0 for p in P]); rec = np.mean([p[y == 1].mean() for p in P])
gate = kap >= 0.40 and prec >= 0.50
t = fit(a, h, y); pa = call(a, h, t)
print(f"CV (5-fold x20): kappa {kap:.3f}, precision {prec:.3f}, recall {rec:.3f} -> GATE {'PASSES' if gate else 'FAILS'}")
print(f"final thresholds: apo <= {t[0]:.4f}, holo >= {t[1]:.4f}; in-sample kappa {cohen_kappa_score(y, pa):.3f}, called {pa.sum()} "
      f"({int((pa & y).sum())} cryptic, {sum(p and l == 'preformed' for p, l in zip(pa, lab3))} pre-formed, {sum(p and l == 'None' for p, l in zip(pa, lab3))} unlabelled)")
summary = dict(n_cal=len(T), cv_kappa=kap, cv_precision=prec, cv_recall=rec, gate=bool(gate), t_apo=float(t[0]), t_holo=float(t[1]))

# relabel CV chains
cvk = [k for k, v in ok.items() if v["split"] == "cv"]
strict = {k for k in cvk if ok[k]["apo"]["mean_p"] <= t[0] and ok[k]["holo_site"]["mean_p"] >= t[1]}
print(f"CV chains called strict-cryptic: {len(strict)} of {len(cvk)} ({len(strict) / len(cvk):.1%}); test rate by the benchmark {y.mean():.1%}")
uni = {ok[k]["uniprot"] for k in strict}; print(f"  distinct UniProt among them {len(uni)}")
summary.update(n_cv=len(cvk), n_strict_cv=len(strict), n_strict_cv_uniprot=len(uni), strict_cv=sorted(strict))

# score
D = torch.load("/tmp/p322b_out/phase322b_cv_preds.pt", map_location="cpu", weights_only=False)["preds"]["stack3"]
d = json.load(open(CP / "phase276/cryptobench_dataset.json"))
RAWS = [CP / "phase325/stage"]


def main_site(p, c, n):
    e = next(x for x in d[p] if x["is_main_holo_structure"] and x["apo_chain"] == c)
    sel = {s.split("_", 1)[1] for s in e["apo_pocket_selection"] if s.split("_", 1)[0] == c}
    ids = chain_parse(CP / f"phase325/stage/{p}.cif", c)["ids"]
    if len(ids) != n: return None
    return np.array([f"{i['resnum']}{i['icode']}" in sel for i in ids], int)


def ens(k, how):
    rs = [D[s][k] for s in range(8)]
    if how == "apo": return np.mean([r["p"] for r in rs], 0)
    return np.mean([np.concatenate([r["p"][None], r["ps"].astype(np.float32), r["pa"].astype(np.float32)]).mean(0) for r in rs], 0)


rows = {}; bad = 0; cover = []
for k in cvk:
    p, c = k.split("_"); key = (p, c); r0 = D[0][key]; ym = main_site(p, c, len(r0["y"]))
    if ym is None or ym.sum() == 0 or ym.sum() == len(ym): bad += 1; continue
    cover.append((r0["y"][ym == 1] > 0).mean())
    rows[k] = dict(ym=ym, yu=r0["y"].astype(int), dep=ens(key, "dep"), apo=ens(key, "apo"), strict=k in strict)
print(f"main-site labels rebuilt for {len(rows)} CV chains ({bad} skipped); main-site residues inside the union label: {np.mean(cover):.3f}")


def metrics(ks, lab, arm):
    auc = np.array([roc_auc_score(rows[k][lab], rows[k][arm]) for k in ks if 0 < rows[k][lab].sum() < len(rows[k][lab])])
    p20 = np.array([rows[k][lab][np.argsort(-rows[k][arm])[:20]].mean() for k in ks])
    hit = np.array([rows[k][lab][np.argsort(-rows[k][arm])[:20]].max() for k in ks])
    bs = [auc[rng.integers(0, len(auc), len(auc))].mean() for _ in range(2000)]
    return dict(n=len(auc), auc=auc.mean(), lo=np.percentile(bs, 2.5), hi=np.percentile(bs, 97.5), p20=p20.mean(), hit20=hit.mean())


res = {}
for grp, ks in (("strict", [k for k in rows if rows[k]["strict"]]), ("rest", [k for k in rows if not rows[k]["strict"]]), ("all", list(rows))):
    for lab in ("ym", "yu"):
        for arm in ("dep", "apo"):
            m = metrics(ks, lab, arm); res[f"{grp}_{lab}_{arm}"] = m
            print(f"  {grp:6s} {('main' if lab == 'ym' else 'union'):5s} {arm}: n={m['n']:3d} per-protein AUC {m['auc']:.3f} (95% CI {m['lo']:.3f}-{m['hi']:.3f}) P@20 {m['p20']:.3f} hit@20 {m['hit20']:.2f}")
summary["metrics"] = res
json.dump(summary, open(f"{OUT}_summary.json", "w"), indent=1, default=float); print("wrote", f"{OUT}_summary.json")
