"""Phase 340 stage 1 repeated on the project's own instrument, as amended in scope340.md. Same measurement as the 65-chain run,
same gate, fifteen times the chains: for every CryptoBench chain in p327_records.pkl (760 cross-validation, 182 test, of which 16
are strict), the labelled site's ligand is read from CryptoBench's own record for that chain (the entry flagged
is_main_holo_structure, which is where the project's labels come from, so the ligand is the one that defines the site rather than
a guess), its contacts in the holo structure are split into residues on the labelled chain and residues on other protein chains,
and the external fraction is tested against the Phase 327 top-3 pocket outcome. The 98 benchmark cryptic chains have no
CryptoBench record and are left out.

No model is run. usage: python3 powered340.py <p327_records.pkl> <holocache> <out.json>
"""
import gzip
import json
import pickle
import sys
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
from Bio.PDB import MMCIFParser
from Bio.PDB.Polypeptide import is_aa
from scipy.spatial import cKDTree
from sklearn.metrics import roc_auc_score

HERE = Path(__file__).resolve().parent
CP = HERE.parent
sys.path.insert(0, str(CP.parent / "tool"))
from crypticpocket.pockets import group_pockets        # noqa: E402

REC, HOLO, OUT = sys.argv[1], Path(sys.argv[2]), sys.argv[3]
HOLO.mkdir(parents=True, exist_ok=True)
CUT, HITR, SPLIT = 4.5, 8.0, 0.25
R = pickle.load(open(REC, "rb"))
D = json.load(open(CP / "phase276/cryptobench_dataset.json"))
par = MMCIFParser(QUIET=True)


def entry(key):
    pdb, ch = key.split("_", 1)
    for e in D.get(pdb.lower(), []):
        if e.get("is_main_holo_structure") and e["apo_chain"] == ch:
            return e
    return None


work = [(r, entry(r["key"])) for r in R if r["source"] in ("CV", "CryptoBench test")]
work = [(r, e) for r, e in work if e]
print(f"{len(work)} chains with a CryptoBench main-site record, of {len(R)} records")


def fetch(pid):
    f = HOLO / f"{pid}.cif.gz"
    if not f.exists():
        try:
            urllib.request.urlretrieve(f"https://files.rcsb.org/download/{pid.upper()}.cif.gz", f)
        except Exception as exc:
            print(f"download failed {pid}: {exc}"); return None
    return f


need = sorted({e["holo_pdb_id"].lower() for _, e in work})
print(f"downloading {len(need)} holo entries")
with ThreadPoolExecutor(6) as ex:
    list(ex.map(fetch, need))

cache = {}
rows, bad = [], 0
for i, (r, e) in enumerate(work):
    hp, hc, lig = e["holo_pdb_id"].lower(), e["holo_chain"], e["ligand"]
    f = HOLO / f"{hp}.cif.gz"
    if not f.exists():
        bad += 1; continue
    if hp not in cache:
        if len(cache) > 40:
            cache.clear()
        with gzip.open(f, "rt") as fh:
            st = par.get_structure(hp, fh)[0]
        coords, owner, ligs = [], [], []
        for ch in st:
            for res in ch:
                if res.get_resname().strip() == lig:
                    ligs.append((ch.id, res))
                if not is_aa(res):
                    continue
                for a in res:
                    if a.element != "H":
                        coords.append(a.coord); owner.append((ch.id, res.id))
        cache[hp] = (np.asarray(coords), owner, st)
    coords, owner, st = cache[hp]
    copies = [(ch.id, res) for ch in st for res in ch if res.get_resname().strip() == lig]
    if not len(coords) or not copies:
        bad += 1; continue
    tree = cKDTree(coords)
    idx = str(e.get("ligand_index", "")).strip()
    lc = e.get("ligand_chain")
    exact = [res for cid, res in copies if (lc is None or cid == lc) and (not idx or str(res.id[1]) == idx)]
    use = exact if exact else [res for _, res in copies]
    best = None
    for res in use:
        L = np.array([a.coord for a in res if a.element != "H"])
        got = {owner[j] for q in tree.query_ball_point(L, CUT) for j in q}
        own = sum(1 for c, _ in got if c == hc)
        if best is None or own > best[0]:
            best = (own, len(got) - own, sorted({c for c, _ in got if c != hc}))
    own, other, ch_other = best
    if own + other == 0:
        bad += 1; continue
    y = r["y"].astype(bool); p = r["p"]; cen = r["cen"]
    pk = group_pockets(p, cen)[:3]
    hit = bool(any(np.linalg.norm(z["centre"] - cen[y].mean(0)) < HITR for z in pk))
    rows.append(dict(key=r["key"], group=r["group"], holo=f"{hp}_{hc}", ligand=lig, own=own, other=other,
                     external_fraction=round(other / (own + other), 3), partner_chains=ch_other,
                     auc=round(float(roc_auc_score(y, p)), 3), hit3=hit, exact_copy=bool(exact)))
    if (i + 1) % 100 == 0:
        print(f"  {i + 1}/{len(work)} scored")
print(f"scored {len(rows)}, skipped {bad}")

rng = np.random.default_rng(0)
def ci(v):
    v = np.asarray(v, float)
    return [float(np.percentile([v[rng.integers(0, len(v), len(v))].mean() for _ in range(5000)], z)) for z in (2.5, 97.5)]

res = dict(n=len(rows), split=SPLIT, rows=rows, skipped=bad)
for name, sel in (("all", rows), ("cv", [r for r in rows if r["group"] == "cv"]),
                  ("test other", [r for r in rows if r["group"] == "test other"]),
                  ("strict", [r for r in rows if r["group"] == "strict"])):
    hi = [r for r in sel if r["external_fraction"] >= SPLIT]; lo = [r for r in sel if r["external_fraction"] < SPLIT]
    if not hi or not lo:
        continue
    a = np.array([r["hit3"] for r in hi], float); b = np.array([r["hit3"] for r in lo], float)
    d = [a[rng.integers(0, len(a), len(a))].mean() - b[rng.integers(0, len(b), len(b))].mean() for _ in range(5000)]
    dci = [float(np.percentile(d, z)) for z in (2.5, 97.5)]
    au = np.array([r["auc"] for r in hi]); bu = np.array([r["auc"] for r in lo])
    da = [au[rng.integers(0, len(au), len(au))].mean() - bu[rng.integers(0, len(bu), len(bu))].mean() for _ in range(5000)]
    daci = [float(np.percentile(da, z)) for z in (2.5, 97.5)]
    res[name] = dict(n=len(sel), n_interfacial=len(hi), share=round(len(hi) / len(sel), 3),
                     success_interfacial=float(a.mean()), ci_interfacial=ci(a),
                     success_rest=float(b.mean()), ci_rest=ci(b), difference=float(a.mean() - b.mean()), difference_ci=dci,
                     auc_interfacial=float(au.mean()), auc_rest=float(bu.mean()),
                     auc_difference=float(au.mean() - bu.mean()), auc_difference_ci=daci)
    print(f"\n{name}: {len(sel)} chains, interfacial {len(hi)} ({len(hi) / len(sel):.1%})")
    print(f"  top-3 success  interfacial {a.mean():.3f} CI {ci(a)[0]:.3f}-{ci(a)[1]:.3f} | rest {b.mean():.3f}"
          f" CI {ci(b)[0]:.3f}-{ci(b)[1]:.3f} | difference {a.mean() - b.mean():+.3f} CI {dci[0]:+.3f} to {dci[1]:+.3f}")
    print(f"  per-protein AUC interfacial {au.mean():.3f} | rest {bu.mean():.3f} | difference {au.mean() - bu.mean():+.3f}"
          f" CI {daci[0]:+.3f} to {daci[1]:+.3f}")

A = res["all"]
g1 = A["n_interfacial"] >= 100
g2 = A["difference"] <= -0.15 and A["difference_ci"][1] < 0
res["gate"] = dict(count_ok=bool(g1), deficit_ok=bool(g2), pass_=bool(g1 and g2),
                   headroom=round(A["share"] * -A["difference"], 4))
print(f"\nGATE: at least 100 interfacial {g1} ({A['n_interfacial']}); deficit at least 0.15 with interval below zero {g2}"
      f"  -> stage 2 {'RUNS' if g1 and g2 else 'DOES NOT RUN'}")
print(f"maximum gain if the deficit were closed entirely: share {A['share']:.3f} x deficit {-A['difference']:.3f}"
      f" = {A['share'] * -A['difference']:+.4f} on the full set")
json.dump(res, open(OUT, "w"), indent=1)
print("wrote", OUT)
