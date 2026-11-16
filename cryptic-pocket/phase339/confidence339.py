"""Phase 339 check: the three case-study misses all carry a low calibrated confidence, which would be a useful thing for a user to
know, but seven hand-picked chains cannot establish it. This script asks the same question of all 65 prospective chains, using only
quantities a user has without labels: the calibrated probability of the chain's most probable residue, and the calibrated
confidence of the top candidate pocket (Phase 329 maps, as shipped). Outcome: whether a top-3 pocket centre lies within 8 A of the
site found later.

POST HOC. Not pre-registered, not a decision, reported as an observation with its interval.

usage: python3 confidence339.py <preds_allavg.pt> <apodir> <out.json>
"""
import json
import sys
from pathlib import Path

import numpy as np
import torch

HERE = Path(__file__).resolve().parent
P333 = HERE.parent / "phase333"
sys.path.insert(0, str(HERE.parents[1] / "tool"))
from crypticpocket.pockets import calibrate, group_pockets          # noqa: E402
from crypticpocket.structure import chain_parse                     # noqa: E402

PREDS, APODIR, OUT = sys.argv[1], Path(sys.argv[2]), sys.argv[3]
A = torch.load(PREDS, map_location="cpu", weights_only=False)["stack3"]["seeds"]
X = A[0]["prospective"]
ens = {k: np.mean([A[s]["prospective"][k]["p"] for s in sorted(A)], 0) for k in X}
M = {m["key"]: m for m in json.load(open(P333 / "phase333a_manifest.json"))}

rows = []
for k in sorted(X):
    y = X[k]["y"].astype(bool); p = ens[k]
    pid, cid = M[k]["pdb_id"].lower(), M[k]["chain"]
    f = next((x for x in (APODIR / f"{pid}.cif.gz", APODIR / f"{pid}.pdb.gz") if x.exists()), None)
    if f is None:
        continue
    a = chain_parse(f, cid)
    if len(a["per"]) != len(y):
        continue
    cen = np.stack([x.mean(0) for x in a["per"]])
    pk = group_pockets(p, cen)[:3]
    sc = cen[y].mean(0)
    rows.append(dict(key=k, hit=bool(any(np.linalg.norm(q["centre"] - sc) < 8.0 for q in pk)),
                     top_residue=float(calibrate(p.max(), "residue")),
                     top_pocket=float(calibrate(pk[0]["score"], "pocket")) if pk else 0.0))

rng = np.random.default_rng(0)
def ci(v):
    v = np.asarray(v, float)
    return [float(np.percentile([v[rng.integers(0, len(v), len(v))].mean() for _ in range(5000)], q)) for q in (2.5, 97.5)]

print(f"{len(rows)} chains scored")
out = dict(n=len(rows), rows=rows, bins={})
for name, key, cut in [("top residue calibrated", "top_residue", 0.28), ("top pocket confidence", "top_pocket", 0.40)]:
    hi = [r["hit"] for r in rows if r[key] >= cut]; lo = [r["hit"] for r in rows if r[key] < cut]
    print(f"{name} >= {cut}: {len(hi)} chains, success@3 {np.mean(hi):.3f} CI {ci(hi)[0]:.3f}-{ci(hi)[1]:.3f}")
    print(f"{name} <  {cut}: {len(lo)} chains, success@3 {np.mean(lo):.3f} CI {ci(lo)[0]:.3f}-{ci(lo)[1]:.3f}")
    a, b = np.array(hi, float), np.array(lo, float)
    dif = [a[rng.integers(0, len(a), len(a))].mean() - b[rng.integers(0, len(b), len(b))].mean() for _ in range(5000)]
    dci = [float(np.percentile(dif, q)) for q in (2.5, 97.5)]
    print(f"  difference {np.mean(hi) - np.mean(lo):+.3f} CI {dci[0]:+.3f} to {dci[1]:+.3f}")
    out["bins"][key] = dict(cut=cut, n_high=len(hi), high=float(np.mean(hi)), high_ci=ci(hi),
                            n_low=len(lo), low=float(np.mean(lo)), low_ci=ci(lo),
                            difference=float(np.mean(hi) - np.mean(lo)), difference_ci=dci)
h = np.array([r["hit"] for r in rows], float)
for key in ("top_residue", "top_pocket"):
    v = np.array([r[key] for r in rows])
    d = float(v[h > 0].mean() - v[h == 0].mean())
    out[f"{key}_gap"] = d
    print(f"{key}: mean {v[h > 0].mean():.3f} when a top-3 pocket hits, {v[h == 0].mean():.3f} when none does, gap {d:+.3f}")
json.dump(out, open(OUT, "w"), indent=1)
print("wrote", OUT)
