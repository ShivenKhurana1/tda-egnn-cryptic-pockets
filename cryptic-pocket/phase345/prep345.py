#!/usr/bin/env python3
"""Phase 345 stage 3: ECLIPSE's answer and its confidence on the 150 held-out chains, and the probe input for the chains the
frozen rule hands over.

The ECLIPSE arm is Phase 344's prep344.py unchanged in substance: the 8-seed mean of the apo probability, group_pockets with the
shipped defaults, top 3, hit when a pocket centre lies within 8 A of the true site centroid in apo coordinates. The confidence is
Phase 339's, calibrate(top pocket score, "pocket") from the shipped calibration. Chains with confidence below the frozen
threshold go into the probe input; the rest cannot change a paired difference and are recorded with their ECLIPSE answer only.

usage: python3 prep345.py <phase345b_heldout_preds.pt> <apodir> <out_dir>
"""
import json
import sys
from pathlib import Path

import numpy as np
import torch

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[1] / "tool"))
from crypticpocket.fetch import fetch_entry                    # noqa: E402
from crypticpocket.pockets import calibrate, group_pockets      # noqa: E402
from crypticpocket.structure import chain_parse                 # noqa: E402

T = 0.45                       # frozen in prereg345.md: the rule decides on this one
PROBE_CUT = 0.50               # probes are run a little wider so the pre-registered secondary thresholds 0.40 and 0.50
                               # can be reported from the same predictions; the decision still uses T
MAXLEN = 500
PREDS, APODIR, OUTDIR = sys.argv[1], Path(sys.argv[2]), Path(sys.argv[3])
OUTDIR.mkdir(parents=True, exist_ok=True)

INST = {r["key"]: r for r in json.load(open(HERE / "instrument345.json"))}
A = torch.load(PREDS, map_location="cpu", weights_only=False)["stack3"]["seeds"]
GROUP = "prospective" if "prospective" in A[0] else sorted(A[0])[0]
X = A[0][GROUP]
ens = {k: np.mean([A[s][GROUP][k]["p"] for s in sorted(A)], 0) for k in X}
print(f"predictions for {len(X)} chains, group '{GROUP}', seeds {sorted(A)}")

rows, skipped = {}, []
for k in sorted(X):
    m = INST.get(k)
    if m is None:
        skipped.append((k, "not in the frozen instrument")); continue
    pid, cid = m["pdb_id"], m["chain"]
    f = next((x for x in (APODIR / f"{pid}.cif.gz", APODIR / f"{pid}.pdb.gz") if x.exists()), None)
    if f is None:
        f = fetch_entry(pid, APODIR)        # the released fetcher, cached in APODIR
    if f is None:
        skipped.append((k, "no apo file")); continue
    a = chain_parse(f, cid)
    y = X[k]["y"].astype(bool)
    if len(a["per"]) != len(y):
        skipped.append((k, "length mismatch")); continue
    if len(a["seq"]) > MAXLEN:
        skipped.append((k, f"{len(a['seq'])} residues, over the {MAXLEN} cap")); continue
    p = ens[k]
    cen = np.stack([z.mean(0) for z in a["per"]])
    sc = cen[y].mean(0)
    pk = group_pockets(p, cen)[:3]
    conf = float(calibrate(pk[0]["score"], "pocket")) if pk else 0.0
    rows[k] = dict(seq=a["seq"], n=len(a["seq"]), ligand=m["ligand"], ligand_name=m["ligand_name"],
                   holo=m["holo"], holo_date=m["holo_date"], uniprot=m["uniprot"],
                   apo_mean_p=m["apo_mean_p"], confidence=round(conf, 4), switched=bool(conf < T),
                   site=[int(i) for i in np.where(y)[0]],
                   centroids=[[round(float(x), 3) for x in c] for c in cen],
                   eclipse=[dict(rank=i + 1, distance=round(float(np.linalg.norm(q["centre"] - sc)), 2),
                                 hit=bool(np.linalg.norm(q["centre"] - sc) < 8.0)) for i, q in enumerate(pk)])

json.dump(rows, open(OUTDIR / "heldout345.json", "w"))
sw = {k: v for k, v in rows.items() if v["confidence"] < PROBE_CUT}
json.dump({k: {f: v[f] for f in ("seq", "n", "ligand", "site", "centroids")} for k, v in sw.items()},
          open(OUTDIR / "chains345.json", "w"))

e1 = np.mean([rows[k]["eclipse"][0]["hit"] for k in rows])
e3 = np.mean([any(q["hit"] for q in rows[k]["eclipse"]) for k in rows])
ln = sorted(v["n"] for v in sw.values())
print(f"{len(rows)} chains scored; skipped {skipped}")
print(f"ECLIPSE on the held-out instrument: success@1 {e1:.3f}, success@3 {e3:.3f}")
print(f"confidence below {T}: {sum(v['switched'] for v in rows.values())} chains handed over by the frozen rule; "
      f"probes are run on the {len(sw)} below {PROBE_CUT}"
      + (f"; lengths {ln[0]} to {ln[-1]}, median {ln[len(ln) // 2]}" if ln else ""))
for t in (0.40, 0.45, 0.50):
    print(f"  threshold {t}: {sum(v['confidence'] < t for v in rows.values())} would switch")
