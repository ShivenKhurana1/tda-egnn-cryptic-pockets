#!/usr/bin/env python3
"""Phase 346 stage 1: every candidate pocket of every chain in one population, with the shipped confidence and whether it hits.

Uses the released code for both halves of the claim: group_pockets with its defaults for the pockets, calibrate(score, "pocket")
for the confidence, and the project's 8 A centre criterion for the hit. Writes one row per pocket so the calibration can be read
per pocket and per chain without recomputing anything.

usage: score346.py <preds.pt> <manifest.json> <apodir> <group> <out.json>
  manifest: a list of records carrying key/pdb_id/chain (phase333a_manifest.json or instrument345.json both qualify)
"""
import json
import sys
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "tool"))
from crypticpocket.fetch import fetch_entry                     # noqa: E402
from crypticpocket.pockets import calibrate, group_pockets       # noqa: E402
from crypticpocket.structure import chain_parse                  # noqa: E402

PREDS, MAN, APODIR, GROUP, OUT = sys.argv[1], sys.argv[2], Path(sys.argv[3]), sys.argv[4], sys.argv[5]
M = {r["key"]: r for r in json.load(open(MAN))}
A = torch.load(PREDS, map_location="cpu", weights_only=False)["stack3"]["seeds"]
X = A[0][GROUP]
ens = {k: np.mean([A[s][GROUP][k]["p"] for s in sorted(A)], 0) for k in X}
print(f"{len(X)} chains, seeds {sorted(A)}, group '{GROUP}'")

chains, skipped = [], []
for k in sorted(X):
    m = M.get(k)
    if m is None:
        skipped.append((k, "not in the manifest")); continue
    pid, cid = m["pdb_id"], m["chain"]
    f = next((x for x in (APODIR / f"{pid}.cif.gz", APODIR / f"{pid.lower()}.cif.gz",
                          APODIR / f"{pid}.pdb.gz", APODIR / f"{pid.lower()}.pdb.gz") if x.exists()), None)
    if f is None:
        f = fetch_entry(pid, APODIR)
    if f is None:
        skipped.append((k, "no apo file")); continue
    a = chain_parse(f, cid)
    y = X[k]["y"].astype(bool)
    if len(a["per"]) != len(y):
        skipped.append((k, f"length {len(a['per'])} against {len(y)}")); continue
    cen = np.stack([z.mean(0) for z in a["per"]])
    sc = cen[y].mean(0)
    pockets = []
    for i, q in enumerate(group_pockets(ens[k], cen)):
        d = float(np.linalg.norm(q["centre"] - sc))
        pockets.append(dict(rank=i + 1, confidence=round(float(calibrate(q["score"], "pocket")), 4),
                            score=round(float(q["score"]), 4), size=int(len(q["idx"])), mean_probability=round(float(q["mean_probability"]), 4),
                            distance=round(d, 2), hit=bool(d < 8.0)))
    chains.append(dict(key=k, n=len(y), n_site=int(y.sum()), pockets=pockets))

tot = sum(len(c["pockets"]) for c in chains)
hit = sum(q["hit"] for c in chains for q in c["pockets"])
json.dump(dict(group=GROUP, preds=Path(PREDS).name, manifest=Path(MAN).name, chains=chains), open(OUT, "w"))
print(f"{len(chains)} chains scored, skipped {skipped}")
print(f"{tot} pockets, {hit} hitting, {np.mean([len(c['pockets']) for c in chains]):.1f} pockets per chain")
print(f"success@1 {np.mean([c['pockets'][0]['hit'] for c in chains if c['pockets']]):.3f}, "
      f"success@3 {np.mean([any(q['hit'] for q in c['pockets'][:3]) for c in chains]):.3f}, "
      f"any pocket hits {np.mean([any(q['hit'] for q in c['pockets']) for c in chains]):.3f} -> {OUT}")
