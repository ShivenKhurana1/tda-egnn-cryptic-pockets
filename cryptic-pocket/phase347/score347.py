#!/usr/bin/env python3
"""Phase 347 stage 1: the shipped candidate pockets of one population with the tool's open/closed call attached to each.

Everything is the released code: group_pockets with its defaults, calibrate(score, "pocket"), and the Phase 327 call computed the
way pipeline.py computes it, as the mean P2Rank probability over the pocket's own residue indices with missing residues counted
as 0.0, open above P2RANK_OPEN. P2Rank probabilities come either from a frozen json (the 65 reuse phase333/p2rank333.json) or from
running the bundled P2Rank 2.5.1.

usage: score347.py <preds.pt> <manifest.json> <apodir> <group> <out.json> <p2rank.json|run>
"""
import json
import sys
from pathlib import Path

import numpy as np
import torch

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[1] / "tool"))
from crypticpocket.fetch import fetch_entry                                       # noqa: E402
from crypticpocket.pockets import P2RANK_OPEN, calibrate, group_pockets, p2rank_probabilities   # noqa: E402
from crypticpocket.structure import chain_parse                                    # noqa: E402

PRANK = HERE.parents[1] / "cryptic-pocket/tools/p2rank_2.5.1/prank"
PREDS, MAN, APODIR, GROUP, OUT, P2SRC = sys.argv[1], sys.argv[2], Path(sys.argv[3]), sys.argv[4], sys.argv[5], sys.argv[6]
FROZEN = None if P2SRC == "run" else json.load(open(P2SRC))
M = {r["key"]: r for r in json.load(open(MAN))}
A = torch.load(PREDS, map_location="cpu", weights_only=False)["stack3"]["seeds"]
X = A[0][GROUP]
ens = {k: np.mean([A[s][GROUP][k]["p"] for s in sorted(A)], 0) for k in X}
print(f"{len(X)} chains, P2Rank source {'frozen ' + Path(P2SRC).name if FROZEN else 'run here'}", flush=True)

rows, skipped, cover = [], [], []
for n_done, k in enumerate(sorted(X), 1):
    m = M.get(k)
    if m is None:
        skipped.append((k, "not in the manifest")); continue
    pid, cid = m["pdb_id"], m["chain"]
    f = next((x for x in (APODIR / f"{pid}.cif.gz", APODIR / f"{pid.lower()}.cif.gz", APODIR / "pdb" / f"{pid.lower()}.cif.gz",
                          APODIR / f"{pid}.pdb.gz", APODIR / f"{pid.lower()}.pdb.gz") if x.exists()), None)
    if f is None:
        f = fetch_entry(pid, APODIR)
    if f is None:
        skipped.append((k, "no apo file")); continue
    a = chain_parse(f, cid)
    y = X[k]["y"].astype(bool)
    if len(a["per"]) != len(y):
        skipped.append((k, f"length {len(a['per'])} against {len(y)}")); continue
    if FROZEN is not None:
        P = FROZEN.get(k) or FROZEN.get(f"{pid}_{cid}") or {}
    else:
        P = p2rank_probabilities(f, cid, PRANK)
    pv = np.array([P.get(f"{d['resnum']}{d['icode']}", P.get(str(d["resnum"]), None)) for d in a["ids"]], dtype=object)
    cover.append(float(np.mean([v is not None for v in pv])))
    pv = np.array([0.0 if v is None else float(v) for v in pv])
    cen = np.stack([z.mean(0) for z in a["per"]])
    sc = cen[y].mean(0)
    pockets = []
    for i, q in enumerate(group_pockets(ens[k], cen)):
        d = float(np.linalg.norm(q["centre"] - sc))
        pm = float(pv[q["idx"]].mean())
        pockets.append(dict(rank=i + 1, confidence=round(float(calibrate(q["score"], "pocket")), 4),
                            size=int(len(q["idx"])), p2rank_mean=round(pm, 4),
                            state="open" if pm > P2RANK_OPEN else "closed",
                            distance=round(d, 2), hit=bool(d < 8.0)))
    rows.append(dict(key=k, n=len(y), site_p2rank_mean=round(float(pv[y].mean()), 4), pockets=pockets))
    if FROZEN is None and n_done % 10 == 0:
        print(f"  {n_done}/{len(X)}", flush=True)
        json.dump(dict(group=GROUP, chains=rows), open(OUT, "w"))

json.dump(dict(group=GROUP, preds=Path(PREDS).name, p2rank="frozen" if FROZEN else "run", chains=rows), open(OUT, "w"))
top = [c["pockets"][0] for c in rows if c["pockets"]]
print(f"{len(rows)} chains, skipped {skipped}")
print(f"P2Rank residue coverage: mean {np.mean(cover):.3f}, min {min(cover):.3f}")
print(f"top pocket called closed: {np.mean([q['state'] == 'closed' for q in top]):.3f}; "
      f"mean site P2Rank probability {np.mean([c['site_p2rank_mean'] for c in rows]):.4f} -> {OUT}")
