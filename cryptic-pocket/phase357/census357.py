"""Phase 357 stage 0, local CPU, no model run. Two jobs, both of which must pass before any GPU is spent.

1. INSTRUMENT CHECK. Rebuild Phase 340's single-chain top-3 outcome from the Phase 333d predictions in the deployed protocol
   (phase322/allavg_preds.py: mean over the apo chain, its ligand-free PDB siblings and its AlphaFold model, then over 8 seeds)
   and require it to reproduce phase340_apo.json chain for chain. If it does not, the baseline this phase is paired against is
   not the baseline Phase 340 measured and nothing may be claimed.
2. PARTNER CENSUS. Every protein chain of each apo entry, with the two label-free filters fixed in prereg357.md: at least 30
   residues, which is the released model's own trained domain, and a heavy atom within 12 A of the labelled chain, which is
   exactly the set that can extend a pocket seeded on the labelled chain. Neither filter looks at the site.

usage: python3 census357.py <apodir> <preds333d.pt> <out.json>
"""
import json
import sys
import warnings
from pathlib import Path

import numpy as np
import torch
from scipy.spatial import cKDTree

warnings.filterwarnings("ignore")
HERE = Path(__file__).resolve().parent
P333, P340 = HERE.parent / "phase333", HERE.parent / "phase340"
sys.path.insert(0, str(HERE.parents[1] / "tool"))
from crypticpocket.pockets import group_pockets        # noqa: E402
from crypticpocket.structure import chain_parse, load_structure, AA1, MIN_RES, MAX_RES        # noqa: E402

APODIR, PREDS, OUT = Path(sys.argv[1]), sys.argv[2], sys.argv[3]
HITR, CONTACT = 8.0, 12.0

A = torch.load(PREDS, map_location="cpu", weights_only=False)["stack3"]["seeds"]
M = {m["key"]: m for m in json.load(open(P333 / "phase333a_manifest.json"))}
REF = {r["key"]: r for r in json.load(open(P340 / "phase340_apo.json"))["rows"]}


def deployed(k):
    """phase322/allavg_preds.py, inlined: p becomes the mean over apo, PDB siblings and the AlphaFold model, then over seeds."""
    out = []
    for s in sorted(A):
        v = A[s]["prospective"][k]
        extra = [np.asarray(v[f], np.float32) for f in ("ps", "pa") if f in v]
        extra = [e for e in extra if len(e)]
        p = np.asarray(v["p"], np.float32)
        out.append(np.concatenate([p[None]] + extra).mean(0) if extra else p)
    return np.mean(out, 0)


rows, mismatch = [], []
for k in sorted(A[0]["prospective"]):
    m = M[k]; pid, cid = m["pdb_id"].lower(), m["chain"]
    p = deployed(k); y = A[0]["prospective"][k]["y"].astype(bool)
    f = next((x for x in (APODIR / f"{pid}.cif.gz", APODIR / f"{pid}.pdb.gz") if x.exists()), None)
    assert f is not None, f"no apo file for {k}"
    a = chain_parse(f, cid)
    assert len(a["per"]) == len(p), (k, len(a["per"]), len(p))
    cen = np.stack([z.mean(0) for z in a["per"]])
    site_centre = cen[y].mean(0)
    hit = bool(any(np.linalg.norm(z["centre"] - site_centre) < HITR for z in group_pockets(p, cen)[:3]))

    own_atoms = cKDTree(np.concatenate(a["per"]))
    partners = []
    for ch in next(load_structure(f).get_models()):          # parsed once: an entry here carries up to 106 chains
        if ch.id == cid:
            continue
        res = [r for r in ch if r.get_resname().strip().upper() in AA1 and "CA" in r]
        if not res:
            continue
        per = [np.asarray([at.coord for at in r.get_unpacked_list() if at.element not in ("H", "D")],
                          dtype=np.float32).reshape(-1, 3) for r in res]
        X = np.concatenate(per); bc = np.stack([z.mean(0) for z in per])
        contact = float(own_atoms.query(X)[0].min())
        skip = None
        if not MIN_RES <= len(res) <= MAX_RES:
            skip = f"size:{len(res)}"
        elif contact > CONTACT:
            skip = f"not_contacting:{contact:.1f}A"
        partners.append(dict(chain=ch.id, n=len(res), seq="".join(AA1.get(r.get_resname().strip().upper(), "X") for r in res),
                             contact_to_labelled=round(contact, 2),
                             d_site_centre=round(float(cKDTree(X).query(site_centre)[0]), 2),
                             n_res_within_12A_of_site=int((np.linalg.norm(bc - site_centre, axis=1) <= 12.0).sum()),
                             skip=skip))

    r = REF[k]
    if r["hit3"] != hit:
        mismatch.append((k, r["hit3"], hit))
    use = [q for q in partners if not q["skip"]]
    rows.append(dict(key=k, pdb_id=pid, chain=cid, n=len(p), hit3=hit, hit3_p340=r["hit3"],
                     external_fraction=r["external_fraction"], partners=partners, n_use=len(use)))
    print(f"{k:9s} n {len(p):4d} hit3 {str(hit):5s} (p340 {str(r['hit3']):5s})  chains {len(partners) + 1:3d} "
          f"partners used {len(use):2d}")

n_hit = sum(r["hit3"] for r in rows)
inter = [r for r in rows if r["external_fraction"] >= 0.25]
print(f"\nINSTRUMENT CHECK: top-3 success {n_hit}/{len(rows)} = {n_hit/len(rows):.3f} (Phase 340: 37/65 = 0.569); "
      f"interfacial {sum(r['hit3'] for r in inter)}/{len(inter)}; per-chain mismatches {len(mismatch)} {mismatch}")
print(f"GATE: {'PASS' if not mismatch and n_hit == 37 else 'FAIL, nothing may be claimed'}")

allp = [q for r in rows for q in r["partners"]]
use = [q for q in allp if not q["skip"]]
print(f"\nPARTNER CENSUS: {len(allp)} partner chains in the 64 entries; {len(use)} pass both filters "
      f"({sum(1 for q in allp if q['skip'] and q['skip'].startswith('size'))} too short or long, "
      f"{sum(1 for q in allp if q['skip'] and q['skip'].startswith('not_contacting'))} not within {CONTACT:.0f} A of the "
      f"labelled chain); {len({q['seq'] for q in use})} unique sequences, {sum(q['n'] for q in use):,} residues to score")
print(f"chains with at least one usable partner: {sum(1 for r in rows if r['n_use'])}/{len(rows)}; "
      f"interfacial chains with one: {sum(1 for r in inter if r['n_use'])}/{len(inter)}")
fix = [r for r in inter if not r["hit3"] and any(q["n_res_within_12A_of_site"] >= 3 for q in r["partners"] if not q["skip"])]
print(f"interfacial misses with a usable partner reaching the site: {len(fix)} {[r['key'] for r in fix]}")
print("largest assemblies after filtering:", sorted(((r["n_use"], r["key"]) for r in rows), reverse=True)[:5])
json.dump(dict(hit_radius=HITR, contact=CONTACT, min_res=MIN_RES, n_hit=n_hit, mismatch=mismatch, rows=rows),
          open(OUT, "w"), indent=1)
print("wrote", OUT)
