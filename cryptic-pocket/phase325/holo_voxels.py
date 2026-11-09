#!/usr/bin/env python3
"""Phase 325c: the benchmark's holo-side quantity with our own detector: cavity voxels (Phase 283 grid_voxels, unchanged parameters)
within 4 A of the ligand's heavy atoms in the main holo structure, protein atoms of the holo chain only (the ligand itself is not an
obstacle). Only atoms within 16 A of the ligand enter the grid; a voxel within 4 A of the ligand depends only on atoms within
4 + 7 (ray length) + 1.7 (ray clearance) = 12.7 A, so the count is identical to a whole-chain run.
usage: holo_voxels.py <p325a_sites.json> <out.json>"""
import gzip, json, sys, types
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import numpy as np
from scipy.spatial import cKDTree
CP = Path(__file__).resolve().parents[1]; HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(CP / "phase283"))
import calibrate_cavity as cc  # noqa: E402  (parse_cif / parse_ligand; reads gzip, so give it a plain-text shim for staged files)
from cavity_voxels import grid_voxels, site_voxel_count  # noqa: E402
cc.gzip = types.SimpleNamespace(open=lambda p, m="rt": open(p, m))
D = json.load(open(CP / "phase276/cryptobench_dataset.json"))


def one(key):
    p, c = key.split("_")
    e = next(x for x in D[p] if x["is_main_holo_structure"] and x["apo_chain"] == c)
    f = HERE / f"stage/{e['holo_pdb_id']}.cif"
    try:
        atoms, _ = cc.parse_cif(f, e["holo_chain"])
        lig = cc.parse_ligand(f, e["ligand_chain"], e["ligand"], e["ligand_index"])
        if atoms is None or lig is None: return key, dict(error="no atoms" if atoms is None else "no ligand")
        near = atoms[np.isfinite(cKDTree(lig).query(atoms, distance_upper_bound=16.0)[0])]
        if len(near) < 20: return key, dict(error="too few atoms near ligand")
        return key, dict(holo_vox=site_voxel_count(grid_voxels(near), lig, 4.0), n_lig_atoms=len(lig))
    except Exception as ex:
        return key, dict(error=f"{type(ex).__name__}: {ex}")


if __name__ == "__main__":
    keys = sorted(json.load(open(sys.argv[1])))
    with ProcessPoolExecutor(8) as ex: res = dict(ex.map(one, keys, chunksize=4))
    json.dump(res, open(sys.argv[2], "w"), indent=1)
    print("holo voxel counts", sum("holo_vox" in v for v in res.values()), "of", len(res), "| errors:",
          {k: v["error"] for k, v in res.items() if "error" in v})
