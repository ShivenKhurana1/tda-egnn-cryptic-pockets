#!/usr/bin/env python3
"""Phase 359 stage 1 -- what the feature pipeline deletes, and whether it sits on the labels.

Residue filter and hetero rule imported from tool/crypticpocket/structure.py, not copied, so this
measures the pipeline that actually ran.

usage: cofactors359.py <out.json> [n_chains] [n_procs]
"""
import json
import sys
import warnings
from collections import Counter
from pathlib import Path

import numpy as np
from scipy.spatial import cKDTree

CP = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(CP.parent / "tool"))
from crypticpocket.structure import AA1, WATER, chain_parse, load_structure  # noqa: E402

warnings.filterwarnings("ignore")

STAGE = CP / "phase325" / "stage"
CHAINS = CP / "cryptobench_pdb_chains.txt"
DATASET = CP / "cryptobench_dataset.json"

MIN_HET_ATOMS = 8          # the hetero_atoms rule
ENCLOSURE_R = 8.0          # A, chain heavy atoms counted around each hetero atom
BURIED_ENCLOSURE = 25.0    # mean count above which a group is called buried (kill-criterion value)
NEAR_SITE = 5.0            # A, "at the labelled site"
NEAR_CHAIN = 5.0           # A, group close enough to the scored chain to matter

# Crystallisation agents, buffers, cryoprotectants: deleting these is correct, they are not cofactors.
ADDITIVE = {
    "GOL", "EDO", "PEG", "PG4", "PGE", "PE4", "P6G", "1PE", "2PE", "XPE", "7PE", "MPD", "DIO", "DOD",
    "MES", "TRS", "EPE", "HEP", "BTB", "IMD", "IMI", "CIT", "FLC", "TLA", "MLA", "MLI", "SIN", "ACT",
    "ACY", "FMT", "OXL", "DMS", "DMF", "BME", "MRD", "IPA", "ETX", "TBU", "URE", "GAI", "ACE", "NH4",
    "SO4", "PO4", "CO3", "NO3", "AZI", "SCN", "BR", "IOD", "CL", "FLU", "MOH", "EOH", "BU3", "PDO",
    "P33", "12P", "15P", "SPD", "SPM", "PUT", "CAC", "CAD", "NHE", "BOG", "LDA", "C8E", "SDS", "LMT",
    "UNX", "UNL", "UNK",
}
# Attached glycans: surface, often partly disordered; a dent, not a cavity.
GLYCAN = {
    "NAG", "NDG", "NGA", "A2G", "BGC", "GLC", "GAL", "GLA", "MAN", "BMA", "FUC", "FUL", "XYS", "XYP",
    "SIA", "SLB", "RAM", "RIP", "GCU", "ADA", "GTR", "IDS", "SGN", "BDP", "MUB", "NAN", "KDO", "TRE",
    "SUC", "MAL", "LAT", "LBT", "CBI", "GLP", "G6P", "F6P",
}
# Modified amino acids: part of the chain, deleted whole (backbone included) because the filter keeps only MSE.
MODRES = {
    "SEP", "TPO", "PTR", "HYP", "CSO", "CSD", "CME", "CSS", "OCS", "CSX", "SNC", "KCX", "MLY", "ALY",
    "M3L", "MLZ", "DAL", "DAR", "DAS", "DCY", "DGL", "DGN", "DHI", "DIL", "DLE", "DLY", "DPN", "DPR",
    "DSG", "DSN", "DTH", "DTR", "DTY", "DVA", "FME", "PCA", "SAC", "ABA", "AIB", "NLE", "ORN", "SAR",
    "TYS", "TRQ", "NEP", "HIC", "MHO", "SMC", "YCM", "SCY", "CAS", "CAF", "LLP", "PYR", "CGU", "MEN",
}


def classify(resname):
    if resname in ADDITIVE:
        return "additive"
    if resname in GLYCAN:
        return "glycan"
    if resname in MODRES:
        return "modres"
    return "cofactor"


def stripped_groups(path, keep_resnames):
    """Hetero groups the feature pipeline deletes: first model, all chains, water out, >= MIN_HET_ATOMS heavy atoms."""
    model = next(load_structure(path).get_models())
    out = []
    for ch in model:
        for r in ch:
            name = r.get_resname().strip().upper()
            if not r.id[0].startswith("H_") or name in WATER or name in keep_resnames:
                continue
            xyz = np.asarray([a.coord for a in r.get_unpacked_list() if a.element not in ("H", "D")],
                             dtype=np.float32).reshape(-1, 3)
            if len(xyz) >= MIN_HET_ATOMS:
                out.append(dict(resname=name, chain=ch.id, n_atoms=int(len(xyz)), xyz=xyz,
                                cls=classify(name)))
    return out


def labels_for(dataset, pdb, chain):
    """Union of apo_pocket_selection over the records whose apo_chain is this chain, plus their ligands."""
    keys, ligands = set(), []
    for rec in dataset.get(pdb, []):
        if rec.get("apo_chain") != chain:
            continue
        ligands.append(str(rec.get("ligand", "")).strip().upper())
        for sel in rec.get("apo_pocket_selection", []):
            parts = str(sel).split("_")
            if len(parts) >= 2:
                keys.add(parts[-1])          # residue number as written
    return keys, ligands


def one(args):
    pdb, chain, split, dataset = args
    path = STAGE / f"{pdb}.cif"
    if not path.exists():
        return dict(pdb=pdb, chain=chain, split=split, error="no_cif")
    try:
        c = chain_parse(str(path), chain)
        groups = stripped_groups(str(path), set(AA1))
    except Exception as exc:                                     # noqa: BLE001
        return dict(pdb=pdb, chain=chain, split=split, error=f"{type(exc).__name__}: {exc}"[:120])

    per = c["per"]
    resnums = [str(i["resnum"]) for i in c["ids"]]
    chain_atoms = np.concatenate(per) if per else np.zeros((0, 3), np.float32)
    if len(chain_atoms) == 0:
        return dict(pdb=pdb, chain=chain, split=split, error="no_chain_atoms")
    ctree = cKDTree(chain_atoms)

    lab_keys, ligands = labels_for(dataset, pdb, chain)
    y = np.array([rn in lab_keys for rn in resnums], bool)

    # per-residue min distance to each class of stripped atoms
    cls_names = ("cofactor", "glycan", "modres", "additive")
    dmin = {k: np.full(len(per), np.inf, np.float32) for k in cls_names}
    gout = []
    for g in groups:
        # enclosure: chain heavy atoms within ENCLOSURE_R of each of the group's atoms
        counts = np.array([len(ix) for ix in ctree.query_ball_point(g["xyz"], ENCLOSURE_R)], np.float32)
        enclosure = float(counts.mean()) if len(counts) else 0.0
        d_chain = float(min(ctree.query(g["xyz"])[0])) if len(g["xyz"]) else np.inf
        gtree = cKDTree(g["xyz"])
        d_res = np.array([float(gtree.query(a)[0].min()) if len(a) else np.inf for a in per], np.float32)
        dmin[g["cls"]] = np.minimum(dmin[g["cls"]], d_res)
        near = d_res <= NEAR_SITE
        gout.append(dict(resname=g["resname"], chain=g["chain"], n_atoms=g["n_atoms"], cls=g["cls"],
                         enclosure=round(enclosure, 1), d_chain=round(d_chain, 2),
                         buried=bool(enclosure >= BURIED_ENCLOSURE and d_chain <= NEAR_CHAIN),
                         n_res_near=int(near.sum()),
                         n_label_near=int((near & y).sum()),
                         is_own_ligand=bool(g["resname"] in ligands)))

    def frac(cls):
        d = dmin[cls]
        near = d <= NEAR_SITE
        return dict(n_near=int(near.sum()),
                    n_label_near=int((near & y).sum()),
                    label_rate_near=float(y[near].mean()) if near.any() else None)

    return dict(pdb=pdb, chain=chain, split=split, n_res=len(per), n_label=int(y.sum()),
                ligands=ligands, groups=gout,
                near={k: frac(k) for k in cls_names},
                error=None)


def main():
    out_path = Path(sys.argv[1])
    limit = int(sys.argv[2]) if len(sys.argv) > 2 else 0
    nproc = int(sys.argv[3]) if len(sys.argv) > 3 else 4

    dataset = json.load(open(DATASET))
    rows = []
    for line in open(CHAINS):
        f = line.split()
        if len(f) >= 3:
            rows.append((f[0], f[1], f[2], dataset))
    if limit:
        rows = rows[:limit]

    if nproc > 1:
        import multiprocessing as mp
        with mp.Pool(nproc) as pool:
            recs = pool.map(one, rows, chunksize=4)
    else:
        recs = [one(r) for r in rows]

    ok = [r for r in recs if not r.get("error")]
    bad = [r for r in recs if r.get("error")]
    summary = dict(n_chains=len(recs), n_ok=len(ok), n_error=len(bad),
                   errors=Counter(r["error"].split(":")[0] for r in bad).most_common())

    # exposure
    def has(r, cls, buried=False):
        return any(g["cls"] == cls and (g["buried"] if buried else g["d_chain"] <= NEAR_CHAIN) for g in r["groups"])

    for cls in ("cofactor", "glycan", "modres", "additive"):
        n_any = sum(has(r, cls) for r in ok)
        n_bur = sum(has(r, cls, True) for r in ok)
        n_at_site = sum(any(g["cls"] == cls and g["n_label_near"] > 0 for g in r["groups"]) for r in ok)
        summary[cls] = dict(chains_with_group_near_chain=n_any, pct=round(100 * n_any / max(len(ok), 1), 1),
                            chains_with_buried_group=n_bur, pct_buried=round(100 * n_bur / max(len(ok), 1), 1),
                            chains_with_group_at_label=n_at_site,
                            pct_at_label=round(100 * n_at_site / max(len(ok), 1), 1))

    # direction (b): a stripped group of the chain's OWN labelled ligand
    own = [r for r in ok if any(g["is_own_ligand"] for g in r["groups"])]
    own_at_site = [r for r in ok if any(g["is_own_ligand"] and g["n_label_near"] > 0 for g in r["groups"])]
    summary["own_ligand_present"] = dict(chains=len(own), pct=round(100 * len(own) / max(len(ok), 1), 1),
                                         chains_at_label=len(own_at_site),
                                         pct_at_label=round(100 * len(own_at_site) / max(len(ok), 1), 1),
                                         keys=[f"{r['pdb']}_{r['chain']}" for r in own_at_site][:60])

    # label enrichment near buried stripped cofactors, pooled and per-chain bootstrap
    rr, per_chain = [], []
    for r in ok:
        if not has(r, "cofactor", True) or r["n_label"] == 0:
            continue
        n_near = r["near"]["cofactor"]["n_near"]
        if n_near == 0:
            continue
        base = r["n_label"] / r["n_res"]
        rate = r["near"]["cofactor"]["n_label_near"] / n_near
        per_chain.append((rate, base))
        rr.append(rate / base if base > 0 else np.nan)
    rr = np.array([x for x in rr if np.isfinite(x)])
    if len(rr):
        rng = np.random.default_rng(0)
        boot = [float(np.mean(rng.choice(rr, len(rr)))) for _ in range(5000)]
        summary["label_enrichment_near_buried_cofactor"] = dict(
            n_chains=len(rr), mean_ratio=round(float(rr.mean()), 3),
            median_ratio=round(float(np.median(rr)), 3),
            ci95=[round(float(np.percentile(boot, 2.5)), 3), round(float(np.percentile(boot, 97.5)), 3)],
            pooled_rate_near=round(float(np.mean([a for a, _ in per_chain])), 4),
            pooled_base_rate=round(float(np.mean([b for _, b in per_chain])), 4))

    summary["top_cofactors"] = Counter(g["resname"] for r in ok for g in r["groups"]
                                       if g["cls"] == "cofactor" and g["buried"]).most_common(30)

    json.dump(dict(summary=summary, chains=recs), open(out_path, "w"), indent=1, default=str)
    print(json.dumps(summary, indent=1, default=str))


if __name__ == "__main__":
    main()
