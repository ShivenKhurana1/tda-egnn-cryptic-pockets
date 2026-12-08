"""End-to-end prediction for one chain, reproducing the deployed inference of the final model (Phase 322e): the probabilities of the
8 fine-tuned models are averaged over the input chain, up to 8 other X-ray structures of the same protein and its AlphaFold DB model
(each structure counts once), then over the 8 models. Sequence inputs always come from the input chain."""
import csv
import json
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import torch
from scipy.spatial import cKDTree

from . import embed, fetch
from .model import load_seed
from .pockets import P2RANK_OPEN, calibrate, group_pockets, p2rank_probabilities
from . import structure as _structure
from .structure import (AA_ALPHABET, AA_TO_IDX, MAX_RES, MIN_RES, TopoScaler, chain_parse, graph_of, hetero_atoms, map_onto,
                        set_residue_map, topo_for_chain, load_structure)
from .weights import find_weights, load_assets

MAX_SIB = 8
LIG_ATOMS, LIG_DIST = 6, 6.0


def _pick_spread(recs, k=MAX_SIB):
    """Best resolution first, then repeatedly the candidate farthest (minimum CA RMSD) from those already picked (Phase 321)."""
    recs = sorted(recs, key=lambda r: r["resolution"])
    pick = []
    while recs and len(pick) < k:
        if not pick:
            pick.append(recs.pop(0)); continue
        j = int(np.argmax([min(np.sqrt(((r["ca"] - q["ca"]) ** 2).sum(1).mean()) for q in pick) for r in recs]))
        pick.append(recs.pop(j))
    return pick


def find_siblings(apo, acc, cache, mode="ligand-free", exclude=(), log=print):
    """Other X-ray structures (<= 3.0 A) of the same UniProt accession, mapped onto the input chain. In 'ligand-free' mode a structure
    is skipped when any hetero group of >= 6 heavy atoms (water excluded, any chain) lies within 6 A of the mapped residues. Training
    applied that rule at the labelled pocket only; without labels the tool applies it to the whole chain."""
    cands = [c for c in fetch.xray_entries(acc) if c[0] not in {e.lower() for e in exclude}]
    with ThreadPoolExecutor(8) as ex:
        paths = dict(zip([c[0] for c in cands], ex.map(lambda c: fetch.fetch_entry(c[0], cache), cands)))
    recs, why = [], {}
    for ep, ec, res in cands:
        p = paths.get(ep)
        if p is None:
            why["download"] = why.get("download", 0) + 1; continue
        try:
            hom = chain_parse(p, ec)
            mp = map_onto(apo, hom)
            if mp is None:
                why["mapping"] = why.get("mapping", 0) + 1; continue
            if mp["n_map"] == len(apo["seq"]) and mp["rmsd"] < 1e-3:
                why["identical to input"] = why.get("identical to input", 0) + 1; continue
            if mode == "ligand-free":
                het = hetero_atoms(p, LIG_ATOMS)
                site = np.concatenate([hom["per"][j] for j in mp["jj"]])
                if len(het) and cKDTree(het).query(site, distance_upper_bound=LIG_DIST)[0].min() <= LIG_DIST:
                    why["ligand bound"] = why.get("ligand bound", 0) + 1; continue
            recs.append(dict(kind="pdb", name=f"{ep}_{ec}", resolution=res, **mp))
        except Exception as e:
            why[type(e).__name__] = why.get(type(e).__name__, 0) + 1
    pick = _pick_spread(recs)
    log(f"  X-ray structures of {acc}: {len(cands)} candidates, {len(recs)} usable, {len(pick)} used; skipped {why or 'none'}")
    return pick


def find_alphafold(apo, acc, cache, log=print):
    """The AlphaFold DB model of the accession that maps the most input residues (>= 80%), as in Phase 322."""
    best = None
    models = fetch.alphafold_models(acc, cache)
    for e in models:
        try:
            hom = chain_parse(e["path"], "A")
            mp = map_onto(apo, hom)
        except Exception:
            continue
        if mp is None or (best is not None and mp["n_map"] <= best["n_map"]):
            continue
        best = dict(kind="alphafold", name=e["entry"], plddt_mapped=float(hom["ca_bfactor"][mp["jj"]].mean()), **mp)
    log(f"  AlphaFold DB models of {acc}: {len(models)} listed, " + (f"using {best['name']} ({best['n_map']} residues mapped, "
        f"mean pLDDT {best['plddt_mapped']:.0f})" if best else "none maps >= 80% of the chain"))
    return [best] if best else []


def predict(structure_path, chain, weights=None, *, pdb_id=None, uniprot=None, siblings="ligand-free", alphafold=True,
            device=None, cache="~/.cache/cryptic-pocket", foldseek=None, n_seeds=8, jobs=-1, n_pockets=3, p2rank=None, log=print):
    """Returns a dict with per-residue rows, candidate pockets and a summary. structure_path: PDB/mmCIF file (gz or plain); chain:
    author chain id; n_pockets: candidate pockets reported; p2rank: path to the P2Rank launcher for the open/closed call."""
    from joblib import Parallel, delayed
    t0 = time.time()
    cache = Path(cache).expanduser(); cache.mkdir(parents=True, exist_ok=True)
    device = torch.device(device) if device else torch.device("cuda" if torch.cuda.is_available() else "cpu")
    wdir = find_weights(weights, log=log)
    A = load_assets(wdir)
    n_pre, topo_dim, geom_dim = A["n_pre"], A["topo_dim"], A["geom_dim"]
    # The parser's residue alphabet is the one the weights were trained with, never a newer one
    # (Phase 359 stage 3): manifests written before the alphabet was versioned mean version 1.
    rmv = set_residue_map(A.get("residue_map_version", 1))
    log(f"residue map v{_structure.RESIDUE_MAP_VERSION} ({len(rmv)} residue names)")
    apo = chain_parse(structure_path, chain)
    n = len(apo["seq"])
    if not MIN_RES <= n <= MAX_RES:
        raise ValueError(f"chain {chain} has {n} usable residues; the model was trained on {MIN_RES}-{MAX_RES}")
    log(f"chain {chain}: {n} residues | device {device}")

    # ---- structure set ----
    structs = [dict(kind="input", name=Path(structure_path).name, ca=apo["ca"], per=apo["per"], dih=apo["dih"])]
    if uniprot is None and pdb_id and (siblings != "none" or alphafold):
        uniprot = fetch.uniprot_of(pdb_id, chain)
        log(f"  UniProt accession of {pdb_id} chain {chain}: {uniprot or 'not found'}")
    if uniprot and siblings != "none":
        structs += find_siblings(apo, uniprot, cache, siblings, exclude=[pdb_id] if pdb_id else [], log=log)
    if uniprot and alphafold:
        structs += find_alphafold(apo, uniprot, cache, log=log)
    if not uniprot and (siblings != "none" or alphafold):
        log("  no UniProt accession (pass --uniprot), so the input structure is used alone")

    # ---- structure features (topology is the slow CPU step) ----
    scale = TopoScaler(A)
    T = Parallel(n_jobs=jobs)(delayed(topo_for_chain)(s["ca"], s["per"]) for s in structs)
    inputs = []
    for j, s in enumerate(structs):
        pos, ei, ea = graph_of(s["ca"])
        dih, topo = s["dih"].float(), scale(T[j])
        if j > 0:   # training stored the other structures' inputs in fp16; round the same way
            pos, ea, dih, topo = (t.half().float() for t in (pos, ea, dih, topo))
        inputs.append((pos, ei, ea, dih, topo))
    log(f"  structure features for {len(structs)} structure(s) [{time.time() - t0:.0f}s]")

    # ---- sequence features ----
    P = A["plms"]
    seq = apo["seq"]
    e3b = embed.esm3b(seq, P["esm3b"], device)
    log(f"  ESM2-3B [{time.time() - t0:.0f}s]")
    plm = embed.esm650(seq, P["esm650"], device)
    plm2 = embed.prott5(seq, P["prott5"], device)
    fs = embed.find_foldseek(foldseek, cache)
    if fs is None:
        log("  WARNING: Foldseek unavailable, SaProt gets no structure tokens (pass --foldseek)")
    tdi = embed.three_di(structure_path, chain, seq, fs)
    if tdi.count("#"):
        log(f"  {tdi.count('#')} residue(s) without a 3Di token")
    plm4 = embed.saprot("".join(a + b for a, b in zip(seq, tdi)), P["saprot"], device)
    log(f"  frozen language models [{time.time() - t0:.0f}s]")

    onehot = torch.zeros(n, len(AA_ALPHABET))
    onehot[torch.arange(n), torch.tensor([AA_TO_IDX.get(c, 20) for c in seq])] = 1.0
    x = torch.cat([onehot, apo["dih"], e3b, scale(T[0]), torch.zeros(n, geom_dim)], dim=1)
    assert x.shape[1] == n_pre + A["side_dim"], x.shape

    # ---- ensemble ----
    probs = np.zeros((n_seeds, len(structs), n), np.float32)
    centre = np.zeros((n_seeds, 3), np.float32)
    with torch.no_grad():
        for si in range(n_seeds):
            m = load_seed(wdir / f"stack3_seed{si}.pt", A, device)
            for j, (pos, ei, ea, dih, topo) in enumerate(inputs):
                xs = x.clone(); xs[:, 21:27] = dih; xs[:, n_pre:n_pre + topo_dim] = topo
                lg, c = m(xs.to(device), pos.to(device), ei.to(device), ea.to(device), plm.to(device), plm2.to(device), plm4.to(device))
                p = torch.sigmoid(lg).cpu().numpy()
                probs[si, j] = p if j == 0 else p.astype(np.float16).astype(np.float32)   # training kept these in fp16
                if j == 0:
                    centre[si] = c.cpu().numpy()
            del m
    per_seed = probs.mean(1)
    p_all, p_apo = per_seed.mean(0), probs[:, 0].mean(0)
    thr = float(A["threshold"])
    order = np.argsort(-p_all, kind="stable")
    rank = np.empty(n, int); rank[order] = np.arange(1, n + 1)
    # ---- candidate pockets (Phase 327) ----
    label = lambda i: f"{apo['ids'][i]['resname']}{apo['ids'][i]['resnum']}{apo['ids'][i]['icode']}"
    P2 = None
    if p2rank:
        P2 = p2rank_probabilities(structure_path, chain, p2rank)
        P2 = np.array([P2.get(f"{d['resnum']}{d['icode']}", 0.0) for d in apo["ids"]])
        log(f"  P2Rank on the input structure [{time.time() - t0:.0f}s]")
    pockets = []
    for k, q in enumerate(group_pockets(p_all, np.stack([a.mean(0) for a in apo["per"]]))[:n_pockets], 1):
        d = dict(pocket=k, n_residues=len(q["idx"]), score=round(q["score"], 3), confidence=round(float(calibrate(q["score"], "pocket")), 3),
                 mean_probability=round(q["mean_probability"], 3),
                 centre=[round(float(v), 2) for v in q["centre"]], residues=[label(i) for i in q["idx"]], idx=q["idx"].tolist())
        if P2 is not None:
            d["p2rank_mean"] = round(float(P2[q["idx"]].mean()), 3)
            d["state"] = "open" if d["p2rank_mean"] > P2RANK_OPEN else "closed"
        pockets.append(d)
    which = np.zeros(n, int)
    for q in pockets:
        which[q["idx"]] = q["pocket"]
    p_cal = calibrate(p_all, "residue")
    rows = [dict(chain=chain, resnum=apo["ids"][i]["resnum"], icode=apo["ids"][i]["icode"], resname=apo["ids"][i]["resname"], aa=seq[i],
                 probability=round(float(p_all[i]), 4), calibrated_probability=round(float(p_cal[i]), 4),
                 probability_input_only=round(float(p_apo[i]), 4), rank=int(rank[i]),
                 above_threshold=int(p_all[i] >= thr), candidate_pocket=int(which[i])) for i in range(n)]
    for q in pockets:
        del q["idx"]
    centre_xyz = (centre.mean(0) + apo["ca"].mean(0)).tolist()
    summary = dict(structure=str(structure_path), chain=chain, pdb_id=pdb_id, uniprot=uniprot, n_residues=n, threshold=thr,
                   n_above_threshold=int((p_all >= thr).sum()), seeds=n_seeds, device=str(device), seconds=round(time.time() - t0, 1),
                   predicted_pocket_centre=[round(v, 2) for v in centre_xyz],
                   structures=[dict(kind=s["kind"], name=s["name"], **({k: s[k] for k in ("n_map", "rmsd", "resolution", "plddt_mapped") if k in s}))
                               for s in structs],
                   top=[f"{r['resname']}{r['resnum']}{r['icode']}" for r in sorted(rows, key=lambda r: r["rank"])[:20]],
                   pockets=pockets, p2rank_open_threshold=P2RANK_OPEN if p2rank else None)
    return dict(rows=rows, pockets=pockets, summary=summary)


def write_outputs(result, out_dir, prefix, structure_path=None):
    """<prefix>_residues.csv (every residue), <prefix>_pockets.csv (candidate pockets), <prefix>_summary.json, and <prefix>_pocket.pdb: the input chain with each residue's
    probability x 100 in the B-factor column (colour by B-factor in PyMOL or ChimeraX)."""
    out = Path(out_dir); out.mkdir(parents=True, exist_ok=True)
    rows, s = result["rows"], result["summary"]
    with open(out / f"{prefix}_residues.csv", "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0])); w.writeheader(); w.writerows(rows)
    with open(out / f"{prefix}_pockets.csv", "w", newline="") as fh:
        cols = ["pocket", "n_residues", "score", "confidence", "mean_probability", "p2rank_mean", "state", "centre_x", "centre_y", "centre_z", "residues"]
        w = csv.DictWriter(fh, fieldnames=cols, extrasaction="ignore"); w.writeheader()
        for q in result["pockets"]:
            w.writerow(dict(q, centre_x=q["centre"][0], centre_y=q["centre"][1], centre_z=q["centre"][2], residues=" ".join(q["residues"])))
    json.dump(s, open(out / f"{prefix}_summary.json", "w"), indent=1)
    paths = [out / f"{prefix}_residues.csv", out / f"{prefix}_pockets.csv", out / f"{prefix}_summary.json"]
    if structure_path:
        from Bio.PDB import PDBIO, MMCIFIO, Select
        st = load_structure(structure_path); m0 = next(st.get_models()); ch = m0[s["chain"]]
        pmap = {(r["resnum"], r["icode"]): r["probability"] for r in rows}
        for r in ch:
            p = pmap.get((int(r.id[1]), r.id[2].strip()))
            for a in r.get_unpacked_list():
                a.set_bfactor(100.0 * p if p is not None else 0.0)

        class Sel(Select):
            def accept_model(self, mo): return mo is m0
            def accept_chain(self, c): return c.id == s["chain"]
        try:
            io = PDBIO(); io.set_structure(st); io.save(str(out / f"{prefix}_pocket.pdb"), Sel()); paths.append(out / f"{prefix}_pocket.pdb")
        except Exception:
            io = MMCIFIO(); io.set_structure(st); io.save(str(out / f"{prefix}_pocket.cif"), Sel()); paths.append(out / f"{prefix}_pocket.cif")
    return paths
