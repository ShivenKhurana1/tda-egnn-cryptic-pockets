#!/usr/bin/env python3
"""Phase 321a: ligand-free sibling structures for every CryptoBench chain (data step, CPU, no GPU). The external benchmark's leading model
uses every deposited X-ray structure of a protein; ours sees one apo chain. Phase 312 bounded what any extra conformation can add at about
+0.05 per-protein AUC on the strictly cryptic proteins (holo oracle), so this is the structural lever with the best-known ceiling.
For each of the 942 CryptoBench chains: RCSB entries of the same UniProt accession (X-ray, resolution <= 3.0 A, released before 2024-05-08,
not the chain's own entry and not any of its CryptoBench holo entries), one chain per entry (the entity's first author chain). The chain is
mapped onto the CryptoBench chain by global alignment, identical residues only (Phase 312 rule); kept if >= 80% of residues and >= 80% of
the labelled pocket residues map. LEAK GUARD: rejected if any hetero group of >= 6 heavy atoms (any chain of the sibling entry, water excluded)
has an atom within 6 A of an atom of a residue mapped to a labelled pocket residue, so no sibling shows a ligand in any site the labels know.
Up to 8 siblings per chain, picked greedily for conformational spread (best resolution first, then the candidate farthest in mapped CA RMSD
from those already picked). Structure inputs are recomputed with Phase 48's code exactly as in Phase 312 (sibling CA for mapped residues,
apo atoms superposed by Kabsch for unmapped ones; graph, edge features, dihedrals, topology z-scored with the Phase 48 blob statistics);
the apo chain itself goes through the same path and must reproduce the stored features. Sequence inputs (one-hot, ESM2-3B, ESM2-650M,
ProtT5, SaProt with apo 3Di) stay those of the CryptoBench chain. Output phase321a_siblings.pt: per chain a list of sibling records
(pos, edge_index, edge_attr, dihedral and topology columns, fp16) plus mapping statistics; phase321a_summary.json.
Phase 321b (GPU) then tests, on the Phase 306 CV instrument, averaging the model's probabilities over the apo chain and its siblings.
usage: build_nb321a.py <output_root>"""
import json, sys
from pathlib import Path
ROOT_OUT = Path(sys.argv[1]).resolve(); SLUG = "321a"
HERE = Path(__file__).resolve().parent
nb48 = json.load(open(HERE.parents[1] / "archived scripts" / "phase48_cryptobench_ingestion_esm3b.ipynb"))
topo48 = "".join(nb48["cells"][10]["source"]); assert "def topo_for_chain" in topo48 and "TOPO_NAMES" in topo48
topo48 = topo48.replace("TOPO_DIM", "TOPO_DIM48")
DS = json.load(open(HERE.parent / "cryptobench_dataset.json"))
UNI = {pid: ents[0]["uniprot_id"] for pid, ents in DS.items()}
HOLO = {pid: sorted({e["holo_pdb_id"].lower() for e in ents}) for pid, ents in DS.items()}
assert len(UNI) == 1107 and all(UNI.values())

CELLS = [
"# Phase 321a - ligand-free sibling structures of every CryptoBench chain, recomputed through Phase 48's structure path (CPU)\n",
"!pip install -q torch-geometric==2.6.1 biopython==1.84 gudhi\n",
r'''import gzip, json, os, time, urllib.request, warnings
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import numpy as np, torch, gudhi
from scipy.spatial import cKDTree
from Bio.PDB import MMCIFParser, PDBParser, PPBuilder
from Bio import Align
from joblib import Parallel, delayed
warnings.filterwarnings("ignore")
def locate(f):
    c = []
    for r in (Path("/kaggle/input"), Path("/kaggle/working"), Path(".")):
        if r.exists(): c.extend(r.rglob(f))
    if not c: raise FileNotFoundError(f)
    return max(c, key=lambda p: p.stat().st_size)
WORK = Path("/kaggle/working"); RAW = Path("/kaggle/tmp/pdb_raw"); RAW.mkdir(parents=True, exist_ok=True)
CUTOFF = "2024-05-08"; MAX_SIB = 8; MAX_CAND = 40; MIN_MAP = 0.8; LIG_ATOMS = 6; LIG_DIST = 6.0
UNI = json.loads(%s); HOLO = json.loads(%s)
AA1 = {"ALA":"A","ARG":"R","ASN":"N","ASP":"D","CYS":"C","GLN":"Q","GLU":"E","GLY":"G","HIS":"H","ILE":"I","LEU":"L","LYS":"K",
       "MET":"M","PHE":"F","PRO":"P","SER":"S","THR":"T","TRP":"W","TYR":"Y","VAL":"V","MSE":"M"}
WATER = {"HOH", "DOD", "WAT", "H2O"}
def fetch(pid):
    pid = pid.lower()
    for ext in ("cif", "pdb"):
        p = RAW / f"{pid}.{ext}.gz"
        if p.exists() and p.stat().st_size > 500: return pid, p
    for ext in ("cif", "pdb"):
        for _ in range(3):
            try:
                with urllib.request.urlopen(f"https://files.rcsb.org/download/{pid}.{ext}.gz", timeout=60) as r: b = r.read()
                if len(b) > 500: p = RAW / f"{pid}.{ext}.gz"; p.write_bytes(b); return pid, p
            except Exception: time.sleep(1)
    return pid, None
def post_json(url, body, tries=5):
    for i in range(tries):
        try:
            req = urllib.request.Request(url, data=json.dumps(body).encode(), headers={"Content-Type": "application/json"})
            with urllib.request.urlopen(req, timeout=300) as r: return json.loads(r.read().decode())
        except urllib.error.HTTPError as e:
            if e.code == 204: return {"result_set": []}
            time.sleep(2 * (i + 1))
        except Exception: time.sleep(2 * (i + 1))
    return None
blob = torch.load(locate("phase48_cryptobench_graphs_esm3b.pt"), map_location="cpu", weights_only=False)
CB = [d for d in blob["dataset"]]; TOPO_NAMES_KEPT = list(blob["topo_names"]); T_MU, T_SD = np.asarray(blob["topo_mean"]), np.asarray(blob["topo_std"])
N_PRE = int(blob["n_pre_topo"]); del blob
print(f"CryptoBench chains {len(CB)}; kept topology columns {len(TOPO_NAMES_KEPT)}; pre-topology columns {N_PRE}")
''' % (json.dumps(json.dumps(UNI)), json.dumps(json.dumps(HOLO))),
"# ---- Phase 48 topology featuriser (verbatim, as spliced in Phase 312) ----\n" + topo48,
r'''# ---- Phase 312 structure recompute path (verbatim) ----
def chain_parse(path, cid):
    parser = MMCIFParser(QUIET=True) if ".cif" in path.name else PDBParser(QUIET=True, PERMISSIVE=True)
    with gzip.open(path, "rt") as fh: model = next(parser.get_structure("s", fh).get_models())
    ch = model[cid]; res = [r for r in ch if r.get_resname().strip().upper() in AA1 and "CA" in r]
    seq = "".join(AA1[r.get_resname().strip().upper()] for r in res)
    ca = np.asarray([r["CA"].coord for r in res], dtype=np.float32)
    per = [np.asarray([a.coord for a in r.get_unpacked_list() if a.element not in ("H", "D")], dtype=np.float32).reshape(-1, 3) for r in res]
    ppmap = {}
    for pp in PPBuilder().build_peptides(ch, aa_only=False):
        for r_, (phi, psi) in zip(pp, pp.get_phi_psi_list()): ppmap[r_.id] = (phi, psi)
    ang = [ppmap.get(r.id, (None, None)) for r in res]
    def enc(a):
        v = torch.tensor([x if x is not None else 0.0 for x in a], dtype=torch.float32)
        m = torch.tensor([x is not None for x in a], dtype=torch.float32)
        return torch.stack([torch.sin(v) * m, torch.cos(v) * m], dim=1), m.unsqueeze(1)
    pf, pm = enc([a[0] for a in ang]); sf, sm = enc([a[1] for a in ang])
    return seq, ca, per, torch.cat([pf, sf, pm, sm], dim=1)
def hetero_atoms(path):
    """heavy-atom coordinates of every hetero group with >= LIG_ATOMS heavy atoms, all chains, water excluded"""
    parser = MMCIFParser(QUIET=True) if ".cif" in path.name else PDBParser(QUIET=True, PERMISSIVE=True)
    with gzip.open(path, "rt") as fh: model = next(parser.get_structure("s", fh).get_models())
    out = []
    for ch in model:
        for r in ch:
            if not r.id[0].startswith("H_") or r.get_resname().strip().upper() in WATER: continue
            xyz = np.asarray([a.coord for a in r.get_unpacked_list() if a.element not in ("H", "D")], dtype=np.float32).reshape(-1, 3)
            if len(xyz) >= LIG_ATOMS: out.append(xyz)
    return np.concatenate(out) if out else np.zeros((0, 3), dtype=np.float32)
def radius_graph_capped(pos, r, max_neighbors=32):
    n = pos.size(0); pos = pos - pos.mean(dim=0, keepdim=True)
    dist = torch.cdist(pos, pos).clone(); dist.fill_diagonal_(float("inf"))
    mask = dist <= r
    if max_neighbors is not None and max_neighbors < n:
        _, knn = torch.topk(dist, max_neighbors, dim=1, largest=False)
        keep_ = torch.zeros_like(mask); keep_.scatter_(1, knn, True); mask &= keep_
    mask = mask | mask.t(); tgt, src = mask.nonzero(as_tuple=True)
    return torch.stack([src, tgt], dim=0).long()
def graph_of(ca):
    pos = torch.from_numpy(ca).float(); pos = pos - pos.mean(0, keepdim=True); ei = radius_graph_capped(pos, 8.0, 32)
    d_ = (pos[ei[0]] - pos[ei[1]]).norm(dim=1, keepdim=True); sep = (ei[0] - ei[1]).abs().float().unsqueeze(1)
    return pos, ei, torch.cat([d_, torch.log1p(sep)], 1)
def kabsch(P, Q):
    pc, qc = P.mean(0), Q.mean(0); U, S, Vt = np.linalg.svd((P - pc).T @ (Q - qc))
    D = np.diag([1.0, 1.0, np.sign(np.linalg.det(Vt.T @ U.T))]); R = Vt.T @ D @ U.T
    return R, qc - R @ pc
al = Align.PairwiseAligner(); al.mode = "global"; al.match_score = 2; al.mismatch_score = -1; al.open_gap_score = -6; al.extend_gap_score = -1
def align_map(aseq, hseq):
    a = al.align(aseq, hseq)[0]; mp = {}
    for (s0, s1), (q0, q1) in zip(*a.aligned):
        for i_, j_ in zip(range(s0, s1), range(q0, q1)):
            if aseq[i_] == hseq[j_]: mp[i_] = j_
    return mp
name_to_col = {n: i for i, n in enumerate(TOPO_NAMES)}; KEEP_IDX = [name_to_col[n] for n in TOPO_NAMES_KEPT]
tz = lambda T: ((T[:, KEEP_IDX] - T_MU) / T_SD).astype(np.float32)
''',
r'''# ---- candidate entries per UniProt accession (RCSB search, sorted by resolution) + their author chain ids (GraphQL) ----
UNIS = sorted({UNI[str(d.pdb_id).lower()] for d in CB}); t0 = time.time()
def search(acc):
    nodes = [{"type": "terminal", "service": "text", "parameters": {"attribute": "rcsb_polymer_entity_container_identifiers.reference_sequence_identifiers.database_accession", "operator": "exact_match", "value": acc}},
             {"type": "terminal", "service": "text", "parameters": {"attribute": "rcsb_polymer_entity_container_identifiers.reference_sequence_identifiers.database_name", "operator": "exact_match", "value": "UniProt"}},
             {"type": "terminal", "service": "text", "parameters": {"attribute": "exptl.method", "operator": "exact_match", "value": "X-RAY DIFFRACTION"}},
             {"type": "terminal", "service": "text", "parameters": {"attribute": "rcsb_entry_info.resolution_combined", "operator": "less_or_equal", "value": 3.0}},
             {"type": "terminal", "service": "text", "parameters": {"attribute": "rcsb_accession_info.initial_release_date", "operator": "less", "value": CUTOFF}}]
    q = {"query": {"type": "group", "logical_operator": "and", "nodes": nodes}, "return_type": "polymer_entity",
         "request_options": {"paginate": {"start": 0, "rows": MAX_CAND}, "sort": [{"sort_by": "rcsb_entry_info.resolution_combined", "direction": "asc"}], "results_content_type": ["experimental"]}}
    r = post_json("https://search.rcsb.org/rcsbsearch/v2/query", q)
    return acc, ([h["identifier"] for h in r["result_set"]] if r else None)
with ThreadPoolExecutor(8) as ex: ENT = dict(ex.map(search, UNIS))
bad = [a for a, v in ENT.items() if v is None]; ENT = {a: v or [] for a, v in ENT.items()}
print(f"{len(UNIS)} accessions searched [{time.time()-t0:.0f}s]: {sum(bool(v) for v in ENT.values())} with >= 1 entity, {bad[:5]} failed; "
      f"entities median {np.median([len(v) for v in ENT.values()]):.0f}, at cap {sum(len(v) >= MAX_CAND for v in ENT.values())}")
ids = sorted({e for v in ENT.values() for e in v}); CHAINS = {}
Q = "query($ids:[String!]!){polymer_entities(entity_ids:$ids){rcsb_id rcsb_polymer_entity_container_identifiers{auth_asym_ids} entry{rcsb_entry_info{resolution_combined}}}}"
for i in range(0, len(ids), 100):
    r = post_json("https://data.rcsb.org/graphql", {"query": Q, "variables": {"ids": ids[i:i + 100]}})
    for e in (r or {}).get("data", {}).get("polymer_entities", []) or []:
        if e and e["rcsb_polymer_entity_container_identifiers"]["auth_asym_ids"]:
            res = e["entry"]["rcsb_entry_info"]["resolution_combined"]
            CHAINS[e["rcsb_id"]] = (e["rcsb_polymer_entity_container_identifiers"]["auth_asym_ids"][0], float(res[0]) if res else 9.9)
print(f"entities {len(ids)}, with a chain id {len(CHAINS)} [{time.time()-t0:.0f}s]")
CAND = {}
for d in CB:
    pid, cid = str(d.pdb_id).lower(), str(d.chain_id); own = {pid} | set(HOLO[pid]); seen = set(); c = []
    for e in ENT[UNI[pid]]:
        ep = e.split("_")[0].lower()
        if ep in own or ep in seen or e not in CHAINS: continue
        seen.add(ep); c.append((ep, CHAINS[e][0], CHAINS[e][1]))
    CAND[(pid, cid)] = c
nc = np.array([len(v) for v in CAND.values()])
print(f"candidate entries per chain: median {np.median(nc):.0f}, 0 for {(nc == 0).sum()} chains, >= 8 for {(nc >= 8).sum()}, total entries {len({e[0] for v in CAND.values() for e in v}):,}")
''',
r'''# ---- per chain: parse, map, leak guard, diversity pick ----
t0 = time.time()
need = sorted({str(d.pdb_id).lower() for d in CB} | {e[0] for v in CAND.values() for e in v})
with ThreadPoolExecutor(16) as ex: PATHS = dict(ex.map(fetch, need))
print(f"structures fetched {sum(p is not None for p in PATHS.values())}/{len(need)} [{(time.time()-t0)/60:.1f}m]")
def process(pid, cid, y, cands):
    try:
        aseq, aca, aper, adih = chain_parse(PATHS[pid], cid)
    except Exception as e: return None, f"apo parse {type(e).__name__}"
    if len(aseq) != len(y): return None, f"apo length {len(aseq)} vs {len(y)}"
    pk = np.flatnonzero(y > 0); recs, why = [], {}
    for ep, ec, res in cands:
        if PATHS.get(ep) is None: why["download"] = why.get("download", 0) + 1; continue
        try:
            hseq, hca, hper, hdih = chain_parse(PATHS[ep], ec); mp = align_map(aseq, hseq)
            if len(mp) < MIN_MAP * len(aseq) or sum(i_ in mp for i_ in pk) < MIN_MAP * max(len(pk), 1): why["mapping"] = why.get("mapping", 0) + 1; continue
            het = hetero_atoms(PATHS[ep])
            if len(het):
                site = np.concatenate([hper[mp[i_]] for i_ in pk if i_ in mp])
                if len(site) and cKDTree(het).query(site, distance_upper_bound=LIG_DIST)[0].min() <= LIG_DIST: why["liganded site"] = why.get("liganded site", 0) + 1; continue
            ii = np.array(sorted(mp)); jj = np.array([mp[k] for k in ii])
            R, t = kabsch(aca[ii].astype(np.float64), hca[jj].astype(np.float64))
            ca_h = (aca @ R.T + t).astype(np.float32); ca_h[ii] = hca[jj]
            per_h = [(p @ R.T + t).astype(np.float32) for p in aper]
            for i_, j_ in mp.items(): per_h[i_] = hper[j_]
            dih_h = adih.clone(); dih_h[torch.from_numpy(ii)] = hdih[torch.from_numpy(jj)]
            dev = np.linalg.norm((aca[ii] @ R.T + t) - hca[jj], axis=1); ps = np.isin(ii, pk)
            recs.append(dict(sib=f"{ep}_{ec}", res=res, n_map=len(ii), n_site_map=int(ps.sum()), rmsd_all=float(np.sqrt((dev ** 2).mean())),
                             rmsd_site=float(np.sqrt((dev[ps] ** 2).mean())) if ps.any() else float("nan"), ca=ca_h, per=per_h, dih=dih_h, ii=ii))
        except Exception as e: why[type(e).__name__] = why.get(type(e).__name__, 0) + 1
    # greedy spread: best resolution first, then the farthest (min CA RMSD over the apo residue set) from the picks so far
    recs.sort(key=lambda r: r["res"]); pick = []
    while recs and len(pick) < MAX_SIB:
        if not pick: pick.append(recs.pop(0)); continue
        def dmin(r):
            return min(np.sqrt(((r["ca"] - q["ca"]) ** 2).sum(1).mean()) for q in pick)
        j = int(np.argmax([dmin(r) for r in recs])); pick.append(recs.pop(j))
    return dict(apo=dict(seq=aseq, ca=aca, per=aper, dih=adih), sibs=pick, why=why, n_cand=len(cands)), None
t0 = time.time()
RES = Parallel(n_jobs=os.cpu_count(), batch_size=2)(delayed(process)(str(d.pdb_id).lower(), str(d.chain_id), d.y.numpy(), CAND[(str(d.pdb_id).lower(), str(d.chain_id))]) for d in CB)
OK = {(str(d.pdb_id).lower(), str(d.chain_id)): r for d, (r, e) in zip(CB, RES) if r is not None}
FAIL = [(str(d.pdb_id).lower(), str(d.chain_id), e) for d, (r, e) in zip(CB, RES) if r is None]
ns = np.array([len(r["sibs"]) for r in OK.values()]); WHY = {}
for r in OK.values():
    for k, v in r["why"].items(): WHY[k] = WHY.get(k, 0) + v
print(f"chains processed {len(OK)}/{len(CB)} (failures {FAIL[:5]}) [{(time.time()-t0)/60:.1f}m]")
print(f"siblings per chain: 0 for {(ns == 0).sum()}, 1-3 for {((ns >= 1) & (ns <= 3)).sum()}, 4-7 for {((ns >= 4) & (ns <= 7)).sum()}, 8 for {(ns == 8).sum()}; total {ns.sum():,}; rejected candidates {WHY}")
for sp in ("train", "val", "test"):
    ks = [(str(d.pdb_id).lower(), str(d.chain_id)) for d in CB if d.split == sp]
    print(f"  {sp}: {len(ks)} chains, with >= 1 sibling {sum(len(OK[k]['sibs']) > 0 for k in ks if k in OK)}")
rs = [s["rmsd_all"] for r in OK.values() for s in r["sibs"]]; rsite = [s["rmsd_site"] for r in OK.values() for s in r["sibs"] if s["rmsd_site"] == s["rmsd_site"]]
print(f"CA RMSD apo -> sibling: median {np.median(rs):.2f} A (90th pct {np.percentile(rs, 90):.2f}); at the labelled site median {np.median(rsite):.2f} A, > 2 A for {np.mean(np.array(rsite) > 2):.1%}")
''',
r'''# ---- Phase 48 structure features for every sibling (and the apo recompute check), save ----
t0 = time.time(); KEYS = sorted(OK); byk = {(str(d.pdb_id).lower(), str(d.chain_id)): d for d in CB}
jobs = [(k, -1, OK[k]["apo"]["ca"], OK[k]["apo"]["per"]) for k in KEYS] + [(k, j, s["ca"], s["per"]) for k in KEYS for j, s in enumerate(OK[k]["sibs"])]
TOPO = Parallel(n_jobs=os.cpu_count(), batch_size=4)(delayed(topo_for_chain)(ca, per) for _, _, ca, per in jobs)
print(f"topology for {len(jobs):,} structures [{(time.time()-t0)/60:.1f}m]")
OUT = {}; chk = dict(topo=0.0, dih=0.0, pos=0.0, edges_equal=0); SUM = {}
for (k, j, ca, _), T in zip(jobs, TOPO):
    d = byk[k]; pos, ei, ea = graph_of(ca); tzz = torch.from_numpy(tz(T))
    if j < 0:
        chk["topo"] = max(chk["topo"], float((tzz - d.x[:, N_PRE:N_PRE + len(KEEP_IDX)]).abs().max()))
        chk["dih"] = max(chk["dih"], float((OK[k]["apo"]["dih"] - d.x[:, 21:27]).abs().max()))
        chk["pos"] = max(chk["pos"], float((pos - d.pos).abs().max())); chk["edges_equal"] += int(torch.equal(ei, d.edge_index))
        continue
    s = OK[k]["sibs"][j]
    OUT.setdefault(k, []).append(dict(sib=s["sib"], res=s["res"], n_map=s["n_map"], n_site_map=s["n_site_map"], rmsd_all=s["rmsd_all"], rmsd_site=s["rmsd_site"],
                                      mapped=torch.from_numpy(s["ii"]).int(), pos=pos.half(), edge_index=ei, edge_attr=ea.half(), dih=s["dih"].half(), topo=tzz.half()))
print(f"apo recompute vs stored features over {len(KEYS)} chains: max |topology z| diff {chk['topo']:.2e}, max |dihedral| diff {chk['dih']:.2e}, "
      f"max |pos| diff {chk['pos']:.2e}, identical edge sets {chk['edges_equal']}/{len(KEYS)}")
assert chk["pos"] < 1e-3 and chk["dih"] < 2e-3 and chk["topo"] < 2e-2, chk
STATS = {f"{k[0]}_{k[1]}": dict(n_cand=OK[k]["n_cand"], n_sib=len(OK[k]["sibs"]), rejected=OK[k]["why"],
                                sibs=[{kk: s[kk] for kk in ("sib", "res", "n_map", "n_site_map", "rmsd_all", "rmsd_site")} for s in OK[k]["sibs"]]) for k in KEYS}
torch.save(dict(siblings={f"{k[0]}_{k[1]}": v for k, v in OUT.items()}, stats=STATS, recompute_check=chk, cutoff=CUTOFF,
                rules=dict(max_sib=MAX_SIB, max_cand=MAX_CAND, min_map=MIN_MAP, lig_atoms=LIG_ATOMS, lig_dist=LIG_DIST)), WORK / "phase321a_siblings.pt")
json.dump(dict(n_chains=len(CB), n_with_sibling=int((ns > 0).sum()), n_siblings=int(ns.sum()), rejected=WHY, recompute_check=chk, failures=FAIL, stats=STATS),
          open(WORK / "phase321a_summary.json", "w"), indent=1, default=float)
print("saved phase321a_siblings.pt, phase321a_summary.json")
''',
]
nb = {"cells": [{"cell_type": "markdown" if i == 0 else "code", "metadata": {}, "source": c, **({} if i == 0 else {"outputs": [], "execution_count": None})}
                for i, c in enumerate(CELLS)],
      "metadata": {"kernelspec": {"name": "python3", "display_name": "Python 3", "language": "python"}}, "nbformat": 4, "nbformat_minor": 5}
d = ROOT_OUT / SLUG; d.mkdir(parents=True, exist_ok=True)
o = d / "phase321a_siblings.ipynb"; o.write_text(json.dumps(nb, indent=1) + "\n")
meta = dict(id="blackpearls1/phase321a-siblings", title="Phase321a Siblings", code_file=o.name, language="python", kernel_type="notebook",
            is_private=True, enable_gpu=False, enable_tpu=False, enable_internet=True, dataset_sources=[], competition_sources=[],
            kernel_sources=["blackpearls1/tda-egnn-phase48-cryptobench-esm3b"])
(d / "kernel-metadata.json").write_text(json.dumps(meta, indent=2) + "\n"); print("wrote", o)
