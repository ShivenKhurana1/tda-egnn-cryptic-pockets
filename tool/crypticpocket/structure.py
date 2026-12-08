"""Structure inputs, computed exactly as the training data was built: chain parsing, backbone dihedrals, radius graph and the
persistent-homology (topology) features follow the Phase 48 featuriser; mapping another structure of the same protein onto the
input chain follows Phase 321 (global alignment, identical residues only, Kabsch superposition, unmapped residues keep the
superposed input atoms)."""
import gzip
from pathlib import Path

import numpy as np
import torch
from scipy.spatial import cKDTree
from Bio.PDB import MMCIFParser, PDBParser, PPBuilder
from Bio import Align

# Residue map version 1: the alphabet the released stack3 weights were trained on -- the 20 standard
# amino acids plus selenomethionine, and nothing else.
AA1_V1 = {"ALA": "A", "ARG": "R", "ASN": "N", "ASP": "D", "CYS": "C", "GLN": "Q", "GLU": "E", "GLY": "G", "HIS": "H", "ILE": "I",
          "LEU": "L", "LYS": "K", "MET": "M", "PHE": "F", "PRO": "P", "SER": "S", "THR": "T", "TRP": "W", "TYR": "Y", "VAL": "V",
          "MSE": "M"}

# Modified residues that version 1 silently deletes. The filter drops the WHOLE residue, backbone
# included, so a labelled site residue carrying one of these names is absent from the graph, from the
# features and from the label vector at once -- invisible to prediction and to ground truth alike
# (Phase 359 stage 3). Each maps to its parent amino acid, which is the residue the one-hot, the
# sequence fed to the language models and the sibling alignment should all see.
AA1_MODIFIED = {
    "MLY": "K", "MLZ": "K", "M3L": "K", "ALY": "K", "KCX": "K", "LLP": "K", "KPI": "K", "DM0": "K",
    "SEP": "S", "TPO": "T", "PTR": "Y", "TYS": "Y", "TYI": "Y", "DSN": "S", "SAC": "S",
    "CSO": "C", "CSD": "C", "OCS": "C", "CME": "C", "CAS": "C", "CSX": "C", "CSS": "C", "YCM": "C",
    "SNC": "C", "SMC": "C", "CAF": "C", "CSW": "C", "SEC": "C",
    "HIC": "H", "MHS": "H", "NEP": "H", "HYP": "P", "AAR": "R", "MEN": "N", "SNN": "N",
    "DGL": "E", "CGU": "E", "PCA": "Q", "MLE": "L", "MVA": "V", "DAL": "A", "NLE": "L", "ABA": "A",
    "FME": "M", "AME": "M", "OMT": "M", "TRQ": "W", "TRO": "W", "PYL": "K", "ASJ": "D",
}

# Residue map version 2: version 1 plus the modified residues above.
AA1_V2 = {**AA1_V1, **AA1_MODIFIED}

RESIDUE_MAPS = {1: AA1_V1, 2: AA1_V2}
RESIDUE_MAP_VERSION = 1        # default: match the released weights

# `AA1` stays the name the rest of the package and the phase scripts use. It is rebound by
# set_residue_map(), which the pipeline calls with the version recorded in the weights' asset
# manifest, so the parser can never disagree with the model that was trained on it.
AA1 = RESIDUE_MAPS[RESIDUE_MAP_VERSION]


def mod_residue_parents(path):
    """{modified resname: parent resname} from the structure's OWN records -- `_pdbx_struct_mod_residue`
    in mmCIF, `MODRES` in PDB. Authoritative and per-structure, where AA1_MODIFIED is a static guess,
    and it naturally excludes free cofactors (SAM, SAH, BET and the like never appear in these records
    even though their atom naming can pass a backbone test). Empty dict when the file carries none."""
    out = {}
    try:
        with _open_text(path) as fh:
            text = fh.read()
    except Exception:
        return out
    if "_pdbx_struct_mod_residue" in text:
        cols, rows, in_loop = [], [], False
        for line in text.splitlines():
            s = line.strip()
            if s.startswith("_pdbx_struct_mod_residue."):
                cols.append(s.split(".", 1)[1].split()[0]); in_loop = True; continue
            if in_loop:
                if not s or s.startswith(("#", "_", "loop_")):
                    break
                rows.append(s)
        try:
            ci, pi = cols.index("label_comp_id"), cols.index("parent_comp_id")
        except ValueError:
            return out
        for r in rows:
            f = r.split()
            if len(f) > max(ci, pi):
                name, parent = f[ci].strip().upper(), f[pi].strip().upper()
                if name and parent and parent != "?":
                    out[name] = parent
    else:
        for line in text.splitlines():
            if line.startswith("MODRES"):
                name, parent = line[12:15].strip().upper(), line[24:27].strip().upper()
                if name and parent:
                    out[name] = parent
    return out


def set_residue_map(version):
    """Select the residue alphabet. Called with the weights' `residue_map_version` (absent -> 1).

    Note for callers: `from .structure import AA1` captures a snapshot of whichever map was active at
    import time and does NOT follow a later switch. Code that must follow the active map should read
    `RESIDUE_MAPS[RESIDUE_MAP_VERSION]`, as `chain_parse` does. Code that deliberately wants the
    trained-on alphabet should name `AA1_V1`.
    """
    global AA1, RESIDUE_MAP_VERSION
    if version not in RESIDUE_MAPS:
        raise ValueError(f"unknown residue_map_version {version!r}; known: {sorted(RESIDUE_MAPS)}")
    RESIDUE_MAP_VERSION = int(version)
    AA1 = RESIDUE_MAPS[RESIDUE_MAP_VERSION]
    return AA1
AA_ALPHABET = "ACDEFGHIKLMNPQRSTVWYX"
AA_TO_IDX = {a: i for i, a in enumerate(AA_ALPHABET)}
MIN_RES, MAX_RES = 30, 1500
MIN_MAP = 0.8          # another structure is used only if >= 80% of the input residues map onto identical residues
WATER = {"HOH", "DOD", "WAT", "H2O"}


def _open_text(path):
    with open(path, "rb") as fh:
        gz = fh.read(2) == b"\x1f\x8b"
    return gzip.open(path, "rt") if gz else open(path, "rt")


def load_structure(path):
    """Biopython structure from a PDB or mmCIF file, gzipped or plain. The parser is chosen by file name, as in training."""
    path = Path(path)
    parser = MMCIFParser(QUIET=True) if ".cif" in path.name.lower() else PDBParser(QUIET=True, PERMISSIVE=True)
    with _open_text(path) as fh:
        return parser.get_structure("s", fh)


def chain_ids(path):
    return [ch.id for ch in next(load_structure(path).get_models())]


def chain_parse(path, cid):
    """First model, one chain: the residues of the active residue map (see RESIDUE_MAP_VERSION), with a CA, heavy atoms only.
    Returns seq, CA coordinates, per-residue heavy atoms, dihedral features [sin phi, cos phi, sin psi, cos psi, mask phi, mask psi]
    and residue identifiers."""
    model = next(load_structure(path).get_models())
    if cid not in model:
        raise KeyError(f"chain {cid!r} not in {Path(path).name}; chains: {[c.id for c in model]}")
    ch = model[cid]
    amap = RESIDUE_MAPS[RESIDUE_MAP_VERSION]
    if RESIDUE_MAP_VERSION >= 2:
        amap = dict(amap)
        for name, parent in mod_residue_parents(path).items():
            if name not in AA1_V1 and parent in AA1_V1:
                amap[name] = AA1_V1[parent]        # the file's own parent wins over the static map
    res = [r for r in ch if r.get_resname().strip().upper() in amap and "CA" in r]
    seq = "".join(amap[r.get_resname().strip().upper()] for r in res)
    ca = np.asarray([r["CA"].coord for r in res], dtype=np.float32).reshape(-1, 3)
    per = [np.asarray([a.coord for a in r.get_unpacked_list() if a.element not in ("H", "D")], dtype=np.float32).reshape(-1, 3)
           for r in res]
    ppmap = {}
    for pp in PPBuilder().build_peptides(ch, aa_only=False):
        for r_, (phi, psi) in zip(pp, pp.get_phi_psi_list()):
            ppmap[r_.id] = (phi, psi)
    ang = [ppmap.get(r.id, (None, None)) for r in res]

    def enc(a):
        v = torch.tensor([x if x is not None else 0.0 for x in a], dtype=torch.float32)
        m = torch.tensor([x is not None for x in a], dtype=torch.float32)
        return torch.stack([torch.sin(v) * m, torch.cos(v) * m], dim=1), m.unsqueeze(1)

    pf, pm = enc([a[0] for a in ang])
    sf, sm = enc([a[1] for a in ang])
    ids = [dict(resnum=int(r.id[1]), icode=r.id[2].strip(), resname=r.get_resname().strip().upper()) for r in res]
    bf = np.asarray([r["CA"].bfactor for r in res], dtype=np.float32)
    return dict(seq=seq, ca=ca, per=per, dih=torch.cat([pf, sf, pm, sm], dim=1), ids=ids, ca_bfactor=bf)


def hetero_atoms(path, min_atoms=6):
    """Heavy atoms of every hetero group with >= min_atoms heavy atoms (all chains, first model, water excluded)."""
    model = next(load_structure(path).get_models())
    out = []
    for ch in model:
        for r in ch:
            if not r.id[0].startswith("H_") or r.get_resname().strip().upper() in WATER:
                continue
            xyz = np.asarray([a.coord for a in r.get_unpacked_list() if a.element not in ("H", "D")], dtype=np.float32).reshape(-1, 3)
            if len(xyz) >= min_atoms:
                out.append(xyz)
    return np.concatenate(out) if out else np.zeros((0, 3), dtype=np.float32)


# ---------------- topology (Phase 48 featuriser, verbatim) ----------------
MAX_HOM_DIM = 2
BETTI_RADII = (2.0, 3.0, 5.0)
NBHD_RADIUS = 12.0
MAX_NBHD_ATOMS = 300
FEATS_PER_DIM = 6 + 2 + len(BETTI_RADII)
TOPO_DIM_RAW = FEATS_PER_DIM * (MAX_HOM_DIM + 1) + 2
TOPO_NAMES = [f"H{d}_{s}" for d in range(MAX_HOM_DIM + 1)
              for s in ["n_bars", "total_pers", "max_pers", "mean_pers", "std_pers", "entropy",
                        "mean_birth", "mean_death", *[f"betti_r{r:g}" for r in BETTI_RADII]]] + ["nbhd_n_atoms", "nbhd_gyration"]


def _diagrams(pts):
    import gudhi
    pts = np.ascontiguousarray(pts, dtype=np.float64)
    st, squared = None, True
    if len(pts) >= 5:
        try:
            st = gudhi.AlphaComplex(points=pts).create_simplex_tree()
        except Exception:
            st = None
    if st is None:
        st = gudhi.RipsComplex(points=pts, max_edge_length=float(NBHD_RADIUS)).create_simplex_tree(max_dimension=MAX_HOM_DIM + 1)
        squared = False
    st.compute_persistence(homology_coeff_field=2, persistence_dim_max=True)
    out = {}
    for d in range(MAX_HOM_DIM + 1):
        b = np.asarray(st.persistence_intervals_in_dimension(d), dtype=np.float64).reshape(-1, 2)
        out[d] = np.sqrt(np.maximum(b, 0.0)) if (squared and len(b)) else b   # alpha filtration is squared radius -> angstrom
    return out


def _vectorize(dgms, pts):
    feats = []
    for d in range(MAX_HOM_DIM + 1):
        bars = dgms.get(d, np.zeros((0, 2)))
        fin = bars[np.isfinite(bars).all(axis=1)] if len(bars) else bars.reshape(-1, 2)
        if len(fin) == 0:
            feats.extend([0.0] * FEATS_PER_DIM)
            continue
        b, dth = fin[:, 0], fin[:, 1]
        pers = np.maximum(dth - b, 0.0)
        tot = float(pers.sum())
        if tot > 0:
            p = pers / tot
            nz = p[p > 0]
            ent = float(-(nz * np.log(nz)).sum())
        else:
            ent = 0.0
        feats.extend([float(len(fin)), tot, float(pers.max()), float(pers.mean()), float(pers.std()), ent, float(b.mean()),
                      float(dth.mean()), *[float(((b <= r) & (dth > r)).sum()) for r in BETTI_RADII]])
    c = pts - pts.mean(0, keepdims=True)
    feats.extend([float(len(pts)), float(np.sqrt((c ** 2).sum(1).mean())) if len(pts) else 0.0])
    return np.asarray(feats, dtype=np.float32)


def topo_for_chain(ca_xyz, per_res):
    """35 raw topology columns per residue: persistence of the heavy atoms within 12 A of its CA (nearest 300 at most)."""
    atoms = np.concatenate([a for a in per_res if len(a)], axis=0)
    tree = cKDTree(atoms)
    out = np.zeros((len(ca_xyz), TOPO_DIM_RAW), np.float32)
    for i, ca in enumerate(ca_xyz):
        idx = tree.query_ball_point(ca, NBHD_RADIUS)
        if len(idx) > MAX_NBHD_ATOMS:
            _, idx = tree.query(ca, k=MAX_NBHD_ATOMS)
        pts = atoms[np.asarray(idx, dtype=int)]
        if len(pts) >= 4:
            out[i] = _vectorize(_diagrams(pts), pts)
    return out


class TopoScaler:
    """Keeps the 34 non-constant columns and z-scores them with the training-set statistics (tool_assets)."""
    def __init__(self, assets):
        col = {n: i for i, n in enumerate(TOPO_NAMES)}
        self.keep = [col[n] for n in assets["topo_names_kept"]]
        self.mu = np.asarray(assets["topo_mean"], dtype=np.float32)
        self.sd = np.asarray(assets["topo_std"], dtype=np.float32)

    def __call__(self, T):
        return torch.from_numpy(((T[:, self.keep] - self.mu) / self.sd).astype(np.float32))


# ---------------- graph ----------------
def radius_graph_capped(pos, r, max_neighbors=32):
    n = pos.size(0)
    pos = pos - pos.mean(dim=0, keepdim=True)
    dist = torch.cdist(pos, pos).clone()
    dist.fill_diagonal_(float("inf"))
    mask = dist <= r
    if max_neighbors is not None and max_neighbors < n:
        _, knn = torch.topk(dist, max_neighbors, dim=1, largest=False)
        keep_ = torch.zeros_like(mask)
        keep_.scatter_(1, knn, True)
        mask &= keep_
    mask = mask | mask.t()
    tgt, src = mask.nonzero(as_tuple=True)
    return torch.stack([src, tgt], dim=0).long()


def graph_of(ca):
    """Mean-centred CA positions, edges within 8 A (at most 32 neighbours, symmetrised), edge features [distance, log1p |i-j|]."""
    pos = torch.from_numpy(np.asarray(ca, dtype=np.float32)).float()
    pos = pos - pos.mean(0, keepdim=True)
    ei = radius_graph_capped(pos, 8.0, 32)
    d_ = (pos[ei[0]] - pos[ei[1]]).norm(dim=1, keepdim=True)
    sep = (ei[0] - ei[1]).abs().float().unsqueeze(1)
    return pos, ei, torch.cat([d_, torch.log1p(sep)], 1)


# ---------------- mapping another structure of the same protein ----------------
_al = Align.PairwiseAligner()
_al.mode = "global"; _al.match_score = 2; _al.mismatch_score = -1; _al.open_gap_score = -6; _al.extend_gap_score = -1


def align_map(aseq, hseq):
    a = _al.align(aseq, hseq)[0]
    mp = {}
    for (s0, s1), (q0, q1) in zip(*a.aligned):
        for i_, j_ in zip(range(s0, s1), range(q0, q1)):
            if aseq[i_] == hseq[j_]:
                mp[i_] = j_
    return mp


def kabsch(P, Q):
    pc, qc = P.mean(0), Q.mean(0)
    U, S, Vt = np.linalg.svd((P - pc).T @ (Q - qc))
    D = np.diag([1.0, 1.0, np.sign(np.linalg.det(Vt.T @ U.T))])
    R = Vt.T @ D @ U.T
    return R, qc - R @ pc


def map_onto(apo, hom, min_map=MIN_MAP):
    """The input chain in the conformation of another structure of the same protein: mapped residues take the other structure's
    CA, heavy atoms and dihedrals; unmapped residues keep the input chain's, superposed by Kabsch on the mapped CAs.
    None if fewer than min_map of the input residues map."""
    mp = align_map(apo["seq"], hom["seq"])
    if len(mp) < min_map * len(apo["seq"]):
        return None
    ii = np.array(sorted(mp))
    jj = np.array([mp[k] for k in ii])
    R, t = kabsch(apo["ca"][ii].astype(np.float64), hom["ca"][jj].astype(np.float64))
    ca_h = (apo["ca"] @ R.T + t).astype(np.float32)
    ca_h[ii] = hom["ca"][jj]
    per_h = [(p @ R.T + t).astype(np.float32) for p in apo["per"]]
    for i_, j_ in mp.items():
        per_h[i_] = hom["per"][j_]
    dih_h = apo["dih"].clone()
    dih_h[torch.from_numpy(ii)] = hom["dih"][torch.from_numpy(jj)]
    dev = np.linalg.norm((apo["ca"][ii] @ R.T + t) - hom["ca"][jj], axis=1)
    return dict(ca=ca_h, per=per_h, dih=dih_h, ii=ii, jj=jj, n_map=int(len(ii)), rmsd=float(np.sqrt((dev ** 2).mean())))
