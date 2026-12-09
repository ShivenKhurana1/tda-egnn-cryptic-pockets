"""Phase 367: a voxel pocket-volume implementation, for computing crypticity labels.

The external benchmark defines crypticity as "at most 30 consensus-pocket voxels within 4 A of the
site residues in apo, and at least 30 within 4 A of the ligand in holo". Its voxel method is NOT
published: the repository ships only data, and the preprint defers to "accompanying records" that
are not in the release. So this is an independent reimplementation in the LIGSITE family
(Hendlich et al. 1997), to be CALIBRATED and VALIDATED against the 128 labelled test chains whose
apo_vox/holo_vox that benchmark does publish. It is not claimed to be their method.

Pocket voxels: a 1 A grid point that is free of protein and enclosed by protein along at least
BURIAL of 7 direction pairs within RAY A -- the standard protein-solvent-protein (PSP) criterion.
apo_vox counts pocket voxels within SITE_R of the site residues' heavy atoms, on the apo structure.
holo_vox counts pocket voxels within SITE_R of the ligand's heavy atoms, on the holo structure with
the ligand removed (otherwise the ligand fills the cavity it is meant to reveal).

Used as a library by run367.py; `python3 -I vox.py <file.cif.gz> <chain>` prints a parse summary.
"""
import gzip, sys
import numpy as np

SPACING = 1.0        # grid spacing, Angstrom
PROBE = 1.4          # solvent probe
R_ATOM = 1.7         # uniform heavy-atom radius
RAY = 10.0           # how far a ray looks for enclosing protein
BURIAL = 5           # PSP events needed out of 7 direction pairs
SITE_R = 4.0         # "within 4 A of the site residues / the ligand"
PAD_OCC = 14.0       # occupancy box padding beyond the region of interest
PAD_EVAL = 5.0       # evaluation box padding
WATER = {"HOH", "DOD", "WAT", "H2O"}

DIRS = [(1, 0, 0), (0, 1, 0), (0, 0, 1),
        (1, 1, 1), (1, 1, -1), (1, -1, 1), (1, -1, -1)]


def parse_cif(path):
    """Minimal mmCIF _atom_site reader: model 1, first altloc, heavy atoms.
    Returns (polymer_xyz, records) where records carry chain/resnum/comp/atom for selection."""
    want = ("group_PDB", "label_atom_id", "label_comp_id", "label_alt_id", "auth_asym_id",
            "auth_seq_id", "pdbx_PDB_ins_code", "Cartn_x", "Cartn_y", "Cartn_z",
            "type_symbol", "pdbx_PDB_model_num")
    op = gzip.open if str(path).endswith(".gz") else open
    cols, rows, in_loop, head = {}, [], False, []
    with op(path, "rt", errors="replace") as fh:
        for line in fh:
            s = line.strip()
            if s.startswith("_atom_site."):
                in_loop = True; head.append(s.split(".", 1)[1]); continue
            if in_loop and not head:
                pass
            if in_loop and head and (s.startswith("_") or s.startswith("#") or s == "loop_"):
                if rows: break
                continue
            if in_loop and head:
                if not s or s.startswith("#"):
                    if rows: break
                    continue
                if s.startswith("ATOM") or s.startswith("HETATM"):
                    rows.append(s.split())
                elif rows:
                    break
    if not head or not rows:
        raise ValueError("no _atom_site records in %s" % path)
    cols = {n: i for i, n in enumerate(head)}
    missing = [w for w in ("group_PDB", "auth_asym_id", "auth_seq_id", "Cartn_x", "type_symbol")
               if w not in cols]
    if missing:
        raise ValueError("mmCIF missing columns %s in %s" % (missing, path))

    def g(r, n, d=""):
        i = cols.get(n)
        return r[i] if i is not None and i < len(r) else d

    out = []
    for r in rows:
        if "pdbx_PDB_model_num" in cols and g(r, "pdbx_PDB_model_num") not in ("1", ".", "?"):
            continue
        alt = g(r, "label_alt_id", ".")
        if alt not in (".", "?", "A"):
            continue
        el = g(r, "type_symbol").upper()
        if el in ("H", "D"):
            continue
        try:
            xyz = (float(g(r, "Cartn_x")), float(g(r, "Cartn_y")), float(g(r, "Cartn_z")))
        except ValueError:
            continue
        comp = g(r, "label_comp_id").upper()
        if comp in WATER:
            continue
        ins = g(r, "pdbx_PDB_ins_code", "")
        out.append((g(r, "group_PDB"), comp, g(r, "auth_asym_id"),
                    g(r, "auth_seq_id"), "" if ins in (".", "?") else ins, xyz))
    return out


def atoms_of_residues(recs, chain, resnums):
    want = {str(n) for n in resnums}
    return np.array([r[5] for r in recs if r[2] == chain and r[3] in want], float)


def atoms_of_pairs(recs, pairs):
    """Heavy atoms of an explicit (chain, residue number) set -- needed for multi-chain sites."""
    want = {(c, str(n)) for c, n in pairs}
    return np.array([r[5] for r in recs if (r[2], r[3]) in want], float)


def atoms_of_ligand(recs, comp, chain=None, index=None):
    sel = [r for r in recs if r[0] == "HETATM" and r[1] == str(comp).upper()]
    if chain:
        c = [r for r in sel if r[2] == chain]
        sel = c or sel
    if index is not None:
        i = [r for r in sel if r[3] == str(index)]
        sel = i or sel
    return np.array([r[5] for r in sel], float)


def protein_atoms(recs, exclude_ligand=None):
    """Heavy atoms that form the wall of the cavity: polymer plus any non-water hetero group
    other than the ligand of interest (cofactors genuinely occlude)."""
    xs = []
    for r in recs:
        if exclude_ligand is not None and r[0] == "HETATM" and r[1] == str(exclude_ligand).upper():
            continue
        xs.append(r[5])
    return np.array(xs, float)


def _occupancy(prot, lo, dims):
    occ = np.zeros(dims, bool)
    R = R_ATOM + PROBE
    rad = int(np.ceil(R / SPACING))
    idx = np.rint((prot - lo) / SPACING).astype(int)
    off = np.arange(-rad, rad + 1)
    dx, dy, dz = np.meshgrid(off, off, off, indexing="ij")
    ball = (dx ** 2 + dy ** 2 + dz ** 2) * SPACING ** 2 <= R ** 2
    bx, by, bz = np.where(ball)
    bx, by, bz = bx - rad, by - rad, bz - rad
    for i in range(len(idx)):
        gx, gy, gz = idx[i]
        X, Y, Z = gx + bx, gy + by, gz + bz
        m = (X >= 0) & (X < dims[0]) & (Y >= 0) & (Y < dims[1]) & (Z >= 0) & (Z < dims[2])
        occ[X[m], Y[m], Z[m]] = True
    return occ


def _buried(occ):
    """PSP count: for each of 7 direction pairs, is protein hit within RAY in BOTH senses?"""
    steps = int(np.ceil(RAY / SPACING))
    count = np.zeros(occ.shape, np.uint8)
    for d in DIRS:
        hit = [np.zeros(occ.shape, bool), np.zeros(occ.shape, bool)]
        for sense in (0, 1):
            v = np.array(d) * (1 if sense == 0 else -1)
            acc = np.zeros(occ.shape, bool)
            for s in range(1, steps + 1):
                sh = v * s
                src = occ
                sl_dst, sl_src = [], []
                ok = True
                for ax in range(3):
                    o = sh[ax]
                    n = occ.shape[ax]
                    if abs(o) >= n:
                        ok = False; break
                    if o >= 0:
                        sl_dst.append(slice(0, n - o)); sl_src.append(slice(o, n))
                    else:
                        sl_dst.append(slice(-o, n)); sl_src.append(slice(0, n + o))
                if not ok:
                    break
                acc[tuple(sl_dst)] |= src[tuple(sl_src)]
            hit[sense] = acc
        count += (hit[0] & hit[1]).astype(np.uint8)
    return count


def pocket_voxels(prot, region, verbose=False):
    """Pocket grid points near `region` (the site atoms or the ligand atoms).
    Returns the count within SITE_R of region, and diagnostics."""
    if len(prot) == 0 or len(region) == 0:
        return 0, {}
    lo = region.min(0) - PAD_OCC
    hi = region.max(0) + PAD_OCC
    dims = tuple(int(np.ceil((hi[i] - lo[i]) / SPACING)) + 1 for i in range(3))
    if np.prod(dims) > 40e6:
        return -1, dict(error="region too large", dims=dims)
    keep = ((prot >= lo - 3) & (prot <= hi + 3)).all(1)
    occ = _occupancy(prot[keep], lo, dims)
    bur = _buried(occ)
    pocket = (~occ) & (bur >= BURIAL)
    # within SITE_R of the region
    near = np.zeros(dims, bool)
    rad = int(np.ceil(SITE_R / SPACING))
    off = np.arange(-rad, rad + 1)
    dx, dy, dz = np.meshgrid(off, off, off, indexing="ij")
    ball = (dx ** 2 + dy ** 2 + dz ** 2) * SPACING ** 2 <= SITE_R ** 2
    bx, by, bz = np.where(ball); bx, by, bz = bx - rad, by - rad, bz - rad
    idx = np.rint((region - lo) / SPACING).astype(int)
    for i in range(len(idx)):
        gx, gy, gz = idx[i]
        X, Y, Z = gx + bx, gy + by, gz + bz
        m = (X >= 0) & (X < dims[0]) & (Y >= 0) & (Y < dims[1]) & (Z >= 0) & (Z < dims[2])
        near[X[m], Y[m], Z[m]] = True
    n = int((pocket & near).sum())
    return n, dict(dims=dims, n_pocket_total=int(pocket.sum()), n_near=int(near.sum()),
                   n_atoms=int(keep.sum()))


if __name__ == "__main__":
    recs = parse_cif(sys.argv[1])
    ch = sys.argv[2] if len(sys.argv) > 2 else None
    print("records:", len(recs))
    chains = {}
    for r in recs:
        chains[r[2]] = chains.get(r[2], 0) + 1
    print("chains:", dict(sorted(chains.items(), key=lambda x: -x[1])[:10]))
    het = {}
    for r in recs:
        if r[0] == "HETATM":
            het[r[1]] = het.get(r[1], 0) + 1
    print("hetero comps:", dict(sorted(het.items(), key=lambda x: -x[1])[:10]))
