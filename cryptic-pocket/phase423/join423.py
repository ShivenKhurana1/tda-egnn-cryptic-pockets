"""Local check of the driver's parse -> PDB -> residue-table path against the records' own `ca`.
Does not run fpocket (not installed locally); it checks the JOIN, which is the part that can be wrong
silently. usage: join423.py <records.pkl> <cifdir> <key> [key ...]
"""
import gzip, pickle, sys
from pathlib import Path
import numpy as np
from Bio.PDB import MMCIFParser

AA3 = set("ALA ARG ASN ASP CYS GLN GLU GLY HIS ILE LEU LYS MET PHE PRO SER THR TRP TYR VAL "
          "MSE SEC PYL".split())
R = pickle.load(open(sys.argv[1], "rb"))
R = R if isinstance(R, list) else list(R.values())
BY = {r["key"]: r for r in R}
CIF = Path(sys.argv[2])
P = MMCIFParser(QUIET=True)

for key in sys.argv[3:]:
    pid, cid = key.split("_")
    with gzip.open(CIF / ("%s.cif.gz" % pid), "rt") as fh:
        st = P.get_structure(pid, fh)
    model = next(iter(st))
    chains = {}
    for ch in model:
        rs = []
        for res in ch:
            if not ("CA" in res and "N" in res and "C" in res):
                continue
            ats = [(a.get_name(), a.get_coord()) for a in res.get_unpacked_list()
                   if (a.element or "C").upper() not in ("H", "D")]
            ca = [c for n, c in ats if n == "CA"]
            if len(ats) < 4 or not ca:
                continue
            rs.append((np.asarray(ca[0], float), len(ats)))
        if rs:
            chains[ch.id] = rs
    rec = BY[key]
    have = cid in chains
    print("%-10s chains=%-22s target present=%s" % (key, sorted(chains)[:6], have))
    if not have:
        continue
    ca_file = np.array([c for c, _ in chains[cid]])
    ca_rec = np.asarray(rec["ca"], float)
    nat = sum(n for _, n in chains[cid])
    nat_rec = sum(len(a) for a in rec["per"])
    print("   residues: file %d, record %d | heavy atoms: file %d, record %d"
          % (len(ca_file), len(ca_rec), nat, nat_rec))
    if len(ca_file) == len(ca_rec):
        d = np.linalg.norm(ca_file - ca_rec, axis=1)
        print("   CA match in file order: max %.4f A, mean %.4f A, within 0.01 A: %d/%d"
              % (d.max(), d.mean(), int((d <= 0.01).sum()), len(d)))
    else:
        from scipy.spatial import cKDTree
        d, j = cKDTree(ca_rec).query(ca_file)
        print("   lengths differ; nearest-record-CA: max %.4f A, within 0.01 A: %d/%d, injective %s"
              % (d.max(), int((d <= 0.01).sum()), len(d), len(set(j[d <= 0.01])) == int((d <= 0.01).sum())))
