#!/usr/bin/env python3
"""Phase 360: single-chain inputs for the lacuna comparator row.

Both tools must see the SAME atoms, or the comparison measures input preparation rather than method.
Each file therefore holds exactly what `chain_parse` at residue map v1 gives ECLIPSE: one chain, the
20 standard amino acids plus MSE, residues with a CA, heavy atoms only -- no waters, no hetero groups.

usage: python3 -I build_inputs360.py <out_dir>
"""
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
CP = HERE.parent
sys.path.insert(0, str(CP.parent / "tool"))
from crypticpocket import structure as S
from Bio.PDB import PDBIO, Select

STAGE = CP / "phase325" / "stage"
CHAINS = CP / "cryptobench_pdb_chains.txt"


class OneChain(Select):
    def __init__(self, cid, keep):
        self.cid, self.keep = cid, keep

    def accept_model(self, m):
        return m.id == 0

    def accept_chain(self, c):
        return c.id == self.cid

    def accept_residue(self, r):
        return (int(r.id[1]), r.id[2].strip()) in self.keep

    def accept_atom(self, a):
        # heavy atoms only; PDBIO resolves disordered atoms itself, so no altloc test here (an
        # earlier version had one and silently dropped residues whose atoms are all altloc B)
        return a.element not in ("H", "D")


def main():
    out = Path(sys.argv[1]); out.mkdir(parents=True, exist_ok=True)
    S.set_residue_map(1)
    rows = [l.split() for l in open(CHAINS) if len(l.split()) >= 3]
    test = [(p.lower(), c) for p, c, s in rows if s == "test"]
    io = PDBIO()
    n_ok = 0
    for pdb, chain in test:
        src = STAGE / f"{pdb}.cif"
        parsed = S.chain_parse(str(src), chain)
        keep = {(i["resnum"], i["icode"]) for i in parsed["ids"]}
        st = S.load_structure(str(src))
        io.set_structure(st)
        dst = out / f"{pdb}_{chain}.pdb"
        io.save(str(dst), select=OneChain(chain, keep))
        # verify the written file round-trips to the same residue count
        back = S.chain_parse(str(dst), chain)
        assert len(back["ids"]) == len(parsed["ids"]), \
            f"{pdb}_{chain}: wrote {len(back['ids'])} residues, expected {len(parsed['ids'])}"
        assert back["seq"] == parsed["seq"], f"{pdb}_{chain}: sequence changed on write"
        n_ok += 1
    print(f"wrote {n_ok}/{len(test)} single-chain PDB files to {out}")


if __name__ == "__main__":
    main()
