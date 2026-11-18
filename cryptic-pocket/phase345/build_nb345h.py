#!/usr/bin/env python3
"""Phase 345 secondary: the homology audit of the 150 held-out chains, Phase 333b's builder with the query set substituted so the
MMseqs2 settings, the pretraining pool definition and the two screens are literally the same code. Answers the pre-registered
exploratory question "does the handoff hold on chains with no ECLIPSE training homolog", which the primary deliberately does not screen.
usage: build_nb345h.py <output_root>   (needs seq345.json, written from heldout345.json by prep's sequences)"""
import json, re, sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
SRC = (HERE.parent / "phase333/build_nb333b.py").read_text()

SUBS = [
    ('SEQ = json.loads(Path(sys.argv[2] if len(sys.argv) > 2 else HERE / "seq333.json").read_text())   # written by seq333.py',
     'SEQ = json.loads(Path(sys.argv[2] if len(sys.argv) > 2 else HERE.parent / "phase345/seq345.json").read_text())'),
    ('M = {f"{m[\'apo\']}_{m[\'apo_chain\']}": m for m in json.load(open(HERE / "final333_strict.json"))}',
     'M = {m["key"]: m for m in json.load(open(HERE.parent / "phase345/instrument345.json"))}'),
    ('assert set(SEQ) == set(M) and len(SEQ) == 65, (len(SEQ), len(M))',
     'assert set(SEQ) == set(M) and len(SEQ) == 150, (len(SEQ), len(M))'),
    ('{f: v[f] for f in ("accession", "holo", "holo_date", "apo_date", "ligand",\n'
     '                                                                   "ambiguous_ligand", "n_site_residues")}',
     '{"accession": v["uniprot"], "ambiguous_ligand": False,     # the instrument selection excluded ambiguous ligands\n'
     '                                                   **{f: v[f] for f in ("holo", "holo_date", "apo_date", "ligand")},\n'
     '                                                   "n_site_residues": len(v["site_residues"])}'),
    ('assert len(Q) == 65 and set(Q) == set(MAN)', 'assert len(Q) == 150 and set(Q) == set(MAN)'),
    ('ROOT_OUT = Path(sys.argv[1]).resolve(); SLUG = "333b"', 'ROOT_OUT = Path(sys.argv[1]).resolve(); SLUG = "345h"'),
    ('phase333b_homology.json', 'phase345h_homology.json'),
    ('phase333b_homology.ipynb', 'phase345h_homology.ipynb'),
    ('"id": "blackpearls1/phase333b-prospective-homology", "title": "Phase333b Prospective Homology"',
     '"id": "blackpearls1/phase345h-heldout-homology", "title": "Phase345H Heldout Homology"'),
    ('P333__', 'P345__'),
    ('"phase333b; python-urllib"', '"phase345h; python-urllib"'),
    ('of the 65 share a cluster', 'of the 150 share a cluster'),
]
out = SRC
for old, new in SUBS:
    n = out.count(old)
    assert n >= 1, f"not found: {old[:70]!r}"
    out = out.replace(old, new)
# the remaining "65" mentions are in prose and print labels; make them say 150 so the log is not misleading
out = out.replace("the 65 prospective chains", "the 150 held-out chains").replace("the 65 query sequences",
      "the 150 query sequences").replace("the 65 strictly cryptic prospective chains", "the 150 held-out chains")
assert re.search(r"len\(SEQ\) == 65|len\(Q\) == 65", out) is None, "a 65 assert survived"

sys.argv = [str(HERE.parent / "phase333/build_nb333b.py")] + list(sys.argv[1:])
exec(compile(out, str(HERE.parent / "phase333/build_nb333b.py") + " (substituted by build_nb345h.py)", "exec"),
     {"__file__": str(HERE.parent / "phase333/build_nb333b.py"), "__name__": "__main__"})
