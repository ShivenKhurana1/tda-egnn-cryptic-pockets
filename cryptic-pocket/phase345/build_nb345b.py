#!/usr/bin/env python3
"""Phase 345b: ECLIPSE inference on the 150 held-out chains.

Phase 333d's builder is substituted rather than copied, so the released stack3 weights, the released package's own inference
code, the three frozen language-model branches and the 8-seed averaging are literally the code that produced the tuning set's
predictions. Three things change: the graphs and manifest it reads, the counts it asserts, and the sibling and AlphaFold
dictionaries, which are empty here. They are empty because the handoff rule reads ECLIPSE's apo-only probability (Phase 344's
ECLIPSE arm averaged the 8 seeds of "p" and nothing else), so fetching ligand-free siblings and AlphaFold models for 150 new
proteins would change no number in this phase.
usage: build_nb345b.py <output_root>
"""
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
SRC = HERE.parent / "phase333/build_nb333d.py"
src = SRC.read_text()

SUBS = [
    ('phase333a_prospective_graphs.pt', 'phase345a_heldout_graphs.pt'),
    ('phase333a_manifest.json', 'phase345a_manifest.json'),
    ('SIB = torch.load(locate("phase333c_siblings.pt"), map_location="cpu", weights_only=False)["siblings"]',
     'SIB = {}          # Phase 345 reads the apo-only probability, exactly as Phase 344\'s ECLIPSE arm did'),
    ('AF = torch.load(locate("phase333c_afdb.pt"), map_location="cpu", weights_only=False)["siblings"]',
     'AF = {}           # same reason'),
    ('assert len(G) == len(MAN) == 65', 'assert len(G) == len(MAN) == 150'),
    ('{len(APO)}/65;', '{len(APO)}/150;'),
    ('phase333d_prospective_preds.pt', 'phase345b_heldout_preds.pt'),
    ('SLUG = "333dgpu" if GPU else "333d"', 'SLUG = "345bgpu" if GPU else "345b"'),
    ('id="blackpearls1/phase333d-prospective-inference"', 'id="blackpearls1/phase345b-heldout-inference"'),
    ('"blackpearls1/phase333a-prospective-featurize"', '"blackpearls1/phase345a-heldout-featurize"'),
    ('# Phase 333d - deployed inference on the 65 prospective chains, released weights, CPU',
     '# Phase 345b - ECLIPSE inference on the 150 held-out chains, released weights, apo only'),
    ('looped over the 65 chains', 'looped over the 150 chains'),
    ('title="Phase333d Prospective Inference"', 'title="Phase345B Heldout Inference"'),
    ('kernel_sources=["blackpearls1/phase345a-heldout-featurize" + ("-gpu" if GPU else ""),\n'
     '                            "blackpearls1/phase333c1-prospective-siblings", "blackpearls1/phase333c2-prospective-afdb"])',
     'kernel_sources=["blackpearls1/phase345a-heldout-featurize"])   # the featurize kernel ran on CPU'),
    ('o = d / "phase333d_inference.ipynb"', 'o = d / "phase345b_heldout_inference.ipynb"'),
]
for a, b in SUBS:
    assert src.count(a) >= 1, a[:70]
    src = src.replace(a, b)
assert "333c_siblings" not in src and "333c_afdb" not in src

sys.argv = [str(SRC)] + [a for a in sys.argv[1:]]
exec(compile(src, str(SRC) + " (substituted by build_nb345b.py)", "exec"),
     {"__file__": str(SRC), "__name__": "__main__"})
