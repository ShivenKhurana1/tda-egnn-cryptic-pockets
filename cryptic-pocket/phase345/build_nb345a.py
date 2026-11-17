#!/usr/bin/env python3
"""Phase 345a: featurize the 150 held-out chains of instrument345.json.

Phase 333a's builder is substituted rather than copied, so the node format, the spliced Phase 48 featurizer, the topology
normalisation, screen 1 and the fp16 rounding are literally the same code that produced the tuning set's features. Only the
manifest it reads, the counts it asserts and the output names change. Runs on CPU, which keeps the GPU quota for the probes and
matches how the 65 tuning chains were featurized.
usage: build_nb345a.py <output_root>
"""
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
SRC = HERE.parent / "phase333/build_nb333a.py"
src = SRC.read_text()

SUBS = [
    # the manifest: the frozen 150, pulled out of the same mined file by key, with the strict flag inverted
    ('M = json.load(open(HERE / "final333_strict.json"))\n'
     'assert len(M) == 65 and all(m["strict_cryptic"] for m in M)',
     'KEYS = [r["key"] for r in json.load(open(HERE.parent / "phase345/instrument345.json"))]\n'
     'ALL = {f"{m[\'apo\']}_{m[\'apo_chain\']}": m for m in json.load(open(HERE / "final333.json"))}\n'
     'M = [ALL[k] for k in KEYS]\n'
     'assert len(M) == 150 and not any(m["strict_cryptic"] for m in M)'),
    ('assert len(entries) == 65 and len({(e["apo"], e["apo_chain"]) for e in entries}) == 65',
     'assert len(entries) == 150 and len({(e["apo"], e["apo_chain"]) for e in entries}) == 150'),
    ('{len(records)} of 65 chains survive screen 1', '{len(records)} of 150 chains survive screen 1'),
    ('phase333a_manifest.json', 'phase345a_manifest.json'),
    ('phase333a_prospective_graphs.pt', 'phase345a_heldout_graphs.pt'),
    ('SLUG = "333agpu" if GPU else "333a"', 'SLUG = "345agpu" if GPU else "345a"'),
    ('phase333a_prospective_featurize.ipynb', 'phase345a_heldout_featurize.ipynb'),
    ('"id": "blackpearls1/phase333a-prospective-featurize"', '"id": "blackpearls1/phase345a-heldout-featurize"'),
    ('"title": "Phase333a Prospective Featurize"', '"title": "Phase345A Heldout Featurize"'),
    ('# Phase 333a - featurize the 65 strictly cryptic prospective chains (holo structures released 2024-05-15 to 2026-10-28)',
     '# Phase 345a - featurize the 150 held-out chains of Phase 345 (holo structures released 2024-05-15 to 2026-11-11)'),
    ('## Cell 2 - The frozen 65-chain manifest, and the apo structures from RCSB',
     '## Cell 2 - The frozen 150-chain manifest, and the apo structures from RCSB'),
    ('"source": "Phase 333 stage 2: strictly cryptic apo/holo pairs mined from RCSB, holo released 2024-05-15 to 2026-10-28"',
     '"source": "Phase 345: the 150 most cryptic-like of Phase 333 stage 2 pairs that were not labelled strictly cryptic, '
     'the held-out instrument for the Phase 344 confidence handoff, frozen in instrument345.json"'),
]
for a, b in SUBS:
    assert src.count(a) >= 1, a[:70]
    src = src.replace(a, b)
assert 'open(HERE / "final333_strict.json")' not in src and "333a_manifest" not in src   # the original docstring may still name it

sys.argv = [str(SRC)] + [a for a in sys.argv[1:]]
exec(compile(src, str(SRC) + " (substituted by build_nb345a.py)", "exec"),
     {"__file__": str(SRC), "__name__": "__main__"})
