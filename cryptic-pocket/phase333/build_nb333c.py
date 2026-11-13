#!/usr/bin/env python3
"""Phase 333c: ligand-free PDB siblings and AlphaFold DB models for the 65 Phase 333a prospective chains (data step, CPU), so the
stage 3 numbers use the deployed inference of Phase 322c (mean over the apo chain, its ligand-free siblings and its AlphaFold model).
Nothing here is new science: both notebooks are Phase 321e's and Phase 322d's, with the three external sets replaced by the single
Phase 333a set. Sibling rules are Phase 321a's, unchanged: entries of the chain's UniProt accession, the chain's own apo entry and its
holo entries excluded, released strictly before that chain's holo structure (phase333a_manifest first_post_release) so no sibling can
post-date the discovery of the site, ligand-free by the Phase 321a atom/distance test, leak guard, diversity pick and the Phase 48
structure recompute. AlphaFold rules are Phase 322a's, unchanged, and carry no release cutoff: a predicted model has no ligand and no
site annotation, and AlphaFold DB models predate every holo here.
Pins: biopython 1.85 and gudhi 3.11.0, the Python 3.13 versions Phase 333a0 checks against Phase 48's stored features.
Writes two notebooks: 333c1 (siblings, phase333c_siblings.pt) and 333c2 (AlphaFold, phase333c_afdb.pt). 333c2 reads 333c1's summary,
so it runs second. usage: build_nb333c.py <output_root>"""
import json, subprocess, sys, tempfile
from pathlib import Path
ROOT_OUT = Path(sys.argv[1]).resolve()
HERE = Path(__file__).resolve().parent
tmp = Path(tempfile.mkdtemp())
subprocess.run([sys.executable, str(HERE.parent / "phase321" / "build_nb321e.py"), str(tmp)], check=True, capture_output=True)
subprocess.run([sys.executable, str(HERE.parent / "phase322" / "build_nb322d.py"), str(tmp)], check=True, capture_output=True)
text = lambda c: c["source"] if isinstance(c["source"], str) else "".join(c["source"])
def rep(s, old, new, n=1):
    assert s.count(old) == n, old[:90]
    return s.replace(old, new)

# ---- the one edit both notebooks share: cell 2 attaches the Phase 333a set instead of the three external sets ----
NEWPRO = '''MAN333 = json.load(open(locate("phase333a_manifest.json")))
PRO = {m["key"]: dict(holos=sorted({h.split("_")[0].lower() for h in m["holos"]}), cut=m["first_post_release"]) for m in MAN333}
print(f"Phase 333a manifest: {len(PRO)} prospective chains, holo release {min(m['first_post_release'] for m in MAN333)} to {max(m['first_post_release'] for m in MAN333)}")
'''
ATTACH = '''# the Phase 333a prospective chains (RCSB apo entries; accession, holos and the holo release date from the manifest)
G2 = torch.load(locate("phase333a_prospective_graphs.pt"), map_location="cpu", weights_only=False)["dataset"]
need0 = sorted({str(d.pdb_id).lower() for d in G2})
with ThreadPoolExecutor(16) as ex: P0 = dict(ex.map(fetch, need0))
print(f"apo entries fetched {sum(p is not None for p in P0.values())}/{len(P0)}")
'''
def prospective_only(cells):
    s = text(cells[2])
    i = s.index('PRO = json.loads("'); j = s.index("\n", i) + 1              # the inlined 313b/CSB tables
    b = s.index("# PocketMiner (Phase 277a graphs")                          # start of the three attachment blocks
    c = s.index("# prospective (Phase 313b graphs")                          # the only block kept
    s = s[:i] + NEWPRO + s[j:b] + ATTACH + s[c:]
    s = rep(s, "# prospective (Phase 313b graphs; RCSB apo entries; accession, holos and the first post-cutoff holo release from the manifest)\n", "")
    s = rep(s, "('pocketminer', 'csb_cryptic', 'prospective')", "('prospective',)")
    cells[2]["source"] = s
    cells[1]["source"] = rep(text(cells[1]), "biopython==1.84 gudhi", "biopython==1.85 gudhi==3.11.0")
    for k in (5, 6, 7):
        t = text(cells[k])
        if '("pocketminer", "csb_cryptic", "prospective")' in t:
            cells[k]["source"] = t.replace('("pocketminer", "csb_cryptic", "prospective")', '("prospective",)')

def write(slug, nb, fname, kid, title, sources):
    d = ROOT_OUT / slug; d.mkdir(parents=True, exist_ok=True)
    o = d / fname; o.write_text(json.dumps(nb, indent=1) + "\n")
    meta = json.load(open(tmp / "321e" / "kernel-metadata.json"))
    meta.update(id=kid, title=title, code_file=o.name)
    meta["enable_gpu"] = False; meta.pop("enable_tpu", None)
    keep = [k for k in meta["kernel_sources"] if "277a" not in k and "277b" not in k and "313b" not in k]
    meta["kernel_sources"] = keep + sources
    (d / "kernel-metadata.json").write_text(json.dumps(meta, indent=2) + "\n"); print("wrote", o)

# ---- 333c1: siblings (Phase 321e's notebook) ----
nb = json.load(open(tmp / "321e" / "phase321e_siblings_external.ipynb")); cells = nb["cells"]
assert "candidate entries per UniProt" in text(cells[5]) and "per chain: parse, map" in text(cells[6])
prospective_only(cells)
cells[0]["source"] = "# Phase 333c1 - ligand-free sibling structures for the 65 Phase 333a prospective chains, Phase 321a rules\n"
s = text(cells[7])
s = rep(s, 'WORK / "phase321e_siblings.pt"', 'WORK / "phase333c_siblings.pt"')
s = rep(s, 'WORK / "phase321e_summary.json"', 'WORK / "phase333c_summary.json"')
s = rep(s, 'print("saved phase321e_siblings.pt, phase321e_summary.json")', 'print("saved phase333c_siblings.pt, phase333c_summary.json")')
cells[7]["source"] = s
write("333c1", nb, "phase333c1_siblings.ipynb", "blackpearls1/phase333c1-prospective-siblings", "Phase333c1 Prospective Siblings",
      ["blackpearls1/phase333a-prospective-featurize"])

# ---- 333c2: AlphaFold DB models (Phase 322d's notebook) ----
nb = json.load(open(tmp / "322d" / "phase322d_afdb_external.ipynb")); cells = nb["cells"]
assert "AlphaFold DB entries per UniProt" in text(cells[5]) and "map every AlphaFold model" in text(cells[6])
prospective_only(cells)
cells[0]["source"] = "# Phase 333c2 - AlphaFold DB models for the 65 Phase 333a prospective chains, Phase 322a rules\n"
s = text(cells[5])
s = rep(s, 'locate("phase321e_summary.json")', 'locate("phase333c_summary.json")')
cells[5]["source"] = s
s = text(cells[7])
s = rep(s, 'WORK / "phase322d_afdb_external.pt"', 'WORK / "phase333c_afdb.pt"')
s = rep(s, 'WORK / "phase322d_summary.json"', 'WORK / "phase333c_af_summary.json"')
s = rep(s, 'print("saved phase322d_afdb_external.pt, phase322d_summary.json")', 'print("saved phase333c_afdb.pt, phase333c_af_summary.json")')
cells[7]["source"] = s
write("333c2", nb, "phase333c2_afdb.ipynb", "blackpearls1/phase333c2-prospective-afdb", "Phase333c2 Prospective Afdb",
      ["blackpearls1/phase333a-prospective-featurize", "blackpearls1/phase333c1-prospective-siblings"])
