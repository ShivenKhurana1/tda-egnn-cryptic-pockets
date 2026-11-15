#!/usr/bin/env python3
"""Phase 336c2: the three frozen language-model branches for the Phase 336c chains, with the Phase 306 code lifted verbatim.

stack3 feeds the model four things: the ESM2-3B columns inside x, and frozen ESM2-650M, ProtT5-XL and SaProt embeddings as
separate branches. Phase 336c builds x; this kernel builds the other three. The embedding code is not rewritten: the Phase 306
notebook is generated locally and the three blocks are sliced out of its feature cell by anchor, so the tokenisation, chunking,
fp16 autocast, half storage, Foldseek 3Di derivation and every assert are the same code that embedded the 760 training chains.
Ankh (plm3) and the holo-state and hotspot blocks are left out: they belong to arms stack3 does not use.

The one thing this kernel adds is the structures. Phase 306 reads apo chains from its own ingestion blob, so `paths` is built
here by downloading each mined apo entry from RCSB. A chain whose re-parsed sequence length does not match its graph is
dropped and listed rather than asserted on, because a crash here would cost the whole kernel.
Output phase336c2_emb.pt, keyed by the Phase 336c graph key.
usage: build_nb336c2.py <output_root>"""
import json, subprocess, sys, tempfile
from pathlib import Path

ROOT_OUT = Path(sys.argv[1]).resolve()
SLUG = "336c2"
HERE = Path(__file__).resolve().parent

tmp = Path(tempfile.mkdtemp())
subprocess.run([sys.executable, str(HERE.parent / "phase306" / "build_nb306.py"), str(tmp)], check=True, capture_output=True)
nb306 = json.load(open(tmp / "306" / "phase306_deploy_cv.ipynb"))
feat = next(c for c in nb306["cells"] if "Foldseek 3Di + SaProt" in (c["source"] if isinstance(c["source"], str)
                                                                     else "".join(c["source"])))
FEAT = feat["source"] if isinstance(feat["source"], str) else "".join(feat["source"])


def slice_between(start, end):
    i = FEAT.index(start)
    j = len(FEAT) if end is None else FEAT.index(end)
    assert i < j, (start, end)
    return FEAT[i:j]


SEQ_OF = slice_between('AA1 = {"ALA"', "from transformers import AutoTokenizer, EsmModel")
ESM650 = slice_between("from transformers import AutoTokenizer, EsmModel", "from transformers import T5EncoderModel, T5Tokenizer")
PROTT5 = slice_between("from transformers import T5EncoderModel, T5Tokenizer", "# ---- Ankh-large ----")
SAPROT = slice_between("# ---- Foldseek 3Di + SaProt ----", "# ---- holo state")
assert "def seq_of(pid, cid):" in SEQ_OF and "for d in dataset:" not in SEQ_OF
for name, blk in (("esm650", ESM650), ("prott5", PROTT5), ("saprot", SAPROT)):
    assert "for d in dataset:" in blk, name
assert "esm2_t33_650M" in ESM650 and "prot_t5_xl_half" in PROTT5 and "SaProt_650M_PDB" in SAPROT
assert "plm3_emb" not in (SEQ_OF + ESM650 + PROTT5 + SAPROT), "the Ankh branch must not come along"

C = []
md = lambda s: C.append({"cell_type": "markdown", "metadata": {}, "source": s.strip("\n")})
code = lambda s: C.append({"cell_type": "code", "execution_count": None, "metadata": {}, "outputs": [], "source": s.strip("\n")})

md('''
# Phase 336c2 - frozen ESM2-650M, ProtT5-XL and SaProt branches for the Phase 336 mined cryptic chains

The three stack3 side branches, computed with the Phase 306 blocks unchanged. Apo structures come from RCSB because the mined
chains are not in Phase 306's ingestion blob. No model of this project is loaded and nothing is trained here.
''')
md("## Cell 1 - Install")
code("!pip install -q torch-geometric==2.6.1 biopython==1.85 transformers==4.46.3\n"
     '!python -c "import sentencepiece" 2>/dev/null || pip install -q sentencepiece')
md("## Cell 2 - The Phase 336c graphs, and the apo structures they were built from")
code(r'''
import gzip, json, os, time, urllib.request
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import numpy as np, torch
from Bio.PDB import MMCIFParser, PDBParser

WORK = Path("/kaggle/working")
def locate(name):
    for p in Path("/kaggle/input").rglob(name): return p
    raise FileNotFoundError(name)
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
blob = torch.load(locate("phase336c_graphs.pt"), map_location="cpu", weights_only=False)
dataset = blob["dataset"]
print(f"device {DEVICE} | chains {len(dataset)} | node dim {dataset[0].x.size(1)}")

SDIR = WORK / "struct"; SDIR.mkdir(exist_ok=True)
def grab(pid):
    f = SDIR / f"{pid}.cif.gz"
    if f.exists() and f.stat().st_size > 500: return pid
    for url in (f"https://files.rcsb.org/download/{pid.upper()}.cif.gz",):
        try:
            with urllib.request.urlopen(url, timeout=180) as r: f.write_bytes(r.read())
            return pid
        except Exception: pass
    return None
need = sorted({str(d.pdb_id) for d in dataset})
with ThreadPoolExecutor(12) as ex: got = [p for p in ex.map(grab, need) if p]
paths = {p: SDIR / f"{p}.cif.gz" for p in got}
print(f"structures {len(got)}/{len(need)}")
''')
md("## Cell 3 - seq_of, Phase 306 verbatim; drop any chain whose re-parsed length disagrees with its graph")
code(SEQ_OF + r'''
keep, bad = [], []
for d in dataset:
    pid, cid = str(d.pdb_id), str(d.chain_id)
    if pid not in paths: bad.append((f"{pid}_{cid}", "no structure")); continue
    try: s = seq_of(pid, cid)
    except Exception as e: bad.append((f"{pid}_{cid}", type(e).__name__)); continue
    if len(s) != d.num_nodes: bad.append((f"{pid}_{cid}", f"len {len(s)} vs {d.num_nodes}")); continue
    keep.append(d)
print(f"usable {len(keep)}/{len(dataset)}; dropped {len(bad)}: {bad[:12]}")
dataset = keep
assert dataset, "no chain survived the sequence check"
''')
md("## Cell 4 - Frozen ESM2-650M (Phase 306 block, verbatim)")
code(ESM650)
md("## Cell 5 - Frozen ProtT5-XL (Phase 306 block, verbatim)")
code(PROTT5)
md("## Cell 6 - Foldseek 3Di and frozen SaProt (Phase 306 block, verbatim)")
code(SAPROT)
md("## Cell 7 - Save, keyed the way Phase 324's embedding kernels are read")
code(r'''
KEYS = [f"{d.pdb_id}_{d.chain_id}" for d in dataset]
assert len(set(KEYS)) == len(KEYS)
for d in dataset:
    assert d.plm_emb.shape == (d.num_nodes, 1280) and d.plm2_emb.shape == (d.num_nodes, 1024) \
        and d.plm4_emb.shape == (d.num_nodes, 1280)
torch.save(dict(keys=KEYS, plm_emb=[d.plm_emb for d in dataset], plm2_emb=[d.plm2_emb for d in dataset],
                plm4_emb=[d.plm4_emb for d in dataset], a3di=[d.a3di for d in dataset], dropped=bad),
           WORK / "phase336c2_emb.pt")
print("saved phase336c2_emb.pt", len(KEYS), "chains |",
      f"residues without a 3Di token {sum(a.count('#') for a in (d.a3di for d in dataset))}")
''')
nb = {"cells": C, "metadata": {"kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
      "language_info": {"name": "python", "version": "3.11"}}, "nbformat": 4, "nbformat_minor": 5}
d = ROOT_OUT / SLUG
d.mkdir(parents=True, exist_ok=True)
o = d / "phase336c2_frozen_emb.ipynb"
o.write_text(json.dumps(nb, indent=1) + "\n")
meta = {"id": "blackpearls1/phase336c2-frozen-emb", "title": "Phase336c2 Frozen Emb", "code_file": o.name,
        "language": "python", "kernel_type": "notebook", "is_private": True,
        "enable_gpu": True, "enable_tpu": False, "enable_internet": True,
        "dataset_sources": [], "competition_sources": [],
        "kernel_sources": ["blackpearls1/phase336c-expansion-featurize"], "machine_shape": "NvidiaTeslaT4"}
(d / "kernel-metadata.json").write_text(json.dumps(meta, indent=2) + "\n")
print("wrote", o)
