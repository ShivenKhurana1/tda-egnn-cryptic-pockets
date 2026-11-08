#!/usr/bin/env python3
"""Phase 324 on CPU (the weekly GPU quota was used up). The Phase 324 notebook is split into three CPU kernels so each stays far inside
the 12-hour session limit: 324e1 computes the frozen ESM2-650M and SaProt embeddings (with the Foldseek 3Di tokens), 324e2 the ProtT5
embeddings (fp32, since half precision is a GPU-only path), and the training kernel (Phase 324 unchanged otherwise) loads both instead
of computing them. Every kernel runs the same preceding cells, so the chain order is identical; the training kernel asserts it.
On CPU the language models run in fp32 instead of fp16 and training is deterministic, so the seeds will not reproduce Phase 322e's
GPU run exactly; phase324_all_preds.pt is re-scored against 322e to show the difference is at seed-noise level.
usage: build_nb324cpu.py <output_root>"""
import json, subprocess, sys, tempfile
from pathlib import Path
ROOT_OUT = Path(sys.argv[1]).resolve()
HERE = Path(__file__).resolve().parent
tmp = Path(tempfile.mkdtemp())
subprocess.run([sys.executable, str(HERE / "build_nb324.py"), str(tmp)], check=True, capture_output=True)
base = json.load(open(tmp / "324" / "phase324_tool_weights.ipynb")); meta0 = json.load(open(tmp / "324" / "kernel-metadata.json"))
src = lambda c: c["source"] if isinstance(c["source"], str) else "".join(c["source"])
i10 = next(i for i, c in enumerate(base["cells"]) if "T5EncoderModel" in src(c))
t = src(base["cells"][i10])
def cut(s, a, b=None):
    assert s.count(a) == 1 and (b is None or s.count(b) == 1)
    j = s.index(a); return s[j:s.index(b)] if b else s[j:]
M650, MT5, MSAP, MEND = ("from transformers import AutoTokenizer, EsmModel", "from transformers import T5EncoderModel",
                         "# ---- Foldseek 3Di + SaProt ----", "for d in dataset: del d.a3di")
HEAD = t[:t.index(M650)]
B650, BT5, BSAP = cut(t, M650, MT5), cut(t, MT5, MSAP), cut(t, MSAP, MEND)
old = "torch_dtype=torch.float16)"; assert BT5.count(old) == 1
BT5 = BT5.replace(old, 'torch_dtype=torch.float16 if DEVICE.type == "cuda" else torch.float32)')
KEYS = 'KEYS = [(str(getattr(d, "split", "")), str(d.pdb_id), str(d.chain_id), str(getattr(d, "ext_key", "")), int(d.num_nodes)) for d in dataset]\n'
TIMING = 'print("threads", torch.get_num_threads(), "| device", DEVICE, flush=True)\n'

def notebook(cell10, title, keep_rest):
    nb = json.loads(json.dumps(base)); cells = nb["cells"]
    cells[0]["source"] = f"# {title}\n"
    cells[i10]["source"] = cell10
    if not keep_rest: nb["cells"] = cells[:i10 + 1]
    return nb

def write(slug, kid, ktitle, nb, sources):
    d = ROOT_OUT / slug; d.mkdir(parents=True, exist_ok=True)
    o = d / f"phase{slug}.ipynb"; o.write_text(json.dumps(nb, indent=1) + "\n")
    meta = dict(meta0, id=kid, title=ktitle, code_file=o.name, enable_gpu=False, kernel_sources=meta0["kernel_sources"] + sources)
    meta.pop("machine_shape", None)
    (d / "kernel-metadata.json").write_text(json.dumps(meta, indent=2) + "\n"); print("wrote", o)

e1 = HEAD + TIMING + B650 + "\n" + BSAP + "\n" + KEYS + \
     'torch.save(dict(keys=KEYS, plm_emb=[d.plm_emb for d in dataset], plm4_emb=[d.plm4_emb for d in dataset], a3di=[d.a3di for d in dataset]), WORK / "phase324e1_emb.pt")\n' \
     'print("saved phase324e1_emb.pt", len(KEYS), "chains")\n'
e2 = HEAD + TIMING + "from transformers import AutoTokenizer, EsmModel\nCHUNK = 1000\n" + BT5 + "\n" + KEYS + \
     'torch.save(dict(keys=KEYS, plm2_emb=[d.plm2_emb for d in dataset]), WORK / "phase324e2_emb.pt")\n' \
     'print("saved phase324e2_emb.pt", len(KEYS), "chains")\n'
tr = HEAD + TIMING + KEYS + r'''E1 = torch.load(locate("phase324e1_emb.pt"), map_location="cpu", weights_only=False)
E2 = torch.load(locate("phase324e2_emb.pt"), map_location="cpu", weights_only=False)
assert E1["keys"] == KEYS and E2["keys"] == KEYS, "chain order differs from the embedding kernels"
for j, d in enumerate(dataset):
    d.plm_emb, d.plm2_emb, d.plm4_emb = E1["plm_emb"][j], E2["plm2_emb"][j], E1["plm4_emb"][j]
    assert d.plm_emb.shape == (d.num_nodes, 1280) and d.plm2_emb.shape == (d.num_nodes, 1024) and d.plm4_emb.shape == (d.num_nodes, 1280)
print(f"loaded frozen embeddings for {len(dataset)} chains; residues without a 3Di token {sum(a.count('#') for a in E1['a3di'])}")
del E1, E2
'''
write("324e1", "blackpearls1/phase324e1-esm-saprot-emb", "Phase324e1 Esm Saprot Emb", notebook(e1, "Phase 324e1 - frozen ESM2-650M and SaProt embeddings on CPU", False), [])
write("324e2", "blackpearls1/phase324e2-prott5-emb", "Phase324e2 Prott5 Emb", notebook(e2, "Phase 324e2 - frozen ProtT5 embeddings on CPU (fp32)", False), [])
write("324cpu", "blackpearls1/phase324-tool-weights", "Phase324 Tool Weights",
      notebook(tr, "Phase 324 - final model weights, inference constants and a reference bundle for the public tool (CPU)", True),
      ["blackpearls1/phase324e1-esm-saprot-emb", "blackpearls1/phase324e2-prott5-emb"])
