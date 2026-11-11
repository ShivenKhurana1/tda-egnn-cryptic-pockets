#!/usr/bin/env python3
"""Phase 332c: Phase 332b on CPU (the weekly GPU quota was used up), split into four kernels so each stays far inside the 12-hour
session limit. Two changes to the 332b notebook, nothing about the experiment:
  1. The frozen embeddings are not recomputed. Cells 2, 4, 6 and 10 of this notebook are byte-identical to Phase 324's, so the
     ESM2-650M, ProtT5 and SaProt embeddings saved by the CPU kernels phase324e1-esm-saprot-emb and phase324e2-prott5-emb cover these
     chains; they are matched by (split, pdb id, chain id, ext key, residue count), and every chain must be found. Those were computed
     on CPU in fp32, as Phase 324's released weights were.
  2. The loop runs seed-major over a subset of seeds, so each kernel holds all three arms for its own seeds and every paired comparison
     stays inside one kernel and one machine (the reason Phase 298 put all arms in one kernel).
Kernels: 332c01 seeds 0-1, 332c23 seeds 2-3, 332c45 seeds 4-5, 332c67 seeds 6-7; 3 arms x 2 seeds x 4 folds = 24 fits each, about 5 h at
Phase 324's measured CPU rate (about 13 min per fit on 570 training chains). Each writes its own prediction file; analyze332.py merges
them. The pre-registered design of 332b is unchanged. usage: build_nb332cpu.py <output_root>"""
import json, subprocess, sys, tempfile
from pathlib import Path
ROOT_OUT = Path(sys.argv[1]).resolve()
HERE = Path(__file__).resolve().parent
tmp = Path(tempfile.mkdtemp())
subprocess.run([sys.executable, str(HERE / "build_nb332.py"), str(tmp)], check=True, capture_output=True)
base = json.load(open(tmp / "332b" / "phase332b_crypticweight_cv.ipynb"))
meta0 = json.load(open(tmp / "332b" / "kernel-metadata.json"))
src = lambda c: c["source"] if isinstance(c["source"], str) else "".join(c["source"])
cells = base["cells"]
i10 = next(i for i, c in enumerate(cells) if "T5EncoderModel" in src(c))
i16 = next(i for i, c in enumerate(cells) if "ARMS = [(" in src(c))
HEAD = src(cells[i10])[:src(cells[i10]).index("from transformers import AutoTokenizer, EsmModel")]   # seq_of + paths, no language models
LOAD = HEAD + r'''print("threads", torch.get_num_threads(), "| device", DEVICE, flush=True)
KEYS = [(str(getattr(d, "split", "")), str(d.pdb_id), str(d.chain_id), str(getattr(d, "ext_key", "")), int(d.num_nodes)) for d in dataset]
E1 = torch.load(locate("phase324e1_emb.pt"), map_location="cpu", weights_only=False)
E2 = torch.load(locate("phase324e2_emb.pt"), map_location="cpu", weights_only=False)
J1 = {k: j for j, k in enumerate(E1["keys"])}; J2 = {k: j for j, k in enumerate(E2["keys"])}
missing = [k for k in KEYS if k not in J1 or k not in J2]; assert not missing, missing[:5]
for d, k in zip(dataset, KEYS):
    d.plm_emb, d.plm2_emb, d.plm4_emb = E1["plm_emb"][J1[k]], E2["plm2_emb"][J2[k]], E1["plm4_emb"][J1[k]]
    assert d.plm_emb.shape == (d.num_nodes, 1280) and d.plm2_emb.shape == (d.num_nodes, 1024) and d.plm4_emb.shape == (d.num_nodes, 1280)
print(f"loaded frozen embeddings for {len(dataset)} chains from Phase 324's CPU kernels; "
      f"residues without a 3Di token {sum(E1['a3di'][J1[k]].count('#') for k in KEYS)}")
del E1, E2, J1, J2
'''
t = src(cells[i16])
old = """for name, dims, flags, ckf in ARMS:
    for seed in range(8):
        if time.time() - T0 > BUDGET: print(f"budget reached before {name} seed {seed}"); break"""
new = """for seed in SEEDS:
    for name, dims, flags, ckf in ARMS:
        if time.time() - T0 > BUDGET: print(f"budget reached before {name} seed {seed}"); break"""
assert t.count(old) == 1 and t.count('WORK / "phase332_cv_preds.pt"') == 1
t = t.replace(old, new)

for slug, seeds in (("332c01", [0, 1]), ("332c23", [2, 3]), ("332c45", [4, 5]), ("332c67", [6, 7])):
    nb = json.loads(json.dumps(base)); cs = nb["cells"]
    cs[0]["source"] = f"# Phase 332c - crypticity-weighted fine-tuning on CPU, seeds {seeds[0]}-{seeds[-1]} (Phase 332b design unchanged)\n"
    cs[i10]["source"] = LOAD
    cs[i16]["source"] = t.replace('WORK / "phase332_cv_preds.pt"', f'WORK / "phase{slug}_cv_preds.pt"').replace(
        "T0 = time.time();", f"SEEDS = {seeds}\nT0 = time.time();")
    d = ROOT_OUT / slug; d.mkdir(parents=True, exist_ok=True)
    o = d / f"phase{slug}_crypticweight.ipynb"; o.write_text(json.dumps(nb, indent=1) + "\n")
    meta = dict(meta0, id=f"blackpearls1/phase{slug}-crypticweight", title=f"Phase{slug} Crypticweight", code_file=o.name, enable_gpu=False,
                kernel_sources=meta0["kernel_sources"] + ["blackpearls1/phase324e1-esm-saprot-emb", "blackpearls1/phase324e2-prott5-emb"])
    meta.pop("machine_shape", None)
    (d / "kernel-metadata.json").write_text(json.dumps(meta, indent=2) + "\n"); print("wrote", o)
