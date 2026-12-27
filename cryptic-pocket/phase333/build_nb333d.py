#!/usr/bin/env python3
"""Phase 333d: the pre-registered inference step of stage 3 (CPU). No training and no tuning happens here: the eight fine-tuned stack3
state dicts released as the public tool (Kaggle dataset blackpearls1/cryptic-pocket-weights, Phase 324) are loaded and run over the
Phase 333a apo graphs, the Phase 333c1 ligand-free siblings and the Phase 333c2 AlphaFold models, which is the deployed inference of
Phase 322c. The architecture, the weight loading, the three frozen language-model branches and the Foldseek 3Di tokens all come from
the released package's own code (crypticpocket.model, crypticpocket.embed, crypticpocket.structure), attached from the same dataset, so
the prospective number is a number about the released artifact rather than a re-implementation of it. As in the tool, the branches are
computed once per chain from the apo sequence and its 3Di tokens and reused for every structure of that chain; only the dihedral and
topology columns change per structure, and non-apo structures are cast through fp16 as training kept them.
The kernel prints shapes and coverage only. It computes no metric: the first read of these predictions is analyze333.py, so that
anything after it is visibly POST HOC.
Output phase333d_prospective_preds.pt, in Phase 322e's record layout ("p" apo, "ps" siblings, "pa" AlphaFold), so
phase322/allavg_preds.py converts it and analyze333.py scores it. usage: build_nb333d.py <output_root>"""
import json, sys
from pathlib import Path
GPU = "--gpu" in sys.argv                                  # a separate kernel: the CPU run and its published numbers stay as they are
ROOT_OUT = Path([a for a in sys.argv[1:] if not a.startswith("--")][0]).resolve(); SLUG = "333dgpu" if GPU else "333d"
cells = []
md = lambda s: cells.append(dict(cell_type="markdown", metadata={}, source=s))
code = lambda s: cells.append(dict(cell_type="code", metadata={}, execution_count=None, outputs=[], source=s))

md("""# Phase 333d - deployed inference on the 65 prospective chains, released weights, CPU

The released stack3 weights and the released package's own inference code, run over the Phase 333a graphs with the Phase 333c
siblings and AlphaFold models. No training, no tuning, no metric: predictions only.
""")

md("## Cell 1 - Install")
code(r'''# sentencepiece 0.2.1 is the first release with a Python 3.13 wheel; 0.2.0 builds from source and fails, taking the
# whole install with it, so the ProtT5 tokeniser's dependency is installed on its own line and the imports are checked here.
!pip install -q sentencepiece==0.2.1
!pip install -q torch-geometric==2.6.1 biopython==1.85 gudhi==3.11.0 transformers==4.46.3
import Bio, gudhi, sentencepiece, torch_geometric, transformers
print("biopython", Bio.__version__, "| gudhi", gudhi.__version__, "| sentencepiece", sentencepiece.__version__,
      "| transformers", transformers.__version__)
''')

md("## Cell 2 - Inputs: the released tool (code and weights) and the three Phase 333 data kernels")
code(r'''
import gzip, json, os, sys, time, warnings
from pathlib import Path
import numpy as np, torch
warnings.filterwarnings("ignore")
torch.set_num_threads(os.cpu_count() or 4)
WORK = Path("/kaggle/working"); CACHE = Path("/kaggle/working/cache"); CACHE.mkdir(parents=True, exist_ok=True)
IN = Path("/kaggle/input")

def locate(f):
    c = sorted(IN.rglob(f))
    if not c: raise FileNotFoundError(f)
    return max(c, key=lambda p: p.stat().st_size)

WDIR = locate("tool_assets.json").parent                      # the released weights directory
CODE = next(p.parent.parent for p in IN.rglob("crypticpocket/model.py"))
sys.path.insert(0, str(CODE))
from crypticpocket import embed, fetch, structure, weights as wmod
from crypticpocket.model import load_seed
A = wmod.load_assets(WDIR)
N_PRE, TOPO_DIM, SIDE_DIM = int(A["n_pre"]), int(A["topo_dim"]), int(A["side_dim"])
SEEDS = sorted(int(p.name[11:-3]) for p in WDIR.glob("stack3_seed*.pt"))
assert SEEDS == list(range(8)), SEEDS
print("weights", WDIR, "| code", CODE, "| seeds", SEEDS)
print(f"n_pre {N_PRE}, topology {TOPO_DIM}, side {SIDE_DIM}, plms {A['plms']}")

G = torch.load(locate("phase333a_prospective_graphs.pt"), map_location="cpu", weights_only=False)["dataset"]
MAN = {m["key"]: m for m in json.load(open(locate("phase333a_manifest.json")))}
SIB = torch.load(locate("phase333c_siblings.pt"), map_location="cpu", weights_only=False)["siblings"]
AF = torch.load(locate("phase333c_afdb.pt"), map_location="cpu", weights_only=False)["siblings"]
sib_key = lambda d: f"{str(d.pdb_id).lower()}_{d.chain_id}"
n_s = sum(len(SIB.get(sib_key(d), [])) for d in G); n_a = sum(len(AF.get(sib_key(d), [])) for d in G)
print(f"chains {len(G)} | siblings {n_s} for {sum(bool(SIB.get(sib_key(d))) for d in G)} chains | "
      f"AlphaFold models {n_a} for {sum(bool(AF.get(sib_key(d))) for d in G)} chains | "
      f"apo only {sum(not SIB.get(sib_key(d)) and not AF.get(sib_key(d)) for d in G)}")
assert len(G) == len(MAN) == 65
for d in G:
    assert d.x.size(1) == N_PRE + SIDE_DIM, (d.cb_key, d.x.shape)
    for s in list(SIB.get(sib_key(d), [])) + list(AF.get(sib_key(d), [])):
        assert s["pos"].shape[0] == d.x.size(0) and s["topo"].shape[1] == TOPO_DIM and s["dih"].shape[1] == 6, d.cb_key
''')

md("## Cell 3 - Apo structures: residue numbers for the analysis and the 3Di tokens for SaProt")
code(r'''
t0 = time.time()
from crypticpocket.structure import AA_ALPHABET          # the released alphabet, which is the training one
onehot_seq = lambda d: "".join(AA_ALPHABET[j] for j in d.x[:, :21].argmax(1).tolist())
FS = embed.find_foldseek(None, CACHE)
print("foldseek:", FS)
assert FS, "Foldseek is required for the SaProt branch; the released tool warns and degrades, this kernel does not"
APO = {}
for d in G:
    pid, cid = str(d.pdb_id).lower(), str(d.chain_id)
    p = fetch.fetch_entry(pid, CACHE); assert p is not None, pid
    a = structure.chain_parse(p, cid)
    assert a["seq"] == onehot_seq(d), (d.cb_key, len(a["seq"]), d.num_nodes)
    tdi = embed.three_di(p, cid, a["seq"], FS)
    APO[d.cb_key] = dict(seq=a["seq"], resnums=[i["resnum"] for i in a["ids"]], tdi="".join(tdi))
    site = set(MAN[d.cb_key]["site_residues"])
    assert int(d.y.sum()) == sum(1 for r in APO[d.cb_key]["resnums"] if r in site), d.cb_key
miss = sum(v["tdi"].count("#") for v in APO.values())
print(f"apo chains parsed {len(APO)}/65; residues without a 3Di token {miss}/{sum(len(v['seq']) for v in APO.values())} [{(time.time()-t0)/60:.1f}m]")
''')

md("""## Cell 4 - The three frozen branches, from the apo sequence, as the released tool computes them

The released `embed` functions load, use and free a language model per call, which suits a tool run on one protein. Here each model
is loaded once and looped over the 65 chains, with the released chunking, tokenisation and output slicing. The first chain is then
recomputed through the released functions themselves and the two are required to agree exactly, so the loop is held to the tool's
own result rather than trusted.
""")
code(r'''
t0 = time.time(); DEV = torch.device("cuda" if torch.cuda.is_available() else "cpu"); P = A["plms"]
print("device", DEV, "| the frozen branches and ESM2-3B run in fp16 on a GPU and fp32 on CPU, as the released tool does")
from transformers import AutoTokenizer, EsmModel, T5EncoderModel, T5Tokenizer
SEQ = {d.cb_key: APO[d.cb_key]["seq"] for d in G}
SA = {d.cb_key: "".join(a + b for a, b in zip(APO[d.cb_key]["seq"], APO[d.cb_key]["tdi"])) for d in G}

def esm_like(name, strings, slice_two):      # ESM2-650M and SaProt: embed.esm650 / embed.saprot with the model kept loaded
    HF_REV = dict([("facebook/esm2_t33_650M_UR50D", "08e4846e537177426273712802403f7ba8261b6c"), ("facebook/esm2_t36_3B_UR50D", "476b639933c8baad5ad09a60ac1a87f987b656fc"), ("westlake-repl/SaProt_650M_PDB", "6f7468fdd0cdffe7e780bd4f57fa291df6b01867"), ("Rostlab/prot_t5_xl_half_uniref50-enc", "94a6abc029ae13029317b140b7424e012bf8dfbf"), ("Rostlab/ProstT5", "d7d097d5bf9a993ab8f68488b4681d6ca70db9e5"), ("ElnaggarLab/ankh-large", "74b371dbfa3ee0a05d32ae74df0c2e0b82d6b9a6")])   # Phase 407: HuggingFace repositories are mutable; pin the commit, not the branch
    tok = AutoTokenizer.from_pretrained(name, revision=HF_REV[name]); m = EsmModel.from_pretrained(name, revision=HF_REV[name], add_pooling_layer=False).to(DEV).eval()
    res = {}
    with torch.no_grad():
        for i, (k, s_) in enumerate(strings.items(), 1):
            n_ = len(s_) // 2 if slice_two else len(s_)
            outs = []
            for a, b in embed._chunks(n_):
                part = s_[2 * a:2 * b] if slice_two else s_[a:b]
                ids = tok(part, return_tensors="pt").to(DEV)
                assert ids["input_ids"].shape[1] == (len(part) // 2 if slice_two else len(part)) + 2
                assert tok.unk_token_id not in ids["input_ids"][0].tolist()
                with torch.autocast("cuda", dtype=torch.float16, enabled=DEV.type == "cuda"):   # embed.py's own wrapper
                    outs.append(m(**ids).last_hidden_state[0, 1:-1].float())
            res[k] = torch.cat(outs).half().cpu()
            if i % 20 == 0 or i == len(strings): print(f"  {name.split('/')[-1]} {i}/{len(strings)} [{(time.time()-t0)/60:.1f}m]", flush=True)
    del m; return res

def t5_all(name, strings):                   # ProtT5: embed.prott5 with the model kept loaded
    HF_REV = dict([("facebook/esm2_t33_650M_UR50D", "08e4846e537177426273712802403f7ba8261b6c"), ("facebook/esm2_t36_3B_UR50D", "476b639933c8baad5ad09a60ac1a87f987b656fc"), ("westlake-repl/SaProt_650M_PDB", "6f7468fdd0cdffe7e780bd4f57fa291df6b01867"), ("Rostlab/prot_t5_xl_half_uniref50-enc", "94a6abc029ae13029317b140b7424e012bf8dfbf"), ("Rostlab/ProstT5", "d7d097d5bf9a993ab8f68488b4681d6ca70db9e5"), ("ElnaggarLab/ankh-large", "74b371dbfa3ee0a05d32ae74df0c2e0b82d6b9a6")])   # Phase 407: HuggingFace repositories are mutable; pin the commit, not the branch
    tok = T5Tokenizer.from_pretrained(name, revision=HF_REV[name], do_lower_case=False)
    m = T5EncoderModel.from_pretrained(name, revision=HF_REV[name], torch_dtype=torch.float16 if DEV.type == "cuda" else torch.float32).to(DEV).eval()
                                                   # embed.prott5 takes fp16 on a GPU and fp32 on CPU; match it or the check below fails
    res = {}
    with torch.no_grad():
        for i, (k, s_) in enumerate(strings.items(), 1):
            outs = []
            for a, b in embed._chunks(len(s_)):
                part = s_[a:b]
                ids = tok(" ".join(part), return_tensors="pt").to(DEV)
                assert ids["input_ids"].shape[1] == len(part) + 1
                outs.append(m(**ids).last_hidden_state[0, :len(part)].float())
            res[k] = torch.cat(outs).half().cpu()
            if i % 20 == 0 or i == len(strings): print(f"  prott5 {i}/{len(strings)} [{(time.time()-t0)/60:.1f}m]", flush=True)
    del m; return res

E650 = esm_like(P["esm650"], SEQ, False)
ET5 = t5_all(P["prott5"], SEQ)
ESAP = esm_like(P["saprot"], SA, True)
EMB = {k: (E650[k], ET5[k], ESAP[k]) for k in SEQ}
a = A["model"]
for k, (e1, e2, e4) in EMB.items():
    assert e1.shape[1] == a["plm_dim"] and e2.shape[1] == a["plm2_dim"] and e4.shape[1] == a["plm4_dim"], k
    assert e1.shape[0] == e2.shape[0] == e4.shape[0] == len(SEQ[k]), k
print(f"frozen branches for {len(EMB)} chains in {(time.time()-t0)/60:.1f} min")

k0 = G[0].cb_key                             # held to the released functions on one chain
ref = (embed.esm650(SEQ[k0], P["esm650"], DEV), embed.prott5(SEQ[k0], P["prott5"], DEV), embed.saprot(SA[k0], P["saprot"], DEV))
for nm, got, want in zip(("esm650", "prott5", "saprot"), EMB[k0], ref):
    dmax = (got.float() - want.float()).abs().max().item()
    print(f"  {nm}: max |loop - released| {dmax:.3e}")
    assert dmax == 0.0, (nm, dmax)
print("the loop reproduces the released embedding functions exactly")
''')

md("## Cell 5 - Eight seeds over apo, siblings and AlphaFold models; predictions only")
code(r'''
t0 = time.time()
def with_structure(d, s):
    x = d.x.clone(); x[:, 21:27] = s["dih"].float(); x[:, N_PRE:N_PRE + TOPO_DIM] = s["topo"].float()
    return x, s["pos"].float(), s["edge_index"], s["edge_attr"].float()

out = {s: {} for s in SEEDS}
for s in SEEDS:
    m = load_seed(WDIR / f"stack3_seed{s}.pt", A, DEV)
    with torch.no_grad():
        for d in G:
            e1, e2, e4 = EMB[d.cb_key]
            e1, e2, e4 = e1.to(DEV), e2.to(DEV), e4.to(DEV)
            lg, _ = m(d.x.to(DEV), d.pos.to(DEV), d.edge_index.to(DEV), d.edge_attr.to(DEV), e1, e2, e4)
            p = torch.sigmoid(lg).cpu().numpy().astype(np.float32)
            def others(recs):
                ps = []
                for r in recs:
                    x, pos, ei, ea = with_structure(d, r)
                    l2, _ = m(x.to(DEV), pos.to(DEV), ei.to(DEV), ea.to(DEV), e1, e2, e4)
                    ps.append(torch.sigmoid(l2).cpu().numpy())
                return np.stack(ps).astype(np.float16) if ps else np.zeros((0, d.num_nodes), np.float16)
            out[s][d.cb_key] = dict(p=p, y=d.y.numpy().astype(np.int8), resnums=APO[d.cb_key]["resnums"],
                                    ps=others(SIB.get(sib_key(d), [])), pa=others(AF.get(sib_key(d), [])))
    del m
    print(f"  seed {s} done [{(time.time()-t0)/60:.1f}m]", flush=True)
D = dict(stack3=dict(seeds={s: {"prospective": out[s]} for s in SEEDS}))
D["source"] = "Phase 333d: released stack3 weights (Phase 324 / Kaggle blackpearls1/cryptic-pocket-weights) and the released package code"
D["protocol"] = "Phase 322c deployed inference: mean over the apo chain, its ligand-free PDB siblings and its AlphaFold DB model, then over 8 seeds"
torch.save(D, WORK / "phase333d_prospective_preds.pt")
r0 = out[0][G[0].cb_key]
print(f"saved phase333d_prospective_preds.pt | seeds {len(SEEDS)}, chains {len(out[0])}, "
      f"example {G[0].cb_key}: p {r0['p'].shape}, ps {r0['ps'].shape}, pa {r0['pa'].shape}")
print("no metric is computed in this kernel; analyze333.py is the first read of these predictions")
''')

nb = dict(cells=cells, metadata=dict(kernelspec=dict(display_name="Python 3", language="python", name="python3"),
                                     language_info=dict(name="python")), nbformat=4, nbformat_minor=5)
d = ROOT_OUT / SLUG; d.mkdir(parents=True, exist_ok=True)
o = d / "phase333d_inference.ipynb"; o.write_text(json.dumps(nb, indent=1) + "\n")
meta = dict(id="blackpearls1/phase333d-prospective-inference" + ("-gpu" if GPU else ""),
            title="Phase333d Prospective Inference" + (" Gpu" if GPU else ""), code_file=o.name,
            language="python", kernel_type="notebook", is_private=True, enable_gpu=GPU, enable_internet=True,
            dataset_sources=["blackpearls1/cryptic-pocket-weights"], competition_sources=[],
            kernel_sources=["blackpearls1/phase333a-prospective-featurize" + ("-gpu" if GPU else ""),
                            "blackpearls1/phase333c1-prospective-siblings", "blackpearls1/phase333c2-prospective-afdb"])
if GPU: meta["machine_shape"] = "NvidiaTeslaT4"
(d / "kernel-metadata.json").write_text(json.dumps(meta, indent=2) + "\n"); print("wrote", o)
