#!/usr/bin/env python3
"""Phase 333a: featurize the 65 strictly cryptic prospective chains mined in Phase 333 stage 2 (final333_strict.json) into this project's
exact node format (21 one-hot + 6 dihedral + 2560 ESM2-3B + 34 topology + 17 zeroed geometry columns), splicing Phase 48's featurizer
verbatim, as Phase 277b did for the cryptic-site benchmark. Labels are unmasked binary: the manifest's apo-chain site residues are
positive (author residue numbers), everything else in the chain is negative.
Screen 1 of the Phase 333 stage 3 pre-registration (prereg333.md) is applied here and nowhere else: the chain parses, is 30 to 1500
residues, and at least 3 and at least 80% of its manifest site residues are present in the parsed chain. The stage 2 labelling kept any
residue with a non-hydrogen atom while this featurizer requires an alpha carbon, so a few site residues can be absent; the rule bounds
that loss. Nothing here looks at a model.
Kaggle's image is Python 3.13, where gudhi 3.10.1 and biopython 1.84 have no wheel, so the nearest versions that do are used
(gudhi 3.11.0, biopython 1.85); Phase 333a0 checks that they reproduce the stored Phase 48 topology and dihedral columns and must pass
before this kernel runs.
CPU kernel: the weekly GPU quota was spent, so ESM2-3B runs on CPU in fp32 instead of fp16 on a T4. The stored features are rounded to
fp16 and widened again, matching how Phase 48 stored fp16 activations, and the notebook re-embeds five CryptoBench chains and prints the
difference against the fp16 GPU columns held in the Phase 48 blob, so the size of the deviation is measured rather than assumed.
Output phase333a_prospective_graphs.pt and phase333a_manifest.json.
usage: build_nb333a.py <output_root>"""
import json, sys
from pathlib import Path
GPU = "--gpu" in sys.argv                                  # a separate kernel: the CPU run and its published numbers stay as they are
ROOT_OUT = Path([a for a in sys.argv[1:] if not a.startswith("--")][0]).resolve(); SLUG = "333agpu" if GPU else "333a"
HERE = Path(__file__).resolve().parent
CP = HERE.parent
cand = [p for p in CP.parent.rglob("phase48_cryptobench_ingestion_esm3b.ipynb")]
assert cand, "phase48 ingestion notebook not found"
nb48 = json.load(open(max(cand, key=lambda p: p.stat().st_size)))
s48 = lambda i: "".join(nb48["cells"][i]["source"])
assert "topo_for_chain" in s48(10) and "dihedrals_for" in s48(14) and "esm2_t36_3B" in s48(16)

M = json.load(open(HERE / "final333_strict.json"))
assert len(M) == 65 and all(m["strict_cryptic"] for m in M)
KEEP = ("accession", "apo", "apo_chain", "holo", "holo_chain", "ligand", "ligand_mw", "ambiguous_ligand", "apo_date", "holo_date",
        "apo_res", "identity", "n_site_residues", "site_residues", "apo_mean_p")
ENTRIES = [{k: m[k] for k in KEEP} for m in M]

C = []
md = lambda s: C.append({"cell_type": "markdown", "metadata": {}, "source": s.strip("\n")})
code = lambda s: C.append({"cell_type": "code", "execution_count": None, "metadata": {}, "outputs": [], "source": s.strip("\n")})

md('''
# Phase 333a - featurize the 65 strictly cryptic prospective chains (holo structures released 2024-05-15 to 2026-10-28)

Mined in Phase 333 stage 2 from 731 homology-clean candidate accessions. Site labels are apo-chain residues within 4.5 A heavy-atom
distance of the holo ligand, a cutoff recovered by fitting against CryptoBench's own published selections (88% exact reproduction).
Strict crypticity is the apo half of the Phase 325 rule: apo site mean P2Rank probability below the Phase 327b threshold 0.06255.
Same node format as every graph in this project, Phase 48's featurizer verbatim, training-time topology mu/sd/keep-mask reused.
No model is involved in this notebook. Screen 1 of prereg333.md is applied here.
''')
md("## Cell 1 - Install")
code("!pip install -q torch-geometric==2.6.1 gudhi==3.11.0 biopython==1.85 transformers==4.46.3")
md("## Cell 2 - The frozen 65-chain manifest, and the apo structures from RCSB")
code("ENTRIES_JSON = %s" % repr(json.dumps(ENTRIES)))
code(r'''
import gzip, json, os, time, urllib.request, urllib.error, warnings
from pathlib import Path
import numpy as np
import torch
import gudhi
from scipy.spatial import cKDTree
from joblib import Parallel, delayed
warnings.filterwarnings("ignore")

WORK = Path("/kaggle/working"); RAW = Path("/tmp/p333_raw"); RAW.mkdir(parents=True, exist_ok=True)
GPU_OK = False
if torch.cuda.is_available():
    try:
        _p = torch.randn(256, 256, device="cuda"); (_p @ _p).sum().item(); torch.cuda.synchronize(); GPU_OK = True
        print(f"GPU: {torch.cuda.get_device_name(0)} (probe PASS)")
    except RuntimeError as e: print("GPU unusable:", e)
DEVICE = torch.device("cuda" if GPU_OK else "cpu")

def locate(f):
    c = []
    for r in (Path("/kaggle/input"), Path("/kaggle/working"), Path(".")):
        if r.exists(): c.extend(r.rglob(f))
    if not c: raise FileNotFoundError(f)
    return max(c, key=lambda p: p.stat().st_size)

entries = json.loads(ENTRIES_JSON)
assert len(entries) == 65 and len({(e["apo"], e["apo_chain"]) for e in entries}) == 65
print(f"prospective chains: {len(entries)} in {len({e['apo'] for e in entries})} apo entries")
print(f"holo release dates {min(e['holo_date'] for e in entries)} .. {max(e['holo_date'] for e in entries)} "
      f"(CryptoBench's newest entry: 2024-05-08)")
print(f"unambiguous ligand {sum(not e['ambiguous_ligand'] for e in entries)}, flagged {sum(e['ambiguous_ligand'] for e in entries)}")

def fetch(pid):
    for ext in ("cif", "pdb"):
        p = RAW / f"{pid}.{ext}.gz"
        if p.exists() and p.stat().st_size > 500: return pid, p
    for ext in ("cif", "pdb"):
        try:
            with urllib.request.urlopen(f"https://files.rcsb.org/download/{pid}.{ext}.gz", timeout=60) as r: b = r.read()
            if len(b) > 500:
                p = RAW / f"{pid}.{ext}.gz"; p.write_bytes(b); return pid, p
        except Exception: continue
    return pid, None

need = sorted({e["apo"] for e in entries})
res = Parallel(n_jobs=16, backend="threading")(delayed(fetch)(p) for p in need)
paths = {p: f for p, f in res if f}
print(f"fetched {len(paths)}/{len(need)} apo structures")
assert len(paths) == len(need), sorted(set(need) - set(paths))
''')
md("## Cell 3 - Parse the apo chains, transfer the site labels by author residue number (pre-registered screen 1)")
code(r'''
AA3_TO_1 = {"ALA":"A","ARG":"R","ASN":"N","ASP":"D","CYS":"C","GLN":"Q","GLU":"E","GLY":"G",
            "HIS":"H","ILE":"I","LEU":"L","LYS":"K","MET":"M","PHE":"F","PRO":"P","SER":"S",
            "THR":"T","TRP":"W","TYR":"Y","VAL":"V","MSE":"M"}
from Bio.PDB import MMCIFParser, PDBParser, PPBuilder
MIN_RES, MAX_RES = 30, 1500
MIN_SITE, MIN_SITE_FRAC = 3, 0.8          # prereg333.md screen 1

def parse_entry(e):
    pid, cid = e["apo"], e["apo_chain"]
    path = paths.get(pid)
    if path is None: return None, "not_fetched"
    try:
        parser = MMCIFParser(QUIET=True) if ".cif" in path.name else PDBParser(QUIET=True, PERMISSIVE=True)
        with gzip.open(path, "rt") as fh: model = next(parser.get_structure(pid, fh).get_models())
        ch = model[cid]
    except Exception as ex: return None, f"parse_error:{type(ex).__name__}"
    residues = [r for r in ch if r.get_resname().strip().upper() in AA3_TO_1 and "CA" in r]
    if not (MIN_RES <= len(residues) <= MAX_RES): return None, f"size:{len(residues)}"
    seq, ca, per_res, resnums = [], [], [], []
    for r in residues:
        seq.append(AA3_TO_1.get(r.get_resname().strip().upper(), "X"))
        ca.append(r["CA"].coord)
        atoms = [a.coord for a in r.get_unpacked_list() if a.element not in ("H", "D")]
        per_res.append(np.asarray(atoms, dtype=np.float32).reshape(-1, 3))
        resnums.append(r.id[1])                      # author residue number; the stage 2 manifest stores the same integers
    site = set(e["site_residues"])
    y = np.array([1.0 if rn in site else 0.0 for rn in resnums], dtype=np.float32)
    n_found = int(y.sum())
    if n_found < MIN_SITE or n_found < MIN_SITE_FRAC * len(site): return None, f"site_match:{n_found}/{len(site)}"
    return dict(pdb_id=pid, chain_id=cid, seq="".join(seq), ca=np.asarray(ca, np.float32), per_res=per_res, y=y,
                n_site_expected=len(site), n_site_found=n_found, entry=e), "ok"

parsed = [parse_entry(e) for e in entries]
records = [r for r, msg in parsed if r is not None]
fails = [(entries[i]["apo"], entries[i]["apo_chain"], msg) for i, (r, msg) in enumerate(parsed) if r is None]
print(f"usable chains: {len(records)}/{len(entries)}; failures: {len(fails)}")
for f in fails: print("  FAIL", f)
partial = [(r["pdb_id"] + "_" + r["chain_id"], r["n_site_found"], r["n_site_expected"]) for r in records
           if r["n_site_found"] < r["n_site_expected"]]
print(f"chains with a partially transferred site: {len(partial)}", partial[:15])
n_res = sum(len(r["y"]) for r in records); n_pos = sum(int(r["y"].sum()) for r in records)
print(f"residues {n_res:,} | cryptic-site residues {n_pos:,} ({100*n_pos/max(n_res,1):.2f}%)")
print(f"PRE-REGISTERED PIPELINE GUARD: {len(records)} of 65 chains survive screen 1 "
      f"({'PASS' if len(records) >= 59 else 'FAIL, no accuracy number may be claimed'})")
''')
md("## Cell 4 - Topology (Phase 48 verbatim), reusing the ORIGINAL blob's mu/sd/keep-mask")
code(s48(10))
code(r'''
t0 = time.time()
topo_all = Parallel(n_jobs=os.cpu_count() or 2, verbose=1)(delayed(topo_for_chain)(r["ca"], r["per_res"]) for r in records)
print(f"topology computed for {len(records)} chains in {(time.time()-t0)/60:.1f} min")

blob48 = torch.load(locate("phase48_cryptobench_graphs_esm3b.pt"), map_location="cpu", weights_only=False)
tr_names, tr_mu, tr_sd = blob48["topo_names"], blob48["topo_mean"], blob48["topo_std"]
name_to_col = {n: i for i, n in enumerate(TOPO_NAMES)}
keep_idx = [name_to_col[n] for n in tr_names]
assert len(keep_idx) == len(tr_names) == tr_mu.shape[0]
N_PRE = int(blob48["n_pre_topo"]); AA_FROM_BLOB = blob48["aa_alphabet"]
GEOM_PAD_DIM = 17   # the model's "full" arm was trained with a 34+17=51-wide side channel; geometry is always zeroed for this arm
# five CryptoBench chains kept as fp16-GPU reference features, for the ESM fidelity check in cell 6b (blob dropped right after)
ref_src = [d for d in blob48["dataset"] if 100 <= int(d.num_nodes) <= 300][:5]
REF = [("".join(AA_FROM_BLOB[k] for k in d.x[:, :21].argmax(1).tolist()), d.x[:, 21 + 6:N_PRE].clone()) for d in ref_src]
assert all(r[1].shape[1] == 2560 for r in REF), [r[1].shape for r in REF]
del blob48, ref_src
print(f"reusing training-time topology stats: {len(keep_idx)} columns, N_PRE={N_PRE}; "
      f"ESM fidelity reference chains {[len(r[0]) for r in REF]}")
for r, t in zip(records, topo_all):
    r["topo_z"] = torch.from_numpy(((t[:, keep_idx] - tr_mu) / tr_sd).astype(np.float32))
''')
md("## Cell 5 - Backbone dihedrals (Phase 48, verbatim)")
code(s48(14))
md("## Cell 6 - ESM2-3B embeddings (Phase 48, with the CPU path made explicit)")
e16 = s48(16)
# Phase 407: the spliced Phase 48 cell loads twice -- the tokenizer first, then the model. Only the model
# line was ever replaced, so the tokenizer stayed unpinned and HF_REV landed after it. HF_REV is defined
# at the tokenizer line because that is the first load in the cell, so both loads sit in its scope.
e16 = e16.replace("tok = AutoTokenizer.from_pretrained(ESM_NAME)",
                  'HF_REV = dict([("facebook/esm2_t33_650M_UR50D", "08e4846e537177426273712802403f7ba8261b6c"), ("facebook/esm2_t36_3B_UR50D", "476b639933c8baad5ad09a60ac1a87f987b656fc"), ("westlake-repl/SaProt_650M_PDB", "6f7468fdd0cdffe7e780bd4f57fa291df6b01867"), ("Rostlab/prot_t5_xl_half_uniref50-enc", "94a6abc029ae13029317b140b7424e012bf8dfbf"), ("Rostlab/ProstT5", "d7d097d5bf9a993ab8f68488b4681d6ca70db9e5"), ("ElnaggarLab/ankh-large", "74b371dbfa3ee0a05d32ae74df0c2e0b82d6b9a6")])   # Phase 407: HuggingFace repositories are mutable; pin the commit, not the branch\n'
                  "tok = AutoTokenizer.from_pretrained(ESM_NAME, revision=HF_REV[ESM_NAME])")
assert "from_pretrained(ESM_NAME, revision=HF_REV[ESM_NAME])" in e16, "Phase 48 tokenizer line no longer matches"
e16 = e16.replace("esm = AutoModel.from_pretrained(ESM_NAME).half().to(DEVICE).eval()   # fp16: inference-only, no grads needed",
                  'ESM_DTYPE = torch.float16 if DEVICE.type == "cuda" else torch.float32   # fp16 matmul is not usable on CPU\n'
                  "try: esm = AutoModel.from_pretrained(ESM_NAME, revision=HF_REV[ESM_NAME], torch_dtype=ESM_DTYPE, low_cpu_mem_usage=True).to(DEVICE).eval()\n"
                  'except Exception as _e:\n'
                  '    print("low_cpu_mem_usage unavailable:", _e); esm = AutoModel.from_pretrained(ESM_NAME, revision=HF_REV[ESM_NAME], torch_dtype=ESM_DTYPE).to(DEVICE).eval()')
assert "ESM_DTYPE" in e16
e16 = e16.replace("del esm; torch.cuda.empty_cache()",
                  "# Phase 48 stored fp16 activations widened to fp32; match that storage precision on either device\n"
                  "esm_feats = [e.half().float() for e in esm_feats]")
assert "del esm;" not in e16
code(e16)
md("## Cell 6b - how far the CPU fp32 embeddings sit from the fp16 GPU columns the model was trained on")
code(r"""
rows = []
for seq, ref in REF:
    e = embed_batch([seq])[0].half().float()
    assert e.shape == ref.shape, (e.shape, ref.shape)
    d_ = (e - ref).abs()
    rows.append((len(seq), float(d_.max()), float(d_.mean()), float(ref.abs().mean()),
                 float(np.corrcoef(e.flatten().numpy(), ref.flatten().numpy())[0, 1])))
print(f"ESM2-3B fidelity against the Phase 48 fp16 GPU features, {len(rows)} CryptoBench chains:")
for n, mx, mn, scale, r_ in rows:
    print(f"  {n:4d} aa | max abs diff {mx:.4f} | mean abs diff {mn:.5f} | feature scale {scale:.4f} "
          f"({100*mn/scale:.2f}% of scale) | correlation {r_:.6f}")
print(f"worst chain: max {max(r[1] for r in rows):.4f}, mean {max(r[2] for r in rows):.5f}, "
      f"lowest correlation {min(r[4] for r in rows):.6f}")
del esm
if DEVICE.type == "cuda": torch.cuda.empty_cache()
""")
md("## Cell 7 - Assemble the graphs in the exact training schema; save graphs and manifest")
code(r'''
AA_ALPHABET = "ACDEFGHIKLMNPQRSTVWYX"
AA_TO_IDX = {a: i for i, a in enumerate(AA_ALPHABET)}
assert "".join(AA_FROM_BLOB) == AA_ALPHABET, AA_FROM_BLOB

def radius_graph_capped(pos, r, max_neighbors=32):
    n = pos.size(0); pos = pos - pos.mean(dim=0, keepdim=True)
    dist = torch.cdist(pos, pos).clone(); dist.fill_diagonal_(float("inf"))
    mask = dist <= r
    if max_neighbors is not None and max_neighbors < n:
        _, knn = torch.topk(dist, max_neighbors, dim=1, largest=False)
        keep_ = torch.zeros_like(mask); keep_.scatter_(1, knn, True); mask &= keep_
    mask = mask | mask.t(); tgt, src = mask.nonzero(as_tuple=True)
    return torch.stack([src, tgt], dim=0).long()

from torch_geometric.data import Data
dataset, n_dropped, drops = [], 0, []
for i, r in enumerate(records):
    key = f"{r['pdb_id']}_{r['chain_id']}"
    if dihed[i] is None or esm_feats[i] is None or dihed[i].shape[0] != len(r["ca"]) or esm_feats[i].shape[0] != len(r["ca"]):
        n_dropped += 1; drops.append((key, "dihedral/esm length")); continue
    n = len(r["ca"])
    onehot = torch.zeros(n, len(AA_ALPHABET))
    onehot[torch.arange(n), torch.tensor([AA_TO_IDX.get(c, 20) for c in r["seq"]])] = 1.0
    geom_zeros = torch.zeros(n, GEOM_PAD_DIM)
    x = torch.cat([onehot, dihed[i], esm_feats[i], r["topo_z"], geom_zeros], dim=1)
    assert x.shape[1] == N_PRE + len(keep_idx) + GEOM_PAD_DIM, (x.shape, N_PRE, len(keep_idx), GEOM_PAD_DIM)
    pos = torch.from_numpy(r["ca"]); pos = pos - pos.mean(0, keepdim=True)
    ei = radius_graph_capped(pos, 8.0, 32)
    d_ = (pos[ei[0]] - pos[ei[1]]).norm(dim=1, keepdim=True); sep = (ei[0] - ei[1]).abs().float().unsqueeze(1)
    y_np = r["y"].astype(bool)
    if not y_np.any(): n_dropped += 1; drops.append((key, "no positive")); continue
    if y_np.all(): n_dropped += 1; drops.append((key, "no negative")); continue
    true_center = torch.from_numpy(r["ca"][y_np].mean(0) - r["ca"].mean(0)).float()
    e = r["entry"]
    d = Data(x=x, pos=pos, edge_index=ei, edge_attr=torch.cat([d_, torch.log1p(sep)], 1), y=torch.from_numpy(r["y"]))
    d.eval_mask = torch.ones(n, dtype=torch.bool); d.true_center = true_center
    d.pdb_id, d.chain_id, d.num_nodes = r["pdb_id"], r["chain_id"], n
    # cb_key / uniprot / cluster95 keep the names the Phase 321e and 322d sibling and AlphaFold steps already read for a prospective set.
    # cluster95 is the UniProt accession here: the set is one chain per accession and was screened at 30% identity in stage 1.
    d.cb_key, d.uniprot, d.cluster95, d.accession = key, e["accession"], e["accession"], e["accession"]
    assert torch.isfinite(d.x).all()
    dataset.append(d)
print(f"built {len(dataset)} graphs ({n_dropped} dropped: {drops})")
n_res = sum(d.num_nodes for d in dataset); n_pos = sum(int(d.y.sum()) for d in dataset)
print(f"residues {n_res} | positives {n_pos} ({100*n_pos/max(n_res,1):.2f}%)")
print(f"site size: median {int(np.median([int(d.y.sum()) for d in dataset]))}, min {min(int(d.y.sum()) for d in dataset)}, "
      f"max {max(int(d.y.sum()) for d in dataset)}")

E = {f"{e['apo']}_{e['apo_chain']}": e for e in entries}
REC = {f"{r['pdb_id']}_{r['chain_id']}": r for r in records}
man = []
for d in dataset:
    e = E[d.cb_key]; r = REC[d.cb_key]
    man.append(dict(key=d.cb_key, pdb_id=d.pdb_id, chain=d.chain_id, accession=e["accession"], cluster95=e["accession"],
                    uniprot=e["accession"], n=int(d.num_nodes), pos=int(d.y.sum()), site_residues=e["site_residues"],
                    n_site_expected=r["n_site_expected"], n_site_found=r["n_site_found"], holo=e["holo"], holo_chain=e["holo_chain"],
                    ligand=e["ligand"], ligand_mw=e["ligand_mw"], ambiguous_ligand=e["ambiguous_ligand"], apo_date=e["apo_date"],
                    holo_date=e["holo_date"], first_post_release=e["holo_date"], holos=[e["holo"].lower()], ligands=[e["ligand"]],
                    apo_release=e["apo_date"], apo_res=e["apo_res"], identity=e["identity"], apo_mean_p=e["apo_mean_p"],
                    known=[]))
json.dump(man, open(WORK / "phase333a_manifest.json", "w"), indent=0)
torch.save({"dataset": dataset, "entries": entries, "failures": fails, "drops": drops,
            "source": "Phase 333 stage 2: strictly cryptic apo/holo pairs mined from RCSB, holo released 2024-05-15 to 2026-10-28",
            "site_rule": "4.5 A heavy-atom ligand contact, recovered against CryptoBench's published selections (88% exact)",
            "strict_rule": "apo site mean P2Rank 2.5.1 probability < 0.06255 (Phase 327b threshold)"},
           WORK / "phase333a_prospective_graphs.pt")
print("saved -> phase333a_prospective_graphs.pt, phase333a_manifest.json")
''')
nb = {"cells": C, "metadata": {"kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
      "language_info": {"name": "python", "version": "3.11"}}, "nbformat": 4, "nbformat_minor": 5}
d = ROOT_OUT / SLUG; d.mkdir(parents=True, exist_ok=True)
o = d / "phase333a_prospective_featurize.ipynb"; o.write_text(json.dumps(nb, indent=1) + "\n")
meta = {"id": "blackpearls1/phase333a-prospective-featurize" + ("-gpu" if GPU else ""),
        "title": "Phase333a Prospective Featurize" + (" Gpu" if GPU else ""),
        "code_file": o.name, "language": "python", "kernel_type": "notebook", "is_private": True,
        "enable_gpu": GPU, "enable_tpu": False, "enable_internet": True,
        "dataset_sources": [], "competition_sources": [],
        "kernel_sources": ["blackpearls1/tda-egnn-phase48-cryptobench-esm3b"]}
if GPU: meta["machine_shape"] = "NvidiaTeslaT4"      # the ESM2-3B cell already takes the fp16 path when a GPU is present
(d / "kernel-metadata.json").write_text(json.dumps(meta, indent=2) + "\n")
print("wrote", o)
