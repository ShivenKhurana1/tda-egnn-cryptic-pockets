#!/usr/bin/env python3
"""Phase 313c: the final model (stack3, Phase 310 training, seeds 0-7) on the Phase 313b prospective cryptic sites. Each chain is re-attached
to its RCSB apo structure (every parsed sequence must equal the graph's one-hot sequence) so the frozen ESM2-650M, ProtT5 and SaProt
branches can embed it, exactly as Phase 311 did for the external sets. Never trained on, never used for early stopping or any choice.
Saves per-residue probabilities, labels and author residue numbers (for the known-site mask) per chain.
usage: build_nb313c.py <output_root>"""
import json, subprocess, sys, tempfile
from pathlib import Path
ROOT_OUT = Path(sys.argv[1]).resolve(); SLUG = "313c"
HERE = Path(__file__).resolve().parent
tmp = Path(tempfile.mkdtemp())
subprocess.run([sys.executable, str(HERE.parent / "phase310" / "build_nb310.py"), str(tmp)], check=True, capture_output=True)
nb = json.load(open(tmp / "310" / "phase310_stack3_16seed_test.ipynb")); cells = nb["cells"]
src = lambda i: cells[i]["source"] if isinstance(cells[i]["source"], str) else "".join(cells[i]["source"])
def rep(s, old, new):
    assert s.count(old) == 1, old
    return s.replace(old, new)

# Phase 404: the spliced cell fetches CryptoBench's folds.json from an OSF file id, which is not
# content-addressed -- OSF serves the current revision of an id. Pin the revision and assert the
# contents, so a new revision fails the build instead of silently repartitioning the folds.
FOLDS_OLD = 'cb_folds = fetch_json("https://osf.io/download/5s93p/")'
FOLDS_NEW = ('cb_folds = fetch_json("https://osf.io/download/5s93p/?revision=1")' + "\n" + 'assert sorted(cb_folds) == ["test", "train-0", "train-1", "train-2", "train-3"], "folds.json keys changed"\nassert [len(cb_folds["train-%d" % _f]) for _f in range(4)] == [219, 222, 222, 222], "folds.json contents changed"')
def pin_folds(s):
    if "5s93p/?revision=1" in s:
        return s
    return rep(s, FOLDS_OLD, FOLDS_NEW)
find = lambda key: next(i for i in range(len(cells)) if key in src(i))
cells[0]["source"] = "# Phase 313c - final model (stack3) on prospective cryptic sites (holo structures released after CryptoBench)\n"

i = find("fold_of = {pid: int(k.split"); cells[i]["source"] = pin_folds(src(i)) + r'''

# ---- Phase 313b prospective set: re-attach structures so the frozen language-model branches can embed them (Phase 311 pattern) ----
AAB = blob["aa_alphabet"]; onehot_seq = lambda d: "".join(AAB[j] for j in d.x[:, :21].argmax(1).tolist())
PRO = torch.load(locate("phase313b_prospective_graphs.pt"), map_location="cpu", weights_only=False)["dataset"]
AA1 = {"ALA":"A","ARG":"R","ASN":"N","ASP":"D","CYS":"C","GLN":"Q","GLU":"E","GLY":"G","HIS":"H","ILE":"I","LEU":"L","LYS":"K",
       "MET":"M","PHE":"F","PRO":"P","SER":"S","THR":"T","TRP":"W","TYR":"Y","VAL":"V","MSE":"M"}
def chain_seq(path, cid):
    parser = MMCIFParser(QUIET=True) if ".cif" in path.name else PDBParser(QUIET=True, PERMISSIVE=True)
    with gzip.open(path, "rt") as fh: model = next(parser.get_structure("x", fh).get_models())
    return "".join(AA1[r.get_resname().strip().upper()] for r in model[cid] if r.get_resname().strip().upper() in AA1 and "CA" in r)
ok, bad = [], []
for j, d in enumerate(PRO):
    try:
        pid = str(d.pdb_id); _, p = fetch(pid); uid = f"pro{j:03d}_{pid}"; cid = str(d.chain_id); d.ext_key = d.cb_key
        paths[uid] = p
        if chain_seq(p, cid) != onehot_seq(d): bad.append((pid, "sequence mismatch")); continue
        d.pdb_id, d.chain_id = uid, cid
        if d.x.size(1) == N_PRE + TOPO_DIM: d.x = torch.cat([d.x, torch.zeros(d.num_nodes, GEOM_DIM)], dim=1)   # Phase 309: geometry is masked to zero anyway
        assert len(resnums_of(uid, cid)) == d.num_nodes and d.x.size(1) == dataset[0].x.size(1)
        ok.append(d)
    except Exception as e: bad.append((str(d.pdb_id), type(e).__name__))
assert len(ok) >= 0.9 * len(PRO), bad
for d in ok:
    for k in ("cb_key", "cluster95", "uniprot"): del d[k]
    d.fold, d.split, d.y_main = -1, "prospective", d.y.clone()
splits["prospective"] = ok; dataset.extend(ok)
print(f"prospective: {len(ok)}/{len(PRO)} chains re-attached with an exact sequence match; failures {bad}")
'''

i = find("ARMS = [("); t = src(i)
t = rep(t, 'ARMS = [("stack3", {})]', '''ARMS = [("stack3", {})]

@torch.no_grad()
def predict_ext(model, name):
    out = {}
    for d in splits[name]:
        b = d.clone().to(DEVICE); lg, _ = model(b)
        out[d.ext_key] = dict(p=torch.sigmoid(lg).cpu().numpy().astype(np.float32), y=d.y.numpy().astype(np.int8), resnums=resnums_of(str(d.pdb_id), str(d.chain_id)))
    return out''')
t = rep(t, "for seed in range(16):", "for seed in range(8):")
t = rep(t, 'locate(f"pretrain266_full_seed{seed % 8}.pt")', 'locate(f"pretrain266_full_seed{seed}.pt")')
t = rep(t, '"test": predict_split(model, "test"),', '"test": predict_split(model, "test"), "prospective": predict_ext(model, "prospective"),')
t = rep(t, 'WORK / "phase310_test_preds.pt"', 'WORK / "phase313c_prospective_preds.pt"')
cells[i]["source"] = t

d = ROOT_OUT / SLUG; d.mkdir(parents=True, exist_ok=True)
o = d / "phase313c_prospective_stack3.ipynb"; o.write_text(json.dumps(nb, indent=1) + "\n")
meta = json.load(open(tmp / "310" / "kernel-metadata.json"))
meta.update(id="blackpearls1/phase313c-prospective-stack3", title="Phase313c Prospective Stack3", code_file=o.name)
meta["kernel_sources"] = meta["kernel_sources"] + ["blackpearls1/phase313b-prospective-graphs"]
(d / "kernel-metadata.json").write_text(json.dumps(meta, indent=2) + "\n"); print("wrote", o)
