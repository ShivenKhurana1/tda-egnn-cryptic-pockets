#!/usr/bin/env python3
"""Phase 321c: sibling-averaged inference on the 182 CryptoBench test chains (the test-set step of Phase 321; run only if Phase 321b confirms
on the CV instrument). Training is Phase 310's deployment protocol (stack3, Phase 266b checkpoints, early stopping on the 60 val chains,
official union labels), seeds 0-7, nothing changed. At test time each of the 126 covered test chains is also run with its structure inputs
replaced by each Phase 321a sibling's (Phase 312 "holo_struct" substitution: CA positions, graph, edge features, dihedral and topology
columns; sequence inputs unchanged); the sibling-averaged probability is the mean over the apo chain and its siblings.
PRE-REGISTERED (analyze321c.py): PRIMARY = pooled PR-AUC on all 182 test chains, official union labels, 8-seed ensemble, sibling-averaged
vs apo-only, paired 95% chain bootstrap (2000) excluding zero. Secondary: pooled ROC and MCC at the apo threshold; per-protein AUC/AP/P@20
on the 126 covered chains; the 16 strictly cryptic proteins (Phase 276 rule, main-site labels): per-protein AUC and the head-to-head P@20 /
hit@20 protocol of benchmark/cryptic_head2head.py.
Kernel blackpearls1/phase321c-sibling-test (~45 min). usage: build_nb321c.py <output_root>"""
import json, subprocess, sys, tempfile
from pathlib import Path
ROOT_OUT = Path(sys.argv[1]).resolve(); SLUG = "321c"
HERE = Path(__file__).resolve().parent
tmp = Path(tempfile.mkdtemp())
subprocess.run([sys.executable, str(HERE.parent / "phase310" / "build_nb310.py"), str(tmp)], check=True, capture_output=True)
nb = json.load(open(tmp / "310" / "phase310_stack3_16seed_test.ipynb")); cells = nb["cells"]
src = lambda i: cells[i]["source"] if isinstance(cells[i]["source"], str) else "".join(cells[i]["source"])
def rep(s, old, new):
    assert s.count(old) == 1, old
    return s.replace(old, new)
find = lambda key: next(i for i in range(len(cells)) if key in src(i))
cells[0]["source"] = "# Phase 321c - sibling-averaged inference on the CryptoBench test set (Phase 321a siblings), Phase 310 deployment protocol\n"

i = find("ARMS = [("); t = src(i)
t = rep(t, "ARMS = [(\"stack3\", {})]\n", '''SIB = torch.load(locate("phase321a_siblings.pt"), map_location="cpu", weights_only=False)["siblings"]
ckey = lambda d: f"{str(d.pdb_id).lower()}_{d.chain_id}"
for d in splits["test"]:
    for s in SIB.get(ckey(d), []): assert s["pos"].shape[0] == d.x.size(0) and s["topo"].shape[1] == TOPO_DIM and s["dih"].shape[1] == 6
n_cov = sum(bool(SIB.get(ckey(d))) for d in splits["test"]); print(f"test chains with >= 1 sibling {n_cov}/{len(splits['test'])}; siblings {sum(len(SIB.get(ckey(d), [])) for d in splits['test'])}")
assert n_cov == 126, n_cov

def with_structure(d, pos, ei, ea, dih, topo):
    b = d.clone(); b.x = b.x.clone(); b.x[:, 21:27] = dih.float(); b.x[:, N_PRE:N_PRE + TOPO_DIM] = topo.float()
    b.pos, b.edge_index, b.edge_attr = pos.float(), ei, ea.float(); return b

@torch.no_grad()
def predict_test_sib(model):
    out = predict_split(model, "test")
    for d in splits["test"]:
        k = (str(d.pdb_id).lower(), str(d.chain_id)); ps = []
        for s in SIB.get(ckey(d), []):
            lg, _ = model(with_structure(d, s["pos"], s["edge_index"], s["edge_attr"], s["dih"], s["topo"]).to(DEVICE)); ps.append(torch.sigmoid(lg).cpu().numpy())
        out[k]["ps"] = np.stack(ps).astype(np.float16) if ps else np.zeros((0, len(d.y)), np.float16)
    return out

ARMS = [("stack3", {})]
''')
t = rep(t, "for seed in range(16):", "for seed in range(8):")
t = rep(t, '"test": predict_split(model, "test"),', '"test": predict_test_sib(model),')
t = rep(t, 'WORK / "phase310_test_preds.pt"', 'WORK / "phase321c_test_preds.pt"')
cells[i]["source"] = t

d = ROOT_OUT / SLUG; d.mkdir(parents=True, exist_ok=True)
o = d / "phase321c_sibling_test.ipynb"; o.write_text(json.dumps(nb, indent=1) + "\n")
meta = json.load(open(tmp / "310" / "kernel-metadata.json"))
meta.update(id="blackpearls1/phase321c-sibling-test", title="Phase321c Sibling Test", code_file=o.name)
meta["kernel_sources"] = meta["kernel_sources"] + ["blackpearls1/phase321a-siblings"]
(d / "kernel-metadata.json").write_text(json.dumps(meta, indent=2) + "\n"); print("wrote", o)
