#!/usr/bin/env python3
"""Phase 322c: the AlphaFold DB model (Phase 322a) added to the deployed structure set on the 182 CryptoBench test chains (the test-set step
of Phase 322; run only after Phase 322b confirms on the CV instrument). Training is Phase 310's deployment protocol exactly as in Phase 321c
(stack3, Phase 266b checkpoints, early stopping on the 60 val chains, official union labels, seeds 0-7); nothing about training changes.
At test time every chain is predicted on its apo structure, on each Phase 321a PDB sibling (as in 321c) and on its Phase 322a AlphaFold
model (Phase 312 substitution of CA positions, graph, edge features, dihedral and topology columns; sequence inputs unchanged). Raw
per-structure probabilities are saved (p, ps, pa); every combination is formed offline by analyze322c.py.
PRE-REGISTERED (analyze322c.py, written before this kernel ran): PRIMARY = pooled PR-AUC on all 182 test chains, official union labels,
8-seed ensemble, mean over apo + PDB siblings + AlphaFold model ("deployed + model") vs the current headline (mean over apo + PDB siblings,
Phase 321c), paired 95% chain bootstrap (2000) excluding zero. Secondary: pooled ROC and MCC at the val-chosen apo threshold; the test
chains with no PDB sibling (apo + model vs apo); deployed + model vs apo-only (the total gain over Phase 310); per-protein AUC/AP/P@20 on
the chains with a model; the 16 strictly cryptic proteins (Phase 276 rule, main-site labels) and the head-to-head P@20 / hit@20 protocol of
benchmark/cryptic_head2head.py. Decision rule: deployed + model becomes the headline inference only if PRIMARY is confirmed.
Kernel blackpearls1/phase322c-afdb-test (~45 min). usage: build_nb322c.py <output_root>"""
import json, subprocess, sys, tempfile
from pathlib import Path
ROOT_OUT = Path(sys.argv[1]).resolve(); SLUG = "322c"
HERE = Path(__file__).resolve().parent
tmp = Path(tempfile.mkdtemp())
subprocess.run([sys.executable, str(HERE.parent / "phase321" / "build_nb321c.py"), str(tmp)], check=True, capture_output=True)
nb = json.load(open(tmp / "321c" / "phase321c_sibling_test.ipynb")); cells = nb["cells"]
src = lambda i: cells[i]["source"] if isinstance(cells[i]["source"], str) else "".join(cells[i]["source"])
def rep(s, old, new):
    assert s.count(old) == 1, old
    return s.replace(old, new)
find = lambda key: next(i for i in range(len(cells)) if key in src(i))
cells[0]["source"] = "# Phase 322c - AlphaFold DB model (Phase 322a) added to the deployed structure set on the CryptoBench test set; Phase 310 deployment protocol\n"

i = find("ARMS = [("); t = src(i)
t = rep(t, "assert n_cov == 126, n_cov\n", '''assert n_cov == 126, n_cov
AF = torch.load(locate("phase322a_afdb.pt"), map_location="cpu", weights_only=False)["siblings"]
for d in splits["test"]:
    for s in AF.get(ckey(d), []): assert s["pos"].shape[0] == d.x.size(0) and s["topo"].shape[1] == TOPO_DIM and s["dih"].shape[1] == 6
n_af = sum(bool(AF.get(ckey(d))) for d in splits["test"]); n_new = sum(bool(AF.get(ckey(d))) and not SIB.get(ckey(d)) for d in splits["test"])
print(f"test chains with an AlphaFold model {n_af}/{len(splits['test'])}; of which without a PDB sibling {n_new}/{len(splits['test']) - n_cov}")
assert n_af >= 100, n_af
''')
t = rep(t, '''        out[k]["ps"] = np.stack(ps).astype(np.float16) if ps else np.zeros((0, len(d.y)), np.float16)
''', '''        out[k]["ps"] = np.stack(ps).astype(np.float16) if ps else np.zeros((0, len(d.y)), np.float16)
        pa = []
        for s in AF.get(ckey(d), []):
            lg, _ = model(with_structure(d, s["pos"], s["edge_index"], s["edge_attr"], s["dih"], s["topo"]).to(DEVICE)); pa.append(torch.sigmoid(lg).cpu().numpy())
        out[k]["pa"] = np.stack(pa).astype(np.float16) if pa else np.zeros((0, len(d.y)), np.float16)
''')
t = rep(t, 'WORK / "phase321c_test_preds.pt"', 'WORK / "phase322c_test_preds.pt"')
cells[i]["source"] = t

d = ROOT_OUT / SLUG; d.mkdir(parents=True, exist_ok=True)
o = d / "phase322c_afdb_test.ipynb"; o.write_text(json.dumps(nb, indent=1) + "\n")
meta = json.load(open(tmp / "321c" / "kernel-metadata.json"))
meta.update(id="blackpearls1/phase322c-afdb-test", title="Phase322c Afdb Test", code_file=o.name)
meta["kernel_sources"] = meta["kernel_sources"] + ["blackpearls1/phase322a-afdb"]
(d / "kernel-metadata.json").write_text(json.dumps(meta, indent=2) + "\n"); print("wrote", o)
