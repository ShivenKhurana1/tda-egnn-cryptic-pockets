#!/usr/bin/env python3
"""Phase 322e: the final model with its deployed inference after Phase 322c (mean over the apo chain, its ligand-free PDB siblings and its
AlphaFold DB model) on every evaluation set at once, so all reported numbers use the same protocol: the 182 CryptoBench test chains (Phase
321a siblings, Phase 322a models), PocketMiner's test set and the cryptic-site benchmark (Phase 311 attachment, Phase 321e siblings, Phase
322d models) and the Phase 313b prospective set (Phase 313c attachment, 321e siblings, 322d models). Training is Phase 310's protocol
(stack3, Phase 266b checkpoints, early stopping on the 60 val chains, official union labels), seeds 0-7, unchanged; this is Phase 321f's
notebook with the AlphaFold model predicted as one more structure per chain ("pa" next to "p" and "ps"). NOT a hypothesis test: the method
was confirmed in Phases 322b and 322c; this run re-scores the external sets with it. All arms are saved, so each external number is
reported with the deployed + model inference and, alongside, the Phase 321f sibling-only and apo-only values from the same run
(phase322/allavg_preds.py and phase321/sibavg_preds.py convert the file; analyze311.py and analyze313.py are unchanged).
usage: build_nb322e.py <output_root>"""
import json, subprocess, sys, tempfile
from pathlib import Path
ROOT_OUT = Path(sys.argv[1]).resolve(); SLUG = "322e"
HERE = Path(__file__).resolve().parent
tmp = Path(tempfile.mkdtemp())
subprocess.run([sys.executable, str(HERE.parent / "phase321" / "build_nb321f.py"), str(tmp)], check=True, capture_output=True)
nb = json.load(open(tmp / "321f" / "phase321f_sibling_all.ipynb")); cells = nb["cells"]
src = lambda i: cells[i]["source"] if isinstance(cells[i]["source"], str) else "".join(cells[i]["source"])
def rep(s, old, new):
    assert s.count(old) == 1, old[:90]
    return s.replace(old, new)
find = lambda key: next(i for i in range(len(cells)) if key in src(i))
cells[0]["source"] = "# Phase 322e - final model, deployed inference (apo + PDB siblings + AlphaFold model) on test, PocketMiner, cryptic-site benchmark and prospective sets\n"

i = find("ARMS = [("); t = src(i)
t = rep(t, 'SIB.update(SIBE["siblings"]); SETS_E = SIBE["sets"]\n',
        '''SIB.update(SIBE["siblings"]); SETS_E = SIBE["sets"]
AF = torch.load(locate("phase322a_afdb.pt"), map_location="cpu", weights_only=False)["siblings"]
AF.update(torch.load(locate("phase322d_afdb_external.pt"), map_location="cpu", weights_only=False)["siblings"])
''')
t = rep(t, '''    print(f"{name}: {len(ds)} chains, with >= 1 sibling {sum(bool(SIB.get(sib_key(d))) for d in ds)}, siblings {sum(len(SIB.get(sib_key(d), [])) for d in ds)}")
assert sum(bool(SIB.get(sib_key(d))) for d in splits["test"]) == 126
''', '''        for s in AF.get(sib_key(d), []): assert s["pos"].shape[0] == d.x.size(0) and s["topo"].shape[1] == TOPO_DIM and s["dih"].shape[1] == 6, (name, sib_key(d))
    print(f"{name}: {len(ds)} chains, with >= 1 sibling {sum(bool(SIB.get(sib_key(d))) for d in ds)}, siblings {sum(len(SIB.get(sib_key(d), [])) for d in ds)}; "
          f"with an AlphaFold model {sum(bool(AF.get(sib_key(d))) for d in ds)}, of which without a sibling {sum(bool(AF.get(sib_key(d))) and not SIB.get(sib_key(d)) for d in ds)}")
assert sum(bool(SIB.get(sib_key(d))) for d in splits["test"]) == 126
assert sum(bool(AF.get(sib_key(d))) for d in splits["test"]) == 176
''')
t = rep(t, '''    return np.stack(ps).astype(np.float16) if ps else np.zeros((0, d.x.size(0)), np.float16)
''', '''    return np.stack(ps).astype(np.float16) if ps else np.zeros((0, d.x.size(0)), np.float16)

@torch.no_grad()
def af_probs(model, d):
    pa = []
    for s in AF.get(sib_key(d), []):
        lg, _ = model(with_structure(d, s["pos"], s["edge_index"], s["edge_attr"], s["dih"], s["topo"]).to(DEVICE)); pa.append(torch.sigmoid(lg).cpu().numpy())
    return np.stack(pa).astype(np.float16) if pa else np.zeros((0, d.x.size(0)), np.float16)
''')
t = rep(t, '''    for d in splits["test"]: out[(str(d.pdb_id).lower(), str(d.chain_id))]["ps"] = sib_probs(model, d)
''', '''    for d in splits["test"]:
        k = (str(d.pdb_id).lower(), str(d.chain_id)); out[k]["ps"] = sib_probs(model, d); out[k]["pa"] = af_probs(model, d)
''')
t = rep(t, 'rec = dict(p=torch.sigmoid(lg).cpu().numpy().astype(np.float32), y=d.y.numpy().astype(np.int8), ps=sib_probs(model, d))',
        'rec = dict(p=torch.sigmoid(lg).cpu().numpy().astype(np.float32), y=d.y.numpy().astype(np.int8), ps=sib_probs(model, d), pa=af_probs(model, d))')
t = rep(t, 'WORK / "phase321f_all_preds.pt"', 'WORK / "phase322e_all_preds.pt"')
cells[i]["source"] = t

d = ROOT_OUT / SLUG; d.mkdir(parents=True, exist_ok=True)
o = d / "phase322e_afdb_all.ipynb"; o.write_text(json.dumps(nb, indent=1) + "\n")
meta = json.load(open(tmp / "321f" / "kernel-metadata.json"))
meta.update(id="blackpearls1/phase322e-afdb-all", title="Phase322e Afdb All", code_file=o.name)
meta["kernel_sources"] = meta["kernel_sources"] + ["blackpearls1/phase322a-afdb", "blackpearls1/phase322d-afdb-external"]
(d / "kernel-metadata.json").write_text(json.dumps(meta, indent=2) + "\n"); print("wrote", o)
