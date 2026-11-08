#!/usr/bin/env python3
"""Phase 324: the final model's weights for the public tool. Phase 322e's notebook unchanged (Phase 310 protocol, stack3, seeds 0-7, deployed
inference on test and the external sets) plus three additions: the fine-tuned state dict of every seed is saved (stack3_seed{s}.pt); the
inference-time constants are exported (tool_assets.pt: kept topology column names and their z-score mean/std from the Phase 48 blob, dims,
pos_weight, the val-chosen MCC threshold, per-seed val PR and epochs, model and language-model identifiers); and a reference bundle is saved
(tool_reference.pt: three test chains with every input tensor, their PDB-sibling and AlphaFold structure records and the per-seed predictions)
so the standalone featuriser can be checked against the training-time features. Not a hypothesis test. usage: build_nb324.py <output_root>"""
import json, subprocess, sys, tempfile
from pathlib import Path
ROOT_OUT = Path(sys.argv[1]).resolve(); SLUG = "324"
HERE = Path(__file__).resolve().parent
tmp = Path(tempfile.mkdtemp())
subprocess.run([sys.executable, str(HERE.parent / "phase322" / "build_nb322e.py"), str(tmp)], check=True, capture_output=True)
nb = json.load(open(tmp / "322e" / "phase322e_afdb_all.ipynb")); cells = nb["cells"]
src = lambda i: cells[i]["source"] if isinstance(cells[i]["source"], str) else "".join(cells[i]["source"])
def rep(s, old, new):
    assert s.count(old) == 1, old[:80]
    return s.replace(old, new)
find = lambda key: next(i for i in range(len(cells)) if key in src(i))
cells[0]["source"] = "# Phase 324 - final model weights, inference constants and a reference bundle for the public tool (Phase 322e protocol)\n"

i = find("ARMS = [("); t = src(i)
t = rep(t, '        model, v, ep = fit_es(seed, locate(f"pretrain266_full_seed{seed % 8}.pt"), flags)\n',
           '        model, v, ep = fit_es(seed, locate(f"pretrain266_full_seed{seed % 8}.pt"), flags)\n'
           '        torch.save({k: w.detach().cpu() for k, w in model.state_dict().items()}, WORK / f"stack3_seed{seed}.pt")\n')
t = rep(t, 'WORK / "phase322e_all_preds.pt"', 'WORK / "phase324_all_preds.pt"')
t = rep(t, 'print("done")', open(HERE / "tail_cell.py").read())
cells[i]["source"] = t

d = ROOT_OUT / SLUG; d.mkdir(parents=True, exist_ok=True)
o = d / "phase324_tool_weights.ipynb"; o.write_text(json.dumps(nb, indent=1) + "\n")
meta = json.load(open(tmp / "322e" / "kernel-metadata.json"))
meta.update(id="blackpearls1/phase324-tool-weights", title="Phase324 Tool Weights", code_file=o.name)
(d / "kernel-metadata.json").write_text(json.dumps(meta, indent=2) + "\n"); print("wrote", o)
