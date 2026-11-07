#!/usr/bin/env python3
"""Phase 322b: the AlphaFold DB model (Phase 322a) as an extra structure at inference, deployment-matched CV instrument. Training is exactly
Phase 321b's (= Phase 306: stack3, Phase 266b checkpoints, 8 seeds x 4 folds, inner early stopping); nothing about training changes. At
held-out prediction each chain is run on its apo structure, on each Phase 321a PDB sibling (as in 321b) and on its Phase 322a AlphaFold
model (Phase 312 substitution of CA positions, graph, edge features, dihedral and topology columns; sequence inputs unchanged). The raw
per-structure probabilities are saved (p, ps, pa) so every combination is formed offline by analyze322.py.
PRE-REGISTERED (analyze322.py, written before this kernel ran): PRIMARY = pooled held-out PR-AUC of the 8-seed ENSEMBLE on the CV chains
that have NO PDB sibling but have an AlphaFold model, mean probability over apo + AlphaFold model vs apo-only, paired 95% chain bootstrap
(2000) excluding zero. GUARD: on all CV chains with an AlphaFold model, the deployed combination extended with the model (mean over apo +
PDB siblings + AlphaFold model) vs the deployed combination (apo + PDB siblings) must not have its CI entirely below zero. Secondary:
cryptic-enriched subsets, pLDDT strata (mean over mapped residues >= 90 vs < 90), site motion (apo -> model site CA RMSD > 2 A vs <= 2 A),
AlphaFold-only prediction, a balanced combiner (mean of apo, PDB-sibling mean, AlphaFold), per-seed t/Wilcoxon, per-protein AUC/AP/P@20.
Decision rule: adopt only if PRIMARY is confirmed and the GUARD passes, and then only after a Phase 321c-style deployment run on test.
Kernel blackpearls1/phase322b-afdb-cv (~45 min). usage: build_nb322b.py <output_root>"""
import json, subprocess, sys, tempfile
from pathlib import Path
ROOT_OUT = Path(sys.argv[1]).resolve(); SLUG = "322b"
HERE = Path(__file__).resolve().parent
tmp = Path(tempfile.mkdtemp())
subprocess.run([sys.executable, str(HERE.parent / "phase321" / "build_nb321b.py"), str(tmp)], check=True, capture_output=True)
nb = json.load(open(tmp / "321b" / "phase321b_sibling_cv.ipynb")); cells = nb["cells"]
src = lambda i: cells[i]["source"] if isinstance(cells[i]["source"], str) else "".join(cells[i]["source"])
def rep(s, old, new):
    assert s.count(old) == 1, old
    return s.replace(old, new)
find = lambda key: next(i for i in range(len(cells)) if key in src(i))
cells[0]["source"] = "# Phase 322b - AlphaFold DB model as an extra inference structure (Phase 322a), on top of Phase 321b's PDB siblings; CV instrument\n"

i = find("ARMS = [("); t = src(i)
t = rep(t, "assert n_cov == 490, n_cov\n", '''assert n_cov == 490, n_cov
AF = torch.load(locate("phase322a_afdb.pt"), map_location="cpu", weights_only=False)["siblings"]
for d in CV:
    for s in AF.get(ckey(d), []): assert s["pos"].shape[0] == d.x.size(0) and s["topo"].shape[1] == TOPO_DIM and s["dih"].shape[1] == 6
n_af = sum(bool(AF.get(ckey(d))) for d in CV); n_new = sum(bool(AF.get(ckey(d))) and not SIB.get(ckey(d)) for d in CV)
print(f"CV chains with an AlphaFold model {n_af}/{len(CV)}; of which without a PDB sibling {n_new}")
assert n_new >= 100, n_new
''')
t = rep(t, '''        out[k]["ps"] = np.stack(ps).astype(np.float16) if ps else np.zeros((0, len(d.y)), np.float16)
''', '''        out[k]["ps"] = np.stack(ps).astype(np.float16) if ps else np.zeros((0, len(d.y)), np.float16)
        pa = []
        for s in AF.get(ckey(d), []):
            lg, _ = model(with_structure(d, s["pos"], s["edge_index"], s["edge_attr"], s["dih"], s["topo"]).to(DEVICE)); pa.append(torch.sigmoid(lg).cpu().numpy())
        out[k]["pa"] = np.stack(pa).astype(np.float16) if pa else np.zeros((0, len(d.y)), np.float16)
''')
t = rep(t, 'def sib_mean(v): return np.concatenate([v["p"][None], v["ps"].astype(np.float32)]).mean(0) if len(v["ps"]) else v["p"]\n',
        'def sib_mean(v): return np.concatenate([v["p"][None], v["ps"].astype(np.float32)]).mean(0) if len(v["ps"]) else v["p"]\n'
        'def all_mean(v): return np.concatenate([v["p"][None], v["ps"].astype(np.float32), v["pa"].astype(np.float32)]).mean(0)\n')
t = rep(t, 'if kk not in ("ps", "p_apo16")}', 'if kk not in ("ps", "p_apo16", "pa")}')
t = rep(t, '''        ss = np.concatenate([sib_mean(v) for v in preds.values()])
        print(f"  seed {seed} [{name}] held-out PR apo {average_precision_score(yy, pp):.4f}, sibling-averaged {average_precision_score(yy, ss):.4f}  epochs {EPOCHS[name][-4:]}  [{(time.time()-T0)/60:.1f}m]", flush=True)''',
        '''        ss = np.concatenate([sib_mean(v) for v in preds.values()]); aa = np.concatenate([all_mean(v) for v in preds.values()])
        print(f"  seed {seed} [{name}] held-out PR apo {average_precision_score(yy, pp):.4f}, sibling-averaged {average_precision_score(yy, ss):.4f}, "
              f"+ AlphaFold {average_precision_score(yy, aa):.4f}  epochs {EPOCHS[name][-4:]}  [{(time.time()-T0)/60:.1f}m]", flush=True)''')
t = rep(t, 'WORK / "phase321b_cv_preds.pt"', 'WORK / "phase322b_cv_preds.pt"')
cells[i]["source"] = t

d = ROOT_OUT / SLUG; d.mkdir(parents=True, exist_ok=True)
o = d / "phase322b_afdb_cv.ipynb"; o.write_text(json.dumps(nb, indent=1) + "\n")
meta = json.load(open(tmp / "321b" / "kernel-metadata.json"))
meta.update(id="blackpearls1/phase322b-afdb-cv", title="Phase322b Afdb Cv", code_file=o.name)
meta["kernel_sources"] = meta["kernel_sources"] + ["blackpearls1/phase322a-afdb"]
(d / "kernel-metadata.json").write_text(json.dumps(meta, indent=2) + "\n"); print("wrote", o)
