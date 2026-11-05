#!/usr/bin/env python3
"""Phase 321b: inference-time averaging over ligand-free sibling structures (Phase 321a). The model is trained exactly as in the Phase 306
deployment-matched CV instrument (stack3, Phase 266b checkpoints, 8 seeds x 4 folds, inner early stopping); nothing about training changes.
At held-out prediction each chain is also run with its structure inputs (CA positions, graph, edge features, dihedral and topology columns)
replaced by each of its Phase 321a siblings, sequence inputs unchanged (the Phase 312 "holo_struct" substitution rule). The sibling-averaged
probability is the mean of the per-structure sigmoid outputs over the apo chain and its siblings; chains without a sibling are unchanged.
Phase 321a coverage: 490 of the 760 CV chains have >= 1 sibling (289 of the 379 cryptic-enriched), 2,499 siblings in all.
Control: the apo chain's own structure inputs rounded through fp16 (the siblings' storage precision) and predicted again, to show that
rounding alone does not move the output.
PRE-REGISTERED (analyze321b.py): PRIMARY = pooled held-out PR-AUC of the 8-seed ENSEMBLE on the cryptic-enriched CV chains (Phase 300,
apo voxel count <= 414) that have >= 1 sibling, sibling-averaged vs apo-only, paired 95% chain bootstrap (2000) excluding zero.
GUARD: the same on all CV chains with >= 1 sibling must not have its CI entirely below zero. Secondary: all 760 chains; per-seed pooled PR
(t and Wilcoxon); ensemble per-protein AUC / AP / P@20; alternative combiners (mean logit, siblings only, max) reported, not adopted;
gain split by whether the labelled site moves between apo and sibling (max sibling site CA RMSD > 2 A vs <= 2 A); the fp16 control.
Kernel blackpearls1/phase321b-sibling-cv (~40 min). usage: build_nb321b.py <output_root>"""
import json, subprocess, sys, tempfile
from pathlib import Path
ROOT_OUT = Path(sys.argv[1]).resolve(); SLUG = "321b"
HERE = Path(__file__).resolve().parent
tmp = Path(tempfile.mkdtemp())
subprocess.run([sys.executable, str(HERE.parent / "phase315" / "build_nb315b.py"), str(tmp)], check=True, capture_output=True)
nb = json.load(open(tmp / "315b" / "phase315b_branch_pretrain_cv.ipynb")); cells = nb["cells"]
src = lambda i: cells[i]["source"] if isinstance(cells[i]["source"], str) else "".join(cells[i]["source"])
def rep(s, old, new):
    assert s.count(old) == 1, old
    return s.replace(old, new)
find = lambda key: next(i for i in range(len(cells)) if key in src(i))
cells[0]["source"] = "# Phase 321b - inference-time averaging over ligand-free sibling structures (Phase 321a), deployment-matched CV instrument\n"

i = find("ARMS = [("); t = src(i)
a, b = t.index("S3 = dict("), t.index("T0 = time.time()")
t = t[:a] + '''S3 = dict(plm_dim=1280, plm2_dim=1024, plm4_dim=1280)
ARMS = [("stack3", S3, {}, "pretrain266_full_seed{seed}.pt")]
SIB = torch.load(locate("phase321a_siblings.pt"), map_location="cpu", weights_only=False)["siblings"]
ckey = lambda d: f"{str(d.pdb_id).lower()}_{d.chain_id}"
for d in CV:
    for s in SIB.get(ckey(d), []): assert s["pos"].shape[0] == d.x.size(0) and s["topo"].shape[1] == TOPO_DIM and s["dih"].shape[1] == 6
n_cov = sum(bool(SIB.get(ckey(d))) for d in CV); print(f"CV chains with >= 1 sibling {n_cov}/{len(CV)}; siblings {sum(len(SIB.get(ckey(d), [])) for d in CV)}")
assert n_cov == 490, n_cov

def with_structure(d, pos, ei, ea, dih, topo):
    b = d.clone(); b.x = b.x.clone(); b.x[:, 21:27] = dih.float(); b.x[:, N_PRE:N_PRE + TOPO_DIM] = topo.float()
    b.pos, b.edge_index, b.edge_attr = pos.float(), ei, ea.float(); return b

@torch.no_grad()
def predict_sib(model, chains):
    out = predict(model, chains)
    for d in chains:
        k = (str(d.pdb_id).lower(), str(d.chain_id)); ps = []
        for s in SIB.get(ckey(d), []):
            lg, _ = model(with_structure(d, s["pos"], s["edge_index"], s["edge_attr"], s["dih"], s["topo"]).to(DEVICE)); ps.append(torch.sigmoid(lg).cpu().numpy())
        out[k]["ps"] = np.stack(ps).astype(np.float16) if ps else np.zeros((0, len(d.y)), np.float16)
        b16 = with_structure(d, d.pos.half(), d.edge_index, d.edge_attr.half(), d.x[:, 21:27].half(), d.x[:, N_PRE:N_PRE + TOPO_DIM].half())
        lg, _ = model(b16.to(DEVICE)); out[k]["p_apo16"] = torch.sigmoid(lg).cpu().numpy().astype(np.float32)
    return out

def sib_mean(v): return np.concatenate([v["p"][None], v["ps"].astype(np.float32)]).mean(0) if len(v["ps"]) else v["p"]
''' + t[b:]
t = rep(t, "preds.update(predict(model, [d for d in CV if d.fold == f]))", "preds.update(predict_sib(model, [d for d in CV if d.fold == f]))")
t = rep(t, "        ALL.setdefault(name, {})[seed] = preds\n",
        '''        ALL.setdefault(name, {})[seed] = preds
        ALL.setdefault(name + "_sib", {})[seed] = {k: dict({kk: vv for kk, vv in v.items() if kk not in ("ps", "p_apo16")}, p=sib_mean(v)) for k, v in preds.items()}
''')
t = rep(t, 'WORK / "phase315b_cv_preds.pt"', 'WORK / "phase321b_cv_preds.pt"')
t = rep(t, '''        print(f"  seed {seed} [{name}] held-out PR {average_precision_score(yy, pp):.4f}  epochs {EPOCHS[name][-4:]}  [{(time.time()-T0)/60:.1f}m]", flush=True)''',
        '''        ss = np.concatenate([sib_mean(v) for v in preds.values()])
        print(f"  seed {seed} [{name}] held-out PR apo {average_precision_score(yy, pp):.4f}, sibling-averaged {average_precision_score(yy, ss):.4f}  epochs {EPOCHS[name][-4:]}  [{(time.time()-T0)/60:.1f}m]", flush=True)''')
cells[i]["source"] = t

d = ROOT_OUT / SLUG; d.mkdir(parents=True, exist_ok=True)
o = d / "phase321b_sibling_cv.ipynb"; o.write_text(json.dumps(nb, indent=1) + "\n")
meta = json.load(open(tmp / "315b" / "kernel-metadata.json"))
meta.update(id="blackpearls1/phase321b-sibling-cv", title="Phase321b Sibling Cv", code_file=o.name)
meta["kernel_sources"] = [s for s in meta["kernel_sources"] if "315a" not in s] + ["blackpearls1/phase321a-siblings"]
(d / "kernel-metadata.json").write_text(json.dumps(meta, indent=2) + "\n"); print("wrote", o)
