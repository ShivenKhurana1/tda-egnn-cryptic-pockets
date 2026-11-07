#!/usr/bin/env python3
"""Phase 321d: ligand-free sibling structures as TRAINING augmentation (step 2 after Phase 321b/c, which used siblings only at prediction
time). Phase 306 deployment-matched CV instrument (stack3, Phase 266b checkpoints, 8 seeds x 4 folds, 8% inner early-stopping set), two arms
trained in the same kernel: stack3 (control, training unchanged) and stack3_aug, where in every epoch each training chain that has a sibling
is, with probability 0.5, presented with its structure inputs replaced by a randomly chosen Phase 321a sibling's (Phase 312 substitution of
CA positions, graph, edge features, dihedral and topology columns; sequence inputs and labels unchanged). Early stopping and held-out
prediction are unchanged; both arms are predicted apo-only and sibling-averaged (Phase 321b's predict_sib), so four prediction sets are saved:
stack3, stack3_sib, stack3_aug, stack3_aug_sib. Hypothesis: seeing several conformations of the same labelled chain teaches the model that the
pocket signal must survive conformational variation, which should help on top of test-time averaging.
PRE-REGISTERED (analyze321d.py): PRIMARY = pooled held-out PR-AUC of the 8-seed ensemble over all 760 CV chains, stack3_aug_sib vs
stack3_sib (both with the deployed sibling-averaged inference), paired 95% chain bootstrap (2000) excluding zero. GUARD: the same on the 379
cryptic-enriched chains (Phase 300) must not have its CI entirely below zero. Secondary: apo-only comparison (stack3_aug vs stack3); the
490 covered chains; per-seed pooled PR (t and Wilcoxon); ensemble per-protein AUC / AP / P@20 on all, enriched and rest; the within-arm
sibling gain (stack3_aug_sib vs stack3_aug) against Phase 321b's (+0.0094 on all 760). Kernel blackpearls1/phase321d-sibling-aug-cv (~85 min).
usage: build_nb321d.py <output_root>"""
import json, subprocess, sys, tempfile
from pathlib import Path
ROOT_OUT = Path(sys.argv[1]).resolve(); SLUG = "321d"
HERE = Path(__file__).resolve().parent
tmp = Path(tempfile.mkdtemp())
subprocess.run([sys.executable, str(HERE / "build_nb321b.py"), str(tmp)], check=True, capture_output=True)
nb = json.load(open(tmp / "321b" / "phase321b_sibling_cv.ipynb")); cells = nb["cells"]
src = lambda i: cells[i]["source"] if isinstance(cells[i]["source"], str) else "".join(cells[i]["source"])
def rep(s, old, new):
    assert s.count(old) == 1, old[:80]
    return s.replace(old, new)
find = lambda key: next(i for i in range(len(cells)) if key in src(i))
cells[0]["source"] = "# Phase 321d - sibling structures as training augmentation (Phase 321a siblings), deployment-matched CV instrument, control arm in the same kernel\n"

i = find("ARMS = [("); t = src(i)
t = rep(t, "def fit_es(train_set, es_set, seed, pretrained_path, dims, flags, epochs=40, patience=8, lam=0.1, batch=16):",
        "def fit_es(train_set, es_set, seed, pretrained_path, dims, flags, epochs=40, patience=8, lam=0.1, batch=16, aug=0.0, rs=None):")
t = rep(t, "    for ep in range(epochs):\n        run_epoch(model, tl, opt, lam, \"bce\", 1.0); sch.step(); model.eval(); v = pooled_pr(model, es_set); ep_used = ep + 1",
        "    for ep in range(epochs):\n        if aug > 0: tl = DataLoader([maybe_sub(d, rs, aug) for d in train_set], batch_size=batch, shuffle=True)\n"
        "        run_epoch(model, tl, opt, lam, \"bce\", 1.0); sch.step(); model.eval(); v = pooled_pr(model, es_set); ep_used = ep + 1")
t = rep(t, 'ARMS = [("stack3", S3, {}, "pretrain266_full_seed{seed}.pt")]',
        'AUG_P = 0.5\nARMS = [("stack3", S3, {}, "pretrain266_full_seed{seed}.pt", 0.0), ("stack3_aug", S3, {}, "pretrain266_full_seed{seed}.pt", AUG_P)]')
t = rep(t, "def sib_mean(v):", '''def maybe_sub(d, rs, p):
    """training augmentation: with probability p, the chain with a random sibling's structure inputs (labels and sequence inputs unchanged)"""
    sibs = SIB.get(ckey(d), [])
    if not sibs or rs.rand() >= p: return d
    s = sibs[rs.randint(len(sibs))]; return with_structure(d, s["pos"], s["edge_index"], s["edge_attr"], s["dih"], s["topo"])
n_tr_cov = sum(bool(SIB.get(ckey(d))) for d in CV); print(f"augmentation applies to {n_tr_cov} of {len(CV)} CV chains with probability {AUG_P} per epoch")

def sib_mean(v):''')
t = rep(t, "for name, dims, flags, ckf in ARMS:", "for name, dims, flags, ckf, aug in ARMS:")
t = rep(t, "model, ep = fit_es(train_set, es_set, seed, ck, dims, flags); EPOCHS.setdefault(name, []).append(ep)",
        "model, ep = fit_es(train_set, es_set, seed, ck, dims, flags, aug=aug, rs=np.random.RandomState(7919 * seed + f)); EPOCHS.setdefault(name, []).append(ep)")
t = rep(t, 'WORK / "phase321b_cv_preds.pt"', 'WORK / "phase321d_cv_preds.pt"')
cells[i]["source"] = t

d = ROOT_OUT / SLUG; d.mkdir(parents=True, exist_ok=True)
o = d / "phase321d_sibling_aug_cv.ipynb"; o.write_text(json.dumps(nb, indent=1) + "\n")
meta = json.load(open(tmp / "321b" / "kernel-metadata.json"))
meta.update(id="blackpearls1/phase321d-sibling-aug-cv", title="Phase321d Sibling Aug Cv", code_file=o.name)
(d / "kernel-metadata.json").write_text(json.dumps(meta, indent=2) + "\n"); print("wrote", o)
