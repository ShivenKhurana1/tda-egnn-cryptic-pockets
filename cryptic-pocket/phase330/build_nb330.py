#!/usr/bin/env python3
"""Phase 330b: family-aware fine-tuning, Phase 306 CV instrument (Phase 322b's notebook: stack3, Phase 266b checkpoints, 8 seeds x 4
CryptoBench folds, inner early stopping, held-out prediction on apo + PDB siblings + AlphaFold model). Only the training loss changes.
Each training chain gets weight size^-alpha, size = members of its Phase 330a sequence family (families330.json) in that fit's training
set, normalised to mean 1 over the training set; residue BCE becomes the weighted mean over residues and the centre loss the weighted
mean over chains. Early stopping is unweighted, as before. Arms, same seeds and splits: base (alpha 0, the unchanged code path), fam
(alpha 1, every family counts once) and famsqrt (alpha 0.5).
PRE-REGISTERED (analyze330.py, written before this kernel ran): PRIMARY = pooled held-out PR-AUC of the 8-seed ensemble on all 760 CV
chains, deployed combination (mean over apo, PDB siblings and AlphaFold model), each arm vs base, paired 95% chain bootstrap (2000), Holm
over the two arms; GUARD: per-protein AUC of the ensemble, CI not entirely below zero. Secondary: per-protein AUC, AP and P@20; held-out
chains in singleton families vs larger; per-seed pooled PR (t, Wilcoxon). Decision rule: adopt only if PRIMARY is confirmed and the GUARD
passes, then retrain the deployed models (a Phase 322e-style run) before any test number. usage: build_nb330.py <output_root>"""
import json, subprocess, sys, tempfile
from pathlib import Path
ROOT_OUT = Path(sys.argv[1]).resolve(); SLUG = "330b"
HERE = Path(__file__).resolve().parent
tmp = Path(tempfile.mkdtemp())
subprocess.run([sys.executable, str(HERE.parent / "phase322" / "build_nb322b.py"), str(tmp)], check=True, capture_output=True)
nb = json.load(open(tmp / "322b" / "phase322b_afdb_cv.ipynb")); cells = nb["cells"]
src = lambda i: cells[i]["source"] if isinstance(cells[i]["source"], str) else "".join(cells[i]["source"])
def rep(s, old, new):
    assert s.count(old) == 1, old[:80]
    return s.replace(old, new)
find = lambda key: next(i for i in range(len(cells)) if key in src(i))
cells[0]["source"] = "# Phase 330b - family-aware fine-tuning (chain weight = family size^-alpha), Phase 306 CV instrument with deployed inference\n"
FAM = {k: v["family"] for k, v in json.load(open(HERE / "families330.json"))["chains"].items()}

i = find("def run_epoch("); t = src(i)
t = rep(t, '''        else:
            loss = crit(logits, b.y)
        if lam > 0 and pred_c is not None: loss = loss + lam * huber(pred_c, b.true_center.view(-1, 3))''',
'''        elif ALPHA > 0:   # Phase 330: chain weights (b.fw, mean 1 over the training set) on residues and on the centre loss
            wr = b.fw[b.batch]; bce = nn.functional.binary_cross_entropy_with_logits(logits, b.y, pos_weight=torch.tensor([POS_WEIGHT], device=DEVICE), reduction="none")
            loss = (bce * wr).sum() / wr.sum()
        else:
            loss = crit(logits, b.y)
        if lam > 0 and pred_c is not None:
            if ALPHA > 0 and mode != "pu":
                hc = nn.functional.smooth_l1_loss(pred_c, b.true_center.view(-1, 3), beta=4.0, reduction="none").mean(1); loss = loss + lam * (hc * b.fw).sum() / b.fw.sum()
            else:
                loss = loss + lam * huber(pred_c, b.true_center.view(-1, 3))''')
t = "ALPHA = 0.0\n" + t
cells[i]["source"] = t

i = find("ARMS = [("); t = src(i)
t = rep(t, 'ARMS = [("stack3", S3, {}, "pretrain266_full_seed{seed}.pt")]',
        'ARMS = [(n, S3, {}, "pretrain266_full_seed{seed}.pt") for n in ("base", "fam", "famsqrt")]\nALPHAS = dict(base=0.0, fam=1.0, famsqrt=0.5)\n'
        f'FAM = json.loads({json.dumps(json.dumps(FAM))})\n'
        'missing_fam = [ckey(d) for d in CV if ckey(d) not in FAM]; assert not missing_fam, missing_fam[:5]\n'
        'from collections import Counter\nfor d in dataset: d.fw = torch.tensor([1.0])\n'
        'def set_weights(train_set, alpha):\n'
        '    c = Counter(FAM[ckey(d)] for d in train_set); w = np.array([c[FAM[ckey(d)]] ** -alpha for d in train_set]); w = w / w.mean()\n'
        '    for d, x in zip(train_set, w): d.fw = torch.tensor([float(x)])\n'
        '    return w\n')
t = rep(t, "ckey = lambda d: f\"{str(d.pdb_id).lower()}_{d.chain_id}\"\n", "")
t = rep(t, "S3 = dict(plm_dim=1280, plm2_dim=1024, plm4_dim=1280)\n",
        "S3 = dict(plm_dim=1280, plm2_dim=1024, plm4_dim=1280)\nckey = lambda d: f\"{str(d.pdb_id).lower()}_{d.chain_id}\"\n")
t = rep(t, "            model, ep = fit_es(train_set, es_set, seed, ck, dims, flags); EPOCHS.setdefault(name, []).append(ep)",
        "            ALPHA = ALPHAS[name]; w = set_weights(train_set, ALPHA)\n"
        "            if seed == 0: print(f\"  [{name}] fold {f}: weight range {w.min():.3f}-{w.max():.3f}, effective chains {w.sum() ** 2 / (w ** 2).sum():.0f} of {len(w)}\", flush=True)\n"
        "            model, ep = fit_es(train_set, es_set, seed, ck, dims, flags); EPOCHS.setdefault(name, []).append(ep)\n"
        "            for d in train_set: d.fw = torch.tensor([1.0])")
t = rep(t, 'WORK / "phase322b_cv_preds.pt"', 'WORK / "phase330_cv_preds.pt"')
cells[i]["source"] = t

d = ROOT_OUT / SLUG; d.mkdir(parents=True, exist_ok=True)
o = d / "phase330b_family_cv.ipynb"; o.write_text(json.dumps(nb, indent=1) + "\n")
meta = json.load(open(tmp / "322b" / "kernel-metadata.json"))
meta.update(id="blackpearls1/phase330b-family-cv", title="Phase330b Family Cv", code_file=o.name)
(d / "kernel-metadata.json").write_text(json.dumps(meta, indent=2) + "\n"); print("wrote", o)
