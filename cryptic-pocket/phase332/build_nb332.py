#!/usr/bin/env python3
"""Phase 332b: crypticity-weighted fine-tuning, Phase 306 CV instrument (Phase 322b's notebook: stack3, Phase 266b checkpoints, 8 seeds x
4 CryptoBench folds, inner early stopping, held-out prediction on apo + PDB siblings + AlphaFold model). Only the training loss changes.
Motivation (Phase 332a): the fine-tuning set is labelled "binding site", and only about 9% of its 760 chains carry a strictly cryptic
site, so the loss is dominated by pre-formed pockets. Each training chain is weighted W if the Phase 300 cryptic-enriched filter keeps it
(our apo cavity-voxel count at the site <= 414, the value Phase 300 fitted on the benchmark's own labelled pairs; 383 of the 751 measured
CV chains, 9 unmeasured chains count as not enriched) and 1 otherwise, normalised to mean 1 over that fit's training set; residue BCE
becomes the weighted mean over residues and the centre loss the weighted mean over chains. Early stopping stays unweighted.
Recorded before the run: the filter's precision is only about 0.29 at a 9% base rate, so W = 3 raises the share of the loss carried by
genuinely cryptic chains from about 0.09 to 0.12 and W = 10 to about 0.14. The phase is therefore a test of a deliberately weak lever.
Arms, same seeds and splits: base (W 1, the unchanged code path), cw3 (W 3), cw10 (W 10).
PRE-REGISTERED (analyze332.py, written before this kernel ran): PRIMARY = per-protein AUC of the 8-seed ensemble on the held-out
cryptic-enriched CV chains (Phase 300 instrument), deployed combination (mean over apo, PDB siblings and AlphaFold model), each arm vs
base, paired 95% protein bootstrap (2000), Holm over the two arms. GUARD: pooled held-out PR over all 760 chains, CI not entirely below
zero. Secondary: pocket success@3 (Phase 327 grouping and 8 A rule, the end metric), per-protein AP and P@20, the non-enriched chains,
per-seed pooled PR (t, Wilcoxon). Decision rule: adopt only if PRIMARY is confirmed and the GUARD passes, then retrain the deployed
models (a Phase 322e-style run) before any test number. usage: build_nb332.py <output_root>"""
import json, subprocess, sys, tempfile
from pathlib import Path
ROOT_OUT = Path(sys.argv[1]).resolve(); SLUG = "332b"
HERE = Path(__file__).resolve().parent
tmp = Path(tempfile.mkdtemp())
subprocess.run([sys.executable, str(HERE.parent / "phase322" / "build_nb322b.py"), str(tmp)], check=True, capture_output=True)
nb = json.load(open(tmp / "322b" / "phase322b_afdb_cv.ipynb")); cells = nb["cells"]
src = lambda i: cells[i]["source"] if isinstance(cells[i]["source"], str) else "".join(cells[i]["source"])
def rep(s, old, new):
    assert s.count(old) == 1, old[:80]
    return s.replace(old, new)
find = lambda key: next(i for i in range(len(cells)) if key in src(i))
cells[0]["source"] = "# Phase 332b - crypticity-weighted fine-tuning (cryptic-enriched chains weighted W), Phase 306 CV instrument with deployed inference\n"
CNT = json.load(open(HERE.parent / "phase300/crypticity_counts.json"))
ENR = sorted(k for k, v in CNT.items() if v["apo"] <= 414)

i = find("def run_epoch("); t = src(i)
t = rep(t, '''        else:
            loss = crit(logits, b.y)
        if lam > 0 and pred_c is not None: loss = loss + lam * huber(pred_c, b.true_center.view(-1, 3))''',
'''        elif WEIGHTED:   # Phase 332: chain weights (b.fw, mean 1 over the training set) on residues and on the centre loss
            wr = b.fw[b.batch]
            bce = nn.functional.binary_cross_entropy_with_logits(logits, b.y, pos_weight=torch.tensor([POS_WEIGHT], device=DEVICE), reduction="none")
            loss = (bce * wr).sum() / wr.sum()
        else:
            loss = crit(logits, b.y)
        if lam > 0 and pred_c is not None:
            if WEIGHTED and mode != "pu":
                hc = nn.functional.smooth_l1_loss(pred_c, b.true_center.view(-1, 3), beta=4.0, reduction="none").mean(1)
                loss = loss + lam * (hc * b.fw).sum() / b.fw.sum()
            else:
                loss = loss + lam * huber(pred_c, b.true_center.view(-1, 3))''')
t = "WEIGHTED = False\n" + t
cells[i]["source"] = t

i = find("ARMS = [("); t = src(i)
t = rep(t, "S3 = dict(plm_dim=1280, plm2_dim=1024, plm4_dim=1280)\n",
        "S3 = dict(plm_dim=1280, plm2_dim=1024, plm4_dim=1280)\nckey = lambda d: f\"{str(d.pdb_id).lower()}_{d.chain_id}\"\n")
t = rep(t, "ckey = lambda d: f\"{str(d.pdb_id).lower()}_{d.chain_id}\"\nfor d in CV:\n", "for d in CV:\n")
t = rep(t, 'ARMS = [("stack3", S3, {}, "pretrain266_full_seed{seed}.pt")]',
        'ARMS = [(n, S3, {}, "pretrain266_full_seed{seed}.pt") for n in ("base", "cw3", "cw10")]\nWGT = dict(base=1.0, cw3=3.0, cw10=10.0)\n'
        f'ENR = set(json.loads({json.dumps(json.dumps(ENR))}))\n'
        'n_enr = sum(ckey(d) in ENR for d in CV); print(f"cryptic-enriched CV chains {n_enr}/{len(CV)}"); assert 350 <= n_enr <= 400, n_enr\n'
        'for d in dataset: d.fw = torch.tensor([1.0])\n'
        'def set_weights(train_set, W):\n'
        '    w = np.array([W if ckey(d) in ENR else 1.0 for d in train_set]); w = w / w.mean()\n'
        '    for d, x in zip(train_set, w): d.fw = torch.tensor([float(x)])\n'
        '    return w\n')
t = rep(t, "            model, ep = fit_es(train_set, es_set, seed, ck, dims, flags); EPOCHS.setdefault(name, []).append(ep)",
        "            WEIGHTED = name != \"base\"; w = set_weights(train_set, WGT[name])\n"
        "            if seed == 0: print(f\"  [{name}] fold {f}: weighted {WEIGHTED}, weight range {w.min():.3f}-{w.max():.3f}, \"\n"
        "                                f\"enriched share of weight {w[[ckey(d) in ENR for d in train_set]].sum() / w.sum():.2f}\", flush=True)\n"
        "            model, ep = fit_es(train_set, es_set, seed, ck, dims, flags); EPOCHS.setdefault(name, []).append(ep)\n"
        "            for d in train_set: d.fw = torch.tensor([1.0])")
t = rep(t, 'WORK / "phase322b_cv_preds.pt"', 'WORK / "phase332_cv_preds.pt"')
cells[i]["source"] = t

d = ROOT_OUT / SLUG; d.mkdir(parents=True, exist_ok=True)
o = d / "phase332b_crypticweight_cv.ipynb"; o.write_text(json.dumps(nb, indent=1) + "\n")
meta = json.load(open(tmp / "322b" / "kernel-metadata.json"))
meta.update(id="blackpearls1/phase332b-crypticweight-cv", title="Phase332b Crypticweight Cv", code_file=o.name)
(d / "kernel-metadata.json").write_text(json.dumps(meta, indent=2) + "\n"); print("wrote", o)
