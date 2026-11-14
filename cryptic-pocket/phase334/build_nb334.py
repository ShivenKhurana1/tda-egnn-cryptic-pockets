#!/usr/bin/env python3
"""Phase 334 tier 1: screen a pocket-ranking term in the training loss on the Phase 306/322b deployment-matched CV instrument
(stack3, Phase 266b checkpoints, 4 CryptoBench folds, inner early stopping, held-out prediction on apo + PDB siblings + AlphaFold
model). Phase 322b's notebook, with one term added to run_epoch and nothing else changed. See prereg334.md, written first.
Motivation: Phase 331 froze the residue probabilities and learned a ranker on them, 24 configurations, all below the bar, and
concluded that no feature carries ranking information beyond those probabilities. Every attempt so far left the objective alone. The
loss still knows nothing about the reported metric, which is whether the labelled site's pocket outranks every decoy pocket on summed
probability, so this phase puts that comparison in the loss.
Arms: base (beta 0, the unchanged path), m03/m10 (margin, beta 0.3/1.0), l03/l10 (listwise, beta 0.3/1.0).
This is a SCREEN: two seeds, ranking only, nothing adopted. usage: build_nb334.py <output_root> --seed N [--arms a,b,c]"""
import json, subprocess, sys, tempfile
from pathlib import Path
ARGS = [a for a in sys.argv[1:] if not a.startswith("--")]
OPT = {sys.argv[i]: sys.argv[i + 1] for i in range(1, len(sys.argv) - 1) if sys.argv[i].startswith("--")}
SEED = int(OPT.get("--seed", 0))
ARM_NAMES = OPT.get("--arms", "m03,m10,l03,l10").split(",")
ROOT_OUT = Path(ARGS[0]).resolve(); SLUG = f"334s{SEED}"
HERE = Path(__file__).resolve().parent
tmp = Path(tempfile.mkdtemp())
subprocess.run([sys.executable, str(HERE.parent / "phase322" / "build_nb322b.py"), str(tmp)], check=True, capture_output=True)
nb = json.load(open(tmp / "322b" / "phase322b_afdb_cv.ipynb")); cells = nb["cells"]
src = lambda i: cells[i]["source"] if isinstance(cells[i]["source"], str) else "".join(cells[i]["source"])
def rep(s, old, new):
    assert s.count(old) == 1, old[:90]
    return s.replace(old, new)
find = lambda key: next(i for i in range(len(cells)) if key in src(i))
cells[0]["source"] = f"# Phase 334 tier 1 screen, seed {SEED} - a pocket-ranking term in the training loss, Phase 306 CV instrument\n"

# ---- the training cell: the pocket term, and one line that adds it to the loss ----
i = find("def run_epoch("); t = src(i)
PT = '''POCKET_FORM, POCKET_BETA = None, 0.0        # set per arm; None is the unchanged Phase 322b path
K_CAND, P_RADIUS, P_MINSIZE, P_MARGIN, P_TAU = 30, 12.0, 3, 1.0, 1.0      # the Phase 327 grouping, unchanged
PSTAT = {}

def pocket_term(logits, b):
    """Phase 327 grouping on the current probabilities (no grad: an assignment, not a function), then the site group against the
    decoys on summed probability. Grouping uses CA coordinates here; evaluation keeps heavy-atom centroids (prereg334.md)."""
    p = torch.sigmoid(logits); terms = []
    bi = b.batch if getattr(b, "batch", None) is not None else torch.zeros(p.size(0), dtype=torch.long, device=p.device)
    for ci in range(int(bi.max().item()) + 1):
        sel = torch.nonzero(bi == ci, as_tuple=True)[0]
        if sel.numel() < P_MINSIZE: continue
        pi, yi, posi = p[sel], b.y[sel] > 0.5, b.pos[sel]
        PSTAT["chains"] = PSTAT.get("chains", 0) + 1
        if not yi.any(): PSTAT["no_label"] = PSTAT.get("no_label", 0) + 1; continue
        with torch.no_grad():
            left = torch.argsort(pi, descending=True)[:K_CAND].tolist(); groups = []
            while left:
                dd = (posi[left] - posi[left[0]]).norm(dim=1)
                take = [left[j] for j in torch.nonzero(dd <= P_RADIUS, as_tuple=True)[0].tolist()]
                left = [x for x in left if x not in set(take)]
                if len(take) >= P_MINSIZE: groups.append(take)
        if not groups: PSTAT["no_group"] = PSTAT.get("no_group", 0) + 1; continue
        gi = [torch.as_tensor(g, device=pi.device) for g in groups]
        nsite = [int(yi[g].sum()) for g in gi]
        if max(nsite) == 0: PSTAT["no_site_group"] = PSTAT.get("no_site_group", 0) + 1; continue
        star = int(np.argmax(nsite)); scores = torch.stack([pi[g].sum() for g in gi])
        if POCKET_FORM == "listwise":
            terms.append(nn.functional.cross_entropy((scores / P_TAU).unsqueeze(0), torch.tensor([star], device=pi.device)))
        else:
            dec = [j for j in range(len(gi)) if nsite[j] == 0]
            if not dec: PSTAT["no_decoy"] = PSTAT.get("no_decoy", 0) + 1; continue
            terms.append(nn.functional.softplus(P_MARGIN - (scores[star] - scores[torch.as_tensor(dec, device=pi.device)].max())))
        PSTAT["used"] = PSTAT.get("used", 0) + 1
    return torch.stack(terms).mean() if terms else logits.new_zeros(())

'''
t = PT + t
t = rep(t, '''        if lam > 0 and pred_c is not None: loss = loss + lam * huber(pred_c, b.true_center.view(-1, 3))''',
        '''        if POCKET_FORM is not None: loss = loss + POCKET_BETA * pocket_term(logits, b)
        if lam > 0 and pred_c is not None: loss = loss + lam * huber(pred_c, b.true_center.view(-1, 3))''')
cells[i]["source"] = t

# ---- the run cell: arms, one seed, per-fold pocket-term statistics ----
i = find("ARMS = [("); t = src(i)
t = rep(t, 'ARMS = [("stack3", S3, {}, "pretrain266_full_seed{seed}.pt")]',
        'ARMS = [(n, S3, {}, "pretrain266_full_seed{seed}.pt") for n in %s]\n'
        'PCFG = dict(base=(None, 0.0), m03=("margin", 0.3), m10=("margin", 1.0), l03=("listwise", 0.3), l10=("listwise", 1.0))\n'
        'assert all(n in PCFG for n, *_ in ARMS)' % json.dumps(ARM_NAMES))
t = rep(t, "    for seed in range(8):", f"    for seed in [{SEED}]:")
t = rep(t, "            model, ep = fit_es(train_set, es_set, seed, ck, dims, flags); EPOCHS.setdefault(name, []).append(ep)",
        "            POCKET_FORM, POCKET_BETA = PCFG[name]; PSTAT.clear()\n"
        "            model, ep = fit_es(train_set, es_set, seed, ck, dims, flags); EPOCHS.setdefault(name, []).append(ep)\n"
        "            print(f\"  [{name}] fold {f}: beta {POCKET_BETA} form {POCKET_FORM} | pocket term over {ep} epochs {dict(sorted(PSTAT.items()))}\", flush=True)\n"
        "            PST.setdefault(name, []).append(dict(sorted(PSTAT.items())))")
t = rep(t, "T0 = time.time(); BUDGET = 11.0 * 3600; ALL = {}; EPOCHS = {}",
        "T0 = time.time(); BUDGET = 11.0 * 3600; ALL = {}; EPOCHS = {}; PST = {}")
t = rep(t, 'torch.save({"preds": ALL, "epochs": EPOCHS}, WORK / "phase322b_cv_preds.pt")',
        'torch.save({"preds": ALL, "epochs": EPOCHS, "pocket_stats": PST, "arms": PCFG},\n'
        f'                   WORK / "phase334_cv_preds_seed{SEED}.pt")')
cells[i]["source"] = t

d = ROOT_OUT / SLUG; d.mkdir(parents=True, exist_ok=True)
o = d / f"phase334_pocketloss_seed{SEED}.ipynb"; o.write_text(json.dumps(nb, indent=1) + "\n")
meta = json.load(open(tmp / "322b" / "kernel-metadata.json"))
meta.update(id=f"blackpearls1/phase334-pocketloss-seed{SEED}", title=f"Phase334 Pocketloss Seed{SEED}", code_file=o.name)
(d / "kernel-metadata.json").write_text(json.dumps(meta, indent=2) + "\n")
print("wrote", o, "| arms", ARM_NAMES, "| seed", SEED)
