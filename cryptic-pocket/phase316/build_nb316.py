#!/usr/bin/env python3
"""Phase 316: teacher-student distillation onto unlabelled chains. Phase 309 showed CryptoBank's own labels hurt (a different site
definition); here the 632 homology-clean CryptoBank chains (Phase 308d) are labelled by the stack3 ensemble instead, so the extra targets
follow CryptoBench's definition by construction.
Teacher, per CV fold f: the 8-seed ensemble of the stack3 comparator models fitted without fold f (so no held-out label reaches any
target). Student (stack3_kd), per seed and fold: the usual deployment fit (Phase 306) on the fold's training chains plus the 632 extra
chains, whose residues are trained towards the fold-f teacher probabilities with unweighted soft BCE (KD_W = 1; the CryptoBench residues
keep the weighted hard-label BCE; the localisation loss uses CryptoBench chains only). Early-stopping sets and held-out folds stay pure
CryptoBench. Ankh and holo cells inherited from Phase 309 are already removed there.
PRE-REGISTERED: PRIMARY = pooled held-out PR-AUC of the 8-seed ENSEMBLE, stack3_kd vs stack3, paired 95% bootstrap over the 760 CV
chains excluding zero (per-seed gains alone do not count: distilling an ensemble into single models raises every seed without
necessarily raising the ensemble, which is what deployment uses). Secondary: per-seed paired t/Wilcoxon on pooled PR; ensemble per-protein
AUC overall, on the cryptic-enriched chains (Phase 300) and on the rest.
usage: build_nb316.py <output_root>"""
import json, subprocess, sys, tempfile
from pathlib import Path
ROOT_OUT = Path(sys.argv[1]).resolve(); SLUG = "316"
HERE = Path(__file__).resolve().parent
tmp = Path(tempfile.mkdtemp())
subprocess.run([sys.executable, str(HERE.parent / "phase309" / "build_nb309.py"), str(tmp)], check=True, capture_output=True)
nb = json.load(open(tmp / "309" / "phase309_cryptobank_extra_cv.ipynb")); cells = nb["cells"]
src = lambda i: cells[i]["source"] if isinstance(cells[i]["source"], str) else "".join(cells[i]["source"])
def rep(s, old, new):
    assert s.count(old) == 1, old
    return s.replace(old, new)
find = lambda key: next(i for i in range(len(cells)) if key in src(i))
cells[0]["source"] = "# Phase 316 - teacher-student distillation: stack3 ensemble soft labels on 632 homology-clean CryptoBank chains, deployment-matched CV\n"

i = find("def run_epoch"); t = src(i)
t = rep(t, '''        else:
            loss = crit(logits, b.y)
        if lam > 0 and pred_c is not None: loss = loss + lam * huber(pred_c, b.true_center.view(-1, 3))''',
'''        else:
            pse = b.soft >= 0; gl = None
            if pse.any():
                lab = ~pse; gl = b.is_lab > 0
                loss = KD_W * nn.functional.binary_cross_entropy_with_logits(logits[pse], b.soft[pse])
                if lab.any(): loss = loss + crit(logits[lab], b.y[lab])
            else:
                loss = crit(logits, b.y)
        if lam > 0 and pred_c is not None:
            tc = b.true_center.view(-1, 3)
            if gl is None: loss = loss + lam * huber(pred_c, tc)
            elif gl.any(): loss = loss + lam * huber(pred_c[gl], tc[gl])''')
cells[i]["source"] = t

i = find("ARMS = [("); t = src(i)
a = t.index("ARMS = [(")
t = t[:a] + r'''ARMS = [("stack3", S3, {}), ("stack3_kd", S3, {})]
KD_W = 1.0
for d in dataset: d.soft = torch.full((d.num_nodes,), -1.0); d.is_lab = torch.ones(1)
for d in EXTRA: d.is_lab = torch.zeros(1)
ekey = lambda d: (str(d.pdb_id).lower(), str(d.chain_id))
@torch.no_grad()
def predict_extra(model):
    out = {}
    for d in EXTRA:
        b = d.clone().to(DEVICE); lg, _ = model(b); out[ekey(d)] = torch.sigmoid(lg).float().cpu()
    return out
T0 = time.time(); BUDGET = 11.0 * 3600; ALL = {}; EPOCHS = {}; TEACH = {}; SOFT = None
for name, dims, flags in ARMS:
    for seed in range(8):
        if time.time() - T0 > BUDGET: print(f"budget reached before {name} seed {seed}"); break
        ck = locate(f"pretrain266_full_seed{seed}.pt"); preds = {}
        for f in range(4):
            pool = [d for d in CV if d.fold != f]
            rs = np.random.RandomState(1000 * seed + f); idx = rs.permutation(len(pool)); n_es = int(round(0.08 * len(pool)))
            es_set = [pool[j] for j in idx[:n_es]]; train_set = [pool[j] for j in idx[n_es:]]
            if name == "stack3_kd":
                for d in EXTRA: d.soft = SOFT[f][ekey(d)]
                tr = train_set + EXTRA
            else: tr = train_set
            model, ep = fit_es(tr, es_set, seed, ck, dims, flags); EPOCHS.setdefault(name, []).append(ep)
            if name == "stack3": TEACH.setdefault(f, []).append(predict_extra(model))
            preds.update(predict(model, [d for d in CV if d.fold == f]))
        ALL.setdefault(name, {})[seed] = preds
        torch.save({"preds": ALL, "epochs": EPOCHS}, WORK / "phase316_cv_preds.pt")
        pp = np.concatenate([v["p"] for v in preds.values()]); yy = np.concatenate([v["y"] for v in preds.values()])
        print(f"  seed {seed} [{name}] held-out PR {average_precision_score(yy, pp):.4f}  epochs {EPOCHS[name][-4:]}  [{(time.time()-T0)/60:.1f}m]", flush=True)
    if name == "stack3":
        SOFT = {f: {k: torch.stack([tt[k] for tt in TEACH[f]]).mean(0) for k in TEACH[f][0]} for f in TEACH}
        allp = torch.cat([SOFT[0][ekey(d)] for d in EXTRA]); ally = torch.cat([d.y for d in EXTRA]).numpy()
        agree = [float(np.corrcoef(torch.cat([SOFT[f][ekey(d)] for d in EXTRA]).numpy(), allp.numpy())[0, 1]) for f in range(4)]
        print(f"teacher (fold-0 ensemble of {len(TEACH[0])}) on {len(EXTRA)} extra chains: mean p {allp.mean():.3f}, share > 0.5 {(allp > 0.5).float().mean():.3f}, "
              f"AUC vs CryptoBank labels {roc_auc_score(ally, allp.numpy()):.3f}; fold-teacher correlation with fold 0 {[round(x, 3) for x in agree]}", flush=True)
print("done")
'''
cells[i]["source"] = t

d = ROOT_OUT / SLUG; d.mkdir(parents=True, exist_ok=True)
o = d / "phase316_distill_cv.ipynb"; o.write_text(json.dumps(nb, indent=1) + "\n")
meta = json.load(open(tmp / "309" / "kernel-metadata.json"))
meta.update(id="blackpearls1/phase316-distill-cv", title="Phase316 Distill Cv", code_file=o.name)
(d / "kernel-metadata.json").write_text(json.dumps(meta, indent=2) + "\n"); print("wrote", o)
