#!/usr/bin/env python3
"""Phase 432b: build the reweighted-training kernel.

Pre-registered in prereg432b.md (sections 0-6) and its section 7 amendment.

Cells 1 to 9 of the published Phase 394b notebook are lifted VERBATIM -- install, setup,
relabel, folds, embeddings, model, run_epoch/fit_es, GATEs 4 and 5 -- so the arms differ from
the shipped pipeline in the loss and nothing else. Only the final cell is new.

The published notebook is never rewritten: it is read, its cells are copied, and the new
notebook is written beside it under a different name.
"""
import json
from pathlib import Path

HERE = Path(__file__).resolve().parent
SRC = HERE.parent / "phase394" / "394b" / "phase394b_stack_clean114.ipynb"
OUT = HERE / "432b"
NB = "phase432b_reweighted.ipynb"
TC = 414
EPOCHS_FOLD = 10          # prereg432b.md section 7: the median of 394b's eight published epochs
SEEDS_FOLD = 4
SEEDS_PUB = 8
PUB_VAL_PR = [0.4757, 0.4676, 0.4669, 0.4754, 0.4614, 0.4980, 0.4477, 0.4741]

src = json.loads(SRC.read_text(encoding="utf-8"))
cells = src["cells"]

# the published notebook's own structure, asserted so a copy cannot silently take the wrong cells
assert len(cells) == 20, len(cells)
assert "pip install" in "".join(cells[3]["source"])
assert "def run_epoch(" in "".join(cells[15]["source"])
assert "GATE 4" in "".join(cells[17]["source"])
assert 'ARMS = [("stack3", {})]' in "".join(cells[19]["source"])
KEEP = list(range(0, 19))          # cells 0-18 verbatim
# Cell 19 defines fit_es, val_pr, predict_split, predict_ext_sib, SIB, AF, with_structure and
# sib_probs/af_probs as well as the arms loop, so it is split rather than dropped: everything up
# to the ARMS line is lifted verbatim, and only the four-line loop after it is replaced.
_c19 = "".join(cells[19]["source"])
_cut = _c19.index('ARMS = [("stack3", {})]')
CELL19_HEAD = _c19[:_cut]
for _need in ("def fit_es(", "def val_pr(", "def predict_split(", "def predict_ext_sib(",
              "def sib_probs(", "def af_probs(", "def with_structure(", "SIB = torch.load("):
    assert _need in CELL19_HEAD, _need
print("lifting %d published cells verbatim, plus cell 19's %d-line definition block; "
      "replacing only its arms loop" % (len(KEEP), CELL19_HEAD.count(chr(10))))


def md(t):
    return {"cell_type": "markdown", "metadata": {}, "source": t}


def code(t):
    return {"cell_type": "code", "execution_count": None, "metadata": {}, "outputs": [], "source": t}


FINAL = r'''
# ======================================================================================
# Phase 432b - reweighted training. prereg432b.md sections 2, 3, 4 and the section 7 amendment.
# Published cells above are verbatim from phase394b_stack_clean114.ipynb; only this cell is new.
# ======================================================================================
import urllib.request, hashlib
KEEP_SIDE = list(range(TOPO_DIM)); m_ = torch.zeros(SIDE_DIM); m_[KEEP_SIDE] = 1.0
for d in dataset: d.x[:, N_PRE:] = d.x[:, N_PRE:] * m_
AUX_W = 0.3
TC = 414
EPOCHS_FOLD = 10
SEEDS_FOLD = 4
SEEDS_PUB = 8
PUB_VAL_PR = [0.4757, 0.4676, 0.4669, 0.4754, 0.4614, 0.4980, 0.4477, 0.4741]
PUB_CV_S3 = 0.6947368421052632
RESEED_VAR = 0.0263

# ---- GATE S: the splits and the feature width are 394b's own
assert len(splits["train"]) == 673 and len(splits["val"]) == 60 and len(splits["test"]) == 182, \
    (len(splits["train"]), len(splits["val"]), len(splits["test"]))
assert dataset[0].x.size(1) == 2638, dataset[0].x.size(1)
assert abs(POS_WEIGHT - 20.73) < 0.01, POS_WEIGHT
print("GATE S PASSED -- train 673 / val 60 / test 182, node dim 2638, pos_weight %.2f" % POS_WEIGHT, flush=True)

# ---- the crypticity weights (prereg432b.md section 2)
CRYPT = json.loads(CRYPT_JSON)            # shipped inline by the builder, sha256-checked below
assert hashlib.sha256(CRYPT_JSON.encode()).hexdigest() == CRYPT_SHA, "crypticity payload changed"
print("crypticity counts: %d chains, threshold TC=%d" % (len(CRYPT), TC), flush=True)

def crypt_of(d):
    return CRYPT.get("%s_%s" % (str(d.pdb_id).lower(), str(d.chain_id)))

def set_weights(ds, alpha):
    """w = 1 + alpha * 1[crypt_apo <= TC]; a chain with no stored count keeps weight 1."""
    n_lo = n_na = 0
    for d in ds:
        c = crypt_of(d)
        if c is None:
            w, n_na = 1.0, n_na + 1
        else:
            lo = c["apo"] <= TC
            n_lo += int(lo); w = 1.0 + (alpha if lo else 0.0)
        d.cw = torch.tensor([float(w)])
    mw = float(np.mean([float(d.cw.item()) for d in ds]))
    return n_lo, n_na, mw

# ---- the reweighted epoch. The published run_epoch is left untouched above and is still the
# ---- function stage 1 calls; this is the only place the loss differs.
def run_epoch_rw(model, loader, opt, lam, gamma, use_cw):
    model.train(True)
    huber = nn.SmoothL1Loss(beta=4.0)
    pw = torch.tensor([POS_WEIGHT], device=DEVICE)
    for b in loader:
        b = b.to(DEVICE)
        logits, pred_c = model(b)
        el = nn.functional.binary_cross_entropy_with_logits(logits, b.y, pos_weight=pw, reduction="none")
        if gamma > 0:
            with torch.no_grad():
                p = torch.sigmoid(logits)
                pt = p * b.y + (1.0 - p) * (1.0 - b.y)
                mod = (1.0 - pt).pow(gamma)
                # Rescale so the batch's mean modulation is 1. Without this, gamma=2 shrinks the
                # loss to ~0.41x and gamma=4 to ~0.22x of the BCE (measured locally on CPU), and
                # at a fixed learning rate that confounds "focal reweighting" with "lower LR".
                # Normalising isolates the relative reweighting, which is the thing under test.
                mod = mod / mod.mean().clamp_min(1e-12)
            el = el * mod
        if use_cw:
            w = b.cw.to(DEVICE)[b.batch]
            loss = (el * w).sum() / w.sum()
        else:
            loss = el.mean()
        if lam > 0 and pred_c is not None: loss = loss + lam * huber(pred_c, b.true_center.view(-1, 3))
        if 'h3' in model.aux_out and b.hmask.any():
            loss = loss + AUX_W * nn.functional.cross_entropy(model.aux_out['h3'][b.hmask], b.h3di[b.hmask])
        if 'hemb' in model.aux_out and b.hmask.any():
            loss = loss + AUX_W * (1 - nn.functional.cosine_similarity(model.aux_out['hemb'][b.hmask], b.plm5_emb[b.hmask].float(), dim=-1)).mean()
        opt.zero_grad(set_to_none=True); loss.backward(); torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0); opt.step()

# ---- GATE W: the reweighting is inert when it should be
def _gate_w():
    torch.manual_seed(0)
    lg = torch.randn(512, device=DEVICE); y = (torch.rand(512, device=DEVICE) < 0.1).float()
    pw = torch.tensor([POS_WEIGHT], device=DEVICE)
    ref = nn.BCEWithLogitsLoss(pos_weight=pw)(lg, y)
    el = nn.functional.binary_cross_entropy_with_logits(lg, y, pos_weight=pw, reduction="none")
    p = torch.sigmoid(lg); pt = p * y + (1 - p) * (1 - y)
    m0 = (1 - pt).pow(0.0); m0 = m0 / m0.mean().clamp_min(1e-12)
    g0 = (el * m0).mean()
    w1 = torch.ones_like(el); cw = (el * w1).sum() / w1.sum()
    assert abs(float(g0 - ref)) < 1e-6, float(g0 - ref)
    assert abs(float(cw - ref)) < 1e-6, float(cw - ref)
    scales = {}
    for gam in (2.0, 4.0):
        mg = (1 - pt).pow(gam); mg = mg / mg.mean().clamp_min(1e-12)
        scales[gam] = float((el * mg).mean() / ref)
        assert 0.5 < scales[gam] < 2.0, (gam, scales[gam])
    print("GATE W PASSED -- gamma=0 focal equals the published BCE to %.2e, all-ones weighting to "
          "%.2e; normalised focal keeps the loss scale at %.3fx (g=2) and %.3fx (g=4)"
          % (abs(float(g0 - ref)), abs(float(cw - ref)), scales[2.0], scales[4.0]), flush=True)
_gate_w()

# ======================= STAGE 1: GATE R, the published path =========================
T0 = time.time(); ALL = {"stage1": {}, "stage2": {}, "config": {}}
set_weights(dataset, 0.0)                      # weight 1 everywhere; stage 1 does not use cw
stage1 = {}
for seed in range(SEEDS_PUB):
    model, v, ep = fit_es(seed, locate(f"pretrain394a_full_seed{seed % 8}.pt"), {})
    stage1[seed] = {"val_pr": float(v), "epochs": int(ep)}
    ALL["stage1"] = stage1; torch.save(ALL, WORK / "phase432b_preds.pt")
    print("  [G0 published] seed %d: val PR %.4f (%d ep)  [%.1fm]  published %.4f"
          % (seed, v, ep, (time.time() - T0) / 60, PUB_VAL_PR[seed]), flush=True)
dev = [abs(stage1[s]["val_pr"] - PUB_VAL_PR[s]) for s in range(SEEDS_PUB)]
gR = max(dev) <= 0.01
print("GATE R %s -- max |val PR - published| = %.4f over %d seeds"
      % ("PASSED" if gR else "FAILED", max(dev), SEEDS_PUB), flush=True)
ALL["config"]["gate_r"] = {"passed": bool(gR), "max_dev": float(max(dev)), "dev": [float(x) for x in dev]}

# ======================= STAGE 2: the arms, fixed-epoch 4-fold CV =====================
FOLDCH = [d for d in dataset if getattr(d, "split", None) in ("train", "val") and hasattr(d, "fold")]
FOLDS = sorted({int(d.fold) for d in FOLDCH})
print("fold path: %d CV chains carrying a fold, folds %s" % (len(FOLDCH), FOLDS), flush=True)
assert len(FOLDS) == 4, FOLDS

def fit_fold(seed, pretrained_path, train_set, gamma, use_cw):
    torch.manual_seed(seed); np.random.seed(seed)
    model = LocalizingEGNN(N_PRE, SIDE_DIM, use_loc_head=True, plm_dim=1280, plm2_dim=1024, plm4_dim=1280).to(DEVICE)
    missing, unexpected = model.load_state_dict(torch.load(pretrained_path, map_location=DEVICE), strict=False)
    assert not [k for k in missing if not k.startswith(("plm_proj", "plm2_proj", "plm4_proj", "hemb_head", "hot_proj"))] and not unexpected
    opt = torch.optim.AdamW(model.parameters(), lr=1e-3, weight_decay=1e-4)
    sch = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=EPOCHS_FOLD)
    tl = DataLoader(train_set, batch_size=16, shuffle=True)
    for ep in range(EPOCHS_FOLD):
        run_epoch_rw(model, tl, opt, 0.1, gamma, use_cw); sch.step()
    return model.eval()

@torch.no_grad()
def predict_list(model, ds):
    out = {}
    for d in ds:
        b = d.clone().to(DEVICE); lg, pc = model(b)
        out[(str(d.pdb_id).lower(), str(d.chain_id))] = dict(
            p=torch.sigmoid(lg).cpu().numpy().astype(np.float32), y=d.y.numpy().astype(np.int8),
            y_main=d.y_main.numpy().astype(np.int8), c=pc.cpu().numpy()[0],
            tc=d.true_center.numpy(), fold=int(d.fold))
    return out

ARMS = [("G0", 0.0, False, 0.0), ("W2", 2.0, False, 0.0), ("W4", 4.0, False, 0.0),
        ("C1", 0.0, True, 1.0), ("C3", 0.0, True, 3.0)]
for name, gamma, use_cw, alpha in ARMS:
    n_lo, n_na, mw = set_weights(dataset, alpha if use_cw else 0.0)
    # ---- GATE T: the weights are what section 2 says
    exp_mw = 1.0 + alpha * n_lo / len(dataset) if use_cw else 1.0
    assert abs(mw - exp_mw) < 1e-9, (mw, exp_mw, n_lo, n_na, len(dataset))
    print("[%s] gamma %.1f  cw %s  alpha %.1f  | closed-site chains %d, no stored count %d, mean weight %.3f"
          % (name, gamma, use_cw, alpha, n_lo, n_na, mw), flush=True)
    arm = {"seeds": {}, "n_closed": int(n_lo), "n_no_count": int(n_na), "mean_weight": float(mw),
           "gamma": float(gamma), "use_cw": bool(use_cw), "alpha": float(alpha)}
    for seed in range(SEEDS_FOLD):
        oof, ext = {}, {}
        for f in FOLDS:
            tr = [d for d in FOLDCH if int(d.fold) != f]
            te = [d for d in FOLDCH if int(d.fold) == f]
            model = fit_fold(seed, locate(f"pretrain394a_full_seed{seed % 8}.pt"), tr, gamma, use_cw)
            oof.update(predict_list(model, te))
            if f == FOLDS[0]:
                ext = {nm: predict_ext_sib(model, nm) for nm in ("pocketminer", "csb_cryptic")}
                ext["test"] = predict_split(model, "test")
        arm["seeds"][seed] = {"oof": oof, "ext_fold0": ext}
        ALL["stage2"][name] = arm; torch.save(ALL, WORK / "phase432b_preds.pt")   # GATE D
        print("  [%s] seed %d: %d oof chains  [%.1fm]" % (name, seed, len(oof), (time.time() - T0) / 60), flush=True)
    ALL["stage2"][name] = arm; torch.save(ALL, WORK / "phase432b_preds.pt")

ALL["config"].update(dict(tc=TC, epochs_fold=EPOCHS_FOLD, seeds_fold=SEEDS_FOLD, seeds_pub=SEEDS_PUB,
                          pub_val_pr=PUB_VAL_PR, pub_cv_s3=PUB_CV_S3, reseed_var=RESEED_VAR,
                          arms=[list(a) for a in ARMS], pos_weight=float(POS_WEIGHT),
                          node_dim=int(dataset[0].x.size(1))))
torch.save(ALL, WORK / "phase432b_preds.pt")
print("done in %.1f min -> phase432b_preds.pt" % ((time.time() - T0) / 60), flush=True)
'''

# the crypticity payload travels with the notebook rather than being fetched
import hashlib
cj = (HERE.parent / "phase300" / "crypticity_counts.json").read_text(encoding="utf-8")
cj = json.dumps(json.loads(cj), separators=(",", ":"), sort_keys=True)
sha = hashlib.sha256(cj.encode()).hexdigest()
payload = 'CRYPT_JSON = r"""%s"""\nCRYPT_SHA = "%s"\n' % (cj, sha)
print("crypticity payload: %d chains, %.1f KB, sha256 %s" % (len(json.loads(cj)), len(cj) / 1e3, sha[:16]))

new = [cells[i] for i in KEEP]
new.append(md("## Cell 9b - Phase 394b's definition block, verbatim (its arms loop removed)"))
new.append(code(CELL19_HEAD))
new.append(md("## Cell 10 - Phase 432b: the crypticity payload (shipped inline, sha256-pinned)"))
new.append(code(payload))
new.append(md("## Cell 11 - Phase 432b: GATE S, GATE W, stage 1 (GATE R) and stage 2 (the five arms)"))
new.append(code(FINAL))

nb = dict(src)
nb["cells"] = new
OUT.mkdir(parents=True, exist_ok=True)
(OUT / NB).write_text(json.dumps(nb, indent=1), encoding="utf-8")

meta = {"id": "blackpearls1/phase432b-reweighted", "title": "Phase 432b reweighted training",
        "code_file": NB, "language": "python", "kernel_type": "notebook",
        "is_private": True, "enable_gpu": True, "enable_internet": True,
        "machine_shape": "NvidiaTeslaT4",
        "dataset_sources": [], "competition_sources": [], "model_sources": [],
        "kernel_sources": json.loads((HERE.parent / "phase394" / "394b" / "kernel-metadata.json")
                                     .read_text(encoding="utf-8"))["kernel_sources"]}
(OUT / "kernel-metadata.json").write_text(json.dumps(meta, indent=1), encoding="utf-8")

import ast
for i, c in enumerate(nb["cells"]):
    if c["cell_type"] != "code":
        continue
    s = "".join(c["source"])
    s = "\n".join("" if ln.startswith(("!", "%")) else ln for ln in s.split("\n"))
    try:
        ast.parse(s)
    except SyntaxError as e:
        raise SystemExit("cell %d does not parse: %s" % (i, e))
print("wrote %s (%d cells, %.1f KB) and kernel-metadata.json"
      % (OUT / NB, len(new), (OUT / NB).stat().st_size / 1e3))
print("kernel_sources:", meta["kernel_sources"])
