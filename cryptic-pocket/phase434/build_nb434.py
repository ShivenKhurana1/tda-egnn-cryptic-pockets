#!/usr/bin/env python3
"""Phase 434: build the learning-curve kernel. Pre-registered in prereg434.md.

Cells 0-18 of the published Phase 394b notebook are lifted VERBATIM, plus cell 19's
definition block up to its arms loop, so the only thing that differs from the shipped
pipeline is HOW MUCH of each fold's training part is used. The loss is the published BCE,
untouched: `run_epoch(model, tl, opt, 0.1, "bce", 1.0)`, exactly as `fit_es` calls it.

The published notebook is never rewritten: it is read, its cells are copied, and the new
notebook is written beside it under a different name.
"""
import ast, hashlib, json
from pathlib import Path

HERE = Path(__file__).resolve().parent
SRC = HERE.parent / "phase394" / "394b" / "phase394b_stack_clean114.ipynb"
OUT = HERE / "434a"
NB = "phase434a_learning_curve.ipynb"
PUB_VAL_PR = [0.4757, 0.4676, 0.4669, 0.4754, 0.4614, 0.4980, 0.4477, 0.4741]

src = json.loads(SRC.read_text(encoding="utf-8"))
cells = src["cells"]

assert len(cells) == 20, len(cells)
assert "pip install" in "".join(cells[3]["source"])
assert "def run_epoch(" in "".join(cells[15]["source"])
assert 'run_epoch(model, tl, opt, lam, "bce", 1.0)' in "".join(cells[19]["source"])
assert "GATE 4" in "".join(cells[17]["source"])
assert 'ARMS = [("stack3", {})]' in "".join(cells[19]["source"])
KEEP = list(range(0, 19))
_c19 = "".join(cells[19]["source"])
CELL19_HEAD = _c19[:_c19.index('ARMS = [("stack3", {})]')]
for _need in ("def fit_es(", "def val_pr(", "def predict_split(", "def predict_ext_sib(",
              "def sib_probs(", "def af_probs(", "def with_structure(", "SIB = torch.load("):
    assert _need in CELL19_HEAD, _need
print("lifting %d published cells verbatim, plus cell 19's %d-line definition block"
      % (len(KEEP), CELL19_HEAD.count(chr(10))))


def md(t):
    return {"cell_type": "markdown", "metadata": {}, "source": t}


def code(t):
    return {"cell_type": "code", "execution_count": None, "metadata": {}, "outputs": [], "source": t}


FINAL = r'''
# ======================================================================================
# Phase 434a - the learning curve on the closed-site stratum. prereg434.md sections 1-4.
# Published cells above are verbatim from phase394b_stack_clean114.ipynb; only this cell is new.
# The loss is the published BCE, unchanged. The ONLY thing that varies is training-set SIZE.
# ======================================================================================
import hashlib, time
KEEP_SIDE = list(range(TOPO_DIM)); m_ = torch.zeros(SIDE_DIM); m_[KEEP_SIDE] = 1.0
for d in dataset: d.x[:, N_PRE:] = d.x[:, N_PRE:] * m_
TC = 414
EPOCHS_FOLD = 10
SEEDS_FOLD = 4
SEEDS_PUB = 8
SIZES = (0.25, 0.50, 0.75, 1.00)
PUB_VAL_PR = [0.4757, 0.4676, 0.4669, 0.4754, 0.4614, 0.4980, 0.4477, 0.4741]

# ---- GATE S: the splits and the feature width are 394b's own
assert len(splits["train"]) == 673 and len(splits["val"]) == 60 and len(splits["test"]) == 182, \
    (len(splits["train"]), len(splits["val"]), len(splits["test"]))
assert dataset[0].x.size(1) == 2638, dataset[0].x.size(1)
assert abs(POS_WEIGHT - 20.73) < 0.01, POS_WEIGHT
print("GATE S PASSED -- train 673 / val 60 / test 182, node dim 2638, pos_weight %.2f" % POS_WEIGHT, flush=True)

# ---- GATE P: the crypticity payload is the builder's
CRYPT = json.loads(CRYPT_JSON)
assert hashlib.sha256(CRYPT_JSON.encode()).hexdigest() == CRYPT_SHA, "crypticity payload changed"
print("GATE P PASSED -- crypticity counts: %d chains, sha256 %s, TC=%d"
      % (len(CRYPT), CRYPT_SHA[:16], TC), flush=True)

def crypt_of(d):
    return CRYPT.get("%s_%s" % (str(d.pdb_id).lower(), str(d.chain_id)))

def stratum(d):
    c = crypt_of(d)
    return "nocount" if c is None else ("closed" if c["apo"] <= TC else "open")

T0 = time.time(); ALL = {"stage1": {}, "curve": {}, "config": {}}

# ======================= STAGE 1: GATE R, the published path reproduced =================
stage1 = {}
for seed in range(SEEDS_PUB):
    model, v, ep = fit_es(seed, locate(f"pretrain394a_full_seed{seed % 8}.pt"), {})
    stage1[seed] = {"val_pr": float(v), "epochs": int(ep)}
    ALL["stage1"] = stage1; torch.save(ALL, WORK / "phase434a_preds.pt")
    print("  [published] seed %d: val PR %.4f (%d ep)  [%.1fm]  published %.4f"
          % (seed, v, ep, (time.time() - T0) / 60, PUB_VAL_PR[seed]), flush=True)
dev = [abs(stage1[s]["val_pr"] - PUB_VAL_PR[s]) for s in range(SEEDS_PUB)]
gR = max(dev) <= 0.01
print("GATE R %s -- max |val PR - published| = %.4f over %d seeds"
      % ("PASSED" if gR else "FAILED", max(dev), SEEDS_PUB), flush=True)
ALL["config"]["gate_r"] = {"passed": bool(gR), "max_dev": float(max(dev)), "dev": [float(x) for x in dev]}

# ======================= STAGE 2: the learning curve ====================================
FOLDCH = [d for d in dataset if getattr(d, "split", None) in ("train", "val") and hasattr(d, "fold")]
FOLDS = sorted({int(d.fold) for d in FOLDCH})
assert len(FOLDS) == 4, FOLDS
print("fold path: %d CV chains carrying a fold, folds %s" % (len(FOLDCH), FOLDS), flush=True)
STR_FULL = {s: sum(1 for d in FOLDCH if stratum(d) == s) for s in ("closed", "open", "nocount")}
print("  strata over the fold pool: " + "  ".join("%s %d" % kv for kv in STR_FULL.items()), flush=True)

def subsample(train_set, frac, rng):
    """Stratified on crypticity, so composition is held fixed while volume varies."""
    if frac >= 1.0:
        return list(train_set), {s: sum(1 for d in train_set if stratum(d) == s)
                                 for s in ("closed", "open", "nocount")}
    out, cnt = [], {}
    for s in ("closed", "open", "nocount"):
        pool = [d for d in train_set if stratum(d) == s]
        k = int(round(frac * len(pool)))
        pick = [pool[i] for i in rng.permutation(len(pool))[:k]] if k else []
        out += pick; cnt[s] = len(pick)
    return out, cnt

def fit_fold(seed, pretrained_path, train_set):
    torch.manual_seed(seed); np.random.seed(seed)
    model = LocalizingEGNN(N_PRE, SIDE_DIM, use_loc_head=True, plm_dim=1280, plm2_dim=1024, plm4_dim=1280).to(DEVICE)
    missing, unexpected = model.load_state_dict(torch.load(pretrained_path, map_location=DEVICE), strict=False)
    assert not [k for k in missing if not k.startswith(("plm_proj", "plm2_proj", "plm4_proj", "hemb_head", "hot_proj"))] and not unexpected
    opt = torch.optim.AdamW(model.parameters(), lr=1e-3, weight_decay=1e-4)
    sch = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=EPOCHS_FOLD)
    tl = DataLoader(train_set, batch_size=16, shuffle=True)
    for ep in range(EPOCHS_FOLD):
        run_epoch(model, tl, opt, 0.1, "bce", 1.0); sch.step()      # the PUBLISHED loss, verbatim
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

for frac in SIZES:
    ent = {"seeds": {}, "frac": float(frac), "train_counts": {}}
    for seed in range(SEEDS_FOLD):
        rng = np.random.default_rng(4340 + 97 * seed + int(frac * 100))
        oof, tc_all = {}, {"closed": 0, "open": 0, "nocount": 0}
        for f in FOLDS:
            tr_full = [d for d in FOLDCH if int(d.fold) != f]
            te = [d for d in FOLDCH if int(d.fold) == f]
            tr, cnt = subsample(tr_full, frac, rng)
            for s in tc_all:
                tc_all[s] += cnt.get(s, 0)
            model = fit_fold(seed, locate(f"pretrain394a_full_seed{seed % 8}.pt"), tr)
            oof.update(predict_list(model, te))
        ent["seeds"][seed] = {"oof": oof, "train_counts": tc_all,
                              "n_train_total": int(sum(tc_all.values()))}
        ent["train_counts"][seed] = tc_all
        ALL["curve"]["%.2f" % frac] = ent; torch.save(ALL, WORK / "phase434a_preds.pt")
        n_tr = sum(tc_all.values())
        sh = tc_all["closed"] / max(1, tc_all["closed"] + tc_all["open"])
        print("  [size %.2f] seed %d: %d oof chains | train %d (closed %d, open %d, nocount %d, "
              "closed share %.4f)  [%.1fm]"
              % (frac, seed, len(oof), n_tr, tc_all["closed"], tc_all["open"], tc_all["nocount"],
                 sh, (time.time() - T0) / 60), flush=True)

# ---- GATE Z, the part the kernel can check: identical oof sets, composition held
keysets = [frozenset(ALL["curve"]["%.2f" % f]["seeds"][s]["oof"])
           for f in SIZES for s in range(SEEDS_FOLD)]
gZ1 = len(set(keysets)) == 1 and len(keysets[0]) == len(FOLDCH)
shares = [ALL["curve"]["%.2f" % f]["seeds"][s]["train_counts"] for f in SIZES for s in range(SEEDS_FOLD)]
sh = [c["closed"] / max(1, c["closed"] + c["open"]) for c in shares]
gZ2 = (max(sh) - min(sh)) < 0.02
print("GATE Z %s -- %d distinct oof key sets (want 1) of size %d (want %d); closed share range "
      "%.4f..%.4f (want span < 0.02)"
      % ("PASSED" if (gZ1 and gZ2) else "FAILED", len(set(keysets)), len(keysets[0]), len(FOLDCH),
         min(sh), max(sh)), flush=True)
ALL["config"]["gate_z"] = {"passed": bool(gZ1 and gZ2), "n_keysets": len(set(keysets)),
                           "n_oof": len(keysets[0]), "closed_share_min": float(min(sh)),
                           "closed_share_max": float(max(sh))}

ALL["config"].update(dict(tc=TC, epochs_fold=EPOCHS_FOLD, seeds_fold=SEEDS_FOLD,
                          seeds_pub=SEEDS_PUB, sizes=list(SIZES), pub_val_pr=PUB_VAL_PR,
                          strata_full=STR_FULL, pos_weight=float(POS_WEIGHT),
                          node_dim=int(dataset[0].x.size(1)),
                          loss="published BCE, run_epoch(..., 0.1, 'bce', 1.0)"))
torch.save(ALL, WORK / "phase434a_preds.pt")
print("done in %.1f min -> phase434a_preds.pt" % ((time.time() - T0) / 60), flush=True)
'''

cj = (HERE.parent / "phase300" / "crypticity_counts.json").read_text(encoding="utf-8")
cj = json.dumps(json.loads(cj), separators=(",", ":"), sort_keys=True)
sha = hashlib.sha256(cj.encode()).hexdigest()
payload = 'CRYPT_JSON = r"""%s"""\nCRYPT_SHA = "%s"\n' % (cj, sha)
print("crypticity payload: %d chains, %.1f KB, sha256 %s" % (len(json.loads(cj)), len(cj) / 1e3, sha[:16]))

new = [cells[i] for i in KEEP]
new.append(md("## Cell 9b - Phase 394b's definition block, verbatim (its arms loop removed)"))
new.append(code(CELL19_HEAD))
new.append(md("## Cell 10 - Phase 434a: the crypticity payload (shipped inline, sha256-pinned)"))
new.append(code(payload))
new.append(md("## Cell 11 - Phase 434a: GATE S/P, stage 1 (GATE R) and the learning curve (GATE Z)"))
new.append(code(FINAL))

nb = dict(src); nb["cells"] = new
OUT.mkdir(parents=True, exist_ok=True)
(OUT / NB).write_text(json.dumps(nb, indent=1), encoding="utf-8")

meta = {"id": "blackpearls1/phase-434a-learning-curve", "title": "Phase 434a learning curve",
        "code_file": NB, "language": "python", "kernel_type": "notebook",
        "is_private": True, "enable_gpu": True, "enable_tpu": False, "enable_internet": True,
        "machine_shape": "NvidiaTeslaT4", "keywords": [],
        "dataset_sources": [], "competition_sources": [], "model_sources": [],
        "kernel_sources": json.loads((HERE.parent / "phase394" / "394b" / "kernel-metadata.json")
                                     .read_text(encoding="utf-8"))["kernel_sources"]}
(OUT / "kernel-metadata.json").write_text(json.dumps(meta, indent=1), encoding="utf-8")

for i, c in enumerate(nb["cells"]):
    if c["cell_type"] != "code":
        continue
    s = "\n".join("" if ln.startswith(("!", "%")) else ln for ln in "".join(c["source"]).split("\n"))
    try:
        ast.parse(s)
    except SyntaxError as e:
        raise SystemExit("cell %d does not parse: %s" % (i, e))
print("wrote %s (%d cells, %.1f KB) and kernel-metadata.json"
      % (OUT / NB, len(new), (OUT / NB).stat().st_size / 1e3))
print("kernel_sources:", meta["kernel_sources"])
