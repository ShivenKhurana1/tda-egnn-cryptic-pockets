#!/usr/bin/env python3
"""Phase 412a: build the encoder fine-tuning kernel pre-registered in prereg412.md.

The data construction (install, blob + geometry + Phase 386 exclusion, the official union-of-pockets
relabel, the fold assignment and the external-set re-attachment) is SPLICED VERBATIM from the
published Phase 394b notebook, so the chains, labels and folds cannot drift from the stack's. Only
the probe, its training loop, the gates and the prediction dump are new.

usage: build_nb412a.py [outdir]
"""
import json, re, sys
from pathlib import Path

CP = Path(__file__).resolve().parents[1]
SRC = CP / "phase394" / "394b" / "phase394b_stack_clean114.ipynb"
OUT = Path(sys.argv[1] if len(sys.argv) > 1 else CP / "phase412" / "412a")
OUT.mkdir(parents=True, exist_ok=True)

nb = json.loads(SRC.read_text(encoding="utf-8"))
SPLICE = [3, 5, 7, 9]                     # install | setup | relabel | folds + external sets
spliced = []
for i in SPLICE:
    c = nb["cells"][i]
    assert c["cell_type"] == "code", (i, c["cell_type"])
    spliced.append("".join(c["source"]))

# Guard the splice: the cells must still be the ones we think they are.
assert "pip install" in spliced[0]
assert "phase48_cryptobench_graphs_esm3b.pt" in spliced[1] and "GATE 1 (finetune side)" in spliced[1]
assert "osf.io/download/ta2ju/?revision=1" in spliced[2] or "osf.io/download/ta2ju/" in spliced[2]
assert "official" in spliced[2] and "y_main" in spliced[2]
assert "fold_of" in spliced[3] and "onehot_seq" in spliced[3] and "csb_cryptic" in spliced[3]
print("spliced 4 cells from 394b: %s" % [len(s.split("\n")) for s in spliced])

# 394b installs torch-geometric/biopython/sentencepiece and takes `transformers` from the Kaggle
# image, unpinned. This kernel inherits that. Recorded as a known unpinned dependency, not fixed here:
# the model weights themselves ARE pinned by revision, which is what governs the representation.
assert "torch-geometric" in spliced[0] and "sentencepiece" in spliced[0], spliced[0]

PROBE = r'''
# ======================================================================================
# Phase 412a - the probe. Everything above this line is Phase 394b's own data construction.
# ======================================================================================
import hashlib
from sklearn.metrics import average_precision_score, roc_auc_score

PLM_NAME = "facebook/esm2_t33_650M_UR50D"
PLM_REV  = "08e4846e537177426273712802403f7ba8261b6c"      # Phase 407 survey: HEAD of the 650M repo. The comment here used to say "weights
#                                                            # byte-identical to first upload", which is wrong:
#                                                            # pytorch_model.bin was rewritten 2022-12-01. This
#                                                            # sha is the commit that ADDED model.safetensors
#                                                            # (2023-03-21), which transformers prefers and
#                                                            # which has never been rewritten.
N_TUNE   = 6                                               # top blocks that receive gradient in arm T
EPOCHS   = 10
SEEDS    = (0, 1)
LR_HEAD, LR_ENC = 1e-3, 1e-5
CHUNK    = 1000                                            # Phase 394b's own chunk length

CV   = [d for d in dataset if d.split in ("train", "val")]
CBT  = [d for d in dataset if d.split == "test"]
CSB  = splits["csb_cryptic"]
POPS = {"cv": CV, "cbtest": CBT, "csb": CSB}
for k, v in POPS.items():
    nres = sum(int(d.num_nodes) for d in v); npos = sum(int(d.y.sum()) for d in v)
    print("pop %-7s chains %4d  residues %7d  positives %6d  rate %.6f"
          % (k, len(v), nres, npos, npos / max(nres, 1)), flush=True)

# ---- GATE 3: the chain sets are the stack's ----
g3 = (len(CV) == 733 and len(CBT) == 182 and len(CSB) >= 98)
print("GATE 3 %s -- cv %d (760 minus the 27 Phase 386 drops), cbtest %d, csb %d"
      % ("PASSED" if g3 else "FAILED", len(CV), len(CBT), len(CSB)), flush=True)
assert g3, "prereg412.md section 3"

# ---- GATE 1: the fold partition is the one Phases 322b/394b/397c used ----
sizes = [sum(1 for d in CV if d.fold == f) for f in range(4)]
g1 = (sum(sizes) == len(CV) and all(s > 0 for s in sizes) and
      all(d.fold in (0, 1, 2, 3) for d in CV))
print("GATE 1 %s -- fold sizes %s from the pinned folds.json" % ("PASSED" if g1 else "FAILED", sizes), flush=True)
assert g1, "prereg412.md section 3"

from transformers import AutoTokenizer, EsmModel
tok = AutoTokenizer.from_pretrained(PLM_NAME, revision=PLM_REV)
SEQ = {}
for k, v in POPS.items():
    for d in v:
        SEQ[id(d)] = onehot_seq(d)
        assert len(SEQ[id(d)]) == int(d.num_nodes)
print("sequences from the one-hot node features for %d chains; max length %d"
      % (len(SEQ), max(len(s) for s in SEQ.values())), flush=True)

TOKS = {}
for key, s in SEQ.items():
    parts = []
    n = -(-len(s) // CHUNK); size = -(-len(s) // n)
    for i in range(0, len(s), size):
        ids = tok(s[i:i + size], return_tensors="pt")["input_ids"]
        assert ids.shape[1] == len(s[i:i + size]) + 2
        parts.append(ids)
    TOKS[key] = parts
print("tokenised; chains needing more than one chunk: %d"
      % sum(1 for p in TOKS.values() if len(p) > 1), flush=True)


class Probe(nn.Module):
    """A per-residue linear readout on ESM-2's last hidden state. No geometry, no topology, no EGNN."""
    def __init__(s, enc, h=1280):
        super().__init__(); s.enc = enc; s.head = nn.Linear(h, 1)

    def forward(s, parts):
        outs = []
        for ids in parts:
            hs = s.enc(input_ids=ids.to(DEVICE)).last_hidden_state
            outs.append(hs[0, 1:-1])
        return s.head(torch.cat(outs, 0)).squeeze(-1)


def param_snapshot(enc):
    return {n: p.detach().to("cpu", torch.float32).clone() for n, p in enc.named_parameters()}


def changed_params(before, enc):
    out = []
    for n, p in enc.named_parameters():
        if not torch.equal(before[n], p.detach().to("cpu", torch.float32)):
            out.append(n)
    return out


def tuned_names(enc):
    keep = set()
    L = len(enc.encoder.layer)
    for i in range(L - N_TUNE, L):
        for n, _ in enc.encoder.layer[i].named_parameters():
            keep.add("encoder.layer.%d.%s" % (i, n))
    for n, _ in enc.encoder.emb_layer_norm_after.named_parameters():
        keep.add("encoder.emb_layer_norm_after.%s" % n)
    return keep


def order_hash(order):
    return hashlib.sha256(",".join(str(i) for i in order).encode()).hexdigest()[:16]


import gc


def train_one(arm, seed, fold):
    """Returns (out-of-fold probabilities for the held-out CV chains, predictions for the external
    sets, diagnostics). Arms F and T differ only in which parameters receive gradient."""
    torch.manual_seed(seed); np.random.seed(seed)
    torch.cuda.reset_peak_memory_stats()
    enc = EsmModel.from_pretrained(PLM_NAME, revision=PLM_REV, add_pooling_layer=False)
    model = Probe(enc).to(DEVICE)
    head_hash = hashlib.sha256(model.head.weight.detach().cpu().numpy().tobytes()).hexdigest()[:16]

    want = tuned_names(enc) if arm == "T" else set()
    for n, p in enc.named_parameters():
        p.requires_grad_(n in want)
    groups = [dict(params=list(model.head.parameters()), lr=LR_HEAD)]
    if want:
        groups.append(dict(params=[p for n, p in enc.named_parameters() if n in want], lr=LR_ENC))
    opt = torch.optim.AdamW(groups, weight_decay=0.01)
    before = param_snapshot(enc)

    tr = [d for d in CV if d.fold != fold]; te = [d for d in CV if d.fold == fold]
    lossf = nn.BCEWithLogitsLoss(pos_weight=torch.tensor(POS_WEIGHT, device=DEVICE))
    rng = np.random.RandomState(1000 * seed + fold)       # Phase 322b's own per-fold stream
    orders = []
    model.train()
    for ep in range(EPOCHS):
        order = rng.permutation(len(tr)); orders.append(order_hash(order))
        tot = 0.0
        for j in order:
            d = tr[int(j)]
            opt.zero_grad(set_to_none=True)
            logit = model(TOKS[id(d)])
            loss = lossf(logit, d.y.float().to(DEVICE))
            loss.backward(); opt.step(); tot += float(loss)
        print("    %s seed %d fold %d epoch %2d loss %.4f [%.1f min]"
              % (arm, seed, fold, ep, tot / max(len(tr), 1), (time.time() - T0) / 60), flush=True)

    model.eval(); pred = {}
    with torch.no_grad():
        for d in te + CBT + CSB:
            pred[(str(d.pdb_id), str(d.chain_id))] = torch.sigmoid(model(TOKS[id(d)])).float().cpu()
    ch = changed_params(before, enc)
    # Peak allocation per fold: v1 OOMed with no record of how much headroom a fold actually had.
    peak = torch.cuda.max_memory_allocated() / 2 ** 30
    print("    %s seed %d fold %d peak %.2f GiB allocated" % (arm, seed, fold, peak), flush=True)
    diag = dict(head_hash=head_hash, order_hashes=orders, n_changed=len(ch), peak_gib=float(peak),
                changed_ok=(set(ch) == want), n_trainable=int(sum(p.numel() for p in enc.parameters()
                                                                  if p.requires_grad)))
    # Phase 412a v1 died here: `del model, enc` dropped the names but AdamW still held the tuned
    # parameters in param_groups and two moment tensors each in .state, so ~1.4 GB per arm-T fold
    # was stranded and fold 3 could not allocate. Clear the optimizer before dropping the model.
    opt.state.clear(); opt.param_groups.clear()
    for prm in enc.parameters():
        prm.grad = None
    del opt, model, enc, before, groups, lossf
    # v2's per-fold peak diagnostic showed BOTH arms growing ~2.49 GiB per fold -- the size of
    # ESM-2 650M in fp32 -- so the retained object is the encoder itself, not the optimizer state
    # v2 cleared. nn.Module graphs are reference cycles, which refcounting never frees and
    # empty_cache() cannot touch; only the cycle collector can. Two passes, cycles with finalizers
    # needing more than one.
    gc.collect(); gc.collect()
    torch.cuda.empty_cache()
    resid = torch.cuda.memory_allocated() / 2 ** 30
    print("    %s seed %d fold %d residual %.3f GiB after free (baseline %.3f)"
          % (arm, seed, fold, resid, BASE_MEM), flush=True)
    # GATE 5: fail at the first fold rather than after hours, if a fold does not give its memory back.
    assert resid <= BASE_MEM + 0.5, ("GATE 5 FAILED -- %.3f GiB still held after fold %d of arm %s "
                                     "(baseline %.3f)" % (resid, fold, arm, BASE_MEM))
    return pred, diag


T0 = time.time()
RESULT = {}
BASE_MEM = torch.cuda.memory_allocated() / 2 ** 30
print('GPU baseline before any model: %.3f GiB' % BASE_MEM, flush=True)


def dump():
    """Write the whole result dict to disk. Called after EVERY fold, so a late failure keeps the
    work already done -- v1 saved only after a complete arm and so discarded three finished
    arm-T folds when fold 3 ran out of memory."""
    torch.save(dict(result=RESULT, pops={k: [(str(d.pdb_id), str(d.chain_id)) for d in v]
                                         for k, v in POPS.items()},
                    ext_key={(str(d.pdb_id), str(d.chain_id)): tuple(d.ext_key) for d in CSB},
                    config=dict(plm=PLM_NAME, revision=PLM_REV, n_tune=N_TUNE, epochs=EPOCHS,
                                seeds=list(SEEDS), lr_head=LR_HEAD, lr_enc=LR_ENC,
                                pos_weight=float(POS_WEIGHT))),
               "/kaggle/working/phase412a_preds.pt")


for seed in SEEDS:
    for arm in ("F", "T"):
        oof, ext, diags = {}, {}, []
        for fold in range(4):
            pred, diag = train_one(arm, seed, fold)
            diags.append(diag)
            for d in CV:
                k = (str(d.pdb_id), str(d.chain_id))
                if d.fold == fold and k in pred: oof[k] = pred[k]
            for d in CBT + CSB:
                k = (str(d.pdb_id), str(d.chain_id))
                ext.setdefault(k, []).append(pred[k])
            # folds_done marks a partial arm; local scoring must refuse anything below 4.
            RESULT["%s_s%d" % (arm, seed)] = dict(
                oof=dict(oof), ext={k: torch.stack(v).mean(0) for k, v in ext.items()},
                diags=list(diags), folds_done=fold + 1)
            dump()
            print("    saved %s_s%d after fold %d [%.1f min]"
                  % (arm, seed, fold, (time.time() - T0) / 60), flush=True)
        ext = {k: torch.stack(v).mean(0) for k, v in ext.items()}
        RESULT["%s_s%d" % (arm, seed)] = dict(oof=oof, ext=ext, diags=diags, folds_done=4)
        y = np.concatenate([d.y.numpy() for d in CV if (str(d.pdb_id), str(d.chain_id)) in oof])
        p = np.concatenate([oof[(str(d.pdb_id), str(d.chain_id))].numpy() for d in CV
                            if (str(d.pdb_id), str(d.chain_id)) in oof])
        print("  arm %s seed %d: CV out-of-fold residue ROC-AUC %.4f  PR-AUC %.4f  (n=%d) [%.1f min]"
              % (arm, seed, roc_auc_score(y, p), average_precision_score(y, p), len(y),
                 (time.time() - T0) / 60), flush=True)
        dump()

# ---- GATE 2: exactly the intended parameters moved ----
g2bad = []
for tag, r in RESULT.items():
    arm = tag.split("_")[0]
    for d in r["diags"]:
        if not d["changed_ok"]:
            g2bad.append((tag, d["n_changed"]))
        if arm == "F" and d["n_changed"] != 0:
            g2bad.append((tag, "frozen arm moved %d parameters" % d["n_changed"]))
print("GATE 2 %s -- arm F's encoder is bit-identical after training and arm T moved exactly the top %d blocks plus the final layer norm"
      % ("PASSED" if not g2bad else "FAILED", N_TUNE), flush=True)
for b in g2bad[:6]:
    print("  G2 VIOLATION", b)

# ---- GATE 4: the arms saw identical data in identical order, from identical head inits ----
g4bad = []
for seed in SEEDS:
    f, t = RESULT["F_s%d" % seed], RESULT["T_s%d" % seed]
    for a, b in zip(f["diags"], t["diags"]):
        if a["order_hashes"] != b["order_hashes"]: g4bad.append(("order", seed))
        if a["head_hash"] != b["head_hash"]: g4bad.append(("head init", seed))
print("GATE 4 %s -- per-epoch chain order and head initialisation are identical between arms at every seed and fold"
      % ("PASSED" if not g4bad else "FAILED"), flush=True)
for b in g4bad[:6]:
    print("  G4 VIOLATION", b)

print("GATES", "ALL PASSED" if not (g2bad or g4bad) else "SOME FAILED", flush=True)
print("trainable encoder parameters, arm T: %d" % RESULT["T_s%d" % SEEDS[0]]["diags"][0]["n_trainable"], flush=True)
print("done [%.1f min]" % ((time.time() - T0) / 60), flush=True)
'''

cells = []
for s in spliced:
    cells.append(dict(cell_type="code", metadata={}, source=s.splitlines(keepends=True),
                      execution_count=None, outputs=[]))
cells.append(dict(cell_type="code", metadata={}, source=PROBE.splitlines(keepends=True),
                  execution_count=None, outputs=[]))

out_nb = dict(cells=cells, metadata=nb["metadata"], nbformat=nb["nbformat"],
              nbformat_minor=nb["nbformat_minor"])
nbp = OUT / "phase412a_encoder_finetune.ipynb"
nbp.write_text(json.dumps(out_nb, indent=1), encoding="utf-8")

# compile every code cell (markdown cells would not parse; magics must be skipped)
import ast
bad = 0
for i, c in enumerate(out_nb["cells"]):
    if c["cell_type"] != "code":
        continue
    src = "".join(c["source"])
    # IPython magics sit at column 0. Do NOT lstrip first: a printf continuation such as
    #       % (a, b), flush=True)
    # lstrips to a line starting with "%", and blanking it manufactures a syntax error in code that
    # is perfectly valid. This checker reported exactly that on its first run.
    src = "\n".join("" if ln.startswith(("!", "%")) else ln for ln in src.split("\n"))
    try:
        ast.parse(src)
    except SyntaxError as e:
        bad += 1; print("  CELL %d SYNTAX: %s" % (i, e))
assert bad == 0, "%d cells failed to compile" % bad

meta = json.loads((SRC.parent / "kernel-metadata.json").read_text(encoding="utf-8"))
meta["id"] = "blackpearls1/phase412a-encoder-finetune"
meta["title"] = "phase412a encoder finetune"
meta["code_file"] = nbp.name
(OUT / "kernel-metadata.json").write_text(json.dumps(meta, indent=1), encoding="utf-8")
print("wrote %s (%d cells) and kernel-metadata.json" % (nbp, len(cells)))
print("  gpu %s | sources %d" % (meta.get("enable_gpu"), len(meta.get("kernel_sources", []))))
