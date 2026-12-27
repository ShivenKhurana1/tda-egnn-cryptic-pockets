#!/usr/bin/env python3
"""Phase 354: a LoRA screen on the late layers of ESM2-650M, in Phase 353a's probe setting, to decide whether ADAPTING the
representation beats SELECTING from it. Patches Phase 349's notebook for its setup (labels, folds, chains, seq_of), drops its
final-layer embedding passes and its EGNN training, and replaces them with four arms: a frozen head, a frozen head given the
same extra epochs, and LoRA on the top 6 and top 12 layers. Trains no EGNN and reports no pocket metric.
See prereg354.md, written first.
usage: build_nb354.py <output_root> [--seeds N] [--budget H]
"""
import json, subprocess, sys, tempfile
from pathlib import Path

ARGS = [a for a in sys.argv[1:] if not a.startswith("--")]
OPT = {sys.argv[i]: sys.argv[i + 1] for i in range(1, len(sys.argv) - 1) if sys.argv[i].startswith("--")}
SEEDS = int(OPT.get("--seeds", 3))
BUDGET_H = float(OPT.get("--budget", 10.5))
ROOT_OUT = Path(ARGS[0]).resolve()
HERE = Path(__file__).resolve().parent

tmp = Path(tempfile.mkdtemp())
subprocess.run([sys.executable, str(HERE.parent / "phase349" / "build_nb349.py"), str(tmp)],
               check=True, capture_output=True)
nb = json.load(open(tmp / "349" / "phase349_heads_cv.ipynb")); cells = nb["cells"]
src = lambda i: cells[i]["source"] if isinstance(cells[i]["source"], str) else "".join(cells[i]["source"])

CUT = "from transformers import AutoTokenizer, EsmModel"
c11 = src(11)
assert c11.count(CUT) == 1, "cell 11 no longer starts its embedding work where expected"
assert "def seq_of(" in c11.split(CUT)[0], "seq_of is no longer above the embedding work"
cells[11]["source"] = c11[:c11.index(CUT)]

cells[0]["source"] = (
    "# Phase 354 - can adapting the representation beat selecting from it?\n"
    "\n"
    "Phase 353 killed the frozen-layer route: both 650M and 3B are near-monotone in depth and the final layer is best or\n"
    "tied, so there is nothing to pick. That says the best frozen slice is already in use, not that the frozen\n"
    "representation is sufficient. Every model this project has trained is a ~500K-parameter EGNN on 6144 frozen\n"
    "language-model dimensions, and no gradient has ever reached any of the four language models.\n"
    "\n"
    "This is a screen in Phase 353a's probe setting: identical chains, labels, folds and bootstraps, so the frozen arm\n"
    "should reproduce its 0.3173 as a control. Four arms, the contrast being whether gradients reach the language model\n"
    "at all. LoRA starts bit-identical to frozen (B is zero-initialised). Adapting late layers is where Phase 353 found\n"
    "the signal and is also four times cheaper, since the stack below the first adapted layer is cached once.\n"
    "\n"
    "Three seeds is a screen: a null declines to open stage 2 and does NOT close the route, and the resolvable floor is\n"
    "reported so a powered run can size itself. Pre-registered in prereg354.md. Strict top-3 stays 0.693.\n")

CELLS = [
    ("mark", "## Cell 6 - Instrument: Phase 353a's subsample, labels, folds and shared bootstraps, unchanged"),
    ("code", r'''
import gc
from sklearn.metrics import average_precision_score, roc_auc_score

NSUB, NBOOT, ALPHA = 200, 4000, 0.05
HEAD_EPOCHS, ADAPT_EPOCHS = 60, 6
HEAD_LR, LORA_LR, WD, HBATCH, ACCUM = 1e-3, 2e-4, 1e-4, 8192, 8
LORA_R, LORA_ALPHA, ES_FRAC = 8, 16, 0.08
N_SEEDS, BUDGET = __SEEDS__, __BUDGET__ * 3600
PLM_NAME = "facebook/esm2_t33_650M_UR50D"

rs_ = np.random.RandomState(353)                      # Phase 353a's draw, reproduced exactly
SUB = [CV[i] for i in sorted(rs_.choice(len(CV), NSUB, replace=False))]
assert len({(str(d.pdb_id), str(d.chain_id)) for d in SUB}) == NSUB
NRES = sum(d.num_nodes for d in SUB); NPOS = sum(int(d.y.sum()) for d in SUB)
print(f"subsample {len(SUB)} chains, {NRES:,} residues, {NPOS:,} positives ({NPOS/NRES:.3%})", flush=True)

Y = np.concatenate([d.y.numpy().astype(np.float32) for d in SUB])
FOLD = np.concatenate([np.full(d.num_nodes, int(d.fold), np.int64) for d in SUB])
CIDX = np.concatenate([np.full(d.num_nodes, k, np.int64) for k, d in enumerate(SUB)])
CHFOLD = np.array([int(d.fold) for d in SUB])
assert len(Y) == NRES

t_ = time.time()
SEQ = []
for d in SUB:
    s = seq_of(str(d.pdb_id), str(d.chain_id))
    assert len(s) == d.num_nodes, f"{d.pdb_id}_{d.chain_id}: seq {len(s)} vs {d.num_nodes}"
    SEQ.append(s)
print(f"sequences for {len(SEQ)} chains [{(time.time()-t_)/60:.1f}m]", flush=True)

NCHA = len(SUB)
GRP = [np.where(CIDX == c)[0] for c in range(NCHA)]
_rg = np.random.default_rng(353)
DRAWS = [np.concatenate([GRP[k] for k in _rg.integers(0, NCHA, NCHA)]) for _ in range(NBOOT)]
ROWS = [np.where(CIDX == c)[0] for c in range(NCHA)]   # residue rows per chain, for assembling splits
print(f"pre-drew {len(DRAWS)} shared chain bootstraps", flush=True)
'''),
    ("mark", "## Cell 7 - Model, cached stack prefix, numerical equivalence check (prereg354.md)"),
    ("code", r'''
from transformers import AutoTokenizer, EsmModel

HF_REV = dict([("facebook/esm2_t33_650M_UR50D", "08e4846e537177426273712802403f7ba8261b6c"), ("facebook/esm2_t36_3B_UR50D", "476b639933c8baad5ad09a60ac1a87f987b656fc"), ("westlake-repl/SaProt_650M_PDB", "6f7468fdd0cdffe7e780bd4f57fa291df6b01867"), ("Rostlab/prot_t5_xl_half_uniref50-enc", "94a6abc029ae13029317b140b7424e012bf8dfbf"), ("Rostlab/ProstT5", "d7d097d5bf9a993ab8f68488b4681d6ca70db9e5"), ("ElnaggarLab/ankh-large", "74b371dbfa3ee0a05d32ae74df0c2e0b82d6b9a6")])   # Phase 407: HuggingFace repositories are mutable; pin the commit, not the branch
tok = AutoTokenizer.from_pretrained(PLM_NAME, revision=HF_REV[PLM_NAME])
plm = EsmModel.from_pretrained(PLM_NAME, revision=HF_REV[PLM_NAME], add_pooling_layer=False).to(DEVICE).eval()  # fp32 weights, autocast compute
for p in plm.parameters(): p.requires_grad = False
LAYERS = plm.encoder.layer
NL = len(LAYERS)
assert NL == 33, f"expected 33 layers, got {NL}"
NORM_AFTER = getattr(plm.encoder, "emb_layer_norm_after", None)
# fail fast on the module path LoRA needs, before anything expensive runs
_sa = LAYERS[0].attention.self
for _nm in ("query", "value"):
    assert isinstance(getattr(_sa, _nm), nn.Linear), f"layer.attention.self.{_nm} is {type(getattr(_sa, _nm))}"
print("LoRA target path verified: layer.attention.self.{query,value}")
print(f"{PLM_NAME}: {NL} layers, hidden {plm.config.hidden_size}, emb_layer_norm_after {NORM_AFTER is not None}")

ARMS = [("frozen", None), ("frozen_plus", None), ("lora6", 6), ("lora12", 12)]
CUTS = sorted({NL - k for _, k in ARMS if k})          # first adapted layer index per LoRA arm
print("cache points (layer index of the first adapted layer):", CUTS)


# The encoder does not build the rotary position embeddings either: its signature takes them as an argument,
# so EsmModel builds them and passes them down. Rather than hunt for that module, capture the exact value the
# model passes, with a forward pre-hook on the encoder during the caching forward, and replay it for the sliced
# call. That is version-agnostic: whatever this transformers release passes is what gets reused.
CAP = {}


def _grab(mod, args, kwargs):
    pe = kwargs.get("position_embeddings")
    if pe is None and len(args) > 4: pe = args[4]
    CAP["pe"] = pe


_H = plm.encoder.register_forward_pre_hook(_grab, with_kwargs=True)


def _pe_cpu(pe):
    if pe is None: return None
    if isinstance(pe, (tuple, list)): return tuple(x.detach().float().cpu() for x in pe)
    return pe.detach().float().cpu()


def _pe_dev(pe):
    if pe is None: return None
    if isinstance(pe, (tuple, list)): return tuple(x.to(DEVICE) for x in pe)
    return pe.to(DEVICE)


@torch.no_grad()
def full_and_prefix(seq, cuts):
    """One frozen forward. Returns last_hidden_state (residues only), the FULL token-length hidden state that is
    the input to each cut layer, and the position embeddings the model built for this sequence. Terminal tokens
    are kept in the prefix, because the layers above attend over them."""
    ids = tok(seq, return_tensors="pt").to(DEVICE)
    CAP.pop("pe", None)
    with torch.autocast("cuda", dtype=torch.float16, enabled=DEVICE.type == "cuda"):
        o = plm(**ids, output_hidden_states=True)
    hs = o.hidden_states
    assert len(hs) == NL + 1, f"hidden_states {len(hs)} vs {NL+1}"
    return (o.last_hidden_state[0, 1:-1].float().cpu(),
            {k: hs[k][0].float().cpu() for k in cuts},
            _pe_cpu(CAP.get("pe")))


# Slicing encoder.layer keeps the SAME layer objects, so LoRA wrappers attached by setattr are preserved and
# gradients flow. Rotary positions are absolute per token and identical at every depth, so starting the stack
# partway down is exactly equivalent provided the same position embeddings are supplied.
SLICES = {k: nn.ModuleList(list(LAYERS)[k:]) for k in CUTS}


def continue_stack(h, k, pe):
    """Layers k..NL-1 plus emb_layer_norm_after, via the encoder itself. h is [T, D] on DEVICE."""
    saved = plm.encoder.layer
    try:
        plm.encoder.layer = SLICES[k]
        o = plm.encoder(h.unsqueeze(0), attention_mask=None, position_embeddings=_pe_dev(pe))
        return (o.last_hidden_state if hasattr(o, "last_hidden_state") else o[0])[0]
    finally:
        plm.encoder.layer = saved


# ---- equivalence check before any training, prereg354.md ----
t_ = time.time()
TOL = 2e-2
import inspect
print("EsmEncoder.forward signature:", inspect.signature(plm.encoder.forward))
CHECK = []
for j in range(3):
    last, pref, pe = full_and_prefix(SEQ[j], CUTS)
    assert pe is not None, "no position embeddings were captured; the hook did not fire"
    if j == 0:
        shp = [tuple(x.shape) for x in pe] if isinstance(pe, (tuple, list)) else tuple(pe.shape)
        print(f"captured position_embeddings: {type(pe).__name__} {shp}")
    for k in CUTS:
        with torch.no_grad(), torch.autocast("cuda", dtype=torch.float16, enabled=DEVICE.type == "cuda"):
            rec = continue_stack(pref[k].to(DEVICE), k, pe)[1:-1].float().cpu()
        dev = (rec - last).abs().max().item(); rel = dev / last.abs().max().item()
        CHECK.append((j, k, dev, rel))
        print(f"  chain {j} cut {k}: max abs deviation {dev:.2e}, relative {rel:.2e}")
assert all(r < TOL for _, _, _, r in CHECK), f"partial-stack forward does not reproduce the full model: {CHECK}"
print(f"equivalence check PASSED for cuts {CUTS} [{(time.time()-t_):.0f}s]", flush=True)

# ---- cache: frozen final layer for the head arms, and the prefix at each cut ----
t_ = time.time()
FROZEN = []; PREF = {k: [] for k in CUTS}; PE = []
for j, s in enumerate(SEQ):
    last, pref, pe = full_and_prefix(s, CUTS)
    assert last.shape[0] == len(s)
    FROZEN.append(last.half()); PE.append(pe)
    for k in CUTS: PREF[k].append(pref[k].half())
    if (j + 1) % 50 == 0: print(f"  cached {j+1}/{len(SEQ)} [{(time.time()-t_)/60:.1f}m]", flush=True)
XF = torch.cat(FROZEN); del FROZEN
assert XF.shape[0] == NRES
print(f"cached frozen features {tuple(XF.shape)} and {len(CUTS)} prefixes [{(time.time()-t_)/60:.1f}m]", flush=True)

# standardisation: frozen training-fold statistics, computed once per fold and then FIXED for every arm
STD = {}
for f in range(4):
    tr = FOLD != f
    Xtr = XF[tr].to(DEVICE).float()
    STD[f] = (Xtr.mean(0, keepdim=True), Xtr.std(0, keepdim=True).clamp(min=1e-6))
    del Xtr; torch.cuda.empty_cache()
print("standardisation fixed from frozen training-fold statistics", flush=True)
'''),
    ("mark", "## Cell 8 - Arms x seeds x folds, LoRA on the late layers, incremental save"),
    ("code", r'''
class LoRALinear(nn.Module):
    """B is zero-initialised, so at step 0 the arm is bit-identical to the frozen model (prereg354.md)."""
    def __init__(s, base, r, alpha):
        super().__init__()
        s.base = base
        s.A = nn.Parameter(torch.randn(r, base.in_features) * 0.01)
        s.B = nn.Parameter(torch.zeros(base.out_features, r))
        s.scale = alpha / r
    def forward(s, x):
        return s.base(x) + ((x @ s.A.t()) @ s.B.t()) * s.scale


def attach_lora(k_layers, seed):
    """Wrap query and value of the top k_layers. Returns (parameters, restore_fn)."""
    torch.manual_seed(seed)
    mods, params = [], []
    for li in range(NL - k_layers, NL):
        sa = LAYERS[li].attention.self
        for nm in ("query", "value"):
            base = getattr(sa, nm)
            assert isinstance(base, nn.Linear), f"layer {li}.{nm} is {type(base)}"
            w = LoRALinear(base, LORA_R, LORA_ALPHA).to(DEVICE)
            setattr(sa, nm, w); mods.append((sa, nm, base)); params += [w.A, w.B]
    def restore():
        for sa, nm, base in mods: setattr(sa, nm, base)
    return params, restore


def pooled(y, p): return float(average_precision_score(y, p))


def train_head(Xtr, ytr, Xes, yes_, mu, sd, seed, epochs, head=None, lora=None, pref_tr=None, cut=None,
               chains_tr=None, chains_es=None):
    """Head-only when lora is None (operates on cached features); otherwise joint LoRA + head over the cached prefix.
    Epoch chosen by pooled PR on the early-stopping set, as fit_es does."""
    torch.manual_seed(seed); np.random.seed(seed)
    if head is None:
        head = nn.Linear(XF.shape[1], 1).to(DEVICE)
    pw = torch.tensor([(len(ytr) - ytr.sum().item()) / max(ytr.sum().item(), 1.0)], device=DEVICE)
    crit = nn.BCEWithLogitsLoss(pos_weight=pw)
    groups = [{"params": head.parameters(), "lr": HEAD_LR}]
    if lora: groups.append({"params": lora, "lr": LORA_LR})
    opt = torch.optim.AdamW(groups, weight_decay=WD)
    scaler = torch.cuda.amp.GradScaler(enabled=DEVICE.type == "cuda" and lora is not None)
    g = torch.Generator().manual_seed(seed)
    best, best_state, best_ep = -1.0, None, 0

    def es_score():
        with torch.no_grad():
            if lora is None:
                return pooled(yes_, torch.sigmoid(head((Xes - mu) / sd).squeeze(-1)).cpu().numpy())
            ps = []
            for c in chains_es:
                with torch.autocast("cuda", dtype=torch.float16, enabled=DEVICE.type == "cuda"):
                    h = continue_stack(PREF[cut][c].to(DEVICE).float(), cut, PE[c])[1:-1]
                    ps.append(torch.sigmoid(head((h.float() - mu) / sd).squeeze(-1)).cpu().numpy())
            return pooled(np.concatenate([Y[ROWS[c]] for c in chains_es]), np.concatenate(ps))

    for ep in range(epochs):
        if lora is None:
            perm = torch.randperm(len(ytr), generator=g)
            for a in range(0, len(ytr), HBATCH):
                b = perm[a:a + HBATCH].to(DEVICE)
                opt.zero_grad(); crit(head(((Xtr[b] - mu) / sd)).squeeze(-1), ytr[b]).backward(); opt.step()
        else:
            order = [chains_tr[i] for i in torch.randperm(len(chains_tr), generator=g).tolist()]
            opt.zero_grad()
            for i, c in enumerate(order):
                with torch.autocast("cuda", dtype=torch.float16, enabled=DEVICE.type == "cuda"):
                    h = continue_stack(PREF[cut][c].to(DEVICE).float(), cut, PE[c])[1:-1]
                    logit = head((h.float() - mu) / sd).squeeze(-1)
                    loss = crit(logit, torch.from_numpy(Y[ROWS[c]]).to(DEVICE)) / ACCUM
                scaler.scale(loss).backward()
                if (i + 1) % ACCUM == 0 or i + 1 == len(order):
                    scaler.step(opt); scaler.update(); opt.zero_grad()
        s = es_score()
        if s > best:
            best, best_ep = s, ep + 1
            best_state = ({k: v.detach().clone() for k, v in head.state_dict().items()},
                          [p.detach().clone() for p in lora] if lora else None)
    head.load_state_dict(best_state[0])
    if lora:
        for p, q in zip(lora, best_state[1]): p.data.copy_(q)
    return head, best_ep, best


T0 = time.time()
PRED = {}
RES = dict(nsub=NSUB, nres=int(NRES), npos=int(NPOS), nboot=NBOOT, seeds=N_SEEDS,
           cfg=dict(head_epochs=HEAD_EPOCHS, adapt_epochs=ADAPT_EPOCHS, head_lr=HEAD_LR, lora_lr=LORA_LR,
                    r=LORA_R, alpha=LORA_ALPHA, accum=ACCUM, es_frac=ES_FRAC, plm=PLM_NAME),
           equivalence=[dict(chain=j, cut=k, abs=d, rel=r) for j, k, d, r in CHECK],
           arms={}, stopped=None)

for seed in range(N_SEEDS):
    if time.time() - T0 > BUDGET: RES["stopped"] = f"budget before seed {seed}"; break
    # one early-stopping carve per (seed, fold), shared by every arm so the arms differ only in what they train
    CARVE = {}
    for f in range(4):
        pool = [c for c in range(NCHA) if CHFOLD[c] != f]
        rs = np.random.RandomState(1000 * seed + f); idx = rs.permutation(len(pool))
        n_es = max(int(round(ES_FRAC * len(pool))), 4)
        CARVE[f] = ([pool[j] for j in idx[n_es:]], [pool[j] for j in idx[:n_es]])

    for name, nk in ARMS:
        if time.time() - T0 > BUDGET: RES["stopped"] = f"budget before {name} seed {seed}"; break
        t0 = time.time(); pred = np.zeros(NRES, np.float32); trpred = {}; eps = []
        for f in range(4):
            tr_ch, es_ch = CARVE[f]
            mu, sd = STD[f]
            rtr = np.concatenate([ROWS[c] for c in tr_ch]); res_ = np.concatenate([ROWS[c] for c in es_ch])
            Xtr = XF[rtr].to(DEVICE).float(); ytr = torch.from_numpy(Y[rtr]).to(DEVICE)
            Xes = XF[res_].to(DEVICE).float()
            head, ep, _ = train_head(Xtr, ytr, Xes, Y[res_], mu, sd, seed, HEAD_EPOCHS)
            if nk:
                lora, restore = attach_lora(nk, seed)
                try:
                    head, ep, _ = train_head(Xtr, ytr, Xes, Y[res_], mu, sd, seed, ADAPT_EPOCHS, head=head,
                                             lora=lora, cut=NL - nk, chains_tr=tr_ch, chains_es=es_ch)
                    te = [c for c in range(NCHA) if CHFOLD[c] == f]
                    with torch.no_grad():
                        for c in te:
                            with torch.autocast("cuda", dtype=torch.float16, enabled=DEVICE.type == "cuda"):
                                h = continue_stack(PREF[NL - nk][c].to(DEVICE).float(), NL - nk, PE[c])[1:-1]
                                pred[ROWS[c]] = torch.sigmoid(head((h.float() - mu) / sd).squeeze(-1)).cpu().numpy()
                        tp = []
                        for c in tr_ch[:60]:
                            with torch.autocast("cuda", dtype=torch.float16, enabled=DEVICE.type == "cuda"):
                                h = continue_stack(PREF[NL - nk][c].to(DEVICE).float(), NL - nk, PE[c])[1:-1]
                                tp.append(torch.sigmoid(head((h.float() - mu) / sd).squeeze(-1)).cpu().numpy())
                        trpred[f] = (np.concatenate([Y[ROWS[c]] for c in tr_ch[:60]]), np.concatenate(tp))
                finally:
                    restore()
            else:
                if name == "frozen_plus":
                    head, ep, _ = train_head(Xtr, ytr, Xes, Y[res_], mu, sd, seed, ADAPT_EPOCHS, head=head)
                with torch.no_grad():
                    te = FOLD == f
                    pred[te] = torch.sigmoid(head((XF[te].to(DEVICE).float() - mu) / sd).squeeze(-1)).cpu().numpy()
                    rtr60 = np.concatenate([ROWS[c] for c in tr_ch[:60]])
                    trpred[f] = (Y[rtr60], torch.sigmoid(head((XF[rtr60].to(DEVICE).float() - mu) / sd).squeeze(-1)).cpu().numpy())
            eps.append(ep)
            del Xtr, ytr, Xes, head; torch.cuda.empty_cache(); gc.collect()
        ap = pooled(Y, pred); roc = float(roc_auc_score(Y, pred))
        tr_ap = float(np.mean([pooled(a, b) for a, b in trpred.values()]))
        PRED.setdefault(name, {})[seed] = pred.astype(np.float16)
        RES["arms"].setdefault(name, {})[str(seed)] = dict(ap=ap, roc=roc, train_ap=tr_ap, epochs=eps)
        print(f"{name} seed {seed}: fold-out PR {ap:.4f}  ROC {roc:.4f}  train PR {tr_ap:.4f}  "
              f"epochs {eps}  [{(time.time()-t0)/60:.1f}m]", flush=True)
        json.dump(RES, open(WORK / "phase354_screen.json", "w"), indent=1)
        torch.save(PRED, WORK / "phase354_preds.pt")
print(f"\ntraining done [{(time.time()-T0)/60:.1f}m]  stopped={RES['stopped']}", flush=True)
'''),
    ("mark", "## Cell 9 - Primary: each LoRA arm against frozen_plus, paired per seed, shared chain bootstrap"),
    ("code", r'''
def arm_pred(name, seed): return PRED[name][seed].astype(np.float32)

done = {n: sorted(int(s) for s in v) for n, v in RES["arms"].items()}
print("arms completed:", done)
SEEDS_OK = sorted(set.intersection(*[set(v) for v in done.values()])) if done else []
print("seeds present in every arm:", SEEDS_OK)

SUMMARY = {}
for name in done:
    aps = [RES["arms"][name][str(s)]["ap"] for s in SEEDS_OK]
    trs = [RES["arms"][name][str(s)]["train_ap"] for s in SEEDS_OK]
    SUMMARY[name] = dict(ap_mean=float(np.mean(aps)), ap_per_seed=[round(a, 4) for a in aps],
                         ap_sd=float(np.std(aps, ddof=1)) if len(aps) > 1 else None,
                         train_ap_mean=float(np.mean(trs)))
    print(f"  {name:12s} fold-out PR {np.mean(aps):.4f}  per seed {[round(a,4) for a in aps]}  train PR {np.mean(trs):.4f}")

print(f"\nPhase 353a's frozen 650M final-layer probe was 0.3173; this run's frozen arm is "
      f"{SUMMARY.get('frozen', {}).get('ap_mean', float('nan')):.4f} (control on the pipeline)")

REF = "frozen_plus" if "frozen_plus" in SUMMARY else "frozen"
OUT = {}
if REF not in SUMMARY or not SEEDS_OK:
    print(f"reference arm {REF} incomplete; no primary comparison is possible from this run")
for name in ([n for n, k in ARMS if k and n in SUMMARY] if (REF in SUMMARY and SEEDS_OK) else []):
    # seed-averaged predictions, then the shared chain bootstrap on the difference
    pa = np.mean([arm_pred(name, s) for s in SEEDS_OK], 0)
    pb = np.mean([arm_pred(REF, s) for s in SEEDS_OK], 0)
    base = pooled(Y, pb)
    dl = np.array([pooled(Y[i], pa[i]) - pooled(Y[i], pb[i]) for i in DRAWS])
    per_seed = [RES["arms"][name][str(s)]["ap"] - RES["arms"][REF][str(s)]["ap"] for s in SEEDS_OK]
    ci = [float(np.percentile(dl, 2.5)), float(np.percentile(dl, 97.5))]
    rel = float(dl.mean() / base)
    gate = rel >= 0.05 and ci[0] > 0
    sd = float(np.std(per_seed, ddof=1)) if len(per_seed) > 1 else None
    floor = (2.78 * sd / np.sqrt(len(per_seed))) if sd else None   # the delta this many seeds could resolve
    OUT[name] = dict(ref=REF, base=base, delta=float(dl.mean()), rel=rel, ci=ci,
                     per_seed=[round(x, 4) for x in per_seed], seed_sd=sd, resolvable_floor=floor, gate=bool(gate))
    print(f"\n{name} vs {REF}: {dl.mean():+.4f} ({rel:+.1%}) 95% [{ci[0]:+.4f}, {ci[1]:+.4f}]")
    print(f"  per-seed deltas {[round(x,4) for x in per_seed]}  sd {sd if sd is None else round(sd,4)}")
    print(f"  gate (>= +5% and CI excludes zero): {gate}")
    if floor: print(f"  floor this many seeds could resolve: {floor:+.4f}")

RES["summary"] = SUMMARY; RES["primary"] = OUT
RES["gate_any"] = bool(any(v["gate"] for v in OUT.values()))
json.dump(RES, open(WORK / "phase354_screen.json", "w"), indent=1)
print(f"\nGATE: stage 2 justified: {RES['gate_any']}")
print("A null here declines to open stage 2 and does not close the route (prereg354.md).")
print("done")
'''),
]

keep = cells[:12]
for kind, body in CELLS:
    if kind == "mark":
        keep.append({"cell_type": "markdown", "metadata": {}, "source": body})
    else:
        body = body.replace("__SEEDS__", str(SEEDS)).replace("__BUDGET__", str(BUDGET_H))
        keep.append({"cell_type": "code", "metadata": {}, "execution_count": None, "outputs": [], "source": body.strip("\n")})
nb["cells"] = keep
cells = keep

for j, c in enumerate(cells):
    if c["cell_type"] != "code":
        continue
    s_ = c["source"] if isinstance(c["source"], str) else "".join(c["source"])
    try:
        compile("\n".join(l for l in s_.split("\n") if not l.strip().startswith("!")), f"cell{j}", "exec")
    except SyntaxError as e:
        raise SystemExit(f"cell {j} does not compile: {e}")

d = ROOT_OUT / "354"; d.mkdir(parents=True, exist_ok=True)
o = d / "phase354_lora_screen.ipynb"; o.write_text(json.dumps(nb, indent=1) + "\n")
meta = json.load(open(tmp / "349" / "kernel-metadata.json"))
meta.update(id="blackpearls1/phase354-lora-screen", title="Phase354 Lora Screen", code_file=o.name)
(d / "kernel-metadata.json").write_text(json.dumps(meta, indent=2) + "\n")
print("wrote", o, f"({len(cells)} cells, {SEEDS} seeds, budget {BUDGET_H}h)")
print("meta", meta["id"], meta.get("enable_gpu"), meta.get("machine_shape"))
