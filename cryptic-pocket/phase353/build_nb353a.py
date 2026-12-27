#!/usr/bin/env python3
"""Phase 353a: a layerwise linear probe of the protein language models, to decide whether the final layer, which every
embedding in this project is taken from, is the wrong layer. Patches Phase 349's notebook so the labels, the folds and the
chain set are the project's gate instrument exactly; keeps its setup cells up to and including seq_of, drops its three
final-layer embedding passes and its EGNN training, and replaces them with the probe. Trains no EGNN and reports no pocket
metric. See prereg353.md, written first.
usage: build_nb353a.py <output_root>
"""
import json, subprocess, sys, tempfile
from pathlib import Path

ARGS = [a for a in sys.argv[1:] if not a.startswith("--")]
OPT = {sys.argv[i]: sys.argv[i + 1] for i in range(1, len(sys.argv) - 1) if sys.argv[i].startswith("--")}
ONLY = [s for s in OPT.get("--only", "650M,3B").split(",") if s]
TAG = OPT.get("--tag", "")
ROOT_OUT = Path(ARGS[0]).resolve()
HERE = Path(__file__).resolve().parent

tmp = Path(tempfile.mkdtemp())
subprocess.run([sys.executable, str(HERE.parent / "phase349" / "build_nb349.py"), str(tmp)],
               check=True, capture_output=True)
nb = json.load(open(tmp / "349" / "phase349_heads_cv.ipynb")); cells = nb["cells"]
src = lambda i: cells[i]["source"] if isinstance(cells[i]["source"], str) else "".join(cells[i]["source"])

# Phase 349's cell 11 is sequences followed by three final-layer embedding passes (650M, ProtT5, SaProt). Keep the
# sequence machinery, drop the passes: this phase extracts its own layers.
CUT = "from transformers import AutoTokenizer, EsmModel"
c11 = src(11)
assert c11.count(CUT) == 1, "cell 11 no longer starts its embedding work where expected"
assert "def seq_of(" in c11.split(CUT)[0], "seq_of is no longer above the embedding work"
cells[11]["source"] = c11[:c11.index(CUT)]

cells[0]["source"] = (
    "# Phase 353a - is the final layer the wrong layer?\n"
    "\n"
    "Every language-model embedding in this project comes from `last_hidden_state`, in all four streams the shipped model\n"
    "uses, and no phase has ever varied depth. The final layer of a masked language model is the one most specialised for\n"
    "token reconstruction, and for structural tasks it is routinely not the most informative. Phase 334 concluded the\n"
    "ceiling needs better residue probabilities; this asks whether the representation they are built from was chosen well.\n"
    "\n"
    "This is stage 1: a linear probe on raw per-residue embeddings, no structure, no topology, no graph, so it isolates\n"
    "what the representation carries. It trains no EGNN and cannot move strict top-3, which stays 0.693. Its only job is\n"
    "to decide whether stage 2 is worth GPU time. 650M is probed and saved first, then 3B is attempted.\n"
    "Pre-registered in prereg353.md, including the pre-specified layer and the gate.\n")

PROBE_CELLS = [
    ("mark", "## Cell 6 - Probe subsample and sequences (prereg353.md: 200 CV chains, RandomState(353), chains not residues)"),
    ("code", r'''
import gc
from sklearn.metrics import average_precision_score, roc_auc_score

ONLY = __ONLY__        # prereg353.md: the layer grid, the subsample and the probe are unchanged
SUFFIX = "_" + "_".join(ONLY) if len(ONLY) < 2 else ""
NSUB, NBOOT, ALPHA = 200, 4000, 0.05
PROBE = dict(lr=1e-3, wd=1e-4, epochs=60, batch=8192, seed=353)
rs_ = np.random.RandomState(353)
SUB = [CV[i] for i in sorted(rs_.choice(len(CV), NSUB, replace=False))]
assert len({(str(d.pdb_id), str(d.chain_id)) for d in SUB}) == NSUB

NRES = sum(d.num_nodes for d in SUB); NPOS = sum(int(d.y.sum()) for d in SUB)
print(f"probe subsample {len(SUB)} chains, {NRES:,} residues, {NPOS:,} positives ({NPOS/NRES:.3%})", flush=True)
for f in range(4):
    ch = [d for d in SUB if d.fold == f]
    print(f"  fold {f}: {len(ch)} chains, {sum(d.num_nodes for d in ch):,} residues, {sum(int(d.y.sum()) for d in ch):,} positives")

Y = np.concatenate([d.y.numpy().astype(np.float32) for d in SUB])
FOLD = np.concatenate([np.full(d.num_nodes, int(d.fold), np.int64) for d in SUB])
CIDX = np.concatenate([np.full(d.num_nodes, k, np.int64) for k, d in enumerate(SUB)])
assert len(Y) == NRES

t_ = time.time()
SEQ = []
for d in SUB:
    s = seq_of(str(d.pdb_id), str(d.chain_id))
    assert len(s) == d.num_nodes, f"{d.pdb_id}_{d.chain_id}: seq {len(s)} vs {d.num_nodes}"
    SEQ.append(s)
print(f"sequences for {len(SEQ)} chains [{(time.time()-t_)/60:.1f}m]", flush=True)
'''),
    ("mark", "## Cell 7 - Layer extraction and the probe (identical hyperparameters for every layer, prereg353.md)"),
    ("code", r'''
from transformers import AutoTokenizer, EsmModel

@torch.no_grad()
def layers_of(mdl, tk, seq, idxs, CH=1000):
    """Per-residue hidden states at the given hidden_states indices, one forward pass for all of them.
    Index 0 is the embedding output, so idx == n_layers is last_hidden_state and reproduces current practice."""
    n = -(-len(seq) // CH); size = -(-len(seq) // n); out = {i: [] for i in idxs}
    for a in range(0, len(seq), size):
        ids = tk(seq[a:a + size], return_tensors="pt").to(DEVICE)
        with torch.autocast("cuda", dtype=torch.float16, enabled=DEVICE.type == "cuda"):
            hs = mdl(**ids, output_hidden_states=True).hidden_states
        for i in idxs:
            out[i].append(hs[i][0, 1:-1].half().cpu())
    return {i: torch.cat(out[i]) for i in idxs}


def probe(X):
    """Linear probe, fold-out predictions pooled over the four folds. Standardisation uses training-fold
    statistics only (prereg353.md: a fairness requirement, since layers differ in activation scale)."""
    pred = np.zeros(len(Y), np.float32)
    for f in range(4):
        tr = FOLD != f; te = ~tr
        Xtr = X[tr].to(DEVICE).float()
        mu = Xtr.mean(0, keepdim=True); sd = Xtr.std(0, keepdim=True).clamp(min=1e-6)
        Xtr = (Xtr - mu) / sd
        ytr = torch.from_numpy(Y[tr]).to(DEVICE)
        pw = torch.tensor([(len(ytr) - ytr.sum().item()) / max(ytr.sum().item(), 1.0)], device=DEVICE)
        torch.manual_seed(PROBE["seed"])
        lin = nn.Linear(X.shape[1], 1).to(DEVICE)
        opt = torch.optim.AdamW(lin.parameters(), lr=PROBE["lr"], weight_decay=PROBE["wd"])
        crit = nn.BCEWithLogitsLoss(pos_weight=pw)
        g = torch.Generator().manual_seed(PROBE["seed"])
        for ep in range(PROBE["epochs"]):
            perm = torch.randperm(len(ytr), generator=g)
            for a in range(0, len(ytr), PROBE["batch"]):
                b = perm[a:a + PROBE["batch"]].to(DEVICE)
                opt.zero_grad(); crit(lin(Xtr[b]).squeeze(-1), ytr[b]).backward(); opt.step()
        del Xtr, ytr
        with torch.no_grad():
            Xte = X[te].to(DEVICE).float()
            pred[te] = torch.sigmoid(lin((Xte - mu) / sd).squeeze(-1)).cpu().numpy()
        del Xte, lin, mu, sd; torch.cuda.empty_cache()
    return pred


# shared chain draws, so every layer-against-final comparison is paired on the same resample
NCHA = len(SUB)
GRP = [np.where(CIDX == c)[0] for c in range(NCHA)]
_rg = np.random.default_rng(353)
DRAWS = [np.concatenate([GRP[k] for k in _rg.integers(0, NCHA, NCHA)]) for _ in range(NBOOT)]
print(f"pre-drew {len(DRAWS)} shared chain bootstraps", flush=True)

# the 3B repo id is esm2_t36_3B_UR50D; the first run of this phase passed "esm2_t36_3B", which is the string
# the project's filenames and dataset slugs use, and HuggingFace rejected it. Recorded in prereg353.md.
MODELS = [("650M", "facebook/esm2_t33_650M_UR50D", 33, [8, 12, 17, 19, 22, 25, 27, 30, 33], 22),
          ("3B",   "facebook/esm2_t36_3B_UR50D",   36, [9, 14, 18, 21, 24, 27, 30, 33, 36], 24)]
MODELS = [m for m in MODELS if m[0] in ONLY]
RESULT = dict(nsub=NSUB, nres=int(NRES), npos=int(NPOS), nboot=NBOOT, probe=PROBE,
              chains=[f"{d.pdb_id}_{d.chain_id}" for d in SUB], models={})


def report(tag, nlayer, idxs, prespec, P):
    """P maps hidden_states index -> pooled fold-out prediction. Final layer is idxs[-1] == nlayer."""
    last = nlayer
    ap = {i: float(average_precision_score(Y, P[i])) for i in idxs}
    roc = {i: float(roc_auc_score(Y, P[i])) for i in idxs}
    base = ap[last]
    d_boot = {}
    for i in idxs:
        if i == last: continue
        d_boot[i] = np.array([average_precision_score(Y[ii], P[i][ii]) - average_precision_score(Y[ii], P[last][ii])
                              for ii in DRAWS])
    def ci(v, alpha):
        return [float(np.percentile(v, 100 * alpha / 2)), float(np.percentile(v, 100 * (1 - alpha / 2)))]
    best = max((i for i in idxs if i != last), key=lambda i: ap[i])
    nc = len(idxs) - 1
    out = dict(n_layers=nlayer, layers=idxs, prespecified=prespec, last=last,
               ap={str(i): ap[i] for i in idxs}, roc={str(i): roc[i] for i in idxs},
               ap_last=base,
               prespec_delta=float(d_boot[prespec].mean()), prespec_rel=float(d_boot[prespec].mean() / base),
               prespec_ci=ci(d_boot[prespec], ALPHA),
               argmax_layer=int(best), argmax_delta=float(d_boot[best].mean()),
               argmax_rel=float(d_boot[best].mean() / base),
               argmax_ci_bonferroni=ci(d_boot[best], ALPHA / nc), n_comparisons=nc,
               rel_by_layer={str(i): float(d_boot[i].mean() / base) for i in idxs if i != last})
    gate_pre = out["prespec_rel"] >= 0.05 and out["prespec_ci"][0] > 0
    gate_arg = out["argmax_rel"] >= 0.05 and out["argmax_ci_bonferroni"][0] > 0
    out["gate_prespecified"] = bool(gate_pre); out["gate_argmax"] = bool(gate_arg)
    out["gate"] = bool(gate_pre or gate_arg)
    print(f"\n=== {tag}: probe PR by hidden_states index (final layer {last} = current practice) ===")
    for i in idxs:
        mark = "  <- current" if i == last else ("  <- pre-specified" if i == prespec else "")
        rel = "" if i == last else f"  rel {d_boot[i].mean()/base:+.1%}"
        print(f"  layer {i:2d} (depth {i/nlayer:.2f})  PR {ap[i]:.4f}  ROC {roc[i]:.4f}{rel}{mark}")
    print(f"  PRE-SPECIFIED layer {prespec}: {out['prespec_delta']:+.4f} ({out['prespec_rel']:+.1%}) "
          f"95% [{out['prespec_ci'][0]:+.4f}, {out['prespec_ci'][1]:+.4f}]  gate {gate_pre}")
    print(f"  ARGMAX (exploratory) layer {best}: {out['argmax_delta']:+.4f} ({out['argmax_rel']:+.1%}) "
          f"Bonferroni 95% [{out['argmax_ci_bonferroni'][0]:+.4f}, {out['argmax_ci_bonferroni'][1]:+.4f}]  gate {gate_arg}")
    print(f"  GATE for stage 2 on {tag}: {out['gate']}", flush=True)
    return out


for tag, name, nlayer, idxs, prespec in MODELS:
    assert idxs[-1] == nlayer and prespec in idxs
    t0 = time.time()
    try:
        HF_REV = dict([("facebook/esm2_t33_650M_UR50D", "08e4846e537177426273712802403f7ba8261b6c"), ("facebook/esm2_t36_3B_UR50D", "476b639933c8baad5ad09a60ac1a87f987b656fc"), ("westlake-repl/SaProt_650M_PDB", "6f7468fdd0cdffe7e780bd4f57fa291df6b01867"), ("Rostlab/prot_t5_xl_half_uniref50-enc", "94a6abc029ae13029317b140b7424e012bf8dfbf"), ("Rostlab/ProstT5", "d7d097d5bf9a993ab8f68488b4681d6ca70db9e5"), ("ElnaggarLab/ankh-large", "74b371dbfa3ee0a05d32ae74df0c2e0b82d6b9a6")])   # Phase 407: HuggingFace repositories are mutable; pin the commit, not the branch
        tk = AutoTokenizer.from_pretrained(name, revision=HF_REV[name])
        mdl = EsmModel.from_pretrained(name, revision=HF_REV[name], add_pooling_layer=False,
                                       torch_dtype=torch.float16 if DEVICE.type == "cuda" else torch.float32)
        mdl = mdl.to(DEVICE).eval()
    except Exception as e:
        print(f"{tag}: model unavailable, skipped ({type(e).__name__}: {str(e)[:160]})", flush=True)
        RESULT["models"][tag] = dict(error=f"{type(e).__name__}: {str(e)[:300]}")
        json.dump(RESULT, open(WORK / f"phase353a_probe{SUFFIX}.json", "w"), indent=1)
        continue
    X = {i: [] for i in idxs}
    for k, s in enumerate(SEQ):
        L = layers_of(mdl, tk, s, idxs)
        for i in idxs:
            assert L[i].shape[0] == len(s), f"{tag} chain {k}: {L[i].shape[0]} vs {len(s)}"
            X[i].append(L[i])
        if (k + 1) % 50 == 0: print(f"  {tag} {k+1}/{len(SEQ)} [{(time.time()-t0)/60:.1f}m]", flush=True)
    del mdl, tk; gc.collect(); torch.cuda.empty_cache()
    X = {i: torch.cat(X[i]) for i in idxs}
    assert all(X[i].shape[0] == NRES for i in idxs)
    print(f"{tag}: extracted {len(idxs)} layers, dim {X[idxs[0]].shape[1]} [{(time.time()-t0)/60:.1f}m]", flush=True)
    P = {}
    for i in idxs:
        P[i] = probe(X[i]); del X[i]
        print(f"  {tag} layer {i} probed [{(time.time()-t0)/60:.1f}m]", flush=True)
    del X; gc.collect()
    RESULT["models"][tag] = report(tag, nlayer, idxs, prespec, P)
    del P; gc.collect()
    json.dump(RESULT, open(WORK / f"phase353a_probe{SUFFIX}.json", "w"), indent=1)
    print(f"saved after {tag} [{(time.time()-t0)/60:.1f}m]", flush=True)

G = {k: v.get("gate") for k, v in RESULT["models"].items()}
RESULT["gate_any"] = bool(any(v for v in G.values() if v is not None))
json.dump(RESULT, open(WORK / f"phase353a_probe{SUFFIX}.json", "w"), indent=1)
print(f"\ngates {G}  ->  stage 2 justified: {RESULT['gate_any']}")
print("done")
'''),
]

keep = cells[:12]
for kind, body in PROBE_CELLS:
    body = body.replace("__ONLY__", repr(ONLY))
    if kind == "mark":
        keep.append({"cell_type": "markdown", "metadata": {}, "source": body})
    else:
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

SUF = f"-{TAG}" if TAG else ""
d = ROOT_OUT / f"353a{SUF}"; d.mkdir(parents=True, exist_ok=True)
o = d / f"phase353a_probe{SUF.replace('-', '_')}.ipynb"; o.write_text(json.dumps(nb, indent=1) + "\n")
meta = json.load(open(tmp / "349" / "kernel-metadata.json"))
meta.update(id=f"blackpearls1/phase353a-layer-probe{SUF}",
            title=f"Phase353a Layer Probe{SUF.replace('-', ' ').title()}", code_file=o.name)
(d / "kernel-metadata.json").write_text(json.dumps(meta, indent=2) + "\n")
print("wrote", o, f"({len(cells)} cells)")
print("meta", meta["id"], meta.get("enable_gpu"), meta.get("machine_shape"))
