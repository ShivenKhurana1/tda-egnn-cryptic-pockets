#!/usr/bin/env python3
"""Phase 355b: the pre-registered comparison. Extracts Boltz-2's trunk single representation for the Phase 353a subsample,
protein sequence only, and probes esm / boltz / both on the same instrument Phases 353a and 354 used. Primary is `both`
against `esm`: does the structure model's trunk add information ESM2 does not already have?
Design and gate are fixed in prereg355.md, including everything 355a resolved. usage: build_nb355b.py <output_root> [--budget H]
"""
import json, subprocess, sys, tempfile
from pathlib import Path

ARGS = [a for a in sys.argv[1:] if not a.startswith("--")]
OPT = {sys.argv[i]: sys.argv[i + 1] for i in range(1, len(sys.argv) - 1) if sys.argv[i].startswith("--")}
BUDGET_H = float(OPT.get("--budget", 9.0))
ROOT_OUT = Path(ARGS[0]).resolve()
HERE = Path(__file__).resolve().parent

tmp = Path(tempfile.mkdtemp())
subprocess.run([sys.executable, str(HERE.parent / "phase349" / "build_nb349.py"), str(tmp)],
               check=True, capture_output=True)
nb = json.load(open(tmp / "349" / "phase349_heads_cv.ipynb")); cells = nb["cells"]
src = lambda i: cells[i]["source"] if isinstance(cells[i]["source"], str) else "".join(cells[i]["source"])

CUT = "from transformers import AutoTokenizer, EsmModel"
c11 = src(11)
assert c11.count(CUT) == 1 and "def seq_of(" in c11.split(CUT)[0]
cells[11]["source"] = c11[:c11.index(CUT)]

cells[0]["source"] = (
    "# Phase 355b - does Boltz-2's trunk carry pocket information ESM2 does not?\n"
    "\n"
    "Phases 353 and 354 closed the representation question for sequence models. All four language models in the shipped\n"
    "pipeline are sequence models, and the internal state of a structure-prediction model has never entered this project:\n"
    "Phases 343 to 345 used Boltz-2's outputs, never its representations.\n"
    "\n"
    "Three arms on Phase 353a's instrument: `esm` (frozen 650M final layer, 1280), `boltz` (trunk single representation,\n"
    "384), `both` (concatenated). PRIMARY is `both` against `esm`, because the pipeline already has ESM2 and three other\n"
    "language models, so an arm that merely matches it is not interesting. Gate +5 percent relative with the interval\n"
    "excluding zero, the same bar Phases 353 and 354 used.\n"
    "\n"
    "Boltz gets the apo SEQUENCE ONLY: no ligand, no SMILES, no pocket, no coordinates. With the MSA server, so this\n"
    "measures the Boltz PIPELINE against ESM2, coevolution included, not one architecture against another.\n"
    "Pre-registered in prereg355.md, 355a's resolutions included. Strict top-3 stays 0.693.\n")

CELLS = [
    ("mark", "## Cell 6 - Instrument and the frozen ESM reference (Phase 353a's subsample, RandomState(353))"),
    ("code", r'''
import subprocess, shutil, gc
from sklearn.metrics import average_precision_score, roc_auc_score

NSUB, NBOOT, ALPHA, N_SEEDS = 200, 4000, 0.05, 5
HEAD_EPOCHS, HEAD_LR, WD, HBATCH, ES_FRAC = 60, 1e-3, 1e-4, 8192, 0.08
BUDGET = __BUDGET__ * 3600
W = Path("/kaggle/temp"); OUT = Path("/kaggle/working")

rs_ = np.random.RandomState(353)
SUB = [CV[i] for i in sorted(rs_.choice(len(CV), NSUB, replace=False))]
KEY = [f"{d.pdb_id}_{d.chain_id}" for d in SUB]
assert len(set(KEY)) == NSUB
SEQ = {}
for d, k in zip(SUB, KEY):
    s = seq_of(str(d.pdb_id), str(d.chain_id)); assert len(s) == d.num_nodes
    SEQ[k] = s
LEN = np.array([len(SEQ[k]) for k in KEY])
print(f"{NSUB} chains; length min {LEN.min()} median {int(np.median(LEN))} mean {LEN.mean():.0f} max {LEN.max()}", flush=True)

Y  = {k: d.y.numpy().astype(np.float32) for d, k in zip(SUB, KEY)}
FLD = {k: int(d.fold) for d, k in zip(SUB, KEY)}

# frozen ESM2-650M final layer, the reference arm and the same features Phases 353a and 354 used
from transformers import AutoTokenizer, EsmModel
PLM_NAME = "facebook/esm2_t33_650M_UR50D"
HF_REV = dict([("facebook/esm2_t33_650M_UR50D", "08e4846e537177426273712802403f7ba8261b6c"), ("facebook/esm2_t36_3B_UR50D", "476b639933c8baad5ad09a60ac1a87f987b656fc"), ("westlake-repl/SaProt_650M_PDB", "6f7468fdd0cdffe7e780bd4f57fa291df6b01867"), ("Rostlab/prot_t5_xl_half_uniref50-enc", "94a6abc029ae13029317b140b7424e012bf8dfbf"), ("Rostlab/ProstT5", "d7d097d5bf9a993ab8f68488b4681d6ca70db9e5"), ("ElnaggarLab/ankh-large", "74b371dbfa3ee0a05d32ae74df0c2e0b82d6b9a6")])   # Phase 407: HuggingFace repositories are mutable; pin the commit, not the branch
tk = AutoTokenizer.from_pretrained(PLM_NAME, revision=HF_REV[PLM_NAME])
pl = EsmModel.from_pretrained(PLM_NAME, revision=HF_REV[PLM_NAME], add_pooling_layer=False).to(DEVICE).eval()
@torch.no_grad()
def esm_of(seq, CH=1000):
    n = -(-len(seq) // CH); size = -(-len(seq) // n); outs = []
    for a in range(0, len(seq), size):
        ids = tk(seq[a:a + size], return_tensors="pt").to(DEVICE)
        with torch.autocast("cuda", dtype=torch.float16, enabled=DEVICE.type == "cuda"):
            outs.append(pl(**ids).last_hidden_state[0, 1:-1].float().cpu())
    return torch.cat(outs)
t_ = time.time()
ESM = {}
for k in KEY:
    ESM[k] = esm_of(SEQ[k]).half()
    assert ESM[k].shape == (len(SEQ[k]), 1280)
del pl; torch.cuda.empty_cache(); gc.collect()
print(f"frozen ESM features for {len(ESM)} chains [{(time.time()-t_)/60:.1f}m]", flush=True)
'''),
    ("mark", "## Cell 7 - Install Boltz 2.2.1 in its own Python 3.11 environment (Phase 343's recipe)"),
    ("code", r'''
t0 = time.time()
def run(c, check=True, tail=400):
    r = subprocess.run(c, shell=True, text=True, capture_output=True)
    print("$", c); print(((r.stdout or "") + (r.stderr or ""))[-tail:].rstrip(), flush=True)
    assert not check or r.returncode == 0, f"exit {r.returncode}"
    return r
run("pip -q install -U uv")
run("uv python install 3.11")
run("uv venv --python 3.11 /kaggle/temp/bz")
run("uv pip install --python /kaggle/temp/bz/bin/python torch --index-url https://download.pytorch.org/whl/cu124", tail=200)
run("uv pip install --python /kaggle/temp/bz/bin/python boltz==2.2.1", tail=200)
PYB = "/kaggle/temp/bz/bin/python"; BOLTZ = "/kaggle/temp/bz/bin/boltz"
print(f"install {(time.time()-t0)/60:.1f}m", flush=True)
'''),
    ("mark", "## Cell 8 - Boltz trunk extraction: sequence only, MSA server, random order, 9 h guard, save per chain"),
    ("code", r'''
IND = W / "in"; IND.mkdir(exist_ok=True)
ORDER = [KEY[i] for i in np.random.RandomState(355).permutation(NSUB)]   # prereg355.md: random, never length-ordered
BOLTZ_S = {}; FAILED = {}; SECS = {}
T0 = time.time()


def extract_s(od, n):
    """Find the single representation in whatever Boltz wrote: the array whose last dim is 384 and which has an
    axis equal to the chain length. Asserted rather than assumed, because the npz key names are not documented."""
    files = sorted(od.rglob("*.npz"), key=lambda f: (0 if "embed" in f.name.lower() else 1, f.name))
    cands = []
    for f in files:
        try: z = np.load(f)
        except Exception: continue
        for key in z.files:
            a = z[key]
            if a.ndim >= 2 and a.shape[-1] == 384 and n in a.shape:
                cands.append((f.name, key, a.squeeze()))
        if cands: break      # the writer's embeddings_ file is searched first and wins
    return cands


for i, k in enumerate(ORDER):
    if time.time() - T0 > BUDGET:
        print(f"budget reached after {len(BOLTZ_S)} chains", flush=True); break
    n = len(SEQ[k]); od = W / f"o_{k}"
    y = IND / f"{k}.yaml"
    y.write_text(f"version: 1\nsequences:\n  - protein:\n      id: A\n      sequence: {SEQ[k]}\n")
    t1 = time.time()
    r = subprocess.run(f"{BOLTZ} predict {y} --use_msa_server --out_dir {od} --write_embeddings "
                       f"--diffusion_samples 1 --output_format mmcif --override",
                       shell=True, text=True, capture_output=True)
    dt = time.time() - t1
    try:
        assert r.returncode == 0, f"exit {r.returncode}: {(r.stderr or '')[-300:]}"
        cands = extract_s(od, n)
        assert cands, f"no [.., {n}, 384] array in {[p.name for p in od.rglob('*.npz')]}"
        if not BOLTZ_S:
            print("  all npz written:", [p.name for p in sorted(od.rglob("*.npz"))], flush=True)
            print("  single-representation candidates:", [(f, key, tuple(a.shape)) for f, key, a in cands], flush=True)
        fn, key, a = cands[0]
        a = a.reshape(-1, 384) if a.ndim > 2 else a
        assert a.shape == (n, 384), f"{a.shape} vs ({n}, 384)"
        BOLTZ_S[k] = torch.from_numpy(np.ascontiguousarray(a)).half()
        SECS[k] = round(dt, 1)
    except Exception as e:
        FAILED[k] = f"{type(e).__name__}: {str(e)[:300]}"
        print(f"  {k} FAILED after {dt:.0f}s: {FAILED[k][:160]}", flush=True)
    shutil.rmtree(od, ignore_errors=True)        # the pair representation alone is up to 320 MB per chain
    if (i + 1) % 10 == 0 or i < 3:
        torch.save(dict(s=BOLTZ_S, failed=FAILED, secs=SECS), OUT / "phase355b_trunk.pt")
        el = (time.time() - T0) / 3600
        print(f"  {i+1}/{NSUB} attempted, {len(BOLTZ_S)} ok, {len(FAILED)} failed, {el:.2f}h "
              f"(median {int(np.median(list(SECS.values()))) if SECS else 0}s/chain)", flush=True)

torch.save(dict(s=BOLTZ_S, failed=FAILED, secs=SECS), OUT / "phase355b_trunk.pt")
DONE = [k for k in KEY if k in BOLTZ_S]
print(f"\nextracted {len(DONE)} of {NSUB}; failed {len(FAILED)}; "
      f"median {int(np.median(list(SECS.values()))) if SECS else 0}s/chain; {(time.time()-T0)/3600:.2f}h", flush=True)
if FAILED:
    from collections import Counter
    print("failure kinds:", Counter(v.split(":")[0] for v in FAILED.values()).most_common())
dl = np.array([len(SEQ[k]) for k in DONE])
print(f"completed-subset length: median {int(np.median(dl))} mean {dl.mean():.0f} max {dl.max()} "
      f"(full 200: median {int(np.median(LEN))} mean {LEN.mean():.0f})")
print("fold counts:", {f: sum(FLD[k] == f for k in DONE) for f in range(4)})
'''),
    ("mark", "## Cell 9 - The probe on the completed subset: esm, boltz, both"),
    ("code", r'''
assert len(DONE) >= 40, f"only {len(DONE)} chains completed; too few for the pre-registered comparison"
for f in range(4):
    assert sum(FLD[k] == f for k in DONE) >= 5, f"fold {f} has too few completed chains"

ROWS, yy, ff, cc = {}, [], [], []
off = 0
for j, k in enumerate(DONE):
    n = len(SEQ[k]); ROWS[k] = np.arange(off, off + n); off += n
    yy.append(Y[k]); ff.append(np.full(n, FLD[k])); cc.append(np.full(n, j))
YV = np.concatenate(yy); FOLD = np.concatenate(ff); CIDX = np.concatenate(cc)
NRES = len(YV); NCHA = len(DONE)
print(f"probe set: {NCHA} chains, {NRES:,} residues, {int(YV.sum()):,} positives ({YV.mean():.3%})", flush=True)

FEAT = {"esm":   torch.cat([ESM[k] for k in DONE]),
        "boltz": torch.cat([BOLTZ_S[k] for k in DONE])}
FEAT["both"] = torch.cat([FEAT["esm"], FEAT["boltz"]], dim=1)
for a, v in FEAT.items(): print(f"  {a:6s} {tuple(v.shape)}")

GRP = [np.where(CIDX == c)[0] for c in range(NCHA)]
_rg = np.random.default_rng(355)
DRAWS = [np.concatenate([GRP[k] for k in _rg.integers(0, NCHA, NCHA)]) for _ in range(NBOOT)]
pooled = lambda y, p: float(average_precision_score(y, p))


def probe(X, seed):
    """Phases 353a and 354's probe: linear head, training-fold standardisation, epoch by pooled PR on an 8 percent carve."""
    pred = np.zeros(NRES, np.float32)
    for f in range(4):
        pool = [c for c in range(NCHA) if FLD[DONE[c]] != f]
        rs = np.random.RandomState(1000 * seed + f); idx = rs.permutation(len(pool))
        n_es = max(int(round(ES_FRAC * len(pool))), 4)
        es_ch = [pool[j] for j in idx[:n_es]]; tr_ch = [pool[j] for j in idx[n_es:]]
        rtr = np.concatenate([GRP[c] for c in tr_ch]); res_ = np.concatenate([GRP[c] for c in es_ch])
        Xtr = X[rtr].to(DEVICE).float()
        mu = Xtr.mean(0, keepdim=True); sd = Xtr.std(0, keepdim=True).clamp(min=1e-6)
        Xtr = (Xtr - mu) / sd
        ytr = torch.from_numpy(YV[rtr]).to(DEVICE)
        Xes = (X[res_].to(DEVICE).float() - mu) / sd
        pw = torch.tensor([(len(ytr) - ytr.sum().item()) / max(ytr.sum().item(), 1.0)], device=DEVICE)
        torch.manual_seed(seed)
        lin = nn.Linear(X.shape[1], 1).to(DEVICE)
        opt = torch.optim.AdamW(lin.parameters(), lr=HEAD_LR, weight_decay=WD)
        crit = nn.BCEWithLogitsLoss(pos_weight=pw)
        g = torch.Generator().manual_seed(seed)
        best, state = -1.0, None
        for ep in range(HEAD_EPOCHS):
            perm = torch.randperm(len(ytr), generator=g)
            for a in range(0, len(ytr), HBATCH):
                b = perm[a:a + HBATCH].to(DEVICE)
                opt.zero_grad(); crit(lin(Xtr[b]).squeeze(-1), ytr[b]).backward(); opt.step()
            with torch.no_grad():
                s_ = pooled(YV[res_], torch.sigmoid(lin(Xes).squeeze(-1)).cpu().numpy())
            if s_ > best: best, state = s_, {kk: vv.detach().clone() for kk, vv in lin.state_dict().items()}
        lin.load_state_dict(state)
        with torch.no_grad():
            te = FOLD == f
            pred[te] = torch.sigmoid(lin((X[te].to(DEVICE).float() - mu) / sd).squeeze(-1)).cpu().numpy()
        del Xtr, Xes, ytr, lin; torch.cuda.empty_cache()
    return pred


P = {}
for a in ("esm", "boltz", "both"):
    P[a] = []
    for s in range(N_SEEDS):
        p = probe(FEAT[a], s); P[a].append(p)
        print(f"  {a:6s} seed {s}: fold-out PR {pooled(YV, p):.4f}", flush=True)
MEAN = {a: np.mean(P[a], 0) for a in P}
SUM = {a: dict(ap=pooled(YV, MEAN[a]), roc=float(roc_auc_score(YV, MEAN[a])),
               per_seed=[round(pooled(YV, p), 4) for p in P[a]]) for a in P}
print()
for a, v in SUM.items(): print(f"  {a:6s} seed-averaged PR {v['ap']:.4f}  ROC {v['roc']:.4f}  per seed {v['per_seed']}")
'''),
    ("mark", "## Cell 10 - Primary: both vs esm, with boltz vs esm as the secondary"),
    ("code", r'''
RES = dict(nsub=NSUB, n_done=len(DONE), nres=int(NRES), npos=int(YV.sum()), nboot=NBOOT, seeds=N_SEEDS,
           msa=True, failed=FAILED, secs_median=(int(np.median(list(SECS.values()))) if SECS else None),
           len_done=dict(median=int(np.median(dl)), mean=float(dl.mean()), max=int(dl.max())),
           len_full=dict(median=int(np.median(LEN)), mean=float(LEN.mean()), max=int(LEN.max())),
           summary=SUM, comparisons={})

def compare(arm, ref):
    base = pooled(YV, MEAN[ref])
    d = np.array([pooled(YV[i], MEAN[arm][i]) - pooled(YV[i], MEAN[ref][i]) for i in DRAWS])
    ps = [pooled(YV, P[arm][s]) - pooled(YV, P[ref][s]) for s in range(N_SEEDS)]
    ci = [float(np.percentile(d, 2.5)), float(np.percentile(d, 97.5))]
    rel = float(d.mean() / base)
    sd = float(np.std(ps, ddof=1)); floor = 2.78 * sd / np.sqrt(len(ps))
    gate = rel >= 0.05 and ci[0] > 0
    o = dict(arm=arm, ref=ref, base=base, delta=float(d.mean()), rel=rel, ci=ci,
             per_seed=[round(x, 4) for x in ps], seed_sd=sd, resolvable_floor=floor, gate=bool(gate))
    print(f"\n{arm} vs {ref}: {d.mean():+.4f} ({rel:+.1%}) 95% [{ci[0]:+.4f}, {ci[1]:+.4f}]")
    print(f"  per-seed deltas {o['per_seed']}  sd {sd:.4f}  floor {floor:+.4f}")
    print(f"  gate (>= +5% and CI excludes zero): {gate}")
    return o

RES["comparisons"]["primary"] = compare("both", "esm")
RES["comparisons"]["secondary"] = compare("boltz", "esm")
RES["gate"] = RES["comparisons"]["primary"]["gate"]
json.dump(RES, open(OUT / "phase355b_result.json", "w"), indent=1)
print(f"\nGATE (primary, both vs esm): stage 2 justified: {RES['gate']}")
bar = 0.05 * RES["comparisons"]["primary"]["base"]
up = RES["comparisons"]["primary"]["ci"][1]
print(f"bar is +{bar:.4f}; primary upper interval bound is {up:+.4f}; "
      f"{'the bar is EXCLUDED' if up < bar else 'the bar is NOT excluded, so this declines rather than closes'}")
print("With MSAs this is the Boltz PIPELINE against ESM2, coevolution included, not architecture against architecture.")
print("done")
'''),
]

keep = cells[:12]
for kind, body in CELLS:
    if kind == "mark":
        keep.append({"cell_type": "markdown", "metadata": {}, "source": body})
    else:
        body = body.replace("__BUDGET__", str(BUDGET_H))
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

d = ROOT_OUT / "355b"; d.mkdir(parents=True, exist_ok=True)
o = d / "phase355b_trunk_probe.ipynb"; o.write_text(json.dumps(nb, indent=1) + "\n")
meta = json.load(open(tmp / "349" / "kernel-metadata.json"))
meta.update(id="blackpearls1/phase355b-boltz-trunk", title="Phase355b Boltz Trunk", code_file=o.name)
meta["enable_internet"] = True
(d / "kernel-metadata.json").write_text(json.dumps(meta, indent=2) + "\n")
print("wrote", o, f"({len(cells)} cells, budget {BUDGET_H}h)")
print("meta", meta["id"], meta.get("enable_gpu"), meta.get("machine_shape"), "internet", meta.get("enable_internet"))
