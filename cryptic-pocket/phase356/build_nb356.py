#!/usr/bin/env python3
"""Phase 356: the memorisation check. Extracts Boltz-2 trunk representations for Phase 333's 65 prospective chains,
every one of whose site-defining holo structures postdates Boltz-2's 2023-06-01 cutoff, trains the probe on 355b's
186 CV chains and tests on those 65. Design in prereg356.md, fixed before this ran. usage: build_nb356.py <out> [--budget H]
"""
import json, subprocess, sys, tempfile
from pathlib import Path

ARGS = [a for a in sys.argv[1:] if not a.startswith("--")]
OPT = {sys.argv[i]: sys.argv[i + 1] for i in range(1, len(sys.argv) - 1) if sys.argv[i].startswith("--")}
BUDGET_H = float(OPT.get("--budget", 7.0))
ROOT_OUT = Path(ARGS[0]).resolve()
HERE = Path(__file__).resolve().parent
DATES = json.load(open(HERE / "dates356.json"))
assert len(DATES) == 65 and all(v[2] >= "2024-01-31" for v in DATES.values())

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
    "# Phase 356 - is the Boltz trunk inferring the site, or recalling it?\n"
    "\n"
    "Phase 355b: the trunk single representation adds +0.0572 pooled PR (+17.4%) on top of frozen ESM2-650M.\n"
    "Phase 355c: that gain is residue-level, not capacity (`noise` is -0.0073), not chain-level statistics\n"
    "(`shuffle_within` is -0.0036) and not feature marginals (`mismatch` is -0.0140). One threat survived both.\n"
    "\n"
    "Boltz-2's structural training set runs to a 2023-06-01 PDB cutoff with a release window reaching January\n"
    "2024. CryptoBench's ligand-bound complexes are older, so the trunk may be RECALLING a holo complex rather\n"
    "than inferring that a site can open. Phase 342 is why that matters: retrieved homolog sites did find binding\n"
    "sites and did not pick the right one.\n"
    "\n"
    "Phase 333's 65 prospective chains settle it. Every one of their site-defining holo structures was deposited\n"
    "between 2024-05-15 and 2026-10-28, so none falls before the cutoff or inside the release window, and all 65\n"
    "are distinct cluster95 accessions. The probe trains on 355b's 186 CV chains and is tested on these 65.\n"
    "PRIMARY `both` against `esm`, +5% relative with the interval excluding zero. Strict top-3 stays 0.693.\n")

CELLS = [
    ("mark", "## Cell 6 - The 186 training chains, the 65 prospective test chains, and frozen ESM for both"),
    ("code", r'''
import gc, glob, shutil, time
from sklearn.metrics import average_precision_score, roc_auc_score

NSUB, NBOOT, N_SEEDS = 200, 4000, 5
HEAD_EPOCHS, HEAD_LR, WD, HBATCH, ES_FRAC = 60, 1e-3, 1e-4, 8192, 0.08
BOLTZ_CUTOFF = "2023-06-01"
BUDGET = __BUDGET__ * 3600
W = Path("/kaggle/temp"); OUT = Path("/kaggle/working")
DATES = json.loads(r"""__DATES__""")
assert len(DATES) == 65

# --- training chains: 355b's completed 186, rebuilt with the same draw -------------------------------------------
rs_ = np.random.RandomState(353)
SUB = [CV[i] for i in sorted(rs_.choice(len(CV), NSUB, replace=False))]
TRK_TR = torch.load(sorted(Path("/kaggle/input").rglob("phase355b_trunk.pt"))[0], map_location="cpu")["s"]
TR = []
for d in SUB:
    k = f"{d.pdb_id}_{d.chain_id}"
    if k not in TRK_TR: continue
    s = seq_of(str(d.pdb_id), str(d.chain_id)); assert len(s) == d.num_nodes
    assert TRK_TR[k].shape == (len(s), 384)
    TR.append(dict(key=k, seq=s, y=d.y.numpy().astype(np.float32), trunk=TRK_TR[k]))
assert len(TR) == 186, len(TR)
print(f"train: {len(TR)} CV chains with 355b trunk features", flush=True)

# --- test chains: Phase 333's prospective set --------------------------------------------------------------------
G = torch.load(sorted(Path("/kaggle/input").rglob("phase333a_prospective_graphs.pt"))[0],
               map_location="cpu", weights_only=False)["dataset"]
assert len(G) == 65, len(G)
ALPH = "ACDEFGHIKLMNPQRSTVWYX"                      # cells 0-11's alphabet, the training one
TE = []
for d in G:
    k = str(d.cb_key)
    n, apo_date, holo_date = DATES[k]
    assert d.num_nodes == n, (k, d.num_nodes, n)
    assert holo_date > BOLTZ_CUTOFF and holo_date >= "2024-01-31", (k, holo_date)
    seq = "".join(ALPH[j] for j in d.x[:, :21].argmax(1).tolist())
    assert len(seq) == n
    TE.append(dict(key=k, seq=seq, y=d.y.numpy().astype(np.float32), nx=seq.count("X"),
                   apo_seen=apo_date < BOLTZ_CUTOFF, holo_date=holo_date, apo_date=apo_date))
print(f"test: {len(TE)} prospective chains, holo dates {min(t['holo_date'] for t in TE)} to "
      f"{max(t['holo_date'] for t in TE)}, all after Boltz-2's {BOLTZ_CUTOFF} cutoff")
print(f"  apo seen by Boltz (pre-cutoff apo): {sum(t['apo_seen'] for t in TE)}; apo unseen: "
      f"{sum(not t['apo_seen'] for t in TE)}")
print(f"  positives {int(sum(t['y'].sum() for t in TE)):,} of {sum(len(t['seq']) for t in TE):,} residues "
      f"({sum(t['y'].sum() for t in TE)/sum(len(t['seq']) for t in TE):.3%})")
print(f"  unknown residues decoded as X: {sum(t['nx'] for t in TE)} over {sum(1 for t in TE if t['nx'])} chains "
      f"(Boltz may reject these; any such chain is counted as a failure, not silently dropped)", flush=True)

# --- frozen ESM2-650M final layer for all 251 chains -------------------------------------------------------------
from transformers import AutoTokenizer, EsmModel
PLM_NAME = "facebook/esm2_t33_650M_UR50D"
HF_REV = dict([("facebook/esm2_t33_650M_UR50D", "08e4846e537177426273712802403f7ba8261b6c"), ("facebook/esm2_t36_3B_UR50D", "476b639933c8baad5ad09a60ac1a87f987b656fc"), ("westlake-repl/SaProt_650M_PDB", "6f7468fdd0cdffe7e780bd4f57fa291df6b01867"), ("Rostlab/prot_t5_xl_half_uniref50-enc", "94a6abc029ae13029317b140b7424e012bf8dfbf"), ("Rostlab/ProstT5", "d7d097d5bf9a993ab8f68488b4681d6ca70db9e5"), ("ElnaggarLab/ankh-large", "74b371dbfa3ee0a05d32ae74df0c2e0b82d6b9a6")])   # Phase 407: HuggingFace repositories are mutable; pin the commit, not the branch
tkz = AutoTokenizer.from_pretrained(PLM_NAME, revision=HF_REV[PLM_NAME])
pl = EsmModel.from_pretrained(PLM_NAME, revision=HF_REV[PLM_NAME], add_pooling_layer=False).to(DEVICE).eval()
@torch.no_grad()
def esm_of(seq, CH=1000):
    n = -(-len(seq) // CH); size = -(-len(seq) // n); outs = []
    for a in range(0, len(seq), size):
        ids = tkz(seq[a:a + size], return_tensors="pt").to(DEVICE)
        with torch.autocast("cuda", dtype=torch.float16, enabled=DEVICE.type == "cuda"):
            outs.append(pl(**ids).last_hidden_state[0, 1:-1].float().cpu())
    return torch.cat(outs)
t_ = time.time()
for r in TR + TE:
    r["esm"] = esm_of(r["seq"]).half()
    assert r["esm"].shape == (len(r["seq"]), 1280)
del pl; torch.cuda.empty_cache(); gc.collect()
print(f"frozen ESM for {len(TR)+len(TE)} chains [{(time.time()-t_)/60:.1f}m]", flush=True)
'''),
    ("mark", "## Cell 7 - Install Boltz 2.2.1 (Phase 343's recipe, as in 355b)"),
    ("code", r'''
t0 = time.time()
def run(c, check=True, tail=300):
    r = subprocess.run(c, shell=True, text=True, capture_output=True)
    print("$", c); print(((r.stdout or "") + (r.stderr or ""))[-tail:].rstrip(), flush=True)
    assert not check or r.returncode == 0, f"exit {r.returncode}"
    return r
import subprocess
run("pip -q install -U uv")
run("uv python install 3.11")
run("uv venv --python 3.11 /kaggle/temp/bz")
run("uv pip install --python /kaggle/temp/bz/bin/python torch --index-url https://download.pytorch.org/whl/cu124", tail=200)
run("uv pip install --python /kaggle/temp/bz/bin/python boltz==2.2.1", tail=200)
BOLTZ = "/kaggle/temp/bz/bin/boltz"
print(f"install {(time.time()-t0)/60:.1f}m", flush=True)
'''),
    ("mark", "## Cell 8 - Trunk extraction for the 65 prospective chains, 355b's call with 355b's loader bug fixed"),
    ("code", r'''
IND = W / "in"; IND.mkdir(exist_ok=True)
ORDER = list(np.random.RandomState(356).permutation(len(TE)))
TRK_TE, FAILED, SECS = {}, {}, {}
T0 = time.time()


def extract_s(od, n):
    """355b scanned every npz and fell through into processed/constraints, where np.load's laziness turned a missing
    embeddings file into an unrelated allow_pickle error and hid the real cause. Read ONLY the embeddings file."""
    emb = [f for f in od.rglob("*.npz") if "embed" in f.name.lower()]
    if not emb:
        raise AssertionError(f"no embeddings npz; wrote {sorted(p.name for p in od.rglob('*.npz'))}")
    z = np.load(emb[0])
    assert "s" in z.files, f"{emb[0].name} holds {z.files}"
    a = np.asarray(z["s"]).squeeze()
    if a.ndim > 2: a = a.reshape(-1, a.shape[-1])
    assert a.shape == (n, 384), f"{emb[0].name} s is {a.shape}, expected ({n}, 384)"
    return a


for i, j in enumerate(ORDER):
    if time.time() - T0 > BUDGET:
        print(f"budget reached after {len(TRK_TE)} chains", flush=True); break
    r_ = TE[j]; k = r_["key"]; n = len(r_["seq"]); od = W / f"o_{k}"
    y = IND / f"{k}.yaml"
    y.write_text(f"version: 1\nsequences:\n  - protein:\n      id: A\n      sequence: {r_['seq']}\n")
    t1 = time.time()
    p = subprocess.run(f"{BOLTZ} predict {y} --use_msa_server --out_dir {od} --write_embeddings "
                       f"--diffusion_samples 1 --output_format mmcif --override",
                       shell=True, text=True, capture_output=True)
    dt = time.time() - t1
    try:
        assert p.returncode == 0, f"exit {p.returncode}: {(p.stderr or '')[-300:]}"
        TRK_TE[k] = torch.from_numpy(np.ascontiguousarray(extract_s(od, n))).half()
        SECS[k] = round(dt, 1)
    except Exception as e:
        FAILED[k] = f"{type(e).__name__}: {str(e)[:300]}"
        print(f"  {k} (n={n}) FAILED after {dt:.0f}s: {FAILED[k][:200]}", flush=True)
    shutil.rmtree(od, ignore_errors=True)
    if (i + 1) % 10 == 0 or i < 2:
        torch.save(dict(s=TRK_TE, failed=FAILED, secs=SECS), OUT / "phase356_trunk.pt")
        print(f"  {i+1}/{len(TE)} attempted, {len(TRK_TE)} ok, {len(FAILED)} failed, "
              f"{(time.time()-T0)/3600:.2f}h (median {int(np.median(list(SECS.values()))) if SECS else 0}s)", flush=True)

torch.save(dict(s=TRK_TE, failed=FAILED, secs=SECS), OUT / "phase356_trunk.pt")
TE = [t for t in TE if t["key"] in TRK_TE]
for t in TE: t["trunk"] = TRK_TE[t["key"]]
print(f"\nextracted {len(TE)} of 65; failed {len(FAILED)}; "
      f"median {int(np.median(list(SECS.values()))) if SECS else 0}s/chain; {(time.time()-T0)/3600:.2f}h")
if FAILED: print("failures:", {k: v[:90] for k, v in FAILED.items()})
print(f"surviving test set: {sum(t['apo_seen'] for t in TE)} apo-seen, {sum(not t['apo_seen'] for t in TE)} apo-unseen,"
      f" positives {sum(t['y'].sum() for t in TE)/sum(len(t['seq']) for t in TE):.3%}", flush=True)
'''),
    ("mark", "## Cell 9 - Train on the 186, test on the prospective chains"),
    ("code", r'''
assert len(TE) >= 40, f"only {len(TE)} prospective chains survived"

def stack(rows, arm, rng):
    out = []
    for r in rows:
        n = len(r["seq"]); e = r["esm"]
        if arm == "esm": out.append(e); continue
        if arm == "boltz": out.append(r["trunk"]); continue
        if arm == "both": b = r["trunk"]
        elif arm == "shuffle_within": b = r["trunk"][rng.permutation(n)]
        elif arm == "noise": b = torch.from_numpy(rng.standard_normal((n, 384)).astype(np.float16))
        else: raise ValueError(arm)
        out.append(torch.cat([e, b], 1))
    return torch.cat(out)

ytr = np.concatenate([r["y"] for r in TR]); yte = np.concatenate([r["y"] for r in TE])
ctr = np.concatenate([np.full(len(r["seq"]), i) for i, r in enumerate(TR)])
cte = np.concatenate([np.full(len(r["seq"]), i) for i, r in enumerate(TE)])
ARMS = ["esm", "both", "boltz", "noise", "shuffle_within"]
XTR, XTE = {}, {}
for a in ARMS:
    XTR[a] = stack(TR, a, np.random.RandomState(356356))
    XTE[a] = stack(TE, a, np.random.RandomState(356357))
    assert XTR[a].shape[1] == XTE[a].shape[1]
print(f"train {len(ytr):,} residues ({ytr.mean():.3%} pos), test {len(yte):,} residues ({yte.mean():.3%} pos)")
for a in ARMS: print(f"  {a:15s} {XTR[a].shape[1]:5d} cols")

GRP_TE = [np.where(cte == c)[0] for c in range(len(TE))]
_rg = np.random.default_rng(356)
DRAWS = [np.concatenate([GRP_TE[k] for k in _rg.integers(0, len(TE), len(TE))]) for _ in range(NBOOT)]
pooled = lambda y, p: float(average_precision_score(y, p))


def fit_predict(a, seed):
    """One linear head on all 186 training chains, epoch chosen on an 8 percent carve of THEM, never on the test set."""
    rs = np.random.RandomState(1000 + seed); idx = rs.permutation(len(TR))
    n_es = max(int(round(ES_FRAC * len(TR))), 4)
    es_c, tr_c = set(idx[:n_es].tolist()), set(idx[n_es:].tolist())
    rtr = np.concatenate([np.where(ctr == c)[0] for c in sorted(tr_c)])
    res_ = np.concatenate([np.where(ctr == c)[0] for c in sorted(es_c)])
    X = XTR[a]
    Xt = X[rtr].to(DEVICE).float()
    mu = Xt.mean(0, keepdim=True); sd = Xt.std(0, keepdim=True).clamp(min=1e-6)
    Xt = (Xt - mu) / sd
    yt = torch.from_numpy(ytr[rtr]).to(DEVICE)
    Xe = (X[res_].to(DEVICE).float() - mu) / sd
    pw = torch.tensor([(len(yt) - yt.sum().item()) / max(yt.sum().item(), 1.0)], device=DEVICE)
    torch.manual_seed(seed)
    lin = nn.Linear(X.shape[1], 1).to(DEVICE)
    opt = torch.optim.AdamW(lin.parameters(), lr=HEAD_LR, weight_decay=WD)
    crit = nn.BCEWithLogitsLoss(pos_weight=pw)
    g = torch.Generator().manual_seed(seed)
    best, state = -1.0, None
    for ep in range(HEAD_EPOCHS):
        pm = torch.randperm(len(yt), generator=g)
        for s0 in range(0, len(yt), HBATCH):
            b = pm[s0:s0 + HBATCH].to(DEVICE)
            opt.zero_grad(); crit(lin(Xt[b]).squeeze(-1), yt[b]).backward(); opt.step()
        with torch.no_grad():
            sc = pooled(ytr[res_], torch.sigmoid(lin(Xe).squeeze(-1)).cpu().numpy())
        if sc > best: best, state = sc, {kk: vv.detach().clone() for kk, vv in lin.state_dict().items()}
    lin.load_state_dict(state)
    with torch.no_grad():
        pr = torch.sigmoid(lin((XTE[a].to(DEVICE).float() - mu) / sd).squeeze(-1)).cpu().numpy()
    del Xt, Xe, yt, lin; torch.cuda.empty_cache()
    return pr, best


P, t0 = {}, time.time()
for a in ARMS:
    P[a] = [fit_predict(a, s)[0] for s in range(N_SEEDS)]
    print(f"  {a:15s} test PR per seed {[round(pooled(yte, p), 4) for p in P[a]]}  [{(time.time()-t0)/60:.1f}m]", flush=True)
MEAN = {a: np.mean(P[a], 0) for a in ARMS}
SUM = {a: dict(ap=pooled(yte, MEAN[a]), roc=float(roc_auc_score(yte, MEAN[a])), dims=int(XTR[a].shape[1]),
               per_seed=[round(pooled(yte, p), 4) for p in P[a]]) for a in ARMS}
print()
for a in ARMS: print(f"  {a:15s} {SUM[a]['dims']:5d} cols  prospective PR {SUM[a]['ap']:.4f}  ROC {SUM[a]['roc']:.4f}")
'''),
    ("mark", "## Cell 10 - The gate, and the apo-date gradient as a declared descriptive secondary"),
    ("code", r'''
def compare(arm, ref, draws=DRAWS, y=yte, M=None):
    M = M or MEAN
    base = pooled(y, M[ref])
    d = np.array([pooled(y[i], M[arm][i]) - pooled(y[i], M[ref][i]) for i in draws])
    ps = [pooled(y, P[arm][s]) - pooled(y, P[ref][s]) for s in range(N_SEEDS)]
    ci = [float(np.percentile(d, 2.5)), float(np.percentile(d, 97.5))]
    rel = float(d.mean() / base)
    o = dict(arm=arm, ref=ref, base=base, delta=float(d.mean()), rel=rel, ci=ci,
             per_seed=[round(x, 4) for x in ps], seed_sd=float(np.std(ps, ddof=1)),
             pass_gate=bool(rel >= 0.05 and ci[0] > 0))
    print(f"  {arm:15s} vs {ref:15s} {d.mean():+.4f} ({rel:+6.1%}) [{ci[0]:+.4f}, {ci[1]:+.4f}] "
          f"seeds {o['per_seed']} gate {o['pass_gate']}")
    return o

RES = dict(n_train=len(TR), n_test=len(TE), nres_test=int(len(yte)), npos_test=int(yte.sum()),
           boltz_cutoff=BOLTZ_CUTOFF, holo_date_min=min(t["holo_date"] for t in TE),
           n_apo_seen=int(sum(t["apo_seen"] for t in TE)), n_apo_unseen=int(sum(not t["apo_seen"] for t in TE)),
           nboot=NBOOT, seeds=N_SEEDS, failed=FAILED, summary=SUM,
           b355b=dict(delta=0.0572, rel=0.1737, ci=[0.0415, 0.0722]), comparisons={}, strata={})

print("\nPRIMARY: does 355b's gain survive on chains whose holo complexes postdate Boltz-2's cutoff?")
RES["comparisons"]["primary"] = compare("both", "esm")
print("\ncontrols carried over, so the new split is checked rather than trusted")
for c in ("noise", "shuffle_within"):
    RES["comparisons"][f"both_vs_{c}"] = compare("both", c)
    RES["comparisons"][f"{c}_vs_esm"] = compare(c, "esm")
RES["comparisons"]["boltz_vs_esm"] = compare("boltz", "esm")

print("\nSECONDARY, descriptive only, declared as such before the run: the apo-date gradient")
for name, want in (("apo_unseen", False), ("apo_seen", True)):
    sel = [i for i, t in enumerate(TE) if t["apo_seen"] == want]
    rows = np.concatenate([GRP_TE[i] for i in sel])
    ys = yte[rows]; Ms = {a: MEAN[a][rows] for a in ARMS}
    grp = [np.where(np.concatenate([np.full(len(GRP_TE[i]), j) for j, i in enumerate(sel)]) == j)[0]
           for j in range(len(sel))]
    rg = np.random.default_rng(356)
    dr = [np.concatenate([grp[k] for k in rg.integers(0, len(sel), len(sel))]) for _ in range(NBOOT)]
    base = pooled(ys, Ms["esm"])
    dd = np.array([pooled(ys[i], Ms["both"][i]) - pooled(ys[i], Ms["esm"][i]) for i in dr])
    RES["strata"][name] = dict(n_chains=len(sel), nres=int(len(ys)), pos=float(ys.mean()), esm_ap=base,
                               both_ap=pooled(ys, Ms["both"]), delta=float(dd.mean()),
                               rel=float(dd.mean() / base),
                               ci=[float(np.percentile(dd, 2.5)), float(np.percentile(dd, 97.5))])
    s_ = RES["strata"][name]
    print(f"  {name:11s} n={s_['n_chains']:2d} chains  esm {base:.4f} -> both {s_['both_ap']:.4f}  "
          f"{s_['delta']:+.4f} ({s_['rel']:+.1%}) [{s_['ci'][0]:+.4f}, {s_['ci'][1]:+.4f}]")

RES["gate"] = RES["comparisons"]["primary"]["pass_gate"]
json.dump(RES, open(OUT / "phase356_result.json", "w"), indent=1)
pr = RES["comparisons"]["primary"]
print(f"\nGATE: {RES['gate']}  (bar +{0.05*pr['base']:.4f}, observed {pr['delta']:+.4f}, "
      f"lower bound {pr['ci'][0]:+.4f})")
if RES["gate"]:
    print("355b's gain survives on proteins whose site-defining complexes Boltz-2 cannot have trained on.")
    print("With 355c that leaves no identified confound. Stage 2 is justified: trunk features into the EGNN.")
else:
    print("355b's gain does NOT survive the temporal split, so it is a property of the benchmark, not the protein.")
    print("The route closes the way Phase 342 closed, and 355b becomes a contamination finding, not a lead.")
print("This cannot exclude a HOMOLOG's pre-cutoff holo complex; Phase 342 measured that route and it failed.")
print("Strict top-3 stays 0.693. done")
'''),
]

keep = cells[:12]
for kind, body in CELLS:
    if kind == "mark":
        keep.append({"cell_type": "markdown", "metadata": {}, "source": body})
    else:
        body = body.replace("__BUDGET__", str(BUDGET_H)).replace("__DATES__", json.dumps(DATES, sort_keys=True))
        keep.append({"cell_type": "code", "metadata": {}, "execution_count": None, "outputs": [], "source": body.strip("\n")})
nb["cells"] = keep

for j, c in enumerate(nb["cells"]):
    if c["cell_type"] != "code":
        continue
    s_ = c["source"] if isinstance(c["source"], str) else "".join(c["source"])
    try:
        compile("\n".join(l for l in s_.split("\n") if not l.strip().startswith("!")), f"cell{j}", "exec")
    except SyntaxError as e:
        raise SystemExit(f"cell {j} does not compile: {e}")

d = ROOT_OUT / "356"; d.mkdir(parents=True, exist_ok=True)
o = d / "phase356_memorisation.ipynb"; o.write_text(json.dumps(nb, indent=1) + "\n")
meta = json.load(open(tmp / "349" / "kernel-metadata.json"))
meta.update(id="blackpearls1/phase356-memorisation", title="Phase356 Memorisation", code_file=o.name)
ks = [s for s in meta.get("kernel_sources", []) if any(t in s for t in ("phase48", "phase227", "phase266b"))]
assert len(ks) == 3, ks        # cells 0-11 need only these three; a sixth source did not mount in 355c
meta["kernel_sources"] = ks + ["blackpearls1/phase333a-prospective-featurize-gpu"]
meta["dataset_sources"] = list(meta.get("dataset_sources", [])) + ["blackpearls1/phase355b-trunk"]
meta["enable_internet"] = True
(d / "kernel-metadata.json").write_text(json.dumps(meta, indent=2) + "\n")
print("wrote", o, f"({len(nb['cells'])} cells, budget {BUDGET_H}h)")
print("kernels", meta["kernel_sources"]); print("datasets", meta["dataset_sources"])
