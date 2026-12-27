#!/usr/bin/env python3
"""Phase 355c: controls for 355b's +17.4%. Mounts 355b's trunk extraction as a kernel source and probes six arms,
so that capacity, chain-level statistics and residue-level correspondence are separated. Design in prereg355c.md,
fixed before this ran. usage: build_nb355c.py <output_root>
"""
import json, subprocess, sys, tempfile
from pathlib import Path

ROOT_OUT = Path(sys.argv[1]).resolve()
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
    "# Phase 355c - is 355b's +17.4% residue-level information, or capacity?\n"
    "\n"
    "355b's primary passed: `both` (ESM + Boltz trunk) beat `esm` by +0.0572 pooled PR, +17.4%, interval\n"
    "[+0.0415, +0.0722]. But `both` has 1664 columns where `esm` has 1280, and a linear probe with more columns\n"
    "fits more. Three controls, all 1664 columns, separate the readings:\n"
    "\n"
    "- `noise`: ESM + 384 Gaussian columns. Pure capacity.\n"
    "- `shuffle_within`: ESM + the chain's OWN trunk rows, permuted within the chain. Keeps chain-level statistics\n"
    "  exactly, destroys residue correspondence.\n"
    "- `mismatch`: ESM + trunk rows drawn from a DIFFERENT chain. Destroys correspondence and chain identity.\n"
    "\n"
    "GATE, fixed in prereg355c.md before this ran: 355b survives only if `both` beats EVERY one of the three by\n"
    "at least +5% relative with the interval excluding zero. This phase cannot address memorisation, since every\n"
    "arm is built from the same trunk features. Strict top-3 stays 0.693.\n")

CELLS = [
    ("mark", "## Cell 6 - Rebuild 355b's subsample, load its trunk features, cache frozen ESM"),
    ("code", r'''
import gc, glob, time
from sklearn.metrics import average_precision_score, roc_auc_score

NSUB, NBOOT, N_SEEDS = 200, 4000, 5
HEAD_EPOCHS, HEAD_LR, WD, HBATCH, ES_FRAC = 60, 1e-3, 1e-4, 8192, 0.08
OUT = Path("/kaggle/working")

rs_ = np.random.RandomState(353)                       # identical to 355b and 353a
SUB = [CV[i] for i in sorted(rs_.choice(len(CV), NSUB, replace=False))]
KEY = [f"{d.pdb_id}_{d.chain_id}" for d in SUB]
SEQ, Y, FLD = {}, {}, {}
for d, k in zip(SUB, KEY):
    s = seq_of(str(d.pdb_id), str(d.chain_id)); assert len(s) == d.num_nodes
    SEQ[k] = s; Y[k] = d.y.numpy().astype(np.float32); FLD[k] = int(d.fold)

hits = sorted(Path("/kaggle/input").rglob("phase355b_trunk.pt"))
assert hits, f"355b features not mounted; /kaggle/input holds {[p.name for p in Path('/kaggle/input').iterdir()]}"
print("355b features at", hits[0], flush=True)
blob355 = torch.load(hits[0], map_location="cpu")
TRUNK = blob355["s"]
DONE = [k for k in KEY if k in TRUNK]
assert len(DONE) == 186, f"{len(DONE)} chains, 355b completed 186"
for k in DONE:
    assert TRUNK[k].shape == (len(SEQ[k]), 384), f"{k} {tuple(TRUNK[k].shape)}"
print(f"355b trunk features for {len(DONE)} of {NSUB} chains, 384 dims, verified against sequence length", flush=True)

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
ESM = {k: esm_of(SEQ[k]).half() for k in DONE}
del pl; torch.cuda.empty_cache(); gc.collect()
print(f"frozen ESM features [{(time.time()-t_)/60:.1f}m]", flush=True)
'''),
    ("mark", "## Cell 7 - The six feature matrices, controls built per chain"),
    ("code", r'''
ROWS, yy, ff, cc = {}, [], [], []
off = 0
for j, k in enumerate(DONE):
    n = len(SEQ[k]); ROWS[k] = np.arange(off, off + n); off += n
    yy.append(Y[k]); ff.append(np.full(n, FLD[k])); cc.append(np.full(n, j))
YV = np.concatenate(yy); FOLD = np.concatenate(ff); CIDX = np.concatenate(cc)
NRES, NCHA = len(YV), len(DONE)
print(f"{NCHA} chains, {NRES:,} residues, {int(YV.sum()):,} positives ({YV.mean():.3%})", flush=True)

rc = np.random.RandomState(355355)
perm = rc.permutation(NCHA)
PARTNER = {DONE[perm[i]]: DONE[perm[(i + 1) % NCHA]] for i in range(NCHA)}   # a fixed derangement
assert all(PARTNER[k] != k for k in DONE)

SHUF, MISM = {}, {}
for k in DONE:
    n = len(SEQ[k])
    SHUF[k] = TRUNK[k][rc.permutation(n)]                                    # own rows, reordered
    p = TRUNK[PARTNER[k]]
    MISM[k] = p[rc.randint(0, p.shape[0], n)]                                # another chain's rows
NOISE = torch.from_numpy(rc.standard_normal((NRES, 384)).astype(np.float16))

E = torch.cat([ESM[k] for k in DONE])
B = torch.cat([TRUNK[k] for k in DONE])
FEAT = {"esm": E, "boltz": B, "both": torch.cat([E, B], 1),
        "noise": torch.cat([E, NOISE], 1),
        "shuffle_within": torch.cat([E, torch.cat([SHUF[k] for k in DONE])], 1),
        "mismatch": torch.cat([E, torch.cat([MISM[k] for k in DONE])], 1)}
for a, v in FEAT.items(): print(f"  {a:15s} {tuple(v.shape)}")
# the controls must differ from `both` only in the trunk block
assert not torch.equal(FEAT["both"], FEAT["shuffle_within"]) and not torch.equal(FEAT["both"], FEAT["mismatch"])
assert torch.equal(FEAT["both"][:, :1280], FEAT["mismatch"][:, :1280])
print("per-chain trunk column means preserved by shuffle_within:",
      bool(np.allclose(torch.stack([TRUNK[k].float().mean(0) for k in DONE]).numpy(),
                       torch.stack([SHUF[k].float().mean(0) for k in DONE]).numpy(), atol=1e-3)))
'''),
    ("mark", "## Cell 8 - 355b's probe, unchanged, on all six arms"),
    ("code", r'''
GRP = [np.where(CIDX == c)[0] for c in range(NCHA)]
_rg = np.random.default_rng(355)
DRAWS = [np.concatenate([GRP[k] for k in _rg.integers(0, NCHA, NCHA)]) for _ in range(NBOOT)]
pooled = lambda y, p: float(average_precision_score(y, p))


def probe(X, seed):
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
            pm = torch.randperm(len(ytr), generator=g)
            for a in range(0, len(ytr), HBATCH):
                b = pm[a:a + HBATCH].to(DEVICE)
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


ARMS = ["esm", "both", "noise", "shuffle_within", "mismatch", "boltz"]
P, t0 = {}, time.time()
for a in ARMS:
    P[a] = [probe(FEAT[a], s) for s in range(N_SEEDS)]
    print(f"  {a:15s} per-seed PR {[round(pooled(YV, p), 4) for p in P[a]]}  [{(time.time()-t0)/60:.1f}m]", flush=True)
MEAN = {a: np.mean(P[a], 0) for a in ARMS}
SUM = {a: dict(ap=pooled(YV, MEAN[a]), roc=float(roc_auc_score(YV, MEAN[a])), dims=int(FEAT[a].shape[1]),
               per_seed=[round(pooled(YV, p), 4) for p in P[a]]) for a in ARMS}
print()
for a in ARMS: print(f"  {a:15s} {SUM[a]['dims']:5d} cols  PR {SUM[a]['ap']:.4f}  ROC {SUM[a]['roc']:.4f}")
'''),
    ("mark", "## Cell 9 - The gate: both must beat every control by +5% relative with the interval excluding zero"),
    ("code", r'''
def compare(arm, ref):
    base = pooled(YV, MEAN[ref])
    d = np.array([pooled(YV[i], MEAN[arm][i]) - pooled(YV[i], MEAN[ref][i]) for i in DRAWS])
    ps = [pooled(YV, P[arm][s]) - pooled(YV, P[ref][s]) for s in range(N_SEEDS)]
    ci = [float(np.percentile(d, 2.5)), float(np.percentile(d, 97.5))]
    rel = float(d.mean() / base)
    o = dict(arm=arm, ref=ref, base=base, delta=float(d.mean()), rel=rel, ci=ci,
             per_seed=[round(x, 4) for x in ps], seed_sd=float(np.std(ps, ddof=1)),
             pass_gate=bool(rel >= 0.05 and ci[0] > 0))
    print(f"  {arm:15s} vs {ref:15s} {d.mean():+.4f} ({rel:+6.1%}) [{ci[0]:+.4f}, {ci[1]:+.4f}] "
          f"seeds {o['per_seed']} gate {o['pass_gate']}")
    return o

RES = dict(n_done=NCHA, nres=int(NRES), npos=int(YV.sum()), nboot=NBOOT, seeds=N_SEEDS, summary=SUM,
           b355_primary=dict(delta=0.0572, rel=0.1737, ci=[0.0415, 0.0722]), comparisons={}, controls={})

print("\nreplication of 355b's primary")
RES["comparisons"]["replication"] = compare("both", "esm")
print("\nthe gate: both against each control")
for c in ("noise", "shuffle_within", "mismatch"):
    RES["comparisons"][f"both_vs_{c}"] = compare("both", c)
print("\nhow much each control gains on its own over esm, which is the diagnostic")
for c in ("noise", "shuffle_within", "mismatch", "boltz"):
    RES["controls"][f"{c}_vs_esm"] = compare(c, "esm")

g = {c: RES["comparisons"][f"both_vs_{c}"]["pass_gate"] for c in ("noise", "shuffle_within", "mismatch")}
RES["gate"] = all(g.values())
json.dump(RES, open(OUT / "phase355c_result.json", "w"), indent=1)
print(f"\nper-control gate {g}")
print(f"GATE (all three): {RES['gate']}")
if RES["gate"]:
    print("355b's gain is residue-level: it is not capacity, not chain-level statistics, and not feature marginals.")
else:
    fail = [c for c, v in g.items() if not v]
    print(f"355b's gain is NOT residue-level. Controls that were not beaten: {fail}")
    if not g["noise"]:
        print("noise was not beaten, so the instrument itself rewards columns, which weakens 353a and 354 too.")
    elif not g["shuffle_within"]:
        print("shuffle_within was not beaten, so the signal is chain-level and cannot rank pockets within a chain.")
print("Memorisation is untouched by this phase. Strict top-3 stays 0.693.")
print("done")
'''),
]

keep = cells[:12]
for kind, body in CELLS:
    if kind == "mark":
        keep.append({"cell_type": "markdown", "metadata": {}, "source": body})
    else:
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

d = ROOT_OUT / "355c"; d.mkdir(parents=True, exist_ok=True)
o = d / "phase355c_controls.ipynb"; o.write_text(json.dumps(nb, indent=1) + "\n")
meta = json.load(open(tmp / "349" / "kernel-metadata.json"))
meta.update(id="blackpearls1/phase355c-trunk-controls", title="Phase355c Trunk Controls", code_file=o.name)
ks = list(meta.get("kernel_sources", []))        # 349's sources carry the blob; APPEND, never replace
assert any("phase48" in s for s in ks), ks
meta["kernel_sources"] = ks
# 355b's trunk features as a dataset, not a kernel source: a sixth kernel source did not mount
meta["dataset_sources"] = list(meta.get("dataset_sources", [])) + ["blackpearls1/phase355b-trunk"]
meta["enable_internet"] = True
(d / "kernel-metadata.json").write_text(json.dumps(meta, indent=2) + "\n")
print("wrote", o, f"({len(nb['cells'])} cells)")
print("meta", meta["id"], meta.get("enable_gpu"), meta.get("machine_shape"), "sources", meta["kernel_sources"])
