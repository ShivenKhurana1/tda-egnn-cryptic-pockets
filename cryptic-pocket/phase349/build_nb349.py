#!/usr/bin/env python3
"""Phase 349: Phase 348's notebook with the loss and the pocket read changed, so the two heads are used for the two questions they
answer. The main head keeps Phase 322b's loss untouched, which is what makes the residue-level guard satisfiable; the auxiliary head
learns cryptic against annotated non-cryptic; the candidate pockets are grouped on the main head and ranked by the auxiliary.
See prereg349.md, written first. usage: build_nb349.py <output_root> [--seeds N]"""
import json, subprocess, sys, tempfile
from pathlib import Path

ARGS = [a for a in sys.argv[1:] if not a.startswith("--")]
OPT = {sys.argv[i]: sys.argv[i + 1] for i in range(1, len(sys.argv) - 1) if sys.argv[i].startswith("--")}
SEEDS = int(OPT.get("--seeds", 4))
ROOT_OUT = Path(ARGS[0]).resolve(); SLUG = "349"
HERE = Path(__file__).resolve().parent

tmp = Path(tempfile.mkdtemp())
subprocess.run([sys.executable, str(HERE.parent / "phase348" / "build_nb348.py"), str(tmp)], check=True, capture_output=True)
nb = json.load(open(tmp / "348" / "phase348_tri_cv.ipynb")); cells = nb["cells"]
src = lambda i: cells[i]["source"] if isinstance(cells[i]["source"], str) else "".join(cells[i]["source"])
def rep(s, old, new):
    assert s.count(old) == 1, f"expected exactly one {old[:80]!r}, found {s.count(old)}"
    return s.replace(old, new)
find = lambda key: next(i for i in range(len(cells)) if key in src(i))

cells[0]["source"] = ("# Phase 349 - one trunk, two heads, read for two questions\n"
                      "\n"
                      "Phase 348 moved pocket success@1 by +0.040 on both seeds and failed its residue-level guard by -0.0248.\n"
                      "Pooled PR measures cross-chain comparability and a product of two sigmoids is not trained to be comparable\n"
                      "between proteins; per-chain AUC, which ranks within a chain, went up. So this phase stops multiplying the\n"
                      "heads into the reported map: the main head keeps Phase 322b's loss exactly, the auxiliary head learns\n"
                      "cryptic against annotated non-cryptic, pockets are grouped on the main head and ranked by the auxiliary.\n"
                      "Pre-registered in prereg349.md. Primary is success@1, changed from Phase 348's success@3 for the reason\n"
                      "given there.\n")

# ---- the loss gains an 'aux' mode that leaves the main head's objective alone, and predictions carry the auxiliary probability ----
i = find("def tri_loss("); t = src(i)
t = rep(t, '''    loss = site_crit(logits, site)
    if ev.any():''', '''    if TRI_MODE == "aux":
        # the main head keeps Phase 322b's objective: BCE against the cryptic labels, nothing added, nothing reweighted
        loss = crit(logits, b.y)
        if ev.any():
            loss = loss + CRYP_W * nn.functional.binary_cross_entropy_with_logits(
                model.aux_out["cryp"][ev], y2[ev].float())
        return loss
    loss = site_crit(logits, site)
    if ev.any():''')
t = rep(t, '''    if TRI_MODE is None or "cryp" not in model.aux_out:
        return torch.sigmoid(logits)
    c = model.aux_out["cryp"]''', '''    if TRI_MODE is None or TRI_MODE == "aux" or "cryp" not in model.aux_out:
        return torch.sigmoid(logits)        # 'aux' reports the main head, which is the point of this phase
    c = model.aux_out["cryp"]''')
t = rep(t, '''out[(str(d.pdb_id).lower(), str(d.chain_id))] = dict(p=arm_score(model, logits).cpu().numpy().astype(np.float32)''',
        '''out[(str(d.pdb_id).lower(), str(d.chain_id))] = dict(
            pc=(torch.sigmoid(model.aux_out["cryp"]).cpu().numpy().astype(np.float32)
                if "cryp" in model.aux_out else np.zeros(len(d.y), np.float32)),
            p=arm_score(model, logits).cpu().numpy().astype(np.float32)''')
cells[i]["source"] = t

# ---- the arms, the sibling/AlphaFold auxiliary probabilities, and the pocket read ----
i = find("ARMS = ["); t = src(i)
t = rep(t, '''ARMS = [("base",  S3, {},             "pretrain266_full_seed{seed}.pt"),
        ("tri",   S3, {"tri": True},  "pretrain266_full_seed{seed}.pt"),
        ("soft3", S3, {"tri": True},  "pretrain266_full_seed{seed}.pt")]
ARM_TRI = {"base": None, "tri": "tri", "soft3": "soft3"}''',
        '''ARMS = [("base",      S3, {},            "pretrain266_full_seed{seed}.pt"),
        ("aux",       S3, {"tri": True}, "pretrain266_full_seed{seed}.pt"),
        ("tri_split", S3, {"tri": True}, "pretrain266_full_seed{seed}.pt")]
ARM_TRI = {"base": None, "aux": "aux", "tri_split": "tri"}
RANK = {"base": "main", "aux": "prod", "aux_mean": "mean", "tri_split": "prod"}   # aux_mean reuses aux's weights''')
# the auxiliary probability for each extra structure, so the deployed mean has one too
t = rep(t, '''        out[k]["ps"] = np.stack(ps).astype(np.float16) if ps else np.zeros((0, len(d.y)), np.float16)''',
        '''        out[k]["ps"] = np.stack(ps).astype(np.float16) if ps else np.zeros((0, len(d.y)), np.float16)
        out[k]["pcs"] = np.stack(pcs).astype(np.float16) if pcs else np.zeros((0, len(d.y)), np.float16)''')
t = rep(t, '''        out[k]["pa"] = np.stack(pa).astype(np.float16) if pa else np.zeros((0, len(d.y)), np.float16)''',
        '''        out[k]["pa"] = np.stack(pa).astype(np.float16) if pa else np.zeros((0, len(d.y)), np.float16)
        out[k]["pca"] = np.stack(pca).astype(np.float16) if pca else np.zeros((0, len(d.y)), np.float16)''')
t = rep(t, '''        k = (str(d.pdb_id).lower(), str(d.chain_id)); ps = []''',
        '''        k = (str(d.pdb_id).lower(), str(d.chain_id)); ps = []; pcs = []; pca = []
        auxp = lambda m: (torch.sigmoid(m.aux_out["cryp"]).cpu().numpy() if "cryp" in m.aux_out else np.zeros(len(d.y), np.float32))''')
SIBLINE = ('lg, _ = model(with_structure(d, s["pos"], s["edge_index"], s["edge_attr"], s["dih"], s["topo"]).to(DEVICE)); '
           '%s.append(arm_score(model, lg).cpu().numpy())')
t = rep(t, SIBLINE % "ps", (SIBLINE % "ps") + "; pcs.append(auxp(model))")
t = rep(t, SIBLINE % "pa", (SIBLINE % "pa") + "; pca.append(auxp(model))")
t = rep(t, '''def sib_mean(v):''', '''def all_mean_pc(v):
    """the auxiliary probability averaged over the same structures the deployed probability averages over"""
    return np.concatenate([v["pc"][None], v["pcs"].astype(np.float32), v["pca"].astype(np.float32)]).mean(0)

def sib_mean(v):''')
t = rep(t, "    for seed in range(N_SEEDS):", f"    for seed in range(N_SEEDS):      # {SEEDS} seeds, prereg349.md")
t = rep(t, f'N_SEEDS = {2}', f'N_SEEDS = {SEEDS}')

# ---- the pocket read: group on the main head, rank by the auxiliary ----
t = rep(t, '''def pocket_metrics(preds):
    s1 = s3 = n = onnc = 0
    for k, v in preds.items():
        key = f"{k[0]}_{k[1]}"; cen = POSC[key]; y = v["y"].astype(bool)
        if not y.any() or len(cen) != len(y):
            continue
        p = all_mean(v); pk = pockets_of(p, cen)[:3]''',
        '''def pocket_metrics(preds, rank="main"):
    """grouping is always the Phase 327 rule on the reported probability; `rank` decides the order of the candidates.
    main: summed reported probability, the current tool. prod: summed p_main x p_cryptic. mean: mean p_cryptic over the
    pocket, tie-broken by summed p_main."""
    s1 = s3 = n = onnc = 0
    for k, v in preds.items():
        key = f"{k[0]}_{k[1]}"; cen = POSC[key]; y = v["y"].astype(bool)
        if not y.any() or len(cen) != len(y):
            continue
        p = all_mean(v); groups = pockets_of(p, cen)
        if rank != "main":
            pc = all_mean_pc(v)
            if rank == "prod":
                key_f = lambda q: -float((p[q["idx"]] * pc[q["idx"]]).sum())
            else:
                key_f = lambda q: (-float(pc[q["idx"]].mean()), -q["score"])
            groups = sorted(groups, key=key_f)
        pk = groups[:3]''')
t = rep(t, '''    for seed, preds in ALL[name].items():
        m = pocket_metrics(preds)''',
        '''    for seed, preds in ALL[name].items():
        m = pocket_metrics(preds, RANK[name])''')
# aux_mean: the same weights, a different read
t = rep(t, '''json.dump(dict(metrics=''', '''for seed, preds in ALL.get("aux", {}).items():
    m = pocket_metrics(preds, "mean")
    yy = np.concatenate([v["y"] for v in preds.values()]); aa = np.concatenate([all_mean(v) for v in preds.values()])
    m["pooled_pr"] = float(average_precision_score(yy, aa))
    m["per_chain_auc"] = float(np.mean([roc_auc_score(v["y"], all_mean(v)) for v in preds.values()
                                        if 0 < v["y"].sum() < len(v["y"])]))
    MET.setdefault("aux_mean", {})[seed] = m
    print(f"  aux_mean seed {seed}: pocket success@1 {m['success1']:.4f} @3 {m['success3']:.4f} | "
          f"pooled PR {m['pooled_pr']:.4f} | top pocket on an annotated non-cryptic pocket {m['top_on_noncryptic']:.4f}",
          flush=True)

# the useless-phase check, reported before the primary: can the auxiliary head separate the two site types at all?
print("\\nAUXILIARY HEAD, cryptic against annotated non-cryptic, on the chains that carry an annotation:")
NCA = {f"{str(d.pdb_id).lower()}_{d.chain_id}": (d.nc.numpy() > 0.5, d.ncmask.numpy() > 0.5) for d in CV}
for name in [n for n in ALL if n in ("aux", "tri_split")]:
    for seed, preds in ALL[name].items():
        yy, pp = [], []
        for k, v in preds.items():
            nc_, mk_ = NCA[f"{k[0]}_{k[1]}"]
            sel = mk_ & ((v["y"] > 0.5) | nc_)
            if sel.sum() and 0 < (v["y"][sel] > 0.5).sum() < sel.sum():
                yy.append((v["y"][sel] > 0.5).astype(int)); pp.append(all_mean_pc(v)[sel])
        if yy:
            a_ = roc_auc_score(np.concatenate(yy), np.concatenate(pp))
            print(f"  {name:9s} seed {seed}: AUC {a_:.4f} on {sum(len(x) for x in yy)} residues of {len(yy)} chains")
            MET[name][seed]["aux_auc"] = float(a_)

json.dump(dict(metrics=''')
t = rep(t, '''print("\\nPRIMARY (pocket success@3, deployed probability, paired by seed):")''',
        '''print("\\nPRIMARY (pocket success@1, deployed probability, paired by seed) and the two guards:")''')
t = rep(t, '''    d_ = [MET[name][s]["success3"] - MET["base"][s]["success3"] for s in MET[name] if s in MET["base"]]
    g_ = [MET[name][s]["pooled_pr"] - MET["base"][s]["pooled_pr"] for s in MET[name] if s in MET["base"]]
    print(f"  {name:6s} vs base: success@3 {np.mean(d_):+.4f} per seed {[round(x, 4) for x in d_]} | "
          f"pooled PR {np.mean(g_):+.4f} (guard: not below -0.01)")''',
        '''    sh = [s for s in MET[name] if s in MET["base"]]
    d_ = [MET[name][s]["success1"] - MET["base"][s]["success1"] for s in sh]
    t3 = [MET[name][s]["success3"] - MET["base"][s]["success3"] for s in sh]
    g_ = [MET[name][s]["pooled_pr"] - MET["base"][s]["pooled_pr"] for s in sh]
    print(f"  {name:9s} vs base: success@1 {np.mean(d_):+.4f} per seed {[round(x, 4) for x in d_]}")
    print(f"  {'':9s}           success@3 {np.mean(t3):+.4f} (guard: not below -0.01) | "
          f"pooled PR {np.mean(g_):+.4f} (guard: not below -0.01)")''')
t = rep(t, '''print("base seed-to-seed spread, the floor this screen can resolve:",
      [round(MET["base"][s]["success3"], 4) for s in MET["base"]])''',
        '''print("base seed-to-seed spread at success@1, the floor this run can resolve:",
      [round(MET["base"][s]["success1"], 4) for s in MET["base"]])''')
t = t.replace('WORK / "phase348_cv_preds.pt"', 'WORK / "phase349_cv_preds.pt"')
t = t.replace('WORK / "phase348_metrics.json"', 'WORK / "phase349_metrics.json"')
cells[i]["source"] = t

nb["cells"] = cells
d = ROOT_OUT / SLUG; d.mkdir(parents=True, exist_ok=True)
for j, c in enumerate(cells):
    if c["cell_type"] != "code":
        continue
    s_ = src(j)
    try:
        compile("\n".join(l for l in s_.split("\n") if not l.strip().startswith("!")), f"cell{j}", "exec")
    except SyntaxError as e:
        raise SystemExit(f"cell {j} does not compile: {e}")
o = d / "phase349_heads_cv.ipynb"; o.write_text(json.dumps(nb, indent=1) + "\n")
meta = json.load(open(tmp / "348" / "kernel-metadata.json"))
meta.update({"id": "blackpearls1/phase349-heads-cv", "title": "Phase349 Heads Cv", "code_file": o.name})
(d / "kernel-metadata.json").write_text(json.dumps(meta, indent=2) + "\n")
print("wrote", o, f"({len(cells)} cells, {SEEDS} seeds per arm)")
