#!/usr/bin/env python3
"""Phase 348 screen: three-class supervision on the Phase 306/322b deployment-matched CV instrument. Phase 322b's notebook with the
head, the loss and the reported score changed, and nothing else: same folds, same checkpoints, same early stopping, same inference
over apo plus PDB siblings plus the AlphaFold model. See prereg348.md, written first.

Arms: base (the unchanged single-head path), tri (a second head, site = cryptic or annotated non-cryptic, cryptic = cryptic against
annotated non-cryptic on residues with binding evidence, reported score the product), soft3 (the same two logits read as a 3-way
softmax with the background logit pinned at zero, so the parameterisation changes and the information does not).

SCREEN: 2 seeds per arm, nothing adopted. usage: build_nb348.py <output_root> [--seeds N]"""
import json, subprocess, sys, tempfile
from pathlib import Path

ARGS = [a for a in sys.argv[1:] if not a.startswith("--")]
OPT = {sys.argv[i]: sys.argv[i + 1] for i in range(1, len(sys.argv) - 1) if sys.argv[i].startswith("--")}
SEEDS = int(OPT.get("--seeds", 2))
ROOT_OUT = Path(ARGS[0]).resolve(); SLUG = "348"
HERE = Path(__file__).resolve().parent
NC = json.load(open(HERE / "phase348_noncryptic.json"))["chains"]

tmp = Path(tempfile.mkdtemp())
subprocess.run([sys.executable, str(HERE.parent / "phase322" / "build_nb322b.py"), str(tmp)], check=True, capture_output=True)
nb = json.load(open(tmp / "322b" / "phase322b_afdb_cv.ipynb")); cells = nb["cells"]
src = lambda i: cells[i]["source"] if isinstance(cells[i]["source"], str) else "".join(cells[i]["source"])
def rep(s, old, new):
    assert s.count(old) == 1, f"expected exactly one {old[:80]!r}, found {s.count(old)}"
    return s.replace(old, new)
find = lambda key: next(i for i in range(len(cells)) if key in src(i))

cells[0]["source"] = ("# Phase 348 screen - three-class supervision: a pre-formed binding site is its own class, not background\n"
                      "\n"
                      "CryptoBench labels one cryptic site per chain and every other binding site a negative. Phase 294 measured\n"
                      "where that lands: 16.3% of this model's top-20 false positives are residues CryptoBench itself annotates as\n"
                      "non-cryptic pockets, a 5.4x enrichment over their base rate among negatives. Phases 337 and 346 located the\n"
                      "project's wall at selection rather than detection. This screen gives the annotated pockets their own class so\n"
                      "the distinction can be learned instead of punished. Pre-registered in prereg348.md.\n")

# ---- labels: attach the annotated non-cryptic pockets to every chain, with the two pre-registered exclusions ----
i = find("POS_WEIGHT = (n_res_ - n_pos_)")
t = src(i)
t = rep(t, 'print(f"{POS_WEIGHT:.3f}")', 'print(f"{POS_WEIGHT:.3f}")\n' + '''
# ---------- Phase 348: class 1, CryptoBench's own annotated non-cryptic pockets ----------
NC348 = json.loads(NC348_JSON)
nc_stats = dict(chains_with_file=0, chains_used=0, pockets_seen=0, dropped_near_site=0, dropped_no_match=0,
                residues=0, residues_after_positives=0)
for d in dataset:
    pid, cid = str(d.pdb_id).lower(), str(d.chain_id)
    d.nc = torch.zeros(d.num_nodes)
    d.ncmask = torch.zeros(d.num_nodes)
    pockets = NC348.get(f"{pid}_{cid}")
    if not pockets:
        continue
    nc_stats["chains_with_file"] += 1
    rn = resnums_of(str(d.pdb_id), cid)
    if len(rn) != d.num_nodes:
        nc_stats["dropped_no_match"] += 1
        continue
    pos_mask = d.y > 0.5
    site_c = d.pos[pos_mask].mean(0) if pos_mask.any() else None
    keep = torch.zeros(d.num_nodes, dtype=torch.bool)
    for q in pockets:
        sel = set(q["res"])
        idx = torch.tensor([j for j, r in enumerate(rn) if r in sel], dtype=torch.long)
        if idx.numel() == 0:
            continue
        nc_stats["pockets_seen"] += 1
        nc_stats["residues"] += int(idx.numel())
        # exclusion 2: a pocket centred within 8 A of the labelled site is the same site, not another one
        if site_c is not None and torch.norm(d.pos[idx].mean(0) - site_c) < 8.0:
            nc_stats["dropped_near_site"] += 1
            continue
        keep[idx] = True
    keep = keep & ~pos_mask                     # exclusion 1: a labelled positive stays class 2
    if keep.any():
        d.nc = keep.float()
        d.ncmask = torch.ones(d.num_nodes)
        nc_stats["chains_used"] += 1
        nc_stats["residues_after_positives"] += int(keep.sum())
print(f"Phase 348 labels: {nc_stats['chains_used']} chains carry a surviving annotated pocket "
      f"(file has {nc_stats['chains_with_file']} of {len(dataset)}; {nc_stats['dropped_no_match']} failed the residue match)")
print(f"  annotated pockets seen {nc_stats['pockets_seen']}, dropped as the same site (8 A) {nc_stats['dropped_near_site']}")
print(f"  class-1 residues {nc_stats['residues_after_positives']:,} of {sum(d.num_nodes for d in dataset):,} "
      f"({nc_stats['residues_after_positives'] / sum(d.num_nodes for d in dataset):.3%}); class 2 is "
      f"{sum(int(d.y.sum()) for d in dataset) / sum(d.num_nodes for d in dataset):.3%}")
for s_ in ("train", "val", "test"):
    print(f"  {s_:5s} chains with class 1: {sum(1 for d in splits[s_] if d.ncmask.any())}/{len(splits[s_])}")
n_site_ = sum(int(((d.y > 0.5) | (d.nc > 0.5)).sum()) for d in dataset)
SITE_POS_WEIGHT = (sum(d.num_nodes for d in dataset) - n_site_) / max(n_site_, 1)
print(f"  POS_WEIGHT {POS_WEIGHT:.3f} for the cryptic class, SITE_POS_WEIGHT {SITE_POS_WEIGHT:.3f} for the union, "
      f"which is the target of the site head")
''')
cells[i]["source"] = t
cells.insert(i, {"cell_type": "code", "execution_count": None, "metadata": {}, "outputs": [],
                 "source": 'NC348_JSON = json.dumps(json.load(open(locate("phase348_noncryptic.json")))["chains"])\n'
                           '# the labels ride in as a dataset rather than inline: the file is 1.0 MB and Kaggle refuses a\n'
                           '# notebook that large. labels348.py in the repo writes it.'})

# ---- model: a second head, off unless the arm asks for it ----
i = find("class LocalizingEGNN"); t = src(i)
t = rep(t, "hot=False, plm6_dim=None):", "hot=False, plm6_dim=None, tri=False):")
t = rep(t, "        s.oracle, s.aux3di, s.auxemb, s.aux_out = oracle, aux3di, auxemb, {}",
        "        s.oracle, s.aux3di, s.auxemb, s.aux_out = oracle, aux3di, auxemb, {}\n"
        "        s.tri = tri                                  # Phase 348: the cryptic-against-other-site head\n"
        "        if tri:\n"
        "            s.cryp_head=nn.Sequential(nn.Linear(h,h//2),nn.SiLU(),nn.Dropout(dr),nn.Linear(h//2,1))\n"
        "            # zero-init the last layer: the head starts at 0.5 everywhere, so the reported product is a constant\n"
        "            # factor times the base probability at initialisation and the ranking starts identical to base\n"
        "            nn.init.zeros_(s.cryp_head[-1].weight); nn.init.zeros_(s.cryp_head[-1].bias)")
t = rep(t, "        logits = s.head(h).squeeze(-1)\n        s.aux_out = {}",
        "        logits = s.head(h).squeeze(-1)\n        s.aux_out = {}\n"
        "        if s.tri: s.aux_out['cryp'] = s.cryp_head(h).squeeze(-1)")
cells[i]["source"] = t

# ---- training: the arm's loss, and one scoring function used everywhere a probability is read ----
i = find("def run_epoch("); t = src(i)
t = ('''TRI_MODE, CRYP_W = None, 1.0            # Phase 348: set per arm; None is the unchanged Phase 322b path

def arm_score(model, logits):
    """The probability every metric and every saved prediction reads. base: the single head. tri: the product, which is
    P(site) x P(cryptic | site). soft3: the same two logits as a 3-way softmax with the background logit pinned at zero."""
    if TRI_MODE is None or "cryp" not in model.aux_out:
        return torch.sigmoid(logits)
    c = model.aux_out["cryp"]
    if TRI_MODE == "soft3":
        z = torch.stack([torch.zeros_like(logits), c, logits], dim=-1)
        return torch.softmax(z, dim=-1)[..., 2]
    return torch.sigmoid(logits) * torch.sigmoid(c)

def tri_loss(model, logits, b, crit):
    """prereg348.md: site = cryptic or annotated non-cryptic; cryptic = cryptic against annotated non-cryptic, on residues with
    binding evidence and only on chains that carry an annotation, so an unannotated chain cannot teach the head to say yes."""
    site_crit = nn.BCEWithLogitsLoss(pos_weight=torch.tensor([SITE_POS_WEIGHT], device=logits.device))
    y2 = b.y > 0.5
    nc = b.nc > 0.5
    site = (y2 | nc).float()
    ev = (y2 | nc) & (b.ncmask > 0.5)
    if TRI_MODE == "soft3":
        if not ev.any():
            return site_crit(logits, site)
        z = torch.stack([torch.zeros_like(logits), model.aux_out["cryp"], logits], dim=-1)
        tgt = y2.long() * 2 + (nc & ~y2).long()        # disjoint by construction; the mask makes it explicit
        w = torch.tensor([1.0, POS_WEIGHT, POS_WEIGHT], device=logits.device)
        return nn.functional.cross_entropy(z[b.ncmask > 0.5], tgt[b.ncmask > 0.5], weight=w)
    loss = site_crit(logits, site)
    if ev.any():
        loss = loss + CRYP_W * nn.functional.binary_cross_entropy_with_logits(
            model.aux_out["cryp"][ev], y2[ev].float())
    return loss

''' + t)
t = rep(t, "        else:\n            loss = crit(logits, b.y)",
        "        elif TRI_MODE is not None:\n            loss = tri_loss(model, logits, b, crit)\n"
        "        else:\n            loss = crit(logits, b.y)")
t = rep(t, '"h3_head", "hemb_head", "hot_proj"))', '"h3_head", "hemb_head", "hot_proj", "cryp_head"))')
t = rep(t, 'out[(str(d.pdb_id).lower(), str(d.chain_id))] = dict(p=torch.sigmoid(logits).cpu().numpy().astype(np.float32)',
        'out[(str(d.pdb_id).lower(), str(d.chain_id))] = dict(p=arm_score(model, logits).cpu().numpy().astype(np.float32)')
cells[i]["source"] = t

# ---- the arms loop: 3 arms, SEEDS seeds, the arm's score read everywhere, and the pocket metric in-kernel ----
i = find("ARMS = ["); t = src(i)
t = rep(t, "b = b.to(DEVICE); lg, _ = model(b); ps.append(torch.sigmoid(lg).cpu().numpy())",
        "b = b.to(DEVICE); lg, _ = model(b); ps.append(arm_score(model, lg).cpu().numpy())")
t = rep(t, '"plm3_proj", "plm4_proj", "plm6_proj"))', '"plm3_proj", "plm4_proj", "plm6_proj", "cryp_head"))')
t = rep(t, 'ARMS = [("stack3", S3, {}, "pretrain266_full_seed{seed}.pt")]',
        'ARMS = [("base",  S3, {},             "pretrain266_full_seed{seed}.pt"),\n'
        '        ("tri",   S3, {"tri": True},  "pretrain266_full_seed{seed}.pt"),\n'
        '        ("soft3", S3, {"tri": True},  "pretrain266_full_seed{seed}.pt")]\n'
        'ARM_TRI = {"base": None, "tri": "tri", "soft3": "soft3"}\n'
        f'N_SEEDS = {SEEDS}                                   # a screen, not an adoption run')
t = rep(t, "for name, dims, flags, ckf in ARMS:\n    for seed in range(8):",
        "for name, dims, flags, ckf in ARMS:\n"
        "    TRI_MODE = ARM_TRI[name]\n"
        "    print(f'=== arm {name}, TRI_MODE {TRI_MODE}', flush=True)\n"
        "    for seed in range(N_SEEDS):")
t = t.replace('lg, _ = model(with_structure(d, s["pos"], s["edge_index"], s["edge_attr"], s["dih"], s["topo"]).to(DEVICE)); '
              'ps.append(torch.sigmoid(lg).cpu().numpy())',
              'lg, _ = model(with_structure(d, s["pos"], s["edge_index"], s["edge_attr"], s["dih"], s["topo"]).to(DEVICE)); '
              'ps.append(arm_score(model, lg).cpu().numpy())')
t = t.replace('lg, _ = model(with_structure(d, s["pos"], s["edge_index"], s["edge_attr"], s["dih"], s["topo"]).to(DEVICE)); '
              'pa.append(torch.sigmoid(lg).cpu().numpy())',
              'lg, _ = model(with_structure(d, s["pos"], s["edge_index"], s["edge_attr"], s["dih"], s["topo"]).to(DEVICE)); '
              'pa.append(arm_score(model, lg).cpu().numpy())')
t = rep(t, 'lg, _ = model(b16.to(DEVICE)); out[k]["p_apo16"] = torch.sigmoid(lg).cpu().numpy().astype(np.float32)',
        'lg, _ = model(b16.to(DEVICE)); out[k]["p_apo16"] = arm_score(model, lg).cpu().numpy().astype(np.float32)')
t = rep(t, 'torch.save({"preds": ALL, "epochs": EPOCHS}, WORK / "phase322b_cv_preds.pt")',
        'torch.save({"preds": ALL, "epochs": EPOCHS}, WORK / "phase348_cv_preds.pt")')
t = rep(t, 'print("done")', '''
# ---------- the pre-registered primary: pocket success on the 760 CV chains, CA coordinates, identical rule for every arm ----------
K_CAND, P_RADIUS, P_MINSIZE = 30, 12.0, 3        # the Phase 327 grouping
POSC = {f"{str(d.pdb_id).lower()}_{d.chain_id}": d.pos.numpy() for d in CV}
NCM = {f"{str(d.pdb_id).lower()}_{d.chain_id}": d.nc.numpy() > 0.5 for d in CV}

def pockets_of(p, cen):
    left = list(np.argsort(-p, kind="stable")[:K_CAND]); out = []
    while left:
        s_ = left[0]
        take = [left[j] for j in np.where(np.linalg.norm(cen[left] - cen[s_], axis=1) <= P_RADIUS)[0]]
        left = [x for x in left if x not in set(take)]
        if len(take) >= P_MINSIZE:
            g = np.array(take); w = p[g]
            out.append(dict(idx=g, score=float(w.sum()), centre=(cen[g] * w[:, None]).sum(0) / w.sum()))
    return sorted(out, key=lambda q: -q["score"])

def pocket_metrics(preds):
    s1 = s3 = n = onnc = 0
    for k, v in preds.items():
        key = f"{k[0]}_{k[1]}"; cen = POSC[key]; y = v["y"].astype(bool)
        if not y.any() or len(cen) != len(y):
            continue
        p = all_mean(v); pk = pockets_of(p, cen)[:3]
        if not pk:
            continue
        sc = cen[y].mean(0); d_ = [float(np.linalg.norm(q["centre"] - sc)) for q in pk]
        n += 1; s1 += d_[0] < 8.0; s3 += any(x < 8.0 for x in d_)
        onnc += bool(NCM[key][pk[0]["idx"]].mean() > 0.5)        # the top pocket sits on an annotated non-cryptic pocket
    return dict(n=n, success1=s1 / max(n, 1), success3=s3 / max(n, 1), top_on_noncryptic=onnc / max(n, 1))

MET = {}
for name in ALL:
    if name.endswith("_sib"):
        continue
    for seed, preds in ALL[name].items():
        m = pocket_metrics(preds)
        yy = np.concatenate([v["y"] for v in preds.values()]); aa = np.concatenate([all_mean(v) for v in preds.values()])
        m["pooled_pr"] = float(average_precision_score(yy, aa))
        m["per_chain_auc"] = float(np.mean([roc_auc_score(v["y"], all_mean(v)) for v in preds.values()
                                            if 0 < v["y"].sum() < len(v["y"])]))
        MET.setdefault(name, {})[seed] = m
        print(f"  {name:6s} seed {seed}: pocket success@1 {m['success1']:.4f} @3 {m['success3']:.4f} on {m['n']} chains | "
              f"pooled PR {m['pooled_pr']:.4f} | per-chain AUC {m['per_chain_auc']:.4f} | "
              f"top pocket on an annotated non-cryptic pocket {m['top_on_noncryptic']:.4f}", flush=True)
json.dump(dict(metrics={a: {str(s): v for s, v in d_.items()} for a, d_ in MET.items()}, nc_stats=nc_stats,
               seeds=N_SEEDS, grouping=dict(k=K_CAND, radius=P_RADIUS, min_size=P_MINSIZE, hit=8.0, coords="CA")),
          open(WORK / "phase348_metrics.json", "w"), indent=1)
print("\\nPRIMARY (pocket success@3, deployed probability, paired by seed):")
for name in MET:
    if name == "base":
        continue
    d_ = [MET[name][s]["success3"] - MET["base"][s]["success3"] for s in MET[name] if s in MET["base"]]
    g_ = [MET[name][s]["pooled_pr"] - MET["base"][s]["pooled_pr"] for s in MET[name] if s in MET["base"]]
    print(f"  {name:6s} vs base: success@3 {np.mean(d_):+.4f} per seed {[round(x, 4) for x in d_]} | "
          f"pooled PR {np.mean(g_):+.4f} (guard: not below -0.01)")
print("base seed-to-seed spread, the floor this screen can resolve:",
      [round(MET["base"][s]["success3"], 4) for s in MET["base"]])
print("done")''')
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
o = d / "phase348_tri_cv.ipynb"; o.write_text(json.dumps(nb, indent=1) + "\n")
(d / "kernel-metadata.json").write_text(json.dumps({
    "id": "blackpearls1/phase348-tri-cv", "title": "Phase348 Tri Cv", "code_file": o.name, "language": "python",
    "kernel_type": "notebook", "is_private": True, "enable_gpu": True, "enable_tpu": False, "enable_internet": True,
    "dataset_sources": ["blackpearls1/phase348-noncryptic"], "competition_sources": [],
    "kernel_sources": json.load(open(tmp / "322b" / "kernel-metadata.json"))["kernel_sources"],
    "machine_shape": "NvidiaTeslaT4"}, indent=2) + "\n")
print("wrote", o, f"({len(cells)} cells, {SEEDS} seeds per arm)")
