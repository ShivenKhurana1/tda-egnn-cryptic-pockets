#!/usr/bin/env python3
"""Phase 314b: evolutionary conservation (Phase 314a, MMseqs2 vs UniRef50) as a zero-initialised branch on stack3, gated by the
Phase 306 deployment-matched CV instrument. Features are standardised over all chains (unsupervised), clamped to +-5, and enter through
a zero-initialised Linear(k, h) added to the EGNN's first hidden state, like every other branch.
  stack3_cons    all 27 conservation features (20 weighted frequencies + 7 scalars)
  stack3_cons7   the 7 scalars only (entropy, JSD, windowed JSD, gap, coverage, wild-type frequency, log hits): no overlap with the
                 amino-acid identity the language models already see
Arms: stack3 (comparator), stack3_cons, stack3_cons7; 8 seeds x 4 folds, inner early stopping (Phase 306). ProstT5 cells inherited from
Phase 307 are removed.
PRE-REGISTERED: PRIMARY = pooled held-out PR-AUC over the 760 CV chains, each arm vs stack3, paired by seed, t AND Wilcoxon < .05
after Holm over the two. Secondary: per-protein AUC/AP overall, on the cryptic-enriched chains (Phase 300) and on the rest. A confirmed
arm goes to the test set (Phase 310 protocol) next; nothing here touches the test chains.
usage: build_nb314b.py <output_root>"""
import json, subprocess, sys, tempfile
from pathlib import Path
ROOT_OUT = Path(sys.argv[1]).resolve(); SLUG = "314b"
HERE = Path(__file__).resolve().parent
tmp = Path(tempfile.mkdtemp())
subprocess.run([sys.executable, str(HERE.parent / "phase307" / "build_nb307.py"), str(tmp)], check=True, capture_output=True)
nb = json.load(open(tmp / "307" / "phase307_prostt5_cv.ipynb")); cells = nb["cells"]
src = lambda i: cells[i]["source"] if isinstance(cells[i]["source"], str) else "".join(cells[i]["source"])
def rep(s, old, new):
    assert s.count(old) == 1, old
    return s.replace(old, new)
find = lambda key: next(i for i in range(len(cells)) if key in src(i))
cells[0]["source"] = "# Phase 314b - evolutionary conservation (MMseqs2 vs UniRef50) as a branch on stack3, deployment-matched CV instrument\n"

i = find("# ---- ProstT5"); s = src(i)
cells[i]["source"] = s[:s.index("# ---- ProstT5")] + r'''# ---- Phase 314a conservation ----
for d in dataset: del d.a3di
CZ = np.load(locate("conservation_feats.npz")); CN = json.load(open(locate("conservation_stats.json")))["names"]; assert len(CN) == 27
for d in dataset:
    F = CZ[f"{d.pdb_id}_{d.chain_id}"]; assert F.shape == (d.num_nodes, 27), (d.pdb_id, F.shape); d.cons = torch.from_numpy(F).float()
allC = torch.cat([d.cons for d in dataset]); C_MU, C_SD = allC.mean(0), allC.std(0) + 1e-6
for d in dataset: d.cons = ((d.cons - C_MU) / C_SD).clamp(-5, 5)
NH = json.load(open(locate("conservation_stats.json")))["n_hits"]; h_ = np.array([NH[f"{d.pdb_id}_{d.chain_id}"] for d in CV])
print(f"conservation attached to {len(dataset)} chains; CV hits median {np.median(h_):.0f}, zero-hit {(h_ == 0).sum()}, <50 {(h_ < 50).sum()}")
'''

i = find("class EGCL"); m = src(i)
m = rep(m, "hot=False, plm6_dim=None):", "hot=False, plm6_dim=None, cons=None):")
m = rep(m, "        if use_loc_head:\n            s.loc_head", "        s.cons = cons\n        if cons:\n            s.cons_proj=nn.Linear(len(cons),h); nn.init.zeros_(s.cons_proj.weight); nn.init.zeros_(s.cons_proj.bias)\n        if use_loc_head:\n            s.loc_head")
m = rep(m, "        if s.plm6_dim: h=h+s.plm6_proj(d.plm6_emb.float())\n", "        if s.plm6_dim: h=h+s.plm6_proj(d.plm6_emb.float())\n        if s.cons: h=h+s.cons_proj(d.cons[:, s.cons])\n")
cells[i]["source"] = m

i = find("ARMS = [("); t = src(i)
t = rep(t, '("plm_proj", "plm2_proj", "plm3_proj", "plm4_proj", "plm6_proj")', '("plm_proj", "plm2_proj", "plm3_proj", "plm4_proj", "plm6_proj", "cons_proj")')
a, b = t.index("ARMS = [("), t.index("T0 = time.time()")
t = t[:a] + '''ARMS = [("stack3", S3, {}), ("stack3_cons", S3, dict(cons=list(range(27)))), ("stack3_cons7", S3, dict(cons=list(range(20, 27))))]
''' + t[b:]
t = rep(t, 'WORK / "phase307_cv_preds.pt"', 'WORK / "phase314b_cv_preds.pt"')
cells[i]["source"] = t

d = ROOT_OUT / SLUG; d.mkdir(parents=True, exist_ok=True)
o = d / "phase314b_conservation_cv.ipynb"; o.write_text(json.dumps(nb, indent=1) + "\n")
meta = json.load(open(tmp / "307" / "kernel-metadata.json"))
meta.update(id="blackpearls1/phase314b-conservation-cv", title="Phase314b Conservation Cv", code_file=o.name)
meta["kernel_sources"] = meta["kernel_sources"] + ["blackpearls1/phase314a-conservation"]
(d / "kernel-metadata.json").write_text(json.dumps(meta, indent=2) + "\n"); print("wrote", o)
