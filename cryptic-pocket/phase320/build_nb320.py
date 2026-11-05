#!/usr/bin/env python3
"""Phase 320: cryptic-weighted fine-tuning. The model scores 0.94 on pre-formed pockets and 0.65 on strictly cryptic ones (Phase 312); the
fine-tune loss weights every CryptoBench chain equally, although only about half the chains (Phase 300 cryptic-enriched, apo voxel count
<= 414) carry the signal the project is after. Here the per-residue BCE of each training chain is multiplied by CW = 3 for cryptic-enriched
chains and 1 otherwise (normalised by the summed weights, so CW = 1 reproduces the current loss exactly). Everything else is the Phase 306
deployment-matched CV instrument from Phase 315b (stack3, Phase 266b checkpoints, 8 seeds x 4 folds, inner early stopping on the unweighted
pooled PR of the 8% early-stopping set). Arms: stack3 (control, CW = 1) and stack3_cw (CW = 3), ~75 min.
PRE-REGISTERED (analyze320.py): PRIMARY = pooled held-out PR-AUC of the 8-seed ENSEMBLE on the 379 cryptic-enriched CV chains, stack3_cw
vs stack3, paired 95% chain bootstrap (2000) excluding zero. GUARD: the same on all 760 chains must not have its CI entirely below zero
(a cryptic gain bought with an overall loss is reported but not adopted). Secondary: per-seed pooled PR on the enriched chains (t and
Wilcoxon); ensemble per-protein AUC / AP / P@20 on the enriched chains, the rest and all; pooled PR on the rest.
usage: build_nb320.py <output_root>"""
import json, subprocess, sys, tempfile
from pathlib import Path
ROOT_OUT = Path(sys.argv[1]).resolve(); SLUG = "320"
HERE = Path(__file__).resolve().parent
tmp = Path(tempfile.mkdtemp())
subprocess.run([sys.executable, str(HERE.parent / "phase315" / "build_nb315b.py"), str(tmp)], check=True, capture_output=True)
nb = json.load(open(tmp / "315b" / "phase315b_branch_pretrain_cv.ipynb")); cells = nb["cells"]
src = lambda i: cells[i]["source"] if isinstance(cells[i]["source"], str) else "".join(cells[i]["source"])
def rep(s, old, new):
    assert s.count(old) == 1, old
    return s.replace(old, new)
find = lambda key: next(i for i in range(len(cells)) if key in src(i))
cells[0]["source"] = "# Phase 320 - cryptic-weighted fine-tuning (CW = 3 on Phase 300 cryptic-enriched chains), deployment-matched CV instrument\n"

C = json.load(open(HERE.parent / "phase300" / "crypticity_counts.json"))
ENR = sorted(k for k, v in C.items() if v["apo"] <= 414); assert len(ENR) == 478, len(ENR)

i = find("def run_epoch"); t = src(i)
t = rep(t, "            loss = crit(logits, b.y)\n", '''            w = b.cw[b.batch]
            l_ = nn.functional.binary_cross_entropy_with_logits(logits, b.y, pos_weight=torch.tensor([POS_WEIGHT], device=DEVICE), reduction="none")
            loss = (w * l_).sum() / w.sum()
''')
cells[i]["source"] = t

i = find("ARMS = [("); t = src(i)
a, b = t.index("S3 = dict("), t.index("T0 = time.time()")
t = t[:a] + '''S3 = dict(plm_dim=1280, plm2_dim=1024, plm4_dim=1280)
ENR = set(json.loads(%s))
ckey = lambda d: f"{str(d.pdb_id).lower()}_{d.chain_id}"
assert sum(ckey(d) in ENR for d in CV) == 379, sum(ckey(d) in ENR for d in CV)
ARMS = [("stack3", S3, {}, "pretrain266_full_seed{seed}.pt", 1.0), ("stack3_cw", S3, {}, "pretrain266_full_seed{seed}.pt", 3.0)]
''' % json.dumps(json.dumps(ENR)) + t[b:]
t = rep(t, "for name, dims, flags, ckf in ARMS:", "for name, dims, flags, ckf, cw in ARMS:\n    for d in CV: d.cw = torch.tensor([cw if ckey(d) in ENR else 1.0])")
t = rep(t, 'WORK / "phase315b_cv_preds.pt"', 'WORK / "phase320_cv_preds.pt"')
cells[i]["source"] = t

d = ROOT_OUT / SLUG; d.mkdir(parents=True, exist_ok=True)
o = d / "phase320_cryptic_weight_cv.ipynb"; o.write_text(json.dumps(nb, indent=1) + "\n")
meta = json.load(open(tmp / "315b" / "kernel-metadata.json"))
meta.update(id="blackpearls1/phase320-cryptic-weight-cv", title="Phase320 Cryptic Weight Cv", code_file=o.name)
meta["kernel_sources"] = [s for s in meta["kernel_sources"] if "315a" not in s]
(d / "kernel-metadata.json").write_text(json.dumps(meta, indent=2) + "\n"); print("wrote", o)
