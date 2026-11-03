#!/usr/bin/env python3
"""Phase 317d: does the bigger pretraining pool (Phase 317c) improve stack3 over the same recipe on the old pool (Phase 315a br)?
Phase 306 deployment-matched CV instrument (Phase 315b's notebook), identical fine-tune for every arm; only the starting checkpoint
differs. Seed s fine-tunes from pretraining seed s.
  stack3_br    Phase 315a br checkpoints (branches pretrained on the 7,004-chain pool), the comparator, re-run in this kernel
  stack3_big   Phase 317c (seeds 0-3) and 317c2 (seeds 4-7) checkpoints (same, on the 7,004 chains plus the Phase 317b chains)
The current model (stack3, Phase 266b checkpoints) is not re-run; its Phase 315b predictions serve as a cross-kernel secondary reference.
PRE-REGISTERED: PRIMARY = pooled held-out PR-AUC of the 8-seed ensemble over the 760 CV chains, stack3_big vs stack3_br, paired 95% chain bootstrap
excluding zero (changed from per-seed t/Wilcoxon before any 317d data existed; see analyze317d.py). Secondary: per-seed pooled PR t/Wilcoxon; per-protein AUC/AP overall, on the cryptic-enriched chains (Phase 300) and on the rest; stack3_big vs stack3 (Phase 315b).
usage: build_nb317d.py <output_root>"""
import json, subprocess, sys, tempfile
from pathlib import Path
ROOT_OUT = Path(sys.argv[1]).resolve(); SLUG = "317d"
HERE = Path(__file__).resolve().parent
tmp = Path(tempfile.mkdtemp())
subprocess.run([sys.executable, str(HERE.parent / "phase315" / "build_nb315b.py"), str(tmp)], check=True, capture_output=True)
nb = json.load(open(tmp / "315b" / "phase315b_branch_pretrain_cv.ipynb")); cells = nb["cells"]
src = lambda i: cells[i]["source"] if isinstance(cells[i]["source"], str) else "".join(cells[i]["source"])
def rep(s, old, new):
    assert s.count(old) == 1, old
    return s.replace(old, new)
find = lambda key: next(i for i in range(len(cells)) if key in src(i))
cells[0]["source"] = "# Phase 317d - stack3 fine-tuned from bigger-pool branch-pretrained checkpoints (Phase 317c), deployment-matched CV instrument\n"
i = find("ARMS = [("); t = src(i)
t = rep(t, '''ARMS = [("stack3", S3, {}, "pretrain266_full_seed{seed}.pt"), ("stack3_br", S3, {}, "pretrain315_br_seed{seed}.pt"),
        ("stack3_nob", S3, {}, "pretrain315_nob_seed{seed}.pt")]''', '''ARMS = [("stack3_br", S3, {}, "pretrain315_br_seed{seed}.pt"), ("stack3_big", S3, {}, "pretrain317_big_seed{seed}.pt")]''')
t = rep(t, 'WORK / "phase315b_cv_preds.pt"', 'WORK / "phase317d_cv_preds.pt"')
cells[i]["source"] = t
d = ROOT_OUT / SLUG; d.mkdir(parents=True, exist_ok=True)
o = d / "phase317d_big_pool_cv.ipynb"; o.write_text(json.dumps(nb, indent=1) + "\n")
meta = json.load(open(tmp / "315b" / "kernel-metadata.json"))
meta.update(id="blackpearls1/phase317d-big-pool-cv", title="Phase317d Big Pool Cv", code_file=o.name)
meta["kernel_sources"] = meta["kernel_sources"] + ["blackpearls1/phase317c-pretrain-big", "blackpearls1/phase317c2-pretrain-big-s47"]
(d / "kernel-metadata.json").write_text(json.dumps(meta, indent=2) + "\n"); print("wrote", o)
