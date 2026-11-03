#!/usr/bin/env python3
"""Phase 315b: does pretraining the language-model branches (Phase 315a) improve stack3? Phase 306 deployment-matched CV instrument,
identical fine-tune for every arm; only the starting checkpoint differs.
  stack3       Phase 266b checkpoints (ESM2-3B only; branches start at zero), the current model
  stack3_br    Phase 315a br checkpoints (branches pretrained on the 7,004-chain pool)
  stack3_nob   Phase 315a nob checkpoints (Phase 266b recipe re-run on the current Kaggle image; control)
8 seeds x 4 folds, seed s fine-tunes from pretraining seed s. ProstT5 cells inherited from Phase 307 are removed.
PRE-REGISTERED: PRIMARY = pooled held-out PR-AUC over the 760 CV chains, stack3_br vs stack3, paired by seed, t AND Wilcoxon < .05.
Secondary: per-protein AUC/AP overall, on the cryptic-enriched chains (Phase 300) and on the rest; stack3_br vs stack3_nob (the branch
effect with the environment held fixed) and stack3_nob vs stack3 (environment drift). A confirmed primary goes to the test set next.
usage: build_nb315b.py <output_root>"""
import json, subprocess, sys, tempfile
from pathlib import Path
ROOT_OUT = Path(sys.argv[1]).resolve(); SLUG = "315b"
HERE = Path(__file__).resolve().parent
tmp = Path(tempfile.mkdtemp())
subprocess.run([sys.executable, str(HERE.parent / "phase307" / "build_nb307.py"), str(tmp)], check=True, capture_output=True)
nb = json.load(open(tmp / "307" / "phase307_prostt5_cv.ipynb")); cells = nb["cells"]
src = lambda i: cells[i]["source"] if isinstance(cells[i]["source"], str) else "".join(cells[i]["source"])
def rep(s, old, new):
    assert s.count(old) == 1, old
    return s.replace(old, new)
find = lambda key: next(i for i in range(len(cells)) if key in src(i))
cells[0]["source"] = "# Phase 315b - stack3 fine-tuned from branch-pretrained checkpoints (Phase 315a), deployment-matched CV instrument\n"
i = find("# ---- ProstT5"); s = src(i)
cells[i]["source"] = s[:s.index("# ---- ProstT5")] + "for d in dataset: del d.a3di\n"

i = find("ARMS = [("); t = src(i)
a, b = t.index("ARMS = [("), t.index("T0 = time.time()")
t = t[:a] + '''ARMS = [("stack3", S3, {}, "pretrain266_full_seed{seed}.pt"), ("stack3_br", S3, {}, "pretrain315_br_seed{seed}.pt"),
        ("stack3_nob", S3, {}, "pretrain315_nob_seed{seed}.pt")]
''' + t[b:]
t = rep(t, "for name, dims, flags in ARMS:", "for name, dims, flags, ckf in ARMS:")
t = rep(t, 'ck = locate(f"pretrain266_full_seed{seed}.pt")', "ck = locate(ckf.format(seed=seed))")
t = rep(t, 'WORK / "phase307_cv_preds.pt"', 'WORK / "phase315b_cv_preds.pt"')
cells[i]["source"] = t

d = ROOT_OUT / SLUG; d.mkdir(parents=True, exist_ok=True)
o = d / "phase315b_branch_pretrain_cv.ipynb"; o.write_text(json.dumps(nb, indent=1) + "\n")
meta = json.load(open(tmp / "307" / "kernel-metadata.json"))
meta.update(id="blackpearls1/phase315b-branch-pretrain-cv", title="Phase315b Branch Pretrain Cv", code_file=o.name)
meta["kernel_sources"] = meta["kernel_sources"] + ["blackpearls1/phase315a-pretrain-branches"]
(d / "kernel-metadata.json").write_text(json.dumps(meta, indent=2) + "\n"); print("wrote", o)
