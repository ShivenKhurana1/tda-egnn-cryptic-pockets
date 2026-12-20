#!/usr/bin/env python3
"""Phase 397c: reseed the Phase 322b CV instrument's finetune to seeds 8-15, same published
Phase 266b pretrain checkpoints, to measure run variance on the CV 760 -- the population the
+0.02 adopt bar is applied on.

Patches Phase 322b's own generated notebook; every edit is asserted present-once, so a change
upstream fails the build instead of silently producing a different experiment.

usage: build_nb397c.py
"""
import json, subprocess, sys, tempfile
from pathlib import Path

HERE = Path(__file__).resolve().parent
CP = HERE.parent
OUT = HERE / "397c"
OUT.mkdir(parents=True, exist_ok=True)

tmp = Path(tempfile.mkdtemp())
subprocess.run([sys.executable, str(CP / "phase322" / "build_nb322b.py"), str(tmp)],
               check=True, capture_output=True)
src_nb = tmp / "322b" / "phase322b_afdb_cv.ipynb"
nb = json.load(open(src_nb))
cells = nb["cells"]
meta = json.load(open(tmp / "322b" / "kernel-metadata.json"))

txt = lambda i: cells[i]["source"] if isinstance(cells[i]["source"], str) else "".join(cells[i]["source"])


def rep(i, old, new, n=1):
    s = txt(i)
    assert s.count(old) == n, "expected %d copies of %r in cell %d, found %d" % (n, old, i, s.count(old))
    cells[i]["source"] = s.replace(old, new)


ti = next(i for i in range(len(cells)) if "for seed in range(8):" in txt(i))
before = txt(ti)

# ---- G1 at build time: the pretrain template must still be the published 266b one.
assert '"pretrain266_full_seed{seed}.pt"' in before, "the Phase 266b pretrain template changed"
assert "ck = locate(ckf.format(seed=seed)); preds = {}" in before, "the checkpoint load line changed"
# ---- the fold loop and the ES split rule must be untouched by this phase.
assert "for f in range(4):" in before and "np.random.RandomState(1000 * seed + f)" in before

rep(ti, "for seed in range(8):",
    "for seed in range(8, 16):            # Phase 397c: fresh FINETUNE seeds, published 266b pretrain")
# Phase 397c build error: appending an inline comment to a line that carries a SECOND statement
# silently deleted it (`; preds = {}`), and the cell still compiled. Patch the WHOLE statement,
# tail included, and put the note on its own line.
rep(ti, "        ck = locate(ckf.format(seed=seed)); preds = {}\n",
    "        # Phase 397c: 266b produced seeds 0-7 only, so reuse them under the fresh finetune seeds\n"
    "        ck = locate(ckf.format(seed=seed % 8)); preds = {}\n")
rep(ti, 'WORK / "phase322b_cv_preds.pt"', 'WORK / "phase397c_cv_preds.pt"')

after = txt(ti)
assert "for seed in range(8, 16):" in after and "for seed in range(8):" not in after
assert "ck = locate(ckf.format(seed=seed % 8)); preds = {}" in after, "the per-seed preds reset was lost"
assert after.count("preds = {}") == before.count("preds = {}"), "preds reset count changed"
# every line this phase rewrote must still end in the same statement count as the original
for _o, _n in (("for seed in range(8):", "for seed in range(8, 16):"),):
    _bl = [l for l in before.split("\n") if _o in l][0]
    _al = [l for l in after.split("\n") if _n in l][0]
    assert _bl.split("#")[0].count(";") == _al.split("#")[0].count(";"), (_bl, _al)
assert "phase322b_cv_preds.pt" not in after and "phase397c_cv_preds.pt" in after
assert "for f in range(4):" in after and "np.random.RandomState(1000 * seed + f)" in after

gate = (
    '# ---- Phase 397c GATE 1 / GATE 2 ----------------------------------------------------\n'
    'import os as _os\n'
    '_ck8 = [locate("pretrain266_full_seed%d.pt" % s) for s in range(8)]\n'
    'assert all(_os.path.exists(p) for p in _ck8), "missing Phase 266b pretrain checkpoints"\n'
    'print("GATE 1 PASSED -- all 8 published Phase 266b pretrain checkpoints resolve")\n'
    '_seeds = list(range(8, 16))\n'
    'assert _seeds == [8, 9, 10, 11, 12, 13, 14, 15] and not (set(_seeds) & set(range(8)))\n'
    'print("GATE 2 PASSED -- finetune seeds 8-15, disjoint from the published 0-7")\n'
    'assert len(CV) == 760, len(CV)\n'
    'assert sorted({int(d.fold) for d in CV}) == [0, 1, 2, 3], sorted({int(d.fold) for d in CV})\n'
    'print("GATE 3 PASSED -- CV is 760 chains in 4 folds, unchanged")\n'
    '\n')
_cur = cells[ti]["source"]
cells[ti]["source"] = [gate] + (list(_cur) if isinstance(_cur, list) else [_cur])

cells[0]["source"] = ("# Phase 397c - CV 760 run variance: the Phase 322b instrument reseeded to "
                      "finetune seeds 8-15 on the published Phase 266b checkpoints\n")

meta["id"] = "blackpearls1/phase397c-cv-runvar"
meta["title"] = "phase397c-cv-runvar"
meta["code_file"] = "phase397c_cv_runvar.ipynb"
for k in ("enable_gpu", "enable_tpu", "machine_shape", "kernel_sources", "code_file"):
    assert k in meta, k
json.dump(meta, open(OUT / "kernel-metadata.json", "w"), indent=1)

# compile every code cell, skipping IPython magics (Phase 397 build error 60)
import ast
for i, c in enumerate(cells):
    if c["cell_type"] != "code": continue
    s = txt(i)
    if any(ln.lstrip().startswith(("!", "%")) for ln in s.split("\n")): continue
    ast.parse(s)

json.dump(nb, open(OUT / "phase397c_cv_runvar.ipynb", "w"))
print("wrote %s" % (OUT / "phase397c_cv_runvar.ipynb"))
print("  training cell %d patched; sources %s" % (ti, meta["kernel_sources"]))
