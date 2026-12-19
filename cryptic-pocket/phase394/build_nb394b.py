#!/usr/bin/env python3
"""Phase 394b: Phase 322e's deployed stack model on Phase 394a's clean-114 checkpoints, with the
Phase 386 finetune exclusion (700 -> 673 CryptoBench-train chains).

322e's notebook is REGENERATED from its own builder chain (322e -> 321f -> ...), never retyped. The
edits are: the three Phase 394a filenames, the finetune exclusion, the output name, and the gates.
"""
import ast, json, re, subprocess, sys, tempfile
from pathlib import Path

HERE = Path(__file__).resolve().parent
CP = HERE.parent
OUT = HERE / "394b"; OUT.mkdir(exist_ok=True)

tmp = Path(tempfile.mkdtemp())
subprocess.run([sys.executable, str(CP / "phase322/build_nb322e.py"), str(tmp)], check=True, capture_output=True)
nbf = tmp / "322e" / "phase322e_afdb_all.ipynb"
nb = json.loads(nbf.read_text()); cells = nb["cells"]
meta = json.loads((tmp / "322e" / "kernel-metadata.json").read_text())
print("regenerated Phase 322e's notebook: %d cells" % len(cells))

ex = json.loads((CP / "phase386/out/phase386_pool_exclusions.json").read_text())
FT_DROP = [[str(a).lower(), str(b)] for a, b in ex["drop_finetune"]]
assert len(FT_DROP) == 27 and ex["n_finetune_after"] == 673

def rep(i, old, new, n=1):
    s = "".join(cells[i]["source"])
    assert s.count(old) == n, "cell %d: %r appears %d times, expected %d" % (i, old[:60], s.count(old), n)
    cells[i]["source"] = s.replace(old, new)

# --- 1. the three Phase 394a filenames ------------------------------------------------------------
rep(4, 'locate("phase266_geom_stats.pt")', 'locate("phase394a_geom_stats.pt")')
rep(16, 'locate(f"pretrain266_full_seed{seed % 8}.pt")', 'locate(f"pretrain394a_full_seed{seed % 8}.pt")')
rep(16, 'torch.save(ALL, WORK / "phase322e_all_preds.pt")', 'torch.save(ALL, WORK / "phase394b_all_preds.pt")')

# --- 2. the Phase 386 finetune exclusion, applied where the splits are formed ----------------------
anchor = 'splits = {s: [d for d in dataset if d.split == s] for s in ("train", "val", "test")}'
s4 = "".join(cells[4]["source"]); assert s4.count(anchor) == 1
add = anchor + '''

# ---- Phase 394b: the Phase 386 finetune exclusion (prereg394.md sections 3-4) ----
_ft = json.loads(r"""%s""")["finetune_drop"]
_fd = {(a, b) for a, b in _ft}
_tr0 = len(splits["train"])
_have_tr = {(str(d.pdb_id).lower(), str(d.chain_id)) for d in splits["train"]}
_miss_tr = sorted(_fd - _have_tr)
splits["train"] = [d for d in splits["train"] if (str(d.pdb_id).lower(), str(d.chain_id)) not in _fd]
_tr1 = len(splits["train"])
print("Phase 386 finetune exclusion: train %%d -> %%d (dropped %%d of 27)" %% (_tr0, _tr1, _tr0 - _tr1))
print("  listed chains NOT found in the train split: %%d %%s" %% (len(_miss_tr), _miss_tr[:6]))
gate2b = (len(_miss_tr) == 0 and _tr0 - _tr1 == 27 and _tr0 == 700)
gate1b = (_tr1 == 673)
print("GATE 2 (finetune side)", "PASSED -- all 27 present and removed from a 700-chain split" if gate2b else "FAILED")
print("GATE 1 (finetune side)", "PASSED -- train is exactly 673" if gate1b else "FAILED, train is %%d" %% _tr1)
assert gate1b and gate2b, "prereg394.md section 4: nothing is trained unless G1 and G2 pass"
dataset = [d for d in dataset if not (d.split == "train" and (str(d.pdb_id).lower(), str(d.chain_id)) in _fd)]
''' % json.dumps(dict(finetune_drop=FT_DROP))
cells[4]["source"] = s4.replace(anchor, add)

# --- 2b. 322e asserts len(CV) == 760 (= 700 train + 60 val). The 27 Phase 386 drops make that false
# by construction. CV is used ONLY to assign CryptoBench folds, and no fold is read by this kernel's
# training loop (ARMS = [("stack3", {})], 8 seeds, no CV), so the count is vestigial here -- but state
# the arithmetic rather than swapping in an opaque 733.
_cvi = [i for i, c in enumerate(cells) if c["cell_type"] == "code" and "assert len(CV) == 760" in "".join(c["source"])]
assert len(_cvi) == 1, _cvi
_cvs = "".join(cells[_cvi[0]]["source"])
assert "for d in CV: d.fold" in _cvs and "fit_es" not in _cvs, "CV is used for more than fold assignment here"
rep(_cvi[0], "assert len(CV) == 760",
    'assert len(CV) == 760 - 27, "expected 760 minus the 27 Phase 386 finetune drops, got %d" % len(CV)')

# --- 3. G4/G5 cell, inserted before the training cell ---------------------------------------------
g45 = r'''
# ---- GATE 4: the scored sets are the expected ones ----
_n = {k: len(splits[k]) for k in ("train", "val", "test", "pocketminer", "csb_cryptic") if k in splits}
print("scored sets:", _n)
# The strict 16 are identified by Phase 374's flag file, which this kernel does not carry, so
# "114 = 16 + 98" is checked locally in phase394/verify114.py, not here.
gate4 = (_n.get("test") == 182 and _n.get("csb_cryptic") in (98, 99) and _n.get("pocketminer") in (34, 35)
         and _n.get("train") == 673 and _n.get("val") == 60)
print("GATE 4", "PASSED" if gate4 else "FAILED -- %s" % _n)
assert gate4, "prereg394.md section 4"

# ---- GATE 5 (adjusted, see RESULTS394.md): the 114 are present and scored. ----
# The prereg asked for an in-kernel re-screen; this kernel has no pool sequences (its sources are the
# CryptoBench blob and the external graphs, not the Phase 96 blob), so mmseqs cannot run here. The
# witness-level check is done locally instead, in phase394/verify114.py, and the deviation is
# disclosed. What IS gated here is that all 114 evaluation chains exist and are scored.
_csb = {(str(d.pdb_id).lower(), str(d.chain_id)) for d in splits["csb_cryptic"]}
print("csb_cryptic chains: %d distinct keys" % len(_csb))
gate5 = len(_csb) >= 98
print("GATE 5 (presence)", "PASSED" if gate5 else "FAILED")
assert gate5, "prereg394.md section 4"
'''
# insert the gates BEFORE the "Cell 8" markdown so the training cell keeps its own heading
_hdr = [j for j, c in enumerate(cells) if c["cell_type"] == "markdown" and c["source"].startswith("## Cell 8 -")]
assert len(_hdr) == 1, _hdr
cells.insert(_hdr[0], {"cell_type": "markdown", "metadata": {}, "source": "## Cell 8a - GATES 4 and 5"})
cells.insert(_hdr[0] + 1, {"cell_type": "code", "execution_count": None, "metadata": {}, "outputs": [], "source": g45.strip("\n")})

cells.insert(0, {"cell_type": "markdown", "metadata": {}, "source":
    "# Phase 394b - the deployed stack on the clean-114 pool and finetune set\n\n"
    "Phase 322e verbatim from its own builder chain, with four changes: Phase 394a's checkpoints and\n"
    "geometry statistics in place of Phase 266b's, the Phase 386 finetune exclusion (700 -> 673), and\n"
    "the prediction dump renamed. Every one of the 114 cryptic evaluation chains is homology-clean\n"
    "against this model's pretraining pool (6,927) and finetune set (673).\n\n"
    "Gates and verdicts: `phase394/prereg394.md`. Output feeds `phase327/records327.py` unchanged."})

for k, c in enumerate(cells):
    if c["cell_type"] == "code" and not c["source"].lstrip().startswith("!"):
        try: ast.parse(c["source"])
        except SyntaxError as e: raise SystemExit("cell %d does not compile: %s" % (k, e))
print("all code cells compile")

o = OUT / "phase394b_stack_clean114.ipynb"
o.write_text(json.dumps(nb, indent=1) + "\n")
src = [s for s in meta["kernel_sources"] if "phase266b" not in s] + ["blackpearls1/phase394a-pretrain-3b-clean114"]
assert len(src) == len(meta["kernel_sources"]), (len(src), len(meta["kernel_sources"]))
assert not any("phase266b" in s for s in src)
meta.update(id="blackpearls1/phase394b-stack-clean114", title="Phase394b Stack Clean114",
            code_file=o.name, kernel_sources=src)
(OUT / "kernel-metadata.json").write_text(json.dumps(meta, indent=2) + "\n")
print("wrote %s (%.1f KB, %d cells)" % (o, o.stat().st_size / 1024, len(cells)))
print("sources:", src)
