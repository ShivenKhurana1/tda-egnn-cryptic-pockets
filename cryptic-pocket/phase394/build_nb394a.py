#!/usr/bin/env python3
"""Phase 394a: Phase 266b's 3B pretrain on the Phase 386 pool (7,004 -> 6,927), so no pool chain is a
>=30% identity homolog of any of the 114 cryptic evaluation chains.

Phase 266b's notebook is REGENERATED from its own builder rather than retyped; the only edits are the
extra exclusion and the gates. 25 builders in this repo reference the archived notebooks at
parents[1], where they no longer live, so the builder's source is patched IN MEMORY to the real path
(this changes nothing about the notebook it emits).
"""
import ast, json, sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
CP = HERE.parent
ARCH = CP.parent / "archived scripts"
OUT = HERE / "394a"; OUT.mkdir(exist_ok=True)

# --- regenerate 266b's notebook from its own builder, with only the stale path fixed -------------
src = (CP / "phase266/build_nb266b.py").read_text()
# build_nb266b.py now resolves the archived notebook itself (see the 25-builder path fix), so this
# in-memory patch is only needed if an older copy is in the tree. Applied conditionally, never blindly.
old = 'nb97 = json.load(open(HERE.parents[1] / "phase97_esm3b_coach420_train.ipynb"))'
if old in src:
    src = src.replace(old, 'nb97 = json.load(open(Path(%r) / "phase97_esm3b_coach420_train.ipynb"))' % str(ARCH))
    print("patched the stale archived-notebook path in memory")
else:
    assert "archived scripts" in src, "build_nb266b.py neither has the old path nor the fallback"
    print("build_nb266b.py resolves the archived notebook itself; no path patch needed")
tmp = Path("/private/tmp/claude-502/s/015024508289/scratchpad/nb266b"); tmp.mkdir(parents=True, exist_ok=True)
g = {"__file__": str(CP / "phase266/build_nb266b.py"), "__name__": "__main__"}
_argv = sys.argv; sys.argv = ["build_nb266b.py", str(tmp)]
exec(compile(src, str(CP / "phase266/build_nb266b.py"), "exec"), g)
sys.argv = _argv
nbf = sorted(tmp.rglob("*.ipynb"))[0]
nb = json.loads(nbf.read_text())
print("regenerated Phase 266b's notebook: %s, %d cells" % (nbf.name, len(nb["cells"])))

# --- the two Phase 386 lists, embedded literally so the committed notebook is auditable ----------
ex = json.loads((CP / "phase386/out/phase386_pool_exclusions.json").read_text())
POOL_DROP = [[str(a), str(b)] for a, b in ex["drop"]]
FT_DROP = [[str(a), str(b)] for a, b in ex["drop_finetune"]]
assert len(POOL_DROP) == 77 and len(FT_DROP) == 27, (len(POOL_DROP), len(FT_DROP))
assert ex["n_pool_after"] == 6927 and ex["n_finetune_after"] == 673
assert ex["verified_zero_leaked"] == {"csb98": 0, "cb16": 0}
(HERE / "phase386_lists.json").write_text(json.dumps(
    dict(pool_drop=POOL_DROP, finetune_drop=FT_DROP, source="phase386/out/phase386_pool_exclusions.json",
         n_pool_after=6927, n_finetune_after=673), indent=1) + "\n")

# --- patch the one cell that applies Phase 266a's exclusions --------------------------------------
# The exclusion MUST land before the dataset is built from order_keys. Version 1 appended it to the
# end of this cell, which also builds the 92/8 split, so the model would have trained on all 7,004
# while G1/G2 reported 6,927 on an object nothing read afterwards. Anchor on the 266a assert instead.
ANCHOR = 'assert 0 < _n0 - len(clean["order_keys"]) < 0.6 * _n0'
hit = [i for i, c in enumerate(nb["cells"]) if c["cell_type"] == "code" and ANCHOR in "".join(c["source"])]
assert len(hit) == 1, "the Phase 266a assert is not in exactly one cell: %r" % hit
i = hit[0]
s = "".join(nb["cells"][i]["source"])
assert s.count(ANCHOR) == 1
_before, _after = s.split(ANCHOR, 1)
# everything that consumes order_keys must be on the far side of the insertion
assert 'for k in clean["order_keys"]:' in _after, "the dataset build is not after the anchor"
assert "RandomState(42)" in _after, "the split is not after the anchor"
add = '''
# ---- Phase 394a: the Phase 386 pool exclusion, applied ON TOP of Phase 266a's ----
_p386 = json.loads(r"""%s""")
_d386 = {(a, b) for a, b in _p386["pool_drop"]}
_have = {(str(a), str(b)) for a, b in clean["order_keys"]}
_missing = sorted(_d386 - _have)
_n1 = len(clean["order_keys"])
clean["order_keys"] = [k for k in clean["order_keys"] if (str(k[0]), str(k[1])) not in _d386]
_n2 = len(clean["order_keys"])
print("Phase 386 exclusions: dropped %%d of %%d; %%d remain" %% (_n1 - _n2, _n1, _n2))
print("  chains in the drop list that were NOT in the pool: %%d %%s" %% (len(_missing), _missing[:6]))
gate2a = (len(_missing) == 0 and _n1 - _n2 == 77)
gate1a = (_n2 == 6927)
print("GATE 2 (pool side)", "PASSED -- all 77 were present and were removed" if gate2a else "FAILED")
print("GATE 1 (pool side)", "PASSED -- pool is exactly 6927" if gate1a else "FAILED, pool is %%d" %% _n2)
assert gate1a and gate2a, "prereg394.md section 4: no model is trained unless G1 and G2 pass"
''' % json.dumps(dict(pool_drop=POOL_DROP))
nb["cells"][i]["source"] = _before + ANCHOR + add + _after

# --- B: the split-size gate, placed where `splits` exists --------------------------------------
NODEDIM = 'print(f"node dim {dataset[0].x.size(1)} = {N_PRE} + {TOPO_DIM} + {GEOM_DIM}; train {len(splits[\'train\'])} / val {len(splits[\'val\'])}")'
s2 = "".join(nb["cells"][i]["source"])
assert s2.count(NODEDIM) == 1, "the node-dim print is not in this cell exactly once"
g3a = NODEDIM + '''
# ---- GATE 3a: the pool the model actually trains on ----
gate3a = (len(dataset) == 6927 and len(splits["train"]) + len(splits["val"]) == 6927)
print("GATE 3a", "PASSED -- the dataset and the split both hold exactly 6927 chains"
      if gate3a else "FAILED -- dataset %d, train+val %d" % (len(dataset), len(splits["train"]) + len(splits["val"])))
assert gate3a, "prereg394.md section 4: the exclusion did not reach the trained dataset"'''
nb["cells"][i]["source"] = s2.replace(NODEDIM, g3a)

for c in nb["cells"]:
    if c["cell_type"] == "code" and 'WORK / "phase266_geom_stats.pt"' in c["source"]:
        c["source"] = c["source"].replace('WORK / "phase266_geom_stats.pt"', 'WORK / "phase394a_geom_stats.pt"')

# --- rename the checkpoints, and add the G3 protocol gate ------------------------------------------
tr = [j for j, c in enumerate(nb["cells"]) if c["cell_type"] == "code" and "for seed in range(8):" in "".join(c["source"])]
assert len(tr) == 1, tr
j = tr[0]; t = "".join(nb["cells"][j]["source"])
import re
saves = re.findall(r'torch\.save\([^\n]*?"([^"\n]*?)"', t)
print("checkpoint save targets in the training cell:", saves[:4])
# Phase 266b names its checkpoints pretrain266_*; rename so nothing collides with the published ones,
# and assert the rename actually fired rather than trusting a silent no-op replace.
assert t.count('cache/pretrain266_') == 1 and t.count('phase266_train_log.json') == 1, t[:200]
t2 = (t.replace("cache/pretrain266_", "cache/pretrain394a_")
       .replace("phase266_train_log.json", "phase394a_train_log.json"))
assert "pretrain394a_" in t2 and "pretrain266_" not in t2
# Version 1 put this in its own cell before the training cell, where BEST_LAMBDA does not yet exist
# (NameError, which crashed the run before GATE 3a could report). Put it after the assignment instead.
LAM = "BEST_LAMBDA = 0.1"
assert t2.count(LAM) == 1, "BEST_LAMBDA is not assigned exactly once in the training cell"
g3b = LAM + '''
# ---- GATE 3b: protocol identity, read out of this very notebook ----
gate3b = (BEST_LAMBDA == 0.1 and SIDE_DIM == 51 and TOPO_DIM == 34 and GEOM_DIM == 17 and N_PRE == 2587
          and len(splits["train"]) + len(splits["val"]) == 6927 and ARM == "full")
print("lambda %s | side %d (%d topo + %d geom) | N_PRE %d | train %d / val %d | arm %s"
      % (BEST_LAMBDA, SIDE_DIM, TOPO_DIM, GEOM_DIM, N_PRE, len(splits["train"]), len(splits["val"]), ARM))
print("GATE 3b", "PASSED -- protocol identical to Phase 266b on the reduced pool" if gate3b else "FAILED")
assert gate3b, "prereg394.md section 4"'''
nb["cells"][j]["source"] = t2.replace(LAM, g3b)
nb["cells"].insert(0, {"cell_type": "markdown", "metadata": {},
    "source": "# Phase 394a - Phase 266b's 3B pretrain on the Phase 386 pool (6,927 chains)\n\n"
              "Phase 266b verbatim from its own builder, with exactly two changes: the Phase 386 pool\n"
              "exclusion applied on top of Phase 266a's (77 chains, 7,004 -> 6,927), and the checkpoints\n"
              "renamed `loc394a_*`. Protocol asserted identical. Seeds Phase 394b, which scores all 114\n"
              "cryptic chains -- every one of them homology-clean against this pool.\n\n"
              "Gates and verdicts: `phase394/prereg394.md`."})

for k, c in enumerate(nb["cells"]):
    if c["cell_type"] == "code" and not c["source"].lstrip().startswith("!"):
        try: ast.parse(c["source"])
        except SyntaxError as e: raise SystemExit("cell %d does not compile: %s" % (k, e))
print("all code cells compile")

o = OUT / "phase394a_pretrain_clean114.ipynb"
o.write_text(json.dumps(nb, indent=1) + "\n")
meta = json.loads((sorted(tmp.rglob("kernel-metadata.json"))[0]).read_text())
meta["id"] = "blackpearls1/phase394a-pretrain-3b-clean114"
meta["title"] = "Phase394a Pretrain 3B Clean114"
meta["code_file"] = o.name
(OUT / "kernel-metadata.json").write_text(json.dumps(meta, indent=2) + "\n")
print("wrote %s (%.1f KB, %d cells)" % (o, o.stat().st_size / 1024, len(nb["cells"])))
print("sources:", meta["kernel_sources"])
