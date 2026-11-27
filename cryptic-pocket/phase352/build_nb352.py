#!/usr/bin/env python3
"""Phase 352: Phase 349's notebook run as a seed shard, so the aux-head route is measured with enough seeds to resolve the bar.
Three changes only, all mechanical: the checkpoint index is taken modulo 8 because only eight pretrainings exist, the seed loop
takes an offset so the run can be split across kernels, and the metrics file is named per shard. The model, the arms, the loss,
the folds and the guards are Phase 349's, inherited by patching its builder. See prereg352.md, written first.
usage: build_nb352.py <output_root> --shard N [--seeds N] [--nshard N]
"""
import json, subprocess, sys, tempfile
from pathlib import Path

ARGS = [a for a in sys.argv[1:] if not a.startswith("--")]
OPT = {sys.argv[i]: sys.argv[i + 1] for i in range(1, len(sys.argv) - 1) if sys.argv[i].startswith("--")}
SHARD = int(OPT["--shard"]); PER = int(OPT.get("--seeds", 10)); NSHARD = int(OPT.get("--nshard", 3))
SEED0 = SHARD * PER
ROOT_OUT = Path(ARGS[0]).resolve()
HERE = Path(__file__).resolve().parent
NCK = 8                                        # phase266c pretrained range(8)

tmp = Path(tempfile.mkdtemp())
# built at Phase 349's own default of 4 seeds, so its anchor strings are the ones this script patches; PER is set below
subprocess.run([sys.executable, str(HERE.parent / "phase349" / "build_nb349.py"), str(tmp)],
               check=True, capture_output=True)
nb = json.load(open(tmp / "349" / "phase349_heads_cv.ipynb")); cells = nb["cells"]
src = lambda i: cells[i]["source"] if isinstance(cells[i]["source"], str) else "".join(cells[i]["source"])


def rep(s, old, new):
    assert s.count(old) == 1, f"expected exactly one {old[:70]!r}, found {s.count(old)}"
    return s.replace(old, new)


find = lambda key: next(i for i in range(len(cells)) if key in src(i))

cells[0]["source"] = (
    f"# Phase 352 shard {SHARD} of {NSHARD} - the aux-head route at {PER * NSHARD} seeds\n"
    "\n"
    "Phase 349 closed this route on four seeds, having written in its own pre-registration that four seeds resolve nothing\n"
    "under about 0.05. Its paired deltas were +0.0102 (aux) and +0.0118 (tri_split) with a per-seed sd near 0.038, so the\n"
    "standard error equalled the +0.02 bar and the experiment could not separate the bar from zero. This run supplies the\n"
    f"seeds. Shard {SHARD} runs seeds {SEED0} to {SEED0 + PER - 1}; the three shards are merged and analysed locally.\n"
    "\n"
    f"Only eight pretrainings exist, so the checkpoint is seed mod {NCK} and the pretraining randomness is shared in groups.\n"
    "The comparison is paired at the seed, so the checkpoint cancels in the delta, and the reported primary interval is\n"
    "bootstrapped clustered on the eight checkpoints. Pre-registered in prereg352.md.\n")

i = find("N_SEEDS = 4")
t = src(i)
t = rep(t, "N_SEEDS = 4                                   # a screen, not an adoption run",
        f"N_SEEDS = {PER}; SEED0 = {SEED0}; NCK = {NCK}        # shard {SHARD} of {NSHARD}, prereg352.md")
t = rep(t, "    for seed in range(N_SEEDS):      # 4 seeds, prereg349.md",
        "    for seed in range(SEED0, SEED0 + N_SEEDS):      # shard offset, prereg352.md")
t = rep(t, "ck = locate(ckf.format(seed=seed)); preds = {}",
        "ck = locate(ckf.format(seed=seed % NCK)); preds = {}   # only NCK pretrainings exist, prereg352.md")
t = rep(t, '          open(WORK / "phase349_metrics.json", "w"), indent=1)',
        f'          open(WORK / "phase352_metrics_shard{SHARD}.json", "w"), indent=1)')
t = rep(t, "               seeds=N_SEEDS, grouping=",
        "               seeds=N_SEEDS, seed0=SEED0, nck=NCK, shard=%d, grouping=" % SHARD)
cells[i]["source"] = t

for j, c in enumerate(cells):
    if c["cell_type"] != "code":
        continue
    s_ = src(j)
    try:
        compile("\n".join(l for l in s_.split("\n") if not l.strip().startswith("!")), f"cell{j}", "exec")
    except SyntaxError as e:
        raise SystemExit(f"cell {j} does not compile: {e}")

d = ROOT_OUT / f"352-{SHARD}"; d.mkdir(parents=True, exist_ok=True)
o = d / f"phase352_seeds{SHARD}.ipynb"; o.write_text(json.dumps(nb, indent=1) + "\n")
meta = json.load(open(tmp / "349" / "kernel-metadata.json"))
meta.update(id=f"blackpearls1/phase352-seeds-{SHARD}", title=f"Phase352 Seeds {SHARD}", code_file=o.name)
(d / "kernel-metadata.json").write_text(json.dumps(meta, indent=2) + "\n")
print("wrote", o, f"(seeds {SEED0}..{SEED0 + PER - 1}, {len(cells)} cells)")
