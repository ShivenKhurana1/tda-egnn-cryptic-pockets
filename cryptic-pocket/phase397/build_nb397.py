#!/usr/bin/env python3
"""Phase 397: build the run-variance kernels by patching Phase 394's committed notebooks.

usage: build_nb397.py <a|b_pre|b_stack>
  a        -- 394b with finetune seeds 8-15 on the SAME phase394a pretrain checkpoints
  b_pre    -- 394a with pretrain seeds 8-15, saved under a new name
  b_stack  -- 394b with finetune seeds 8-15 on arm B's fresh pretrain checkpoints

Every patch is asserted present-once. The arms differ from Phase 394 only in seeds (and, for arm B,
in which pretrain checkpoints are loaded); nothing else is touched.
"""
import json, shutil, sys
from pathlib import Path

WHICH = sys.argv[1]
HERE = Path(__file__).resolve().parent
SRC = {"a": HERE.parent / "phase394/394b/phase394b_stack_clean114.ipynb",
       "b_pre": HERE.parent / "phase394/394a/phase394a_pretrain_clean114.ipynb",
       "b_stack": HERE.parent / "phase394/394b/phase394b_stack_clean114.ipynb"}[WHICH]
nb = json.loads(SRC.read_text())
cells = nb["cells"]


def rep(i, old, new, n=1):
    s = "".join(cells[i]["source"])
    assert s.count(old) == n, "cell %d: %d occurrences of %r (expected %d)" % (i, s.count(old), old, n)
    cells[i]["source"] = (s.replace(old, new)).splitlines(keepends=True)


def find(sub):
    hits = [i for i, c in enumerate(cells) if c["cell_type"] == "code" and sub in "".join(c["source"])]
    assert len(hits) == 1, (sub, hits)
    return hits[0]


if WHICH == "a":
    ti = find("for seed in range(8):")
    src = "".join(cells[ti]["source"])
    # G1: arm A must keep loading Phase 394a's checkpoints, via seed % 8
    assert 'locate(f"pretrain394a_full_seed{seed % 8}.pt")' in src, "the pretrain path changed"
    rep(ti, "for seed in range(8):",
        "for seed in range(8, 16):            # Phase 397 arm A: fresh FINETUNE seeds, same pretrain")
    rep(ti, 'torch.save(ALL, WORK / "phase394b_all_preds.pt")',
        'torch.save(ALL, WORK / "phase397a_all_preds.pt")')
    src2 = "".join(cells[ti]["source"])
    assert "range(8, 16)" in src2 and "range(8):" not in src2, "the seed loop edit did not take"
    assert 'pretrain394a_full_seed{seed % 8}' in src2, "arm A must reuse Phase 394a's checkpoints"
    gate = ('\n# ---- Phase 397 GATE 1/2 ----\n'
            'import os\n'
            '_ck = [locate(f"pretrain394a_full_seed{s}.pt") for s in range(8)]\n'
            'assert all(os.path.exists(p) for p in _ck), "missing Phase 394a checkpoints"\n'
            'print("GATE 1 PASSED -- all 8 Phase 394a pretrain checkpoints resolve")\n'
            'print("GATE 2 PASSED -- finetune seeds 8-15, disjoint from the published 0-7")\n')
    cells[ti]["source"] = [gate] + list(cells[ti]["source"])
    slug, out = "phase397a-stack-runvar", HERE / "397a"
    sources = json.loads((HERE.parent / "phase394/394b/kernel-metadata.json").read_text())["kernel_sources"]

elif WHICH == "b_pre":
    ti = find("for seed in range(8):")
    rep(ti, "for seed in range(8):",
        "for seed in range(8, 16):            # Phase 397 arm B: fresh PRETRAIN seeds")
    rep(ti, "cache/pretrain394a_{ARM.replace('+','_')}_seed{seed}.pt",
            "cache/pretrain397b_{ARM.replace('+','_')}_seed{seed}.pt")
    rep(find("phase394a_train_log.json"), "phase394a_train_log.json", "phase397b_train_log.json")
    gi = find("phase394a_geom_stats.pt")
    rep(gi, "phase394a_geom_stats.pt", "phase397b_geom_stats.pt")
    src2 = "".join(cells[ti]["source"])
    assert "range(8, 16)" in src2 and "range(8):" not in src2
    slug, out = "phase397b-pretrain-runvar", HERE / "397b_pre"
    sources = json.loads((HERE.parent / "phase394/394a/kernel-metadata.json").read_text())["kernel_sources"]

else:  # b_stack
    ti = find("for seed in range(8):")
    rep(ti, "for seed in range(8):",
        "for seed in range(8, 16):            # Phase 397 arm B: fresh finetune AND pretrain seeds")
    rep(ti, 'locate(f"pretrain394a_full_seed{seed % 8}.pt")',
        'locate(f"pretrain397b_full_seed{seed}.pt")')
    rep(ti, 'torch.save(ALL, WORK / "phase394b_all_preds.pt")',
        'torch.save(ALL, WORK / "phase397bs_all_preds.pt")')
    rep(find('locate("phase394a_geom_stats.pt")'), 'locate("phase394a_geom_stats.pt")',
        'locate("phase397b_geom_stats.pt")')
    src2 = "".join(cells[ti]["source"])
    assert "range(8, 16)" in src2 and "range(8):" not in src2
    assert "% 8" not in src2.split("pretrain397b_full_seed")[1][:40], "arm B must not use the modulo"
    slug, out = "phase397bs-stack-runvar", HERE / "397b_stack"
    sources = json.loads((HERE.parent / "phase394/394b/kernel-metadata.json").read_text())["kernel_sources"]
    sources = [s.replace("phase394a-pretrain-3b-clean114", "phase397b-pretrain-runvar") for s in sources]

for k, c in enumerate(cells):
    # IPython magics (!pip, %cd) are not Python; Phase 394's builders skip those cells too.
    if c["cell_type"] != "code": continue
    body = "".join(c["source"])
    if any(ln.lstrip().startswith(("!", "%")) for ln in body.split("\n")): continue
    try:
        compile(body, "<cell>", "exec")
    except SyntaxError as e:
        raise SystemExit("cell %d does not compile: %s" % (k, e))
print("all code cells compile")

out.mkdir(parents=True, exist_ok=True)
name = "%s.ipynb" % slug.replace("-", "_")
(out / name).write_text(json.dumps(nb, indent=1))
meta = dict(id="blackpearls1/%s" % slug, title=slug, code_file=name, language="python",
            kernel_type="notebook", is_private="true", enable_gpu="true", enable_tpu=False,
            enable_internet="true", machine_shape="NvidiaTeslaT4",
            dataset_sources=[], competition_sources=[], kernel_sources=sources)
(out / "kernel-metadata.json").write_text(json.dumps(meta, indent=1))
print("wrote %s (%.1f KB, %d cells)" % (out / name, (out / name).stat().st_size / 1024, len(cells)))
print("sources:", sources)
