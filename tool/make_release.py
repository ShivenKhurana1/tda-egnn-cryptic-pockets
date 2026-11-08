#!/usr/bin/env python3
"""Developer step: turn the Phase 324 Kaggle outputs (stack3_seed0-7.pt, tool_assets.pt) into the public release directory. The state
dicts are re-saved as plain tensors and checked to load with weights_only=True and strictly into the tool's model; the inference
constants become JSON. usage: make_release.py <phase324_output_dir> <release_dir>"""
import json
import shutil
import sys
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
from crypticpocket.model import load_seed  # noqa: E402
from crypticpocket.structure import TOPO_NAMES  # noqa: E402

src, dst = Path(sys.argv[1]), Path(sys.argv[2])
dst.mkdir(parents=True, exist_ok=True)
A = torch.load(src / "tool_assets.pt", map_location="cpu", weights_only=False)   # our own Kaggle output
conv = lambda v: v.tolist() if isinstance(v, np.ndarray) else v
assets = {k: conv(v) for k, v in A.items()}
assets["val_pr"] = {str(k): v for k, v in assets["val_pr"].items()}
assets["epochs"] = {str(k): v for k, v in assets["epochs"].items()}
assert set(assets["topo_names_kept"]) <= set(TOPO_NAMES) and len(assets["topo_names_kept"]) == assets["topo_dim"] == 34
assert assets["side_dim"] == assets["topo_dim"] + assets["geom_dim"] == 51 and assets["n_pre"] == 2587
json.dump(assets, open(dst / "tool_assets.json", "w"), indent=1)
for s in range(8):
    sd = torch.load(src / f"stack3_seed{s}.pt", map_location="cpu", weights_only=True)
    torch.save({k: v.contiguous().clone() for k, v in sd.items()}, dst / f"stack3_seed{s}.pt")
    load_seed(dst / f"stack3_seed{s}.pt", assets, torch.device("cpu"))
code = dst / "code"
if code.exists():
    shutil.rmtree(code)
shutil.copytree(Path(__file__).resolve().parent, code, ignore=shutil.ignore_patterns("__pycache__", "*.pyc", "release*", "*.ipynb_checkpoints"))
print("threshold", assets["threshold"], "| dropped topology columns", assets["dropped_names"], "| wrote", sorted(p.name for p in dst.iterdir()))
