"""Locating the released weights: an explicit directory, $CRYPTIC_POCKET_WEIGHTS, an attached Kaggle dataset, or a download of the
public Kaggle dataset with kagglehub. Weights are plain tensor state dicts (loaded with weights_only=True) and the inference constants
are JSON, so nothing in the release is unpickled as code."""
import json
import os
from pathlib import Path

DATASET = "blackpearls1/cryptic-pocket-weights"
NEEDED = ["tool_assets.json"] + [f"stack3_seed{s}.pt" for s in range(8)]


def _complete(d):
    return d is not None and all((Path(d) / f).exists() for f in NEEDED)


def find_weights(explicit=None, log=print):
    if explicit:
        if not _complete(explicit):
            raise FileNotFoundError(f"{explicit} must contain {', '.join(NEEDED)}")
        return Path(explicit)
    env = os.environ.get("CRYPTIC_POCKET_WEIGHTS")
    if _complete(env):
        return Path(env)
    kin = Path("/kaggle/input")
    if kin.exists():
        for p in kin.rglob("tool_assets.json"):
            if _complete(p.parent):
                return p.parent
    try:
        import kagglehub
        log(f"downloading weights from the Kaggle dataset {DATASET}")
        d = Path(kagglehub.dataset_download(DATASET))
        for p in [d, *d.rglob("*")]:
            if p.is_dir() and _complete(p):
                return p
    except Exception as e:
        log(f"kagglehub download failed: {type(e).__name__}: {e}")
    raise FileNotFoundError(f"weights not found; download the Kaggle dataset {DATASET} and pass --weights <dir>")


def load_assets(d):
    a = json.load(open(Path(d) / "tool_assets.json"))
    assert len(a["topo_names_kept"]) == a["topo_dim"] == len(a["topo_mean"]) == len(a["topo_std"])
    assert a["side_dim"] == a["topo_dim"] + a["geom_dim"]
    return a
