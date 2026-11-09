"""Candidate pockets from the per-residue probabilities (Phase 327). The 30 most probable residues are grouped greedily: the most
probable residue not yet assigned claims every unassigned candidate whose heavy-atom centroid lies within 12 A of its own; groups of
fewer than 3 residues are dropped and the rest are ranked by summed probability. Chosen on held-out CV chains; on the strictly cryptic
test proteins a top-3 pocket centre lies within 8 A of the site centre for 69%, against 63% for the centre of the top-20 list.

Optional open/closed call with P2Rank (Java): a pocket is 'open' when the mean P2Rank probability of its residues in the input
structure exceeds 0.063, i.e. a ligand-binding pocket is already visible there, and 'closed' otherwise. Threshold from the true sites
of the labelled test chains (cross-validated sensitivity 0.69, specificity 0.90 for cryptic vs pre-formed).

Calibration (Phase 329): see calibrate()."""
import csv
import gzip
import shutil
import subprocess
import tempfile
from pathlib import Path

import numpy as np

_CAL = __import__("json").load(open(Path(__file__).with_name("calibration.json")))

K_CANDIDATES, RADIUS, MIN_SIZE = 30, 12.0, 3
P2RANK_OPEN = 0.063


def calibrate(values, kind):
    """Phase 329 isotonic maps fitted on held-out CV chains (deployed predictions). kind 'residue': probability -> observed share of
    pocket-lining residues (test ECE 0.114 -> 0.003). kind 'pocket': summed probability -> share of pockets centred within 8 A of the
    labelled site (test ECE 0.036); a lower bound, since a pocket at an unlabelled real site counts as a miss."""
    c = _CAL[kind]
    return np.interp(np.asarray(values, float), c["x"], c["y"])


def group_pockets(p, centroids, k=K_CANDIDATES, radius=RADIUS, min_size=MIN_SIZE):
    """p: (n,) probabilities; centroids: (n, 3) residue heavy-atom centroids. Returns pockets, best first, each with residue indices
    (descending probability), summed and mean probability and the probability-weighted centre."""
    p = np.asarray(p, float); cen = np.asarray(centroids, float)
    left = list(np.argsort(-p, kind="stable")[:k]); out = []
    while left:
        s = left[0]
        take = [left[i] for i in np.where(np.linalg.norm(cen[left] - cen[s], axis=1) <= radius)[0]]
        taken = set(take); left = [x for x in left if x not in taken]
        if len(take) < min_size:
            continue
        g = np.array(take); w = p[g]
        out.append(dict(idx=g, score=float(w.sum()), mean_probability=float(w.mean()), centre=(cen[g] * w[:, None]).sum(0) / w.sum()))
    return sorted(out, key=lambda q: -q["score"])


def p2rank_probabilities(structure_path, chain, prank, threads=4):
    """Per-residue P2Rank probability for one chain of the input structure, keyed by residue number + insertion code."""
    src = Path(structure_path)
    with tempfile.TemporaryDirectory() as td:
        td = Path(td); name = src.name[:-3] if src.name.endswith(".gz") else src.name
        with open(src, "rb") as fh:
            gz = fh.read(2) == b"\x1f\x8b"
        with (gzip.open(src, "rb") if gz else open(src, "rb")) as fi, open(td / name, "wb") as fo:
            shutil.copyfileobj(fi, fo)
        r = subprocess.run([str(prank), "predict", "-f", str(td / name), "-o", str(td / "out"), "-threads", str(threads),
                            "-visualizations", "0"], capture_output=True, text=True)
        hits = list((td / "out").glob("*_residues.csv"))
        if r.returncode != 0 or not hits:
            raise RuntimeError(f"P2Rank failed: {(r.stderr or r.stdout)[-500:]}")
        R = {}
        for row in csv.DictReader(open(hits[0]), skipinitialspace=True):
            row = {k.strip(): v.strip() for k, v in row.items()}
            if row["chain"] == chain:
                R[row["residue_label"]] = float(row["probability"])
    return R
