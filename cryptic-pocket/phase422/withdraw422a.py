#!/usr/bin/env python3
"""Withdraw the queued Phase 422a GPU run.

Kaggle's public API has no cancel endpoint -- /kernels/cancel, /stop, /abort and /kill all return 404 --
so the only way to take a queued run out of the GPU queue is to push a new version of the same kernel
that does not ask for a GPU. That is what this does: a one-cell CPU notebook recording the withdrawal.

The real kernel is not lost. It is committed at phase422/422a/phase422a_validation_timing.ipynb and can
be re-pushed verbatim with push422a.py once GPU time is available again; build_nb422a.py regenerates it
from phase419/scorer419.py either way.

usage: withdraw422a.py        (writes the notebook; push with push422a.py push)
"""
import json
from pathlib import Path

D = Path(__file__).resolve().parent / "422a"
NB = D / "phase422a_validation_timing.ipynb"
REAL = D / "phase422a_validation_timing.REAL.ipynb"
if not REAL.exists():                      # keep the real notebook beside the placeholder
    REAL.write_text(NB.read_text(encoding="utf-8"), encoding="utf-8")

NOTE = (
    'print("Phase 422a: this run was WITHDRAWN while queued, not completed.")\n'
    'print("")\n'
    'print("It sat in the Kaggle GPU queue for about an hour with no GPU kernel of this account")\n'
    'print("running, which is consistent with the weekly GPU allowance being spent. It was withdrawn")\n'
    'print("so that phase425a-boltz-probe -- four small proteins, answering whether ligand")\n'
    'print("conditioning places a cryptic open state at all -- takes the next GPU slot instead.")\n'
    'print("")\n'
    'print("422a validates the GPU port of Phase 419s G4 and measures the throughput needed to")\n'
    'print("budget 422b/c, whose pre-registered grid Phase 419 measured at 175.9 hours. Nothing")\n'
    'print("about Y4 is settled by withdrawing it; the verdict simply stays as Phase 419 left it,")\n'
    'print("explicitly weakened by the budget cut recorded in prereg422.md section 0.")\n'
    'print("")\n'
    'print("The real notebook is committed in the repository and can be re-pushed unchanged.")\n'
)
nb = {"cells": [{"cell_type": "code", "execution_count": None, "metadata": {}, "outputs": [],
                 "source": NOTE.strip("\n")}],
      "metadata": {"kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
                   "language_info": {"name": "python", "version": "3.11"}},
      "nbformat": 4, "nbformat_minor": 5}
NB.write_text(json.dumps(nb, indent=1) + "\n", encoding="utf-8")

meta = json.loads((D / "kernel-metadata.json").read_text())
meta["enable_gpu"] = False                 # the point: leave the GPU queue
meta["machine_shape"] = None
meta["enable_internet"] = False
meta["dataset_sources"] = []               # the 79 MB dataset need not be mounted to print a note
(D / "kernel-metadata.json").write_text(json.dumps(meta, indent=1) + "\n", encoding="utf-8")
print("422a replaced with a CPU withdrawal note; real notebook kept at %s" % REAL.name)
