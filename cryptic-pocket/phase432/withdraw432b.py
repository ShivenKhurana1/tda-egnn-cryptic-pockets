#!/usr/bin/env python3
"""Withdraw the queued Phase 432b GPU run.

Kaggle's public API has no cancel endpoint -- /kernels/cancel, /stop, /abort and /kill all return
404 -- so the only way to take a queued run out of the GPU queue is to push a new version of the
same kernel that does not ask for a GPU. That is what this does: a one-cell CPU notebook recording
the withdrawal.

The real kernel is not lost. It is kept beside the placeholder as
phase432b_reweighted.REAL.ipynb, and build_nb432b.py regenerates it from the published
phase394b_stack_clean114.ipynb in any case. Re-pushing needs the REAL notebook restored over the
placeholder and the GPU metadata put back (enable_gpu true, machine_shape NvidiaTeslaT4,
enable_internet true, and 394b's ten kernel_sources).

usage: withdraw432b.py        (writes the notebook; push with push432b.py push)
"""
import json
from pathlib import Path

D = Path(__file__).resolve().parent / "432b"
NB = D / "phase432b_reweighted.ipynb"
REAL = D / "phase432b_reweighted.REAL.ipynb"
if not REAL.exists():                      # keep the real notebook beside the placeholder
    REAL.write_text(NB.read_text(encoding="utf-8"), encoding="utf-8")

NOTE = (
    'print("Phase 432b: this run was WITHDRAWN while queued, not completed.")\n'
    'print("")\n'
    'print("It sat in the Kaggle GPU queue for about 80 minutes with no GPU kernel of this")\n'
    'print("account running, which is consistent with the weekly GPU allowance being spent.")\n'
    'print("It was withdrawn so that phase-434a-learning-curve takes the next GPU slot.")\n'
    'print("")\n'
    'print("Why 434a was preferred. 432b tests five training-side arms, three of which")\n'
    'print("up-weight closed-site chains. Phase 433 then measured the premise directly and")\n'
    'print("refuted it: the CV training pool is already 50.7 percent closed-site (379 of 747")\n'
    'print("counted chains, 137 at zero apo cavity), so scarcity of closed examples is not")\n'
    'print("what the model lacks. Phase 433 also showed the deficit is systematic rather than")\n'
    'print("noise -- the per-chain miss fraction across eight independently seeded runs is")\n'
    'print("7.4x over-dispersed relative to binomial, with 10 of 12 clean cryptic chains")\n'
    'print("missed by all eight seeds or by none. The question 432b cannot answer, and 434a")\n'
    'print("can, is the SLOPE: whether more data of the same kind moves the closed stratum")\n'
    'print("at all. That needs retraining at several training-set sizes.")\n'
    'print("")\n'
    'print("Nothing about predictions D1-D5 in prereg432b.md is settled by withdrawing this.")\n'
    'print("They stay untested, and the focal arms W2/W4 -- hard-example weighting, the one")\n'
    'print("family Phase 432a leaves supported -- remain worth running once GPU time returns.")\n'
    'print("")\n'
    'print("The real notebook is kept in the repository as phase432b_reweighted.REAL.ipynb")\n'
    'print("and can be re-pushed unchanged once the GPU metadata is restored.")\n'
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
meta["dataset_sources"] = []
meta["kernel_sources"] = []                # no need to mount ten kernel outputs to print a note
(D / "kernel-metadata.json").write_text(json.dumps(meta, indent=1) + "\n", encoding="utf-8")
print("432b replaced with a CPU withdrawal note; real notebook kept at %s" % REAL.name)
