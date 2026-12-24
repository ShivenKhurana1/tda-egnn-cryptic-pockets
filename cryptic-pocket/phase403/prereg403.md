# Phase 403 pre-registration — pinning micromamba, the last moving source

Written before any file was downloaded. Phase 400 pinned the homology binary, Phase 401 the benchmark
chain lists, Phase 402 the PocketMiner labels. This is the last one, and it is the first where the
moving reference has **actually moved**.

## 0. The defect

Two builders install micromamba from a rolling endpoint, one line each:

    phase278/build_nb278_probe3.py:12   !curl -Ls https://micro.mamba.pm/api/micromamba/linux-64/latest | tar -xvj -C /tmp bin/micromamba
    phase281/build_nb281.py:21          (the same line, inside a code() call)

Both then build a conda-forge environment with that binary: Phase 278 probes whether OpenMM+CUDA can
be installed on a Kaggle GPU at all, Phase 281 runs the production MD pilot through it.

## 1. What the published run recorded, and what it did not

`phase281/results/phase281-md-pilot.log` captures the install cell's output and ends there:

    bin/micromamba
    2.9.0

So **micromamba 2.9.0** is the only version this repository records. Phase 278 recorded none — its
`probe3/` holds the notebook and kernel metadata but no log.

What no log records: the versions conda-forge resolved for `openmm`, `pdbfixer`, `numpy` and `scipy`.
The create line pins only `python=3.11` and `cudatoolkit=11.8`; the rest float.

## 2. Survey, before this file was written

  * `micro.mamba.pm/api/micromamba/linux-64/latest` resolves **today** to
    `conda-forge/linux-64/micromamba-2.10.0-1.tar.bz2`.
  * `.../linux-64/2.9.0` resolves to `conda-forge/linux-64/micromamba-2.9.0-0.tar.bz2`.
  * conda-forge holds exactly **one** non-prerelease linux-64 build of 2.9.0 — `2.9.0-0`,
    6,988,090 bytes — alongside `2.9.0.rc0-0` and `2.9.0.rc1-0`.

So `latest` has moved a minor version past what Phase 281 used. Unlike Phases 400 to 402, pinning
here **changes what a rerun installs** — back to the version the published run used.

**Pin to `https://micro.mamba.pm/api/micromamba/linux-64/2.9.0`**: same host and same API as the
published runs, and with only one non-rc build of 2.9.0 it is equivalent to the direct conda-forge
URL, which will be recorded in the artifact as a fallback.

## 3. Verdicts, with predictions stated first

* **V1 — the pinned URL serves what Phase 281 used.** Download it; check sha256, that its size is
  conda-forge's recorded 6,988,090 bytes, that `bin/micromamba` extracts and is an ELF 64-bit x86-64
  executable, and that the version string embedded in the binary is `2.9.0`.
  *Prediction: all four hold.* The binary is linux-64 and **cannot be executed on this macOS machine**,
  so `--version` is read from the file, not run — stated here, not discovered later.
* **V2 — `latest` really has moved.** Download `latest` too and show it is a different version and a
  different sha256. *Prediction: 2.10.0, different hash — so re-running Phases 278/281 today would not
  reproduce the published environment.*
* **V3 — provenance no phase stored.** sha256 of the pinned tarball and of the extracted binary.
* **V4 — what the pin does not fix.** *Prediction: the OpenMM, pdbfixer, numpy and scipy versions
  Phase 281 actually ran are unrecoverable from this repository, so the environment remains
  reproducible only down to the package manager, not down to the packages.*

## 4. Decision rule, fixed before the numbers

Pin both builders to `https://micro.mamba.pm/api/micromamba/linux-64/2.9.0` **if** V1 holds.

* If the pinned URL does not serve 2.9.0, do not pin to it: report, and fall back to the direct
  conda-forge URL for build `2.9.0-0`.
* V2 does not gate the pin either way; it only establishes how much drift had accumulated.
* Published notebooks are the record of what ran and are **not** rewritten (Phase 400 convention).

## 5. Limits, stated now

* Phase 281's results are MD features from a GPU run. This phase does **not** re-run them, so it
  cannot show that micromamba 2.9.0 reproduces those numbers — only that the pinned URL serves the
  version the published run reported installing.
* Phase 278's probe recorded no version at all; it is pinned to 2.9.0 on the assumption that the two
  phases used the same `latest`, which the record does not prove.
* The downloaded archive is untrusted data: it goes in its own empty directory, only `bin/micromamba`
  is extracted, and nothing in it is executed.
