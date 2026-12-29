# Phase 403 results — micromamba is pinned, and this one actually changed something

Pre-registered in `prereg403.md` (commit `b7fc2e2`) before anything was downloaded. Pinned in
`e24ed8e`.

## What was wrong

Two builders installed micromamba from a rolling endpoint, one line each —
`phase278/build_nb278_probe3.py:12` and `phase281/build_nb281.py:21`:

    !curl -Ls https://micro.mamba.pm/api/micromamba/linux-64/latest | tar -xvj -C /tmp bin/micromamba

Phase 278 probes whether OpenMM+CUDA can be installed on a Kaggle GPU at all; Phase 281 runs the MD
pilot through the environment it builds.

## This is the first pin in the series where the reference had moved

| ref | resolves to | tarball sha256 | bytes |
|---|---|---|---|
| `latest`, **today** | `conda-forge/linux-64/micromamba-**2.10.0-1**.tar.bz2` | `ac4e93e4e20c4152…` | 7,349,399 |
| `2.9.0`, **pinned** | `conda-forge/linux-64/micromamba-**2.9.0-0**.tar.bz2` | `8761c382127e6363…` | 6,988,090 |

`phase281/results/phase281-md-pilot.log` records the install cell printing `2.9.0`. So `latest` has
moved a minor version past what the published run used, and **re-running Phases 278 or 281 today
would not have reproduced the published environment**. Phases 400 to 402 each found a reference that
had not moved; this one had.

## Verdicts

**V1 — the pinned URL serves what Phase 281 used. PASSED, as predicted.** The pinned tarball is
exactly conda-forge's recorded **6,988,090 bytes** for `micromamba-2.9.0-0.tar.bz2`, its
`bin/micromamba` extracts to an **ELF 64-bit x86-64** executable of 18,292,808 bytes, and `2.9.0` is
embedded in it. conda-forge holds exactly one non-prerelease linux-64 build of 2.9.0, so the API's
version path and the direct package URL are equivalent; the direct URL is recorded in the artifact as
a fallback should `micro.mamba.pm` ever drop version paths.

The embedded-string check is corroborating, not decisive on its own — a binary carries dozens of
version strings from its dependencies. The decisive evidence is the resolved filename plus the exact
byte-size match. The cleanest discriminator is asymmetric: `2.10.0` appears in `latest`'s binary and
**not** in the pinned one.

**V2 — `latest` really has moved. PASSED, as predicted.** Different version, different sha256,
different size, and `latest`'s binary carries version strings (`2.10.0`, `1.71.0`, `1.11.1`,
`1.6.0`, `1.22.3`) that the pinned one does not.

**V3 — provenance no phase stored.** Pinned tarball sha256
`8761c382127e6363bd9e0a2451aa3ef90d071a79133f736e2f759a3bf13040dd`; extracted binary sha256 recorded
in `out/phase403_micromamba_pin.json`.

**V4 — what the pin does not fix. Holds, as predicted.** The create line pins only `python=3.11` and
`cudatoolkit=11.8`; `openmm`, `pdbfixer`, `numpy` and `scipy` float, and **no log in this repository
records what conda-forge resolved them to**. Phase 281's log ends at the install cell. So the MD
environment is now reproducible down to the package manager and no further — pinning micromamba does
not pin the environment it builds.

## The archive was treated as untrusted and nothing was executed

The binary is linux-64 and this machine is macOS, so `--version` could not be run — stated in the
pre-registration rather than discovered afterwards. Each archive went into its own empty directory,
every member path was checked for absolute paths and `..` traversal before extraction, only
`bin/micromamba` was extracted, and the version was read out of the file.

## The published notebooks

Both builders were rebuilt; each changed cell was checked by applying the one URL substitution to the
committed cell and requiring equality with the rebuilt cell — **1 substitution each, nothing else** —
and the notebooks were then restored with `git checkout`. `build_nb278_probe3.py` writes to a
relative `Path("probe3")`, so it was run from `phase278/` to land on the published location rather
than leave a stray.

## Where the repository now stands — and three sources I had not flagged

Every install and dataset fetch named in Phases 400 to 403 is pinned. The only `mmseqs.com/latest`
fetch left is Phase 400's deliberate control, and every `raw.githubusercontent.com` reference now
carries a 40-hex commit SHA.

But a full sweep of external hosts, run after the pin, turned up **three moving sources I had not
previously named** — so micromamba was not "the last" one, as I had told the user it was:

- **UniRef50** — `ftp.uniprot.org/.../uniref50/uniref50.fasta.gz` (Phases 296, 314a, 324). UniProt
  re-releases UniRef on a roughly 8-weekly cycle and serves only the current one at that path.
- **BioLiP** — `zhanggroup.org/BioLiP/download/BioLiP.txt.gz` (Phases 342a, 351). BioLiP is updated
  weekly and the path is not versioned.
- **OSF file links** — `osf.io/download/{ta2ju,37ztm,5s93p}/` (Phases 291, 294, 295, 308b). OSF
  serves the *current* revision of a file id; the id is not a content hash. `5s93p` is CryptoBench's
  fold partition, which defines the CV 760's four folds.

  > **Phase 404 correction.** `5s93p` is pinned: OSF revision 1, sha256 `ced97a50b555...`, 17,826
  > bytes, asserted in the five builders that can reach the fetch. It reproduces Phase 397c's
  > 181 / 193 / 191 / 195 split exactly, so the pin changed no figure. `ta2ju` and `37ztm` remain.

  > **Phase 405 correction.** `ta2ju` and `37ztm` are pinned too: OSF revision 1, sha256
  > `79519369a1d32b63...` and `680f9d2d62917f60...`, asserted in all three authoring builders and
  > inherited by four more. Both downloads are byte-identical to the copies committed here, and the
  > pinned `dataset.json` reproduces all 760 CV label vectors element for element, so the pin changed
  > no figure. Also: the Phase attributions in the two bullets above are wrong. Phase 296 and 324's
  > `uniref50` hits are the HuggingFace model name `Rostlab/prot_t5_xl_half_uniref50-enc`, not a
  > UniRef50 download, and Phase 351's BioLiP mention is prose about Phase 342a's artifact. Exactly
  > one builder fetches each: `phase314/build_nb314a.py:46` and `phase342/build_nb342a.py:56`.
  > Phase 405's sweep also found a class this one missed entirely, because it looked only at URLs:
  > 29 HuggingFace model loads across 6 ids, none pinned to a revision.

Already immutable and needing nothing: the Zenodo record URL (`records/19099155`, versioned by
Zenodo), P2Rank 2.5.1, the pinned MMseqs2 and foldseek releases, RCSB structure downloads (keyed by
PDB id), and the two commit-pinned GitHub datasets.
