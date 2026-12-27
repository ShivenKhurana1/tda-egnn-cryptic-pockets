# Phase 418 pre-registration — pinning the two rolling data sources

Written before any patch. Phase 407 §6 named these two as the only unpinned *data* sources left, and Phase 405
§6 said of them: "These can only ever be hash-asserted after the fact, never version-addressed." This phase
tests that claim and applies whatever pin is actually available.

## 0. The asymmetry, stated first

Phases 400–405 pinned to **immutable content identifiers** (sha256 of a release binary, a git commit, an OSF
revision). Phase 407 pinned to **immutable revision ids** (HuggingFace commit shas). Neither is available here:

| | UniRef50 | BioLiP |
|---|---|---|
| call site | `phase314/build_nb314a.py:46` | `phase342/build_nb342a.py:56` |
| URL | `ftp.uniprot.org/.../uniref50/uniref50.fasta.gz` | `zhanggroup.org/BioLiP/download/BioLiP.txt.gz` |
| revision parameter | none | none |
| published hash of the file as used | none (see §3) | none |
| archived copy of the version used | only inside a 136 GB bundle | none at all |

So this phase **cannot** produce what 400–407 produced. What it can produce is a *version assertion*: record the
identity the published run actually used, read from the run's own artifacts, and make any drift fail loudly
instead of passing silently. That is a weaker guarantee and this pre-registration does not dress it as more.

## 1. The identities the published runs used, read from their own artifacts

**UniRef50.** `phase314/conservation_stats.json` records `uniref50_n = 38840027` — the entry count of the MMseqs2
database built from the FASTA, which equals the release's cluster count. Scanning the archived per-release notes
at `previous_releases/release-<rel>/uniref/uniref50.release_note` for 2024_01 … 2026_03 gives exactly one match:

```
2026_02  clusters=38,794,121
2026_03  clusters=38,840,027   <- matches conservation_stats.json exactly
2026_04  clusters=41,243,524   (current, 04-Nov-2026)
```

So Phase 314a used **UniProt release 2026_03, 03-Sep-2026**. The count is a discriminating identifier precisely
because it moves between releases, and it is non-monotonic (70,198,728 at 2025_03, 58,875,981 at 2025_04), so a
match to the unit is not a coincidence.

**BioLiP.** `phase342/p342a_retrieval.log` records `BioLiP rows kept 813433, chains with a small-molecule site
389275`, and `phase342/phase342a_stats.json` records `biolip_chains = 389275`. BioLiP publishes no release
number, no dated snapshot and no archive; the live file today is 85,488,475 bytes, last modified 25-Dec-2026.
The derived counts are therefore the **only** identity this source admits.

## 2. What is patched

**`phase314/build_nb314a.py`** — add, before the 8.6 GB stream, a gate that:
  1. fetches the **archived** release note for the recorded release (immutable, 311 bytes) and asserts its
     cluster count equals the recorded `uniref50_n`, so the transcription in §1 is checked against UniProt's
     own file rather than trusted;
  2. fetches the **live** release note and asserts it is the same release, failing with both release strings
     named if it is not.
  Also correct the docstring's "UniProt current release", which is the defect in prose form.

**`phase342/build_nb342a.py`** — add, after the parse, a gate asserting the row and chain counts equal the
recorded figures, and print the download's `Last-Modified` and `Content-Length` so a future run's file is
identified in its own log even when the gate fails.

Recorded constants are defined once per builder, named for what they are, and carry the artifact they came from
in a comment.

## 3. What is NOT pinned, and why

- **No content hash for either file.** UniProt's `RELEASE.metalink` carries md5 and byte size for
  `uniref50.fasta.gz`, but only for the **current** release; the archived per-release metalink covers the
  release-note files only. BioLiP publishes no hash. Computing one here would hash *today's* file, which pins
  nothing about a figure computed from a different file.
- **No version-addressed download.** The 2026_03 FASTA is reachable only inside `uniref2026_03.tar.gz` (136 GB);
  BioLiP's old file is not reachable at all. The gates therefore detect drift; they do not repair it.
- The recovery path for UniRef50, if an exact rerun is ever required, is that tarball, and it is named in the
  builder so it does not have to be rediscovered.

## 4. Verdicts, each with a prediction

- **V1 — the live sources have both already moved.** Predict: **HELD for both.** UniRef50 is at 2026_04 against
  the recorded 2026_03; BioLiP's file is dated two days ago. A consequence worth stating plainly: after this
  phase, **both builders will fail at their gate on any fresh run**. That is the intended behaviour — the
  figures cannot be reproduced from the live URLs, and a gate that says so is better than a rerun that quietly
  produces different numbers against the same recorded artifacts.
- **V2 — the recorded identity can be checked against an upstream authority rather than my transcription**, for
  UniRef50 via the archived release note. Predict: **HELD for UniRef50, REFUTED for BioLiP** (no upstream
  identity of any kind exists there, so its gate can only check the run's own derived counts).
- **V3 — no content hash is obtainable for either file as used.** Predict: **HELD for both**, confirming Phase
  405 §6's claim.
- **V4 — nothing moves.** No model runs, no figure changes, no notebook under `phase*/` is rewritten. Predict:
  **HELD.**

## 5. Decision rule

Apply the patch only if every patched file still parses and both regenerated notebooks pass the checks in §6.
If any site is refused, reject the whole patch, as Phase 407 §5 did.

## 6. Reproduction checks on the generated notebooks

Read from the AST of the generated notebooks, not by text search, because `revision=`-style text can appear in a
comment or a string and Phase 407 C2 showed a text check passing where the AST check did not:

- **D1** every generated code cell compiles.
- **D2** each builder's gate constants are present in its notebook and equal the figures stored in
  `conservation_stats.json`, `phase342a_stats.json` and `p342a_retrieval.log`.
- **D3** the assertion statements are reachable in the cell that performs the download, not merely defined.
- **D4** no committed `.ipynb` is modified.

## 7. Limits

A version assertion cannot change a measured value, and cannot make an unreproducible figure reproducible. What
it does is convert a silent difference into a loud one and leave the version on the record. Phase 314a's
conservation features and Phase 342a's retrieval votes are unchanged by this phase, as is every figure derived
from them.
