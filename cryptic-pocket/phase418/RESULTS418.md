# Phase 418 results — the two rolling data sources, pinned as far as they can be

Pre-registered in `prereg418.md` before any patch. Scripts committed before any release was identified.

## 1. What the sources turned out to allow

| | UniRef50 | BioLiP |
|---|---|---|
| version Phase 314a / 342a used | **UniProt 2026_03**, 03-Sep-2026 | unnameable; identified only by its own parse |
| recorded identity | 38,840,027 clusters | 813,433 site rows / 389,275 chains |
| where that identity came from | `phase314/conservation_stats.json` `uniref50_n` | `p342a_retrieval.log` + `phase342a_stats.json` |
| upstream authority to check it against | archived `uniref50.release_note` (311 B, immutable) | **none** |
| live source today | **2026_04**, 41,243,524 clusters | 85,488,475 B, modified 25-Dec-2026 |
| archived copy of the version used | only inside `uniref2026_03.tar.gz`, 136 GB | **none** |
| content hash of the file as used | none published | none published |

The release was identified, not assumed. `conservation_stats.json` records `uniref50_n = 38840027`; scanning
UniProt's archived per-release notes over 2024_01–2026_04 gives **exactly one** match, and `pin418.py` asserts
that uniqueness rather than taking the first hit:

```
2025_03  clusters=70,198,728
2025_04  clusters=58,875,981
2026_01  clusters=60,315,044
2026_02  clusters=38,794,121
2026_03  clusters=38,840,027   <- the unique match
2026_04  clusters=UNAVAILABLE  (current release, not yet archived; read live instead)
```

The count is a sharp discriminator precisely because it moves and is **not monotonic** — UniRef50 roughly halved
between 2025_03 and 2026_02 — so a match to the unit across fourteen candidate releases is not a coincidence.

## 2. What was patched

```
sites patched 5 | files 2 | refused 0
```

- `phase314/build_nb314a.py` — a release gate **before** the 8.6 GB stream that (a) fetches the *archived* note
  for 2026_03 and asserts its cluster count equals the recorded `uniref50_n`, so the transcription above is
  checked against UniProt's own file rather than trusted, and (b) fetches the *live* note and fails, naming both
  releases, when they differ. Plus `assert n_db == UNIREF_CLUSTERS` on the database actually built, and a
  docstring correction: "UniProt current release" was the defect in prose form.
- `phase342/build_nb342a.py` — a `Last-Modified` / `Content-Length` print before the download, so a future run
  identifies its file in its own log, and an identity gate after the parse asserting both recorded counts.

## 3. Verification, on the generated notebooks

```
D1 PASSED -- 12 generated code cells compile
D2 PASSED -- 4 gate constants match the stored artifacts
D3 PASSED -- every gate asserts at the top level of its download cell
D4 PASSED -- no committed .ipynb modified
CHECKS ALL PASSED
```

D2 and D3 read the AST, not the text, because Phase 407's C2 found a cell that *contained* `revision=` while the
load above it was unpinned. D3 additionally requires the constants to sit in the cell that performs the
download and to be followed by a top-level `assert`, so a gate cannot be defined and then never reached.

**The UniRef50 gate was exercised, not asserted to work.** Lifting its twelve lines out of the generated
notebook by text and running them:

```
RESULT: LIVE assertion fired
  message: UniRef50 has moved: the live URL serves 2026_04 (41243524 clusters), Phase 314a used 2026_03
           (38840027). The published conservation features cannot be reproduced from the live URL.
```

The archived assertion passed and the live one fired — exactly the two halves doing their separate jobs.

## 4. Verdicts

- **V1 HELD for both.** Both sources have already moved. The consequence was pre-registered and is now
  demonstrated: **these two builders fail at their gate on any fresh run.** That is the intended behaviour. The
  published figures cannot be reproduced from the live URLs by anyone, and a gate that says so is worth more
  than a rerun that quietly produces different numbers against the same stored artifacts.
- **V2 HELD for UniRef50, REFUTED for BioLiP — as predicted.** UniRef50's identity is checkable against an
  immutable upstream file. BioLiP publishes no release number, no dated snapshot and no archive, so its gate can
  only check the counts the run's own parse produces, and it can only fire *after* the download.
- **V3 HELD for both, with a wrinkle worth stating.** No hash of either file as used is obtainable. UniProt's
  `RELEASE.metalink` *does* carry md5 and byte size — `0dd988dc772143255691f30c0fb9e396`, 9,182,717,121 bytes —
  but only for the **current** release; the archived per-release metalink covers the release-note files alone.
  So a run made *from now on* could be hash-pinned at the time it runs. Retroactively, it cannot. Phase 405 §6's
  claim that these "can only ever be hash-asserted after the fact" is confirmed, and the forward-looking half of
  it is the part worth acting on next time a conservation run happens.
- **V4 HELD.** Nothing moves. No model run, no figure recomputed, no published notebook rewritten.

## 5. What this is not

This is a **version assertion**, not a content pin, and §0 of the pre-registration said so before any code.
Phases 400–405 and 407 pinned to immutable identifiers; this phase could not, because neither source offers one.
A count match identifies the release and is the strongest available evidence, but it is not proof the file was
byte-identical to the archived bundle — a release could in principle be re-spun under the same number.

What changed is narrow and real: the version each published figure rests on is now recorded in the builder that
fetched it, checked against upstream where upstream permits, and a drift fails loudly instead of passing
silently. Phase 314a's conservation features and Phase 342a's retrieval votes are unchanged, as is every figure
derived from them.
