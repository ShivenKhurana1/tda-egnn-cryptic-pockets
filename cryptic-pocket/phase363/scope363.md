# Phase 363 — do ECLIPSE and lacuna fail in complementary directions?

Pre-registered 2026-12-08, before any number was computed.

## Hypothesis

Phase 360/361 measured opposite failure modes, as recorded in `RESULTS360.md`:

| | existence (site in *some* candidate) | conversion (ranking lifts it to the top) |
|---|--:|--:|
| ECLIPSE | **0.930** | 0.745 |
| lacuna | 0.736 (its oracle) | **0.901** |

ECLIPSE's probability field locates sites well but its greedy-grow **generates** candidates poorly;
lacuna's NMA ensemble generates broadly and **ranks** well. If that is right, scoring the union of
both candidate sets with ECLIPSE's probability field should beat either alone — ECLIPSE supplying the
scorer, lacuna supplying candidates ECLIPSE's grow never proposes.

Phase 360 already showed the two detectors find different things: only 19.9% of lacuna's
surface-fusion pockets sit within 2 A of an alpha pocket, and the detectors agree on the top pocket
on 35/181 chains.

## Hard constraint: no tuning is possible

**lacuna was never run on the 60-chain val split** — 0/60 coverage, verified. Phase 361's protocol
(tune on val, score test once) is therefore unavailable: there is no held-out set on which to fit a
merge parameter.

Consequence, accepted in advance: **the merge must be parameter-free.** No thresholds, no weights, no
dedupe radius, nothing fitted. A parameter-free method has nothing to select, so scoring test once is
a single clean evaluation rather than a selected result. If this phase later wants a tuned merge, it
needs either a lacuna run over the val chains (~2 h of ESM compute) or K-fold cross-fitting over
test, and that would be a new pre-registration.

## Arms

ECLIPSE candidates come from Phase 361's fixed configuration (r=14 A, trim N=10), not re-tuned here.
lacuna candidates are the 10 pockets per chain from the surface-fusion run, lining residues mapped to
ECLIPSE residue indices.

| arm | candidates | ranking |
|---|---|---|
| **A** | ECLIPSE only | summed probability (Phase 361 baseline; DCC 0.577/0.764/0.819/0.852) |
| **B** | ECLIPSE only | **mean** probability over members |
| **C** | ECLIPSE ∪ lacuna | **mean** probability over members |

**B is the control that makes this interpretable.** C uses mean rather than sum because summed
probability rewards larger pockets, and lacuna's pockets have a different size distribution
(median 11 residues) than ECLIPSE's trimmed 10 — ranking a mixed pool by sum would favour one method
for a reason unrelated to pocket quality. B isolates that scoring change, so **C − B is the
contribution of lacuna's candidates** and C − A is the end-to-end effect. Reporting only C − A would
confound the two.

No deduplication: it would need a distance or overlap threshold, i.e. a parameter. Duplicate
candidates waste top-k slots, so this costs arm C something; the duplicate rate is reported.

## Kill switch, evaluated first

**Union oracle** — does the merged set contain the site more often than ECLIPSE's alone, over all
candidates? ECLIPSE contributes up to 30 candidates and lacuna 10, so the union is also reported at
matched budgets. If the union oracle does not exceed ECLIPSE's existence by a margin whose interval
excludes zero, the hypothesis is dead regardless of ranking, and this phase stops there and says so.

## Metrics

DCC <= 8 A and Jaccard >= 0.25, at k = 1, 3, 5, 10, over all 182 test chains. Paired bootstrap over
chains, 5000 draws, for C − B, C − A, and C − lacuna.

**Bootstrap seeds:** Phase 362 found that significance calls on differences near zero flip with the
RNG seed. Every interval here is therefore computed under three seeds (363, 1363, 2363) and reported
as significant only if all three agree.

## What would count as success

C − B positive at k=5 and k=10 with intervals excluding zero under all three seeds — i.e. recovering
the tail where lacuna beat ECLIPSE by 7-9 points. Anything less, including a win only at k=1, is a
weaker result than the existence/conversion split predicts and should be reported as such.

## Known limitation of the result either way

A hybrid that needs a second tool at inference is a weaker contribution than improving the model, and
"two methods ensembled beat each alone" is a modest claim. It is also not deployable as ECLIPSE: it
requires running lacuna's NMA ensemble per chain (~130 s with the PLM pass).
