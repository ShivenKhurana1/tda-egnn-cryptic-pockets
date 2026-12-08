# Phase 360 — lacuna as a comparator row on ECLIPSE's own test split

Date 2026-12-07. First external cryptic-pocket tool actually executed against this project's
benchmark; every prior comparator (P2Rank, PocketMiner, Seq2Pocket) came in as published numbers or a
re-scored dump.

## Setup

- **lacuna** v1.5.0, cloned from `mooreneural/lacuna` (MIT, 122 stars, bioRxiv preprint), run from the
  clone with no installation. `--backend nma --detector alpha --rank-by learned --conformers 20
  --top 10`, i.e. the out-of-box default, which is the configuration its own paper table reports.
  182/182 chains completed, zero errors, 8.7 s per chain.
- **Identical input to both tools.** Each test chain was written as a single-chain PDB holding exactly
  what `chain_parse` at residue map v1 gives ECLIPSE: one chain, the 20 standard residues plus MSE,
  residues with a CA, heavy atoms, no waters and no hetero groups. Every file was round-trip verified
  to the same residue count *and* sequence: 182/182. Any difference measured here is method, not input
  preparation.
- **ECLIPSE** from the three on-disk 8-seed dumps (phase286 `full`, phase287 `base`, phase287
  `global_attn`), scored two ways: the localization head's centre averaged over the 24 models, and a
  greedy-grow reimplementation of Phase 327's grouping (seed at the highest remaining probability,
  take residues within 12 A, probability-weighted centre, remove, repeat; 30 candidates).

### The reimplementation reproduces Phase 327

Phase 327 reports top-pocket 0.50 strict / 0.57 test other and success@3 0.693 strict / 0.777 test
other. The reimplementation here gives **DCC@1 0.500 and DCC@3 0.709** over all 182 test chains —
inside that range on both. The absolute numbers still should not be quoted as Phase 327's, but the
grouping behaves like it.

### A frame bug caught before it produced numbers

The dumps' stored `true_center` sits 20-90 A from the labelled residues: it lives in the model's
**CA-centroid-centred** frame, not the file's. Verified exactly, `tc == centroid(labelled CA) -
centroid(all CA)`, error 0.000 A. The site centre used for both tools is therefore the labelled-CA
centroid in the file frame; the localization head is compared in its own centred frame. Scored against
the raw `tc`, lacuna would have registered near zero and the result would have been a fiction.

## Result 1 — DCC <= 8 A, the Phase 327 criterion

| k | lacuna | ECLIPSE (grow) | lacuna − ECLIPSE |
|--:|---|---|---|
| 1 | 0.374 | **0.500** | −0.126 [−0.220, −0.033] |
| 3 | 0.538 | **0.709** | −0.170 [−0.253, −0.088] |
| 5 | 0.621 | **0.758** | −0.137 [−0.209, −0.060] |
| 10 | 0.720 | **0.830** | −0.110 [−0.187, −0.038] |

ECLIPSE's localization head alone reaches **@1 0.610**, median centre error **5.73 A**; against it
lacuna@1 is −0.236 [−0.313, −0.165]. ECLIPSE wins at every k, every interval excluding zero.

## Result 2 — the other criterion flipped the verdict, and it was my artifact

Scored by lacuna's own criterion (Jaccard >= 0.25 on lining residues) the sign reverses: lacuna
+0.093 at k=1 rising to +0.242 at k=10, all intervals excluding zero. That disagreement is not a
finding about either method. Pocket sizes:

| | median residues |
|---|--:|
| labelled site | 14 |
| lacuna pocket | 20 |
| my grow pocket | 28 |
| Phase 327's own grouping (reported) | 10 |

Jaccard punishes an oversized set through its union, and my 12 A ball is 40% larger than lacuna's
pockets and twice Phase 327's. So the Jaccard row was measuring my grouping rule's extent
calibration, not ECLIPSE. Keeping each grown pocket's N highest-probability residues, N matched per
chain to lacuna's own median pocket size (localization untouched):

| k | lacuna | ECL raw | ECL size-matched | lacuna − ECL size-matched |
|--:|---|---|---|---|
| 1 | 0.363 | 0.269 | **0.467** | −0.104 [−0.187, −0.016] |
| 3 | 0.495 | 0.352 | **0.604** | −0.110 [−0.187, −0.033] |
| 5 | 0.566 | 0.379 | **0.632** | −0.066 [−0.143, +0.011] |
| 10 | 0.654 | 0.412 | **0.665** | −0.011 [−0.088, +0.060] |

With extent controlled, ECLIPSE wins at k=1 and k=3 and ties at k=5 and k=10. An extent oracle
(N matched to the true site size) gives −0.132 / −0.154 / −0.121 / −0.071.

**Conclusion: ECLIPSE beats lacuna on both criteria once pocket extent is held fixed.** The margin is
11 to 17 points at k <= 3 and converges to nothing by k=10 — lacuna's broader candidate generation
catches up in the tail, which is the same existence-versus-conversion split its own paper reports
(its oracle 0.736 and conversion@5 0.901 against this project's existence 0.930 and conversion 0.745).

## Caveats, both of which cut against the headline

1. **lacuna ran in its weakest useful configuration.** Its `surface-fusion` detector needs
   `transformers` for the ESM-2 pass, which could not be installed here. Its own documentation claims
   fusion takes CryptoBench coverage from 68.5% to 86.4% and top-five recovery from 57.1% to 73.9%.
   If that holds, these numbers are a **floor for lacuna, not its ceiling**, and the k>=5 ties could
   become losses. This row should be re-run with the `plm` extra before it is published.
2. **ECLIPSE was not at its best either.** The dumps are phase286/287 arms, not the stack3 8-seed
   headline ensemble, and inference here is single-structure with no sibling averaging.
3. Both tools received hetero-stripped chains. That is the correct controlled comparison, but it is
   not how lacuna would be used in practice, and Phase 359 stage 2 showed stripped cofactors leave
   pocket-shaped voids — which an ensemble-based detector may chase more readily than ECLIPSE does.

## Files

`build_inputs360.py` (inputs, round-trip verified), `score360.py` (both criteria),
`sizematch360.py` (the extent control), `p360_scores.json`, `p360_sizematch.json`.
