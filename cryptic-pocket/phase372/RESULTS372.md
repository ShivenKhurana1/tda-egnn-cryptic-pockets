# Phase 372: the CryptoBench test split is not homology-clean. Phase 371's clean 32 is a clean 26.

Pre-registered in `prereg372.md` and pushed before the kernel returned anything. Kaggle kernel
`blackpearls1/phase372-cryptobench-test-homology` v1, CPU, 11 minutes.

## 1. The reproduction gate passed exactly

The 99 benchmark cryptic apo chains went in as a third query set, fetched from RCSB the way Phase
277c fetched them. The run recovered **82 leaked of 98 resolved — Phase 277c's numbers to the
chain.** It also printed the same pool size, 7,339 chains. The pipeline is the one that produced
`phase277c_homology.json`, so the CryptoBench numbers below are on the same footing as the
`csb_leak` flags Phases 370 and 371 are built on.

## 2. The answer

| query set | n | with a >=30% identity / 80% coverage homolog in CryptoBench train or the Phase 266a pool |
|---|---|---|
| CryptoBench test split | 182 | **49 (26.9%)** |
| of those, the 16 strict cryptic chains | 16 | **6 (37.5%)** |

**The construction argument is wrong.** The 6 are `1bzj_A`, `2rfj_B`, `2w8n_A`, `5tvi_V`, `6n5j_B`,
`7f2m_B`. Phase 371 called all 16 clean because CryptoBench clusters its own train split against
test at 30% identity and the Phase 266a pool was built by dropping every chain homologous to a
CryptoBench val/test chain. Measured under this project's own criterion, neither half of that
argument holds:

| chain | witnesses in the training set |
|---|---|
| `1bzj_A` | `CBTRAIN__6bn5_B`, `POOL__8S01_A` |
| `2rfj_B` | `CBTRAIN__2e3k_B`, `CBTRAIN__4qc1_B`, `POOL__4RVR_A` |
| `6n5j_B` | `CBTRAIN__1ffh_A`, `CBTRAIN__6cy1_A` |
| `7f2m_B` | `CBTRAIN__1t9r_A`, `POOL__6BLF_B` |
| `2w8n_A` | `POOL__6MVS_A` |
| `5tvi_V` | `POOL__1FK5_A` |

**Four of the six are homologous to CryptoBench *train* chains.** That is not a pool-cleaning
failure; it means CryptoBench's own train/test separation does not survive mmseqs2 at 30% identity
with 80% coverage in cov-mode 1. Whatever clustering CryptoBench used to build its split, it is not
this one, and this one is the criterion the project defines leakage by everywhere else.

## 3. A caveat that cuts the other way, and is not resolved here

> **Resolved, Phase 374, and it mattered more than this section allowed for.** The 335 chains are the
> ones Phase 251 removed as COACH420-homologous; `phase266a_pool_exclusions.json` carries `n_pool: 7178`,
> which settles that Phase 266a ran on the Phase 251 list and both later screens reached past it. A
> quarter of every leak flag in the repository was a false positive. The direction stated below is right
> -- the effects measured here were conservative -- but the size was not: half of this phase's headline
> difference was those 335 chains.

Both this run and Phase 277c screen against a pool of **7,339** chains, while Phase 266b reports the
model actually trained on **7,004** ("dropped 174 of 7178 pool chains; 7004 remain"). The Phase 96
blob minus the Phase 266a exclusion list is 335 chains larger than the set that was trained on. So
every leakage flag in this project — `csb_leak` included, and therefore Phases 370 and 371 — can
**over-call** leakage: a chain whose only homolog is one of those 335 is flagged and was not
actually trained against.

The direction matters and is worth being plain about:

* It cannot rescue `1bzj_A`, `2rfj_B`, `6n5j_B` or `7f2m_B`, whose witnesses include CryptoBench
  train chains, and CryptoBench train is exactly the 700 chains that were fine-tuned on.
* `2w8n_A` and `5tvi_V` have POOL-only witnesses and are the two that could be false positives. The
  honest count is therefore **4 definitely leaked, 6 under the project's standard flag**.
* Over-calling puts genuinely clean chains in the *leaked* group, which dilutes the leaked group's
  advantage. Phases 370 and 371 therefore **understate** the homology effect if anything, rather
  than overstate it.

Settling it needs the Phase 251/266 chain list that defines the 7,004, which is not on this
machine. It is recorded here as an open item rather than guessed at.

## 4. Phase 371 recomputed on the measured split

The pre-registered consequence: clean = 16 benchmark chains with `csb_leak == False` plus the **10**
CryptoBench chains that measured clean; leaked = 88. Every verdict is unchanged and every number
moves slightly further against the model.

| quantity | strict 114 | clean 32 (as reported) | **clean 26 (measured)** | leaked 88 | verdict |
|---|---|---|---|---|---|
| **top-3 success** | 0.693 | 0.531 [0.344, 0.719] | **0.500** [0.308, 0.692] | 0.750 | leakage-driven |
| top-1 success | 0.500 | 0.438 | 0.423 [0.231, 0.615] | 0.523 | not established |
| residue AUC | 0.828 | 0.709 | **0.700** [0.607, 0.786] | 0.866 | leakage-driven |
| apo P2Rank AUC | 0.740 | 0.694 | 0.698 [0.631, 0.761] | 0.752 | survives |
| **AUC − P2Rank, paired** | +0.089 | +0.015 | **+0.002** [−0.074, +0.079] | +0.114 | leakage-driven |
| hit@20 | 0.860 | 0.688 | 0.692 [0.500, 0.846] | 0.909 | leakage-driven |
| top-20 precision | 0.396 | 0.277 | 0.260 [0.164, 0.362] | 0.436 | leakage-driven |
| share far | 0.140 | 0.344 | 0.346 [0.154, 0.538] | 0.080 | differs |
| oracle top-3 (pool ceiling) | 0.860 | 0.656 | 0.654 [0.462, 0.846] | 0.921 | differs |
| median ENM rho | −0.831 | −0.825 | −0.820 [−0.849, −0.764] | −0.832 | survives |

The Phase 327 guard still holds in all three groups.

**The two firmest results of Phase 371 are untouched by this**, because the confound control never
used a CryptoBench chain: within the benchmark cohort alone, 16 clean against 82 leaked, residue AUC
is −0.106 [−0.196, −0.020] and the margin over apo P2Rank is −0.135 [−0.212, −0.055] with the clean
level at **−0.021** [−0.084, +0.045]. On homology-clean cryptic chains the model is still not shown
to beat apo P2Rank, and now the pooled estimate agrees more closely: +0.002 against +0.015.

The clean group's two halves have separated a little: CryptoBench clean (n=10) now scores 0.400
top-3 and 0.605 AUC against the benchmark clean 16's 0.563 and 0.760. At 10 chains that is an
interval of [0.100, 0.700] and nothing should be read into the gap.

## 5. What this changes beyond Phase 371

1. **The clean cryptic set is 26 chains, not 32**, and the project's primary number on it is 0.500
   [0.308, 0.692] top-3 success. The 0.80 goal is 0.30 away.

   **Corrected, Phase 374.** 37 chains and 0.622 [0.459, 0.784]. The caveat in §3 below turned out to
   matter: 23 of the 49 CryptoBench flags and 9 of the 82 benchmark flags were false positives from
   screening against 7,339 pool chains instead of 7,004. Of the 6 strict chains flagged here, **4 are
   leaked and 2 were false positives** -- exactly the firm-4/flagged-6 split §3 predicted, since
   `2w8n_A` and `5tvi_V` were the two resting on a POOL witness alone.
2. **27% of the CryptoBench test split is leaked** under the project's own criterion. The "test
   other" instrument (166 chains) and the 760-chain CV instrument used across Phases 325–358 both
   live on that split, and neither has ever been screened this way. Whatever those instruments
   measure, it is not homology-clean generalisation for roughly a quarter of their chains. This is
   the larger finding here and it is not something Phase 371 anticipated.

   **Done, Phase 373** for the "test other" 166: its clean 123 reproduces the published figures to
   within half a point on every conclusion, so that instrument survives the screen the strict 114 failed.
   The 760-chain CV instrument is still unscreened, and a pool-only screen is the only one that would
   mean anything there, since those chains are CryptoBench train.
3. **CryptoBench's published train/test split does not meet this project's leakage standard.** Any
   number quoted on CryptoBench test, by this project or by anyone comparing against it, carries
   that caveat.
4. The 7,339-against-7,004 pool mismatch means every `*_leak` flag in the repository is a slight
   over-call of uncertain size. It makes the measured homology effects conservative, and it is worth
   fixing once rather than per phase.

## 6. Correction

`phase371/RESULTS371.md` §1 and §9 said the 16 CryptoBench chains were clean by construction and
named measuring them as the cheapest way to make the phase firmer. That measurement has now been
made and it refuted the assumption for 6 of the 16. Those sections are amended in place with a
pointer here; the phase's conclusions survive the correction, slightly strengthened.

## Files

`prereg372.md` (pre-registration), `build_nb372.py` (kernel builder), `push372.py` (push and poll),
`372/` (the pushed notebook and metadata), `out/phase372_homology.json` (per-chain flags for all 182
CryptoBench test chains, the 98 benchmark chains, and the witness clusters), `out/log.txt`,
`p372_recheck_measured.json` (Phase 371 recomputed; produced by
`python3 phase371/recheck371.py <out> phase372/out/phase372_homology.json`).
