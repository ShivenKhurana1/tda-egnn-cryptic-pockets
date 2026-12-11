# Phase 371 pre-registration: re-check the strict-114 conclusions on the homology-clean 32

Written before any clean/leaked number was computed. Phase 370 established that 82 of the 98
cryptic-site-benchmark chains in the strict 114 carry a >=30% identity / 80% coverage homolog of
something the model trained on, and that having one is worth +0.131 [+0.036, +0.230] residue AUC
after adjustment. The strict 114 is the instrument Phases 325-358 report their primary numbers on.
If 82 of its 114 chains are leaked, every number quoted on it is a mixture, and this phase asks
which of those numbers survive on the 32 chains that are not.

## The clean 32

* 16 of 98 benchmark cryptic chains flagged `csb_leak == False` in `phase277/results/phase277c_homology.json`.
* All 16 CryptoBench strict cryptic test chains (Phase 325 test16), clean by construction on both
  training sources: CryptoBench's own split clusters train against test at 30% identity, and the
  pretraining pool the shipped checkpoints come from is the Phase 266a list, built by dropping every
  pool chain homologous to a CryptoBench val/test chain (`phase266/build_nb266b.py`, and the deployed
  stack3 loads `pretrain266_full_seed{s}.pt`). This is an argument from construction, not a run of
  mmseqs2 on those 16; it is recorded as such and is the one assumption this phase does not test.
* The remaining 82 are the leaked group.

## Power, stated before the numbers

n = 32 against n = 82. For a rate near 0.70 the clean-group standard error is about 0.081, so a
95% interval is about +-0.16, and the minimum detectable difference between the groups is about
+-0.18. This phase therefore cannot refute a conclusion; it can only show that a number moves
further than sampling explains, or that it does not move detectably. "Not established" will be
written where the interval is wide, never "no difference".

## What is re-checked

Only conclusions whose per-chain strict-114 outputs exist on this disk. The ~20 arms refuted in
Phases 331-358 were scored on Kaggle and only their aggregates were kept, so they are out of scope
and will be listed as such.

| # | conclusion | source | quantity |
|---|---|---|---|
| C1 | strict-114 top-3 success is 0.693, against the project's 0.80 goal | `phase327/p327b.json` | share of chains with a top-3 pocket at DCC <= 8 A |
| C2 | strict-114 top-1 success is 0.500 | same | same at top 1 |
| C3 | the Phase 327 guard holds: mean top-3 pocket size <= 25 residues, top-3 site precision >= 0.8 * p20 | same + `phase326/p326_rows.json` | size, pooled precision |
| C4 | strict-114 residue AUC is 0.828 | `phase326/p326_rows.json` | mean per-chain AUC |
| C5 | the model beats apo P2Rank on the strict 114 | same | per-chain AUC minus `auc_p2r`, paired |
| C6 | the strict 114 are selected to be where apo P2Rank is unconfident (mean site P2Rank 0.0626), which is why P2Rank is the weakest comparator there (Phase 337 scope) | same | mean `site_p2r` |
| C7 | top-20 residue precision and hit@20 on the strict 114 | same | `p20`, `hit20` |
| C8 | Phase 335: 79 hit / 19 near / 16 far, oracle top-3 0.816, oracle gain +0.123, 73.7% of near chains recoverable | `phase335/phase335_precheck.json` | class shares and the three derived rates |
| C9 | Phase 350 gate 0a: the ENM openness coordinate is anti-correlated with the model's probability, median rho -0.797 | `phase350/phase350_gate0a.json` | median `rho` |

## Analysis

Every estimate gets a 95% bootstrap interval over chains, 10,000 resamples, seed 0, resampling the
clean and leaked groups independently for a difference and the group itself for a level. C5 is
paired within chain. The clean-32 level is reported beside the strict-114 level and the leaked-82
level in one table, with the clean-minus-leaked difference and its interval.

## Verdicts, fixed now

* **Leakage-driven**: the clean-minus-leaked interval excludes 0 and the clean level falls outside
  the strict-114 bootstrap interval. The strict-114 number is then an overestimate of clean
  performance and the amended number is the clean one.
* **Survives**: the clean level sits inside the strict-114 interval and the difference interval
  contains 0 with half-width below 0.10.
* **Not established**: the difference interval contains 0 with half-width 0.10 or more. The
  conclusion is neither confirmed nor refuted at this sample size.
* For C3, C6 and C9, which are threshold or premise statements rather than performance claims, the
  verdict is whether the threshold still holds or the premise still reads the same on the clean 32.

## Pre-committed write-up

All nine rows are reported whichever way they come out, including any that make the project's
headline worse. If C1 is leakage-driven the project's primary number is restated on the clean 32
with its interval, and the 0.80 goal is re-expressed against that number. No arm is re-selected and
no configuration changes in this phase; it reports, and does not fit anything.
