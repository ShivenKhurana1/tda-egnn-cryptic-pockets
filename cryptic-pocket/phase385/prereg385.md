# Phase 385 pre-registration — Phase 350's openability arms on homology-clean cryptic chains

Committed before any arm figure is computed on any cryptic chain. Phase 384 closed the other two bars
Phase 350's kill criterion rests on; this is the third, and the only one whose own arms have never been
read on cryptic chains at all.

## 0. What Phase 350 actually reported, and the gap

`prereg350.md` fixes the protocol as **"Selected on CV, reported once on strict."** No arm cleared the
+0.020 bar on CV, so **no arm ever earned a strict readout**, and `phase350_result.json` contains a `"cv"`
block for every arm and nothing else. The published table is therefore entirely CV:

```
base 0.687 (-0.008) | omax 0.549 (-0.146) | oslope 0.447 (-0.248)
hinge 0.563 (-0.132) | pxo 0.667 (-0.028) | pxoh 0.672 (-0.023)     bar +0.020 over 0.695
```

Two things follow, and the second is the reason to run this at all:

1. **There is no published strict figure to re-read.** Unlike Phases 312 and 341, where Phase 384
   re-read numbers that already existed, this phase must *compute* the strict readout for the first time.
2. **CV is 760 pool chains, which are not cryptic.** Phase 350 killed a hypothesis about cryptic sites on a
   population that contains none, and whose chains have never been homology-screened (the flag files cover
   csb 98, CryptoBench test 182 and PocketMiner 35 — no CV chain appears in any of them). The clean/leaked
   split exists only on the strict 114.

So this phase asks the question Phase 350's protocol never asked: **do the openability arms behave
differently on cryptic chains, and in particular on the homology-clean cryptic chains, than they do on the
non-cryptic CV pool?**

## 1. This is exploratory, and that is fixed here in advance

Reading all six arms on strict, after seeing them fail on CV, is **outside** `prereg350.md`'s protocol.
It is post-hoc by construction. Fixed in advance:

- **No arm can be adopted on this evidence, whatever it shows.** A positive result here is
  hypothesis-generating only, and would require a fresh selection on CV before anything is adopted.
- **No arm is selected.** All six are reported together, so there is no selection to bias.
- The project's own +0.020 bar and the Phase 327 guard are applied as stated, to keep the numbers
  comparable with the published CV row, not because clearing them would license adoption.

## 2. What is rebuilt, and what is not

`p350_open.pkl` was written to a scratchpad belonging to a different session and is gone. `p350_feats.log`
records the cost of rebuilding it whole: **874 chains, 12,042 pockets, 30,173 s = 8.4 h wall at 4 workers.**
A timing probe on this machine gives 50.4 s for one strict chain single-core.

**Only the strict 114 are rebuilt** (~1–2 h at 4 workers). The CV 760 are not. Stated plainly as the cost
of that choice: **the six published CV arm figures are NOT reproduced by this phase.** They cannot be
without the 8.4 h run, and the clean/leaked question does not need them. What that leaves unverified is the
cavity-volume-under-deformation path as it behaved on the CV chains specifically; G1 and G2 below gate the
machinery itself, on every chain and on the cavity detector, but not that.

The records pickle is Phase 379's rebuild
(`/private/tmp/claude-502/s/015024508289/scratchpad/p327_records.pkl`, 52,242,067 bytes), which already
reproduced Phase 327a's strict figures exactly.

## 3. Hard gates

A hard-gate failure is reported as a failure, named, with the per-cell numbers.

- **G1 — the elastic network, per chain, over every chain.** Re-run `enm350.py 0a` on the rebuilt records
  and compare all 1033 scored rows of `phase350_gate0a.json` chain by chain: `rho`, `lam1`, `n` and the
  skipped list. Tolerance 1e-9 on `lam1`, 1e-9 on `rho`. This gates `hessian`, `modes`, `msf` and `burial`
  exactly, including on the 114 chains being rebuilt, and is the strongest gate available without the 8.4 h.
- **G2 — the cavity detector.** `open350.py check`: the fast cavity path must equal Phase 283's own
  reference path on every sampled pocket, as Phase 350 itself required.
- **G3 — the pool and the judge.** The Phase 327 reference on strict must come out at **0.6930**, and
  `rank350.py`'s pocket-by-pocket cross-path assertions (independent pool rebuild vs the saved rows: count,
  size, psum to 1e-5, dcc to 1e-4) must hold for all 114 chains.
- **G4 — stage 0 on the rebuilt chains.** G0b (share with ≥ 3 distinct `open_max` ≥ 0.80) and G0c (median
  within-chain |rho(open_max, psum)| < 0.70) recomputed on the strict 114. The published values are pooled
  over cv+strict, so these are reported against their thresholds, not against the published numbers.

## 4. Statistics, and the power limit stated before the fact

Chain bootstrap, 10,000 resamples, seed 0, one shared resample matrix per population, paired within chain
for every difference. Splits taken from `phase374/out/phase374_homology.json` and
`phase376/out/phase376_homology.json` through `phase377/homflags.py`, resolved by `source` exactly as
`phase374/recheck374.py` does.

**The clean cryptic group is 37 chains and the leaked group is 77.** Phase 371 measured the minimum
detectable difference at this size as ±0.19 on top-3 success. A clean-versus-leaked contrast is therefore
not establishable, and **V3 is expected to come back "not established" whatever the data shows.** It is
recorded so the direction is on paper, not because the phase can settle it.

## 5. Verdicts, fixed now

- **V1** — does any arm beat the Phase 327 base on the **homology-clean cryptic 37** by ≥ +0.020 with the
  guard passing? This is the question the phase exists to ask.
- **V2** — does any arm beat base on the **strict 114** as a whole by ≥ +0.020 with the guard passing?
- **V3** — is the arms' effect different on clean than on leaked cryptic chains? Expected: not established.
- **V4** — does any arm's clean-37 success@3 reach the project goal of **0.80**?

**V1 is the one that changes what the project does next.** If it comes back yes for any arm, the mechanics
route is not closed on cryptic chains and a fresh CV selection restricted to cryptic-like chains is owed.
If it comes back no, Phase 350's kill criterion survives on the population the hypothesis was about, and
all three physical descriptions are closed on homology-clean cryptic chains specifically.

## 6. What this phase cannot do

- It cannot reproduce the published CV arm figures (§2).
- It cannot adopt anything (§1).
- It cannot separate "openability does not help" from "this ENM cannot represent the opening", which
  `prereg350.md` already names as the main reason to expect a null: rigid-residue propagation at 1.5 Å
  RMSD, with no sidechain rearrangement.
- It says nothing about the 760 CV chains' own homology status, which has never been screened.

## Addendum, committed while the rebuild was still running and before it printed any result

A further reproduction check on the degeneracy path, fixed here because the expected value is derivable from
artifacts that already exist. Phase 350's full run reported five degenerate chains (openability undefined,
so the arm falls back to the reference ordering): `2rfj_B`, `2fyu_D`, `4c6b_A`, `5ics_C`, `6ddl_B`. Looking
up their groups in the records pickle, **exactly one is strict: `2rfj_B`.**

- **G3c** — the strict-only rebuild must report its degenerate set as exactly `['2rfj_B']`, and zero errors.

Two consequences worth stating now. `2rfj_B` is one of the four **leaked** strict CryptoBench chains
(Phase 384), so **the homology-clean 37 contain no degenerate chain** and every arm genuinely reorders on
all of them — no clean-group result can be an artifact of the fallback. And the gate 0a `skipped` list has
seven entries of which only `2rfj_B` is strict, which G1 checks directly.
