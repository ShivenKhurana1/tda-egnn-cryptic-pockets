# The Boltz-2 line — closed

Phases 424 to 427. Opened 2026-12-28 on the question of whether a co-folding model could supply the
open conformation that this project's apo inputs do not contain; closed the same day, at the user's
instruction, after the measurements below. **Total GPU: 56 minutes of one T4.** The shipped pipeline
was never changed and is not changed by this closure.

Primary documents: `phase424/scope424.md`, `phase425/RESULTS425.md`, `phase425/RESULTS425b.md`,
`phase426/scope426.md`, `phase427/scope427.md`. Every entry is also in `NULLS.md`.

---

## 1. Why the line was opened

Fourteen phases had closed every axis of the pocket stage, and Phase 383a had measured the one
remaining input-side lever: an elastic network model reaches **6.4%** of the apo→holo site gap against
**3.6%** for random motion of the same size, paired margin +0.0141, Wilcoxon p = 0.1549. The apo
structure does not contain the pocket and the ENM cannot open it. Boltz-2 was the one instrument that
might, because it can be conditioned on the ligand.

## 2. What the line measured

**Phase 424 — the method, closed on contamination for ~15 API calls.** Boltz-2's training cutoff is
**2023-06-01**, quoted twice from its technical report. **14 of the 15 chains** in Phase 383a's
population have holo structures released before it.

**Phase 425a — the offline probe. Not answerable offline.** At `msa: empty`, five of eight runs fell
below the pre-registered pLDDT floor of 50. On the single valid pair, adding the ligand *destroyed* the
fold (1.55 Å → 10.95 Å). Six of eight rows sat within 0.6 of a matched random displacement and three
were worse than it. This fired the pre-registration's third outcome and put the MSA-egress decision to
the user, who granted it for the four public PDB sequences.

**Phase 425b — the MSA arms. A large, directional, control-beating effect.** All ten runs cleared the
floor (site pLDDT **90.7–98.8**). The B2 arm closed **0.72, 0.85 and 0.80** of the apo→holo site gap on
three of four chains; **every** matched random control was negative. On the *same chains*, the ENM's
best-of-80 closed 0.024–0.092 — so a best-of-5 co-folding prediction wins by **9× to 36×** where it
wins. W5 was refuted with a measurement: 726 residues fit a T4 at **14,649 MiB of 15,360**, 836–900 s.

And three things that cut the other way, all in `RESULTS425b.md`: the large effect needs **no ligand**
(`5b0e_B` closes 0.897 in the B1 arm, so V3 is refuted); V1b held only marginally (2 of 4, one win by
**0.0049**); and `3pbf_A` is wrong in both arms at site pLDDT 94.6 and 96.5, so confidence does not flag
failure.

**Phase 426 — the confound could not be removed.** 942 CryptoBench pairs → **52** with post-cutoff holo
entries → **21** with no pre-cutoff liganded sibling → **2** that this project would call cryptic. And
the power calculation: MDE **0.4219** against a 0.10 target, ICC of `frac` across diffusion samples
**0.9636** (so 21 chains × 5 samples is an effective n of 21.6 and more samples buy nothing), 434 chains
per stratum needed for 0.10, and **power 0.641** even for the full-recall scenario.

**Phase 427 — the rebuild was specified and priced.** Measured on a random sample of 200 post-cutoff
liganded entries: 45.5% pairable, **32.4%** sibling-clean (cross-checking CryptoBench's independent
**42.0%**), 19 distinct clean proteins per 200 entries. With structural-QC survival derived at 21.3%,
**50 clean proteins needs ~2,500 entries screened and 9.7 GPU-hours; 109 needs ~5,400 and 21.2**.

## 3. Why the line closes, and it is not because the confound is unresolved

> **[AMENDED BY PHASE 429 — this section's argument does not hold as written.]** The limit this section
> states at its end turned out to be the decisive one. Phase 429 computed the missing success@3 oracle
> from the same dump and found **+0.1667 [+0.0000, +0.4167]** on the homology-clean cryptic cohort —
> **4.6x the +0.0366 this section relies on**, and above the +0.08 bar that was fixed in advance as the
> threshold for reopening. **The conformer route is therefore not closed by the argument below.**
>
> It is also not shown to reach the target: +0.1667 is below the +0.178 the clean 37 needs for 0.80, and
> three things bound it — it is 2 chains of 12, only 2 of 8 individual seeds improve (per-seed mean
> +0.0104), and the baseline is Phase 312's 0.3333 rather than the shipped pipeline's 0.6216, so
> headroom measured at 0.33 does not transfer to 0.62. See `phase429/RESULTS429.md`.
>
> The honest status of the conformer route is **open and bounded**, not closed. Sections 1, 2, 4 and 5
> below are unaffected: they record what the Boltz line measured, and nothing in Phase 429 changes any
> of it. What changes is the reason this line stops, which is now the contamination confound of
> sections 2 and 4 plus a ceiling that is uncertain rather than small.

The contamination question was never the binding constraint. **The ceiling of the entire
conformer-generation route was already measured, before Boltz-2 was considered, and it is small.**

Phase 312 handed the model the **true holo structure** — a perfect conformer, which no generator can
beat — and Phase 384 re-read it on homology-clean chains:

| cryptic16 | n | apo | holo_struct | **holo_struct − apo_re** |
|---|---|---|---|---|
| published | 16 | 0.6496 | 0.6920 | +0.0424 [−0.0058, +0.0963] |
| **homology-clean** | **12** | 0.6424 | 0.6790 | **+0.0366 [−0.0188, +0.0959]** |

**A perfect conformer is worth +0.0366 residue AUC on clean cryptic chains, and the interval includes
zero.** Phase 384's pre-registered V4 fixed +0.08 in advance as the threshold for overturning Phase
383's conclusion that conformer generation is not worth pursuing. It came in at less than half of that,
and **V4 was recorded as "no"** at the time.

So even the most favourable possible answer to the Boltz question — that its conformational accuracy is
genuine generalisation, not recall — leads to a gain bounded by a quantity whose confidence interval
contains zero. Resolving the confound would cost a week of GPU quota and ~5,400 entries of screening
(Phase 427), to decide whether to pursue a route whose ceiling has already been measured at +0.037.

**One honest limit on that argument**: +0.0366 bounds *residue AUC*, and this project's headline metric
is top-3 pocket success. The corresponding success@3 oracle was never computed on the homology-clean
cryptic chains. The bound is therefore strong but not complete, and this sentence is here so that no
future reader mistakes it for complete.

## 4. What the line established, stated plainly

- **Boltz-2 at `msa: empty` is not usable** for this and is not directionally better than random motion
  of the same size (425a).
- **Boltz-2 with MSAs predicts conformations far closer to holo than an ENM can reach** on the same
  chains, with negative random controls throughout — the largest conformational effect this project has
  measured (425b).
- **That effect does not require the ligand**, so it is not ligand-conditioned pocket opening; it is
  sequence-and-MSA conformational prediction (425b, V3 refuted).
- **Whether it is recall is unresolved**, and on data this project can obtain it is not resolvable at
  useful power (426, 427).
- **It does not matter**, because the route's ceiling was measured at +0.0366 [−0.0188, +0.0959] before
  the line opened (312, 384).

## 5. Corrections the line forced

1. **`7o1i_A` is not uncontaminated.** `scope424.md` and `RESULTS425b.md` both called it the one chain
   outside the cutoff; both screened the *entry's* release date. Its protein, UniProt **O53872**, has 8
   pre-cutoff entries carrying a ligand, one released the same day as the apo structure. **Phase 425b
   contains no uncontaminated chain at all.** Both files are amended in place. *A release date is a
   property of an entry, not of a protein.*
2. **425a's V1 was withdrawn**, not merely failed: "PL beats P0 on 3 of 4 chains" held while counting
   three chains where both predictions were wrong and PL was less wrong. Replaced by V1b before 425b ran.
3. **Two screens called rows clean because they could not see the contaminating entries** — an
   accession search that returned nothing (`fixup426.py`) and a 500-row pagination cap that hid
   hundreds of pre-2023 Mpro structures (`fixyield426.py`, 14 false cleans from `P0DTD1` alone).
4. **`scope426.md` section 7 proposed a 52-chain run and section 13 retracted it** once the power
   calculation it had itself required came back at MDE 0.4219.
5. **Two engineering defects in 425a** — peak GPU memory never measured (the subprocess has its own CUDA
   context) and nothing saved until all eight runs finished — both fixed in 425b.

## 6. What would reopen it

- A co-folding model whose training cutoff postdates this project's cryptic populations, making the
  existing instruments clean **by date** and the whole Phase 427 build unnecessary.
- A published post-cutoff cryptic benchmark from someone else.
- ~~A success@3 holo oracle on the homology-clean cryptic chains that comes in materially above
  +0.08.~~ **Done in Phase 429: it came in at +0.1667 and this bar is met.** What would now settle
  the ceiling is the same oracle on the **shipped** pipeline rather than Phase 312's single run,
  since the +0.1667 is measured against a 0.3333 baseline. That needs the Phase 312 kernel re-run
  against the shipped stack, which is GPU work.

Until then: the **Boltz-2 method** stays closed on contamination, and the **conformer route**
is open with an uncertain ceiling (Phase 429). No kernel is queued, no poll is running, and the adopted configuration —
`("grow", K=30, d=12.0, min_size=3)`, depth 3, ranked by summed residue probability, untruncated —
stands exactly as it did before Phase 424 opened.
