# Phase 424 scope — Boltz-2 as a conformer generator for cryptic sites

A scope document, not a run. Nothing here has been computed. Phase 383's `scope383.md` is the model:
it priced a run, named what would make it worth doing, and the run was opened only when the cheap
prerequisite had been measured. Two things have to be settled before any GPU is spent here, and one of
them is a threat to validity that no amount of compute fixes.

## 0. What prompted it

Phase 383a closed the elastic-network route by measuring the thing directly: on the 12 homology-clean
cryptic chains with a mapped holo structure, the apo-to-holo **site-residue RMSD** is a median
**2.064 A**, the best of 10 modes x 2 signs x 4 amplitudes reaches **1.936 A** — **6.4%** of the gap, against
**3.6%** for a random direction of the same length — and the margin was **+0.0282**, below the bar. The
conclusion was mechanical: *a linear expansion around the apo structure does not reach the open state, so
nothing downstream of it can find a pocket that is not there.*

`RESULTS383a.md` named MD, BioEmu and AF2 subsampling as untouched, and said only that whatever they
produce still faces +0.0366 [-0.0188, +0.0959] in detection and +0.000 in conversion. Boltz-2 is a fourth
option that none of those three is: it is a **co-folding** model, so it can be conditioned on the ligand,
and a cryptic pocket conditioned on its own ligand is the one setting where an open state is the
thermodynamically sensible prediction.

## 1. The question

**Does a co-folding model, given a cryptic chain's sequence, predict a conformation whose site residues
are closer to the holo state than the deposited apo structure is?** Measured in the same units as Phase
383a, so the answer is directly comparable to the ENM's 0.064 and random's 0.036.

A second question follows only if the first is answered yes, and is deliberately **not** scoped here:
whether the shipped pipeline run on that predicted structure converts the gain into success@3. Phase 383a's
own numbers say conversion is +0.000 even where detection gains, so stage 2 is conditional and priced
separately.

## 2. The instrument, and what is genuinely unknown about it

`clawbio:struct-predictor` wraps `boltz predict` (PyPI `boltz`, latest **2.2.1**, 2025-09-08; Boltz-2
released 2.0.0 in June 2025). Read from the project's own documentation rather than assumed:

- **Hardware requirement: not stated.** Neither the README nor `docs/prediction.md` names a GPU, a VRAM
  figure, bfloat16, Ampere, sm_75 or sm_80. The only relevant text is the Troubleshooting note that on
  "old NVIDIA GPUs" the `cuequivariance` kernels error, and that **`--no_kernels`** is the documented
  fallback, at "slightly lower performance". So a Tesla T4 is **neither supported nor excluded on the
  record**, and feasibility is a measurement, not a reading.
- **Runtime: not stated anywhere.** No per-structure time, no scaling with length. The only quantitative
  hint is that `--recycling_steps 10 --diffusion_samples 25` takes "significantly longer" than the
  defaults (3 and 1).
- **Memory and cost knobs that do exist:** `--recycling_steps` (3), `--sampling_steps` (200),
  `--diffusion_samples` (1), `--max_parallel_samples` (5), `--subsample_msa`, `--num_subsampled_msa`
  (1024), `--max_msa_seqs` (8192), `--no_kernels`. No chunking or explicit low-memory mode.
- **Ligand co-folding is supported**, as `ligand: {id: X, ccd: SAH}` or `smiles:`, one or the other.
- **A `pocket` constraint also exists** (`binder`, `contacts`, `max_distance` 4-20 A, `force`). It is
  **excluded by this scope as leakage** -- see section 3.

One thing about the wrapper matters. `struct-predictor` **injects `msa: empty` into every protein chain**
so that the run stays offline, and Boltz's own docs call single-sequence mode "not recommended, as it
reduces accuracy". Running the skill at its default on 12 natural proteins would therefore be the weakest
available test, and a null from it would say nothing about Boltz-2. Any real test needs MSAs, and MSAs
need either `--use_msa_server` (which sends the sequences to `https://api.colabfold.com`, a third party)
or precomputed `.a3m` files. **That is a decision for the user, not for me.** The sequences are public PDB
entries, so nothing private is at stake, but sending them is still sending them.

## 3. The arms, and the leakage ladder

The ladder is the design. Each rung gives the model more of the answer, and only the lowest rungs
correspond to anything deployable.

| arm | input | deployable? |
|---|---|---|
| **B0** | sequence, `msa: empty` | yes, but the weakest mode the tool has |
| **B1** | sequence + MSA | **yes -- this is the honest method** |
| **B2** | sequence + MSA + the **holo ligand** by CCD code | **no** -- a mechanism probe |
| ~~B3~~ | + `pocket` constraint at the known site residues | **excluded: this is telling it the answer** |

**B2 is the interesting arm and the one that cannot be reported as a method.** The real task hands you an
apo structure and no ligand; knowing which ligand binds is most of knowing where it binds. B2 answers
"can this model open the pocket at all, when told what opens it", which is worth knowing because a no
there closes the whole co-folding route. B1 answers "would this help us", which is the question that
bears on the deliverable. Reporting B2's number as the method's number would be the same error as reading
an oracle as a result, which this repo has already had to correct once (`geom|oracle`, Phase 419).

## 4. The threat to validity, which is the real reason to scope before running

**Every holo structure in this population may be in Boltz-2's training set.** The targets are deposited
PDB entries -- `5qel`, `3lya`, `6dwk`, `2w8q`, `5b09`, `7w9a`, `3nx2`, `6fqd`, `4wux`, `3vkx`, `8oqp`,
`7x0e`, `6feb`, `7qk4`, `7cuc` -- and Boltz-2 is trained on the PDB. A predicted open conformation could
be recall of the very structure we are scoring against, not generalisation from sequence.

This is not a caveat to put in a limits section; it decides whether the experiment means anything. Before
any run, the scope requires:

1. **Boltz-2's training cutoff, established from its own paper or repository**, not assumed.
2. **Stratification by holo deposition date.** Any chain whose holo entry predates the cutoff is
   contaminated and its result is recall, not prediction. The apo entries are old, so the uncontaminated
   stratum will be small -- possibly empty, which would itself be the finding.
3. If the uncontaminated stratum is too small to read, the honest report is that **this experiment cannot
   be run cleanly on this population**, and the right population is cryptic pairs deposited after the
   cutoff, which this project does not currently have.

I expect step 3 is where this lands. That is the single most likely reason not to spend the GPU hours.

## 5. Measurement

Reused from `phase383/reach383.py` rather than rewritten, so the numbers are comparable:

- `fit_site(...)` and `kabsch(...)` lifted by text, with **GATE A** (the apo parse reproduces the Phase 327
  records) and **GATE B** (`n`, `n_map`, `rmsd_all`, `rmsd_site` reproduce Phase 384's stored rows) carried
  over unchanged. Phase 383a's v1 frame error -- eigenvectors in the apo frame against a displacement in
  the holo frame -- was caught only because the least-squares fit failed to reduce the quantity it
  minimises, so that diagnostic is carried over too.
- Per chain: superpose the predicted model on the apo by residue index (the input sequence **is** the apo
  chain's sequence, so the mapping is the identity -- a gate, not an assumption), then report site-residue
  RMSD to holo and **`frac` = (rmsd_site - pred_site) / rmsd_site**, the fraction of the apo-to-holo site
  gap closed. ENM scored 0.064; random scored 0.036.
- **A quality floor.** A prediction can be globally wrong, in which case its site RMSD is noise. Mean
  pLDDT over the site residues is reported beside every row and a floor is pre-registered before looking.
- **A direction control.** `frac` can come out negative: the prediction may be *further* from holo than the
  apo crystal is. That is a real outcome and is reported as such, not clipped.

## 6. Cost, which is also unknown and must be probed

The documentation gives no runtime, so the first deliverable is a **probe, not a run**: Boltz-2 on three
chains spanning the size range -- `5tvi_V` (90 residues), `3nx1_B` (165), `7o1i_A` (726) -- on a Kaggle T4
with `--no_kernels`, at default `--recycling_steps 3 --diffusion_samples 1`, measuring wall time and peak
VRAM per chain and whether 726 residues fits in 14.56 GiB at all. Only then is the 12-chain, 3-arm run
priced. Phase 422's GATE T exists for exactly this reason, and Phase 412 paid twice for not having it.

Scheduling: Kaggle allows **two concurrent GPU sessions**, and 422b/c are expected to want both. This
probe is small and can take a slot between them; the full run cannot be assumed to.

## 7. Predictions, stated before anything runs

- **W1 -- B1 lands near zero.** `frac` for sequence+MSA within [-0.05, +0.10], i.e. not distinguishable
  from the ENM's 0.064 and possibly negative. The PDB is enriched in whichever state crystallises, and a
  single-structure predictor conditioned on sequence alone has no reason to pick the ligand-bound one.
- **W2 -- B2 beats B1 clearly**, `frac` above 0.25 on at least half the chains, because the ligand is the
  thing the open state exists for and Boltz-2 trained on complexes where it is present.
- **W3 -- B2's advantage correlates with contamination**, i.e. it is larger on chains whose holo entry
  predates the training cutoff. If W2 holds and W3 also holds, the honest reading is recall.
- **W4 -- B0 is worse than B1 on every chain**, confirming that the wrapper's default `msa: empty` is not
  a usable configuration for this population.
- **W5 -- 726 residues does not fit on a T4** at default settings, so `7o1i_A` needs either a smaller
  configuration or a different card.

## 8. What would make this worth building

Run it if, and only if: the training cutoff leaves a stratum of at least ~8 chains uncontaminated, **or**
the user wants B2 purely as a mechanism probe with the leakage stated. Otherwise the result is
uninterpretable at any compute budget, and the money is better spent on a population this project would
have to build first.

## 9. Limits

Single-structure prediction, not an ensemble: Boltz-2 with `--diffusion_samples 1` gives one conformer,
and whether a cryptic pocket is reachable is a question about an ensemble. Raising the sample count is
available (`--diffusion_samples`, `--step_scale` for diversity) but multiplies the cost, and this scope
does not price it. Nothing here touches whether a reached conformation converts to success@3, which Phase
383a measured at +0.000 and which remains the binding constraint on the deliverable. And the DCC <= 8 A
criterion, the populations and the homology flags are all this repo's; nothing in this phase would be
comparable to a published Boltz-2 figure.

---

## 10. Resolution — the prerequisite was measured, and it closes the run

Written after section 9 and before any GPU was requested. Section 4 said the training cutoff had to be
established from Boltz-2's own documents and the population stratified by it, and that I expected step 3 --
too small a clean stratum to read -- was where this would land. It is.

**The cutoff, quoted from the Boltz-2 technical report** (the GitHub README and `docs/training.md` are
still Boltz-1's and state nothing; the bioRxiv Boltz-1 page rate-limited):

> "The experimental data used for training comprises structures in the Protein Data Bank (PDB)
> [Berman et al., 2000] released before 2023-06-01." — *Structural Data*

> "We use every PDB structure up to the training date cutoff of 06/01/2023." — *A.1.1 PDB data*

**The stratification**, from RCSB's `rcsb_accession_info.initial_release_date` for every holo entry in
Phase 383a's population (`phase424/out/phase424_contamination.json`):

| apo | holo | clean | holo released | in Boltz-2's training set | apo→holo site RMSD |
|---|---|---|---|---|---|
| 1bzj_A | 5qel_A | no | 2018-10-10 | **yes** | 4.764 |
| 3ly8_A | 3lya_A | yes | 2011-02-09 | **yes** | 3.561 |
| 6tx0_B | 6dwk_D | yes | 2018-10-10 | **yes** | 3.336 |
| 2w8n_A | 2w8q_A | yes | 2009-06-09 | **yes** | 3.121 |
| 5b0e_B | 5b09_A | yes | 2016-01-27 | **yes** | 2.705 |
| 5tvi_V | 7w9a_A | yes | 2022-07-13 | **yes** | 2.617 |
| 3nx1_B | 3nx2_A | yes | 2011-02-16 | **yes** | 2.248 |
| 6n5j_B | 6fqd_A | no | 2018-05-09 | **yes** | 2.076 |
| 3pbf_A | 4wux_A | yes | 2016-02-10 | **yes** | 1.880 |
| 5e0v_A | 3vkx_A | yes | 2012-03-14 | **yes** | 1.763 |
| **7o1i_A** | **8oqp_A** | **yes** | **2024-01-24** | **no** | **1.448** |
| 7x0f_A | 7x0e_A | yes | 2022-07-06 | **yes** | 1.184 |
| 7f2m_B | 6feb_A | no | 2019-04-10 | **yes** | 0.735 |
| 3jzg_A | 7qk4_A | yes | 2022-04-13 | **yes** | 0.431 |
| 5yj2_C | 7cuc_A | yes | 2020-11-25 | **yes** | 0.222 |

**14 of 15 holo structures are in Boltz-2's training set. The homology-clean, uncontaminated stratum is
`7o1i_A` alone — n = 1**, against the n >= 8 section 8 required, and it carries the second-smallest gap in
the population (1.448 A), so it is also the chain where there is least to close.

> **[Corrected by Phase 426]** `7o1i_A` is **not** uncontaminated. This paragraph screened the entry's
> own release date and nothing else. `phase426/siblings426.py` screened the *protein*: UniProt **O53872**
> has 32 PDB entries, 14 released before the cutoff, and **8 of those carry a non-trivial ligand** —
> `4B3I`, `4B3J`, `7O1L`, `7O4R`, `7O4S`, `7O4T`, `7O4U`, `7O4V`, with `7O1L` released the same day as the
> apo `7O1I`. A liganded conformation of this protein was in Boltz-2's training set under seven other
> accessions. **The uncontaminated stratum of this population is empty, n = 0**, and the conclusion of
> section 10 — do not run on this population — is strengthened, not weakened. See `phase426/scope426.md`
> section 0. A release date is a property of an entry, not of a protein.

`8oqp` was *deposited* 2023-04-12, before the cutoff, and released 2024-01-24, after it. The report's
wording is "released before", so release is the field that governs; on deposit date the clean stratum
would be empty.

Note also that the **apo** structures are themselves mostly pre-cutoff, so for 14 of 15 pairs Boltz-2 has
seen *both* end states. That makes the contamination worse rather than better: a predicted conformation
near either state is consistent with recall.

**Decision: do not run.** Not on this population, at any budget. A result would be uninterpretable --
success would be indistinguishable from reciting a structure the model was trained on, and failure would
be indistinguishable from the model declining to recite it.

**What would make it runnable**, in order of cost:

1. **A post-cutoff cryptic population.** Apo/holo pairs whose holo entry was released on or after
   2023-06-01, drawn from the PDB and labelled by the Phase 325 crypticity procedure. This project does
   not have one and would have to build it; that build is the actual prerequisite, and it is worth scoping
   on its own since **every** sequence-trained model this project might test from now on faces the same
   contamination, not just Boltz-2.
2. **B2 as a declared mechanism probe only**, on the contaminated population, reported as "can a co-folding
   model place the open state when handed the ligand" with the recall confound stated in the same sentence
   as the number, and never as a method figure. Cheap, and it would answer whether the route is worth the
   population build. This is the only version I would run today, and only if the user wants it on those
   terms.
3. Nothing else. Sections 5-7 stand as written for whenever a clean population exists; the predictions
   W1-W5 are left unamended so they can be scored if it ever does.

The cost of finding this out was fifteen RCSB metadata calls and one PDF. That is what the scope was for.
