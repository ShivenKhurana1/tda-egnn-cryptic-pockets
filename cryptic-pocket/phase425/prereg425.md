# Phase 425 pre-registration — the Boltz-2 ligand-conditioning mechanism probe

Written before any structure is predicted. Authorised by `phase424/scope424.md` section 10, item 2, and
constrained by it.

## 0. What this is, and what it is not

`scope424.md` closed the Boltz-2 conformer *method* on this population: **14 of the 15 holo structures were
released before Boltz-2's 2023-06-01 training cutoff**, leaving a homology-clean uncontaminated stratum of
`7o1i_A` alone. That decision stands and this phase does not reopen it.

What section 10 item 2 authorised is narrower and differently framed: **can a co-folding model place the
open state at all, when it is handed the ligand?** A no closes the whole co-folding route without anyone
building a post-cutoff population. A yes says the route is worth that build. Neither outcome is a method
figure.

**The confound, stated here so it travels with every number this phase produces: all four chains' holo
structures are inside Boltz-2's training set, so a predicted open conformation is consistent with recall
of a structure the model was trained on, and cannot be distinguished from generalisation.** No gate in
section 4 addresses this and none can. It is a property of the population, not of the measurement.

## 1. Population

The four smallest chains of Phase 383a's 15, all **homology-clean** by the Phase 374 flags:

| chain | residues | holo | apo->holo site RMSD | ENM best | holo released |
|---|---|---|---|---|---|
| 5tvi_V | 90 | 7w9a_A | 2.617 | 2.491 | 2022-07-13 |
| 5b0e_B | 104 | 5b09_A | 2.705 | 2.641 | 2016-01-27 |
| 3pbf_A | 145 | 4wux_A | 1.880 | 1.831 | 2016-02-10 |
| 3nx1_B | 165 | 3nx2_A | 2.248 | 2.041 | 2011-02-16 |

Chosen by size, before looking at anything else about them. Two reasons, both stated in `scope424.md`:
single-sequence prediction degrades with length, and section 7's W5 predicts 726 residues will not fit a
T4 at all. Three of the four carry gaps above 2.2 A, so there is something to close. The selection is by
**size only** -- not by gap, not by anything that could favour the arms.

## 2. Arms, and an honest correction to the scope's labels

`scope424.md` section 3 defined B1 as sequence+MSA and B2 as sequence+MSA+ligand. **This phase runs
neither.** Getting MSAs means `--use_msa_server`, which sends the sequences to `https://api.colabfold.com`;
the scope said that decision is the user's and it has not been made. So both arms here run
**`msa: empty`**, fully offline:

- **P0** — sequence alone, `msa: empty`. This is the scope's **B0**.
- **PL** — sequence + the holo site ligand by CCD code, `msa: empty`. A **ligand-conditioned B0**.

So the quantity measured is **PL - P0 at a fixed, weak MSA setting**, which is what isolates ligand
conditioning. It is not B2 - B1, and it must not be reported as such. Boltz's own documentation calls
`msa: empty` "not recommended, as it reduces accuracy", so absolute accuracy here is the worst the tool
offers and only the *contrast* carries weight. If both arms fail the quality floor in section 3, the
finding is that the question cannot be answered offline, and the MSA-server decision becomes the next
thing to put to the user -- not a null.

The `pocket` constraint stays excluded, as in the scope: it would hand over the site itself.

Five diffusion samples per arm (`--diffusion_samples 5`), so the probe asks whether **any** sampled
conformer places the open state. Both the best and the median over the five are reported. Best-of-5 is
optimistically biased, and it is named as such -- but note the comparator is itself a best-of-80 (Phase
350's 10 modes x 2 signs x 4 amplitudes), so this is the *less* optimistic of the two.

## 3. Measurement

Lifted from `phase383/reach383.py` so the numbers are comparable to the ENM's:

- `fetch_entry` + `chain_parse` from `tool/crypticpocket`, Phase 312's aligner for the apo-to-holo residue
  map, and `fit_site` for the superposition -- all by text, unchanged.
- Per chain and arm: superpose the prediction on the apo, then
  **`frac` = (rmsd_site - pred_site) / rmsd_site**, the fraction of the apo-to-holo site gap closed.
  **ENM scored 0.064 on the clean 12; a random direction of the same length scored 0.036.**
- `frac` may come out **negative** -- the prediction further from holo than the apo crystal is. Reported,
  not clipped.
- **Quality floor, fixed now: mean pLDDT over the mapped site residues >= 50.** Rows below it are reported
  but excluded from the headline contrast, because a globally wrong structure has a meaningless site RMSD.
- Reported beside every row: mean site pLDDT, whole-chain mean pLDDT, and `rmsd_all` so that a prediction
  which is globally bad cannot be read as locally good.

## 4. Gates

- **GATE A** — the apo parse reproduces the Phase 327 records (`ca` and `cen` to 1e-3), as in Phase 383a.
- **GATE B** — `n`, `n_map`, `rmsd_all`, `rmsd_site` reproduce Phase 384's stored rows for these four
  chains. This is what makes `frac` comparable to the ENM figure.
- **GATE S** — the predicted model carries exactly one chain whose residue count equals the apo record's,
  so the prediction-to-record mapping is the identity. Asserted, not assumed; the sequence handed to Boltz
  is built from the record's own residues.
- **GATE L** — the ligand chosen for PL is within 5 A of at least one mapped **site** residue in the holo
  structure, so it is the cryptic-site ligand and not an unrelated het group. Chains where no such ligand
  exists are dropped from PL and reported.
- **GATE I** — `boltz` reports version **2.2.1** in the kernel before any prediction.

## 5. Predictions

- **V1 — PL beats P0 on at least 3 of 4 chains**, best-of-5 `frac`, because the ligand is what the open
  state exists for.
- **V2 — PL's best `frac` exceeds 0.25 on at least two chains**, which would be four times the ENM's 0.064
  and would say the route is worth a population build.
- **V3 — P0's `frac` is within [-0.10, +0.10]**, i.e. single-sequence prediction reproduces roughly the
  apo state or something no closer to holo.
- **V4 — at least one chain fails the pLDDT floor**, since `msa: empty` on a 165-residue natural protein is
  the weakest mode the tool has.
- **V5 — nothing adoptable**, by construction: this phase cannot change the shipped configuration, and
  its only output is whether a post-cutoff population is worth building.

## 6. Decision rule

Not an adoption rule, because nothing here is adoptable.

- **PL - P0 > 0 on >= 3 chains and PL best `frac` > 0.25 somewhere** → the co-folding route is live, and
  the next step is the post-cutoff population build that `scope424.md` section 10 item 1 describes.
- **PL - P0 ~ 0, both arms above the floor** → ligand conditioning does not place the open state even when
  the ligand is given, on chains the model was trained on. That closes the co-folding route for this
  project without any population build, which is the cheapest useful outcome available.
- **Both arms below the floor** → not answerable offline; put the MSA-server egress decision to the user.

## 7. Limits

Four chains, one MSA setting, one model, five samples. Nothing here touches whether a reached conformation
converts to success@3, which Phase 383a measured at +0.000. The contamination in section 0 is not a limit
that further compute reduces. And `--no_kernels` will be passed because the T4 is pre-Ampere and Boltz's
troubleshooting names that fallback for old GPUs; the documentation does not say what it costs in accuracy
beyond "slightly lower performance", so any null here carries that unquantified caveat too.
