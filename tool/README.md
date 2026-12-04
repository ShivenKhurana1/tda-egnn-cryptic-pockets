# ECLIPSE cryptic pocket prediction tool

**ECLIPSE: Equivariant Cryptic Ligand-site Inference from Protein Structure Ensembles**

Predicts which residues of a protein chain line a cryptic pocket: a binding site that is closed or absent in the unbound
structure and opens when a ligand binds. It runs the final model of this project (an 8-model TDA-EGNN ensemble) on any protein chain
of 30 to 1500 residues and returns a probability and a rank for every residue, plus up to three candidate pockets.

> **Status:** released. Weights and code are in the public Kaggle dataset `blackpearls1/cryptic-pocket-weights`. Run from that
> dataset, the tool reproduces the training-time features and predictions of three reference test chains (`verify_reference.py`:
> 8-model mean within 0.004 in probability). One chain (1ALB, 131 residues, 8 structures) takes about 80 s on a Kaggle CPU once the
> language models are downloaded.

## Quick start

**Kaggle (free GPU).** Open `cryptic_pocket_predict.ipynb` as a Kaggle notebook. Attach the dataset `blackpearls1/cryptic-pocket-weights`,
set the accelerator to GPU T4 and turn Internet on. Set `PDB_ID` and `CHAIN`, then run all cells.

**Colab.** Upload the same notebook and pick a GPU runtime. The notebook downloads the dataset with `kagglehub`.

**Command line** (a CUDA GPU with 16 GB is recommended):

```bash
pip install -r requirements.txt
```

```bash
python predict.py --pdb 1ALB --chain A
```

```bash
python predict.py --file my_protein.pdb --chain A --uniprot P04117
```

The first run downloads four protein language models from Hugging Face, about 20 GB in all. On a CPU the models run in fp32. ESM2-3B
then needs about 12 GB of RAM and is slow.

## Output

For `--pdb 1ALB --chain A` the tool writes four files to `cryptic_pocket_out/`:

| File | Contents |
|---|---|
| `1alb_A_residues.csv` | every residue: number, insertion code, name, `probability`, `calibrated_probability`, `probability_input_only`, `rank`, `above_threshold`, `candidate_pocket` |
| `1alb_A_pockets.csv` | the candidate pockets: rank, size, summed and mean probability, confidence, centre, residues, and with `--p2rank` the open/closed call |
| `1alb_A_summary.json` | structures averaged over, top 20 residues, candidate pockets, predicted pocket centre, threshold |
| `1alb_A_pocket.pdb` | the chain with probability x 100 in the B-factor column |

`above_threshold` is 1 when the probability reaches the threshold of 0.75. That threshold maximised the Matthews correlation on the
validation proteins. The raw `probability` is overconfident (expected calibration error 0.114 on test) and is best read as a
ranking. `calibrated_probability` maps it through an isotonic curve fitted on the 760 held-out cross-validation chains (Phase 329).
On test, the calibration error is then 0.003 and the ranking is unchanged: of residues given about 0.4, about 40% line a binding
site. The threshold of 0.75 corresponds to a calibrated 0.28. In PyMOL, `spectrum b, blue_red` colours the structure by probability.

### Candidate pockets

A protein often has several real binding sites, and when the model misses the labelled cryptic site it is usually ranking a different
real site above it (Phase 326). The tool therefore groups its 30 most probable residues into candidate pockets: the most probable
unassigned residue claims every other candidate within 12 A, groups of fewer than 3 residues are dropped, and the pockets are ranked
by summed probability. `candidate_pocket` in the residue table is the pocket number (0 for none). The grouping was chosen on held-out
cross-validation chains and then scored once on test (Phase 327). A pocket is a hit when its centre lies within 8 A of the site's centre:

| Proteins | Top pocket | Any of top 3 | Top-20 list centre | Mean pocket size |
|---|---|---|---|---|
| Strictly cryptic (114) | 0.50 | 0.69 | 0.63 | 10 residues |
| Other test (166) | 0.57 | 0.78 | 0.65 | 10 residues |
| CV (760) | 0.51 | 0.70 | 0.57 | 10 residues |

The model's own pockets also beat P2Rank's apo pockets re-ranked by the model (strictly cryptic: 0.69 vs 0.52 in the top 3).

`confidence` is the share of cross-validation pockets with the same summed probability whose centre lay within 8 A of the labelled
site (isotonic, Phase 329; calibration error 0.036 on test pockets). It runs from about 0.1 to 0.6. It is a lower bound: a pocket at a
real but unlabelled binding site counts as a miss, and Phase 326 found that most confident misses are such sites.

**How much to trust a pocket.** The confidence was fitted on cross-validation data, and Phase 346 asked whether it still means what
it says on proteins whose ligand-bound structures were released after the model's training data. Over every candidate pocket of 65
strictly cryptic prospective chains its expected calibration error is 0.043, against 0.036 measured in distribution, and over the
446 pockets of 150 borderline-cryptic chains it is 0.084, where it understates: a pocket carrying 0.57 hits 0.79 of the time there.
So the number is accurate to roughly five to ten points of probability and errs toward promising too little on easier targets. A
correction fitted on either of those populations made the other worse, so the released calibration is kept unchanged.

Per chain, by the confidence of the top candidate pocket, with 95% intervals over chains:

| top pocket confidence | strictly cryptic (65 chains) | borderline cryptic (150 chains) |
| --- | --- | --- |
| 0.2 to 0.3 | top-3 0.36 [0.09, 0.64] (n=11) | top-3 0.75 [0.25, 1.00] (n=4) |
| 0.3 to 0.4 | top-3 0.29 [0.00, 0.71] (n=7) | top-3 0.80 [0.50, 1.00] (n=10) |
| 0.4 to 0.5 | top-3 0.40 [0.10, 0.70] (n=10) | top-3 0.81 [0.69, 0.94] (n=32) |
| 0.5 or more | top-3 0.78 [0.62, 0.91] (n=32) | top-3 0.90 [0.85, 0.95] (n=104) |

Half of the strictly cryptic proteins reach the 0.5 or more row. Read the table as the practical rule: at 0.5 or more, three candidate
pockets usually contain the site; below 0.4, treat them as a shortlist to inspect rather than a prediction. Take the strictly cryptic
column as the figure to plan with unless you know your site is pre-formed: Phase 347 tested whether the open or closed call below can
pick the right column for you and it cannot, since at a confidence of 0.5 or more both calls land on the same 0.875 over 136 chains. Among chains where some
candidate pocket does hit, the highest-confidence pocket is the right one about three times in four (0.74 and 0.79 on the two
populations), which is also the project's main remaining weakness.

What a low confidence does not justify is swapping in a co-folding prediction. On the 150 chains above, replacing the pockets with
Boltz-2 probe co-folding wherever the confidence fell below 0.45 lowered top-3 success from 0.873 to 0.807, a difference of -0.067
with a 95% interval of -0.113 to -0.027, and the loss was larger on the proteins with no training homolog (Phase 345).

**Open or closed** (`--p2rank`, needs Java 17 or later and [P2Rank 2.5.1](https://github.com/rdk/p2rank/releases/tag/2.5.1)). P2Rank
predicts ligand-binding pockets from a single structure, so it sees pockets that are already open. A candidate pocket is `open` when
its residues' mean P2Rank probability in the input structure exceeds 0.063, meaning a pocket is already visible there and is likely
pre-formed, and `closed` otherwise, making it a cryptic candidate. On the true sites of the labelled test proteins the call separates
cryptic from pre-formed sites with sensitivity 0.69 and specificity 0.90 (5-fold cross-validated threshold). On predicted pockets that
hit the site, it calls 52% closed in strictly cryptic proteins and 10% in proteins whose site is pre-formed. A `closed` call is
therefore informative, but about half of all cryptic sites already look partly open to P2Rank. A cavity measure computed without
P2Rank did not separate the two (AUC 0.61), so the tool has no standalone open/closed call.

### A known weak point: sites between two chains

The model scores one chain. When a pocket is formed partly by a neighbouring chain, the missing half is not in its input. On the
65 prospective chains, the 12 whose site has at least a quarter of its ligand contacts on another chain are found in the top 3
for 0.33 of them against 0.62 for the rest, a difference of -0.289 with an interval of -0.577 to +0.017. **That interval includes
zero**: with 12 such chains the weakness is consistent in sign and size but it is not established, and an earlier version of this
section overstated it (Phase 357 found a chain-matching bug in the Phase 340 count that had manufactured 13 of its 15 interfacial
chains).

The labelled benchmark cannot settle it either way, because it barely contains the case: 4 of 940 labelled chains, 0.4%, and none
of the 16 strict test chains. That is itself the more useful finding here, since 18.5% of a set built straight from the PDB by the
same site rule is interfacial (difference +0.180, interval +0.174 to +0.294, Fisher p = 3e-12). The benchmark differs from the PDB
on this axis by a factor of forty.

Pooling the assembly at inference does not fix it, and this was measured rather than assumed. Phase 357 fed the neighbouring
chains' own predicted probabilities and residue positions into the same pocket grouping, in deposited coordinates and with no
retraining, on the 6 interfacial misses that had a partner chain reaching within 12 A of the site centre. **None of them
converted**, the change on the 12 interfacial chains was exactly 0.000, and one non-interfacial chain was broken by it. Partner
residues did join candidate pockets, 132 of them across 18 chains, but they only tugged the centres of pockets the model already
favoured; they never created a candidate at the interface, because every candidate is seeded from the scored chain's own top
residues. Letting the partner seed candidates too made things worse, moving the nearest candidate 7.6 A further from the site.

So if your target binds its ligand in a cleft between subunits, treat the output as weak evidence, and note that the evidence
about how weak is itself thin: run each chain of the assembly separately and look at where the high-probability residues sit
relative to the interface. Do not expect the candidate pockets to span the interface, and do not expect pooling the chains
yourself to recover it.

## Options

| Option | Effect |
|---|---|
| `--siblings ligand-free` | default; averages over up to 8 other X-ray structures of the protein with no ligand on the chain |
| `--siblings all` | also uses structures with a bound ligand |
| `--siblings none` | input structure (and AlphaFold model) only |
| `--no-alphafold` | skip the AlphaFold DB model |
| `--uniprot ACC` | needed for a local file to find other structures; looked up automatically for `--pdb` |
| `--weights DIR` | a local copy of the weights dataset |
| `--device cpu` | force CPU |
| `--pockets N` | candidate pockets to report (default 3) |
| `--p2rank PATH` | P2Rank launcher (`p2rank_2.5.1/prank`); adds the open/closed call to each pocket |
| `--foldseek PATH` | Foldseek binary; otherwise taken from PATH or downloaded from mmseqs.com |

## How it works

1. **Input chain.** The first model and the chosen chain are parsed. Only standard amino acids (and selenomethionine) with a CA atom are kept.
2. **Structure inputs.** Each residue gets backbone dihedral angles and 34 persistent-homology features of the heavy atoms within 12 A.
   The residues form a graph with edges within 8 A, at most 32 neighbours each.
3. **Sequence inputs.** ESM2-3B embeddings enter the node features. ESM2-650M, ProtT5-XL and SaProt are added as frozen branches.
   SaProt also reads the Foldseek 3Di structure tokens of the input chain.
4. **Other conformations.** Other X-ray structures of the same UniProt accession (resolution 3.0 A or better) are searched on RCSB.
   The AlphaFold DB model is fetched too. A structure is used only if at least 80% of the input residues map onto identical residues.
   Mapped residues take that structure's coordinates and angles. Unmapped ones keep the input's, superposed. Up to 8 X-ray structures
   are picked, best resolution first, then for conformational spread.
5. **Ensemble.** Each of the 8 models scores every structure. Its probabilities are averaged over the structures, each counting once.
   The 8 models are then averaged.

The featuriser repeats the training-time code. It is checked against tensors saved during training (`verify_reference.py`).

## Accuracy

Final model with this structure-averaged inference. The released weights were retrained on CPU (Phase 324) and differ from the
paper's GPU run by seed noise only:

| Evaluation | Metric | Released weights | Paper (Phase 322e) |
|---|---|---|---|
| CryptoBench test, 182 chains | ROC-AUC / PR-AUC / MCC | 0.913 / 0.492 / 0.504 | 0.914 / 0.495 / 0.507 |
| CryptoBench test | mean per-protein ROC-AUC | 0.880 | 0.879 |
| 16 strictly cryptic test proteins | mean per-protein ROC-AUC | 0.681 | 0.658 |
| PocketMiner test set, 34 proteins | ROC-AUC | 0.948 | 0.953 |
| independent cryptic-site benchmark, 98 chains | ROC-AUC | 0.867 | 0.873 |
| 22 proteins released after training | mean per-protein ROC-AUC | 0.662 | 0.656 |

Truly cryptic sites, which leave no trace in the unbound structure, remain hard. Expect useful but noisy rankings there.

## Limits

- Chains need 30 to 1500 usable residues. Each chain is predicted alone, so other chains of a complex are ignored.
- Training rejected other structures with a ligand at the labelled pocket. The tool has no labels, so `ligand-free` rejects a structure
  with a ligand of 6 or more heavy atoms anywhere within 6 A of the chain.
- Without a UniProt accession, only the input structure is used. The validated numbers above include the other structures.
- The three frozen language models and Foldseek carry their own licences.

## Files

| File | Role |
|---|---|
| `predict.py` | command line |
| `crypticpocket/structure.py` | parsing, dihedrals, topology, graph, structure mapping |
| `crypticpocket/fetch.py` | RCSB, UniProt and AlphaFold DB downloads |
| `crypticpocket/embed.py` | language models and Foldseek 3Di tokens |
| `crypticpocket/model.py` | the network |
| `crypticpocket/pockets.py` | candidate pockets and the P2Rank open/closed call |
| `crypticpocket/pipeline.py` | end-to-end prediction and output files |
| `make_release.py`, `verify_reference.py` | developer steps: build the weights release, check against training |
