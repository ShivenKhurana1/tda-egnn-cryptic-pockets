# Cryptic pocket prediction tool

Predicts which residues of a protein chain line a cryptic pocket: a binding site that is closed or absent in the unbound
structure and opens when a ligand binds. It runs the final model of this project (an 8-model TDA-EGNN ensemble) on any protein chain
of 30 to 1500 residues and returns a probability and a rank for every residue.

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

For `--pdb 1ALB --chain A` the tool writes three files to `cryptic_pocket_out/`:

| File | Contents |
|---|---|
| `1alb_A_residues.csv` | every residue: number, insertion code, name, `probability`, `probability_input_only`, `rank`, `pocket` |
| `1alb_A_summary.json` | structures averaged over, top 20 residues, predicted pocket centre, threshold |
| `1alb_A_pocket.pdb` | the chain with probability x 100 in the B-factor column |

`pocket` is 1 when the probability reaches the threshold of 0.74. That threshold maximised the Matthews correlation on the
validation proteins. The raw probabilities are overconfident: the expected calibration error on test is 0.16. Read them as a ranking.
The top-ranked residues are the useful output. In PyMOL, `spectrum b, blue_red` colours the structure by probability.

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
| `crypticpocket/pipeline.py` | end-to-end prediction and output files |
| `make_release.py`, `verify_reference.py` | developer steps: build the weights release, check against training |
