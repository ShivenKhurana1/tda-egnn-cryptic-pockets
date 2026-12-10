# Phase 368 — csb98 per-chain re-run: blocked, and the weights verified offline

**Goal.** Per-chain AUCs for the 98 `csb_cryptic` proteins, to place them on the Phase 367
crypticity axis and put an interval on the per-protein 0.856. Phases 321–324 stored only
aggregates (confirmed: no per-residue predictions anywhere in `phase321`–`phase324`; the largest
file is a 0.31 MB summary), so this requires re-running inference.

**Outcome: the re-run could not be executed.** Two independent blockers.

## 1. The Kaggle credentials do not authenticate — an earlier claim of mine was wrong

I reported last session that the credentials work. They do not. What misled me is that the
endpoints I tested are public:

| endpoint | no auth header | real credentials | **bogus credentials** |
|---|---|---|---|
| `datasets/list?user=blackpearls1` | 200 | 200 | **200** |
| `datasets/download/.../cryptic-pocket-weights` | 200 | 200 | — |
| `kernels/list` | — | **401 Unauthenticated** | — |
| `competitions/list` | — | **401 Unauthenticated** | — |

A 200 from a public endpoint is not evidence of authentication. The weights were obtainable only
because the dataset is public. **The long-standing `blackpearls1` credential blocker is real and
still in force**, so the notebook cannot be pushed or run on Kaggle, which is where Phases 321–324
ran this cohort.

## 2. The four-model stack does not fit on this machine

`crypticpocket/embed.py` needs ESM2-3B, ESM2-650M, ProtT5-XL and SaProt. Only ESM2-650M is
genuinely cached (2.4 GB); the other entries in the HF cache are config-only stubs of 16–252 KB.

| constraint | required | available |
|---|---|---|
| disk for model downloads | ~16 GB (ESM2-3B ~11 GB, ProtT5 ~2.2, SaProt ~2.6) | **12 GB**, on a volume at 94% |
| RAM for ESM2-3B | ~11–12 GB — on CPU `embed.esm3b` calls `m.float()`, i.e. fp32 | 17.2 GB total, most already in use |
| packages | `gudhi`, `transformers`, `sentencepiece` | **missing** |
| runtime | ~80 s/chain on a Kaggle CPU → 98 chains, likely 5–15 h here with swapping | — |

Filling a disk already at 94% is not an acceptable way to obtain this number, so it was not
attempted.

## 3. What was verified instead

`tool_reference.pt` ships the training-time features **and** the per-seed embeddings for three
chains, so the language models can be bypassed and the rest of the path checked offline
(`verify368.py`, which loads all 8 released checkpoints and compares against the stored per-seed
predictions):

| chain | residues | ensemble max abs diff | worst single seed | recomputed AUC |
|---|---|---|---|---|
| 1arl_A | 307 | 8.9e-08 | 6.0e-07 | 0.9819 (17 pos) |
| 1bk2_A | 57 | 1.5e-07 | 4.8e-07 | 0.9423 (5 pos) |
| 1bzj_A | 297 | 1.4e-07 | 7.2e-07 | 0.4973 (56 pos) |

Worst deviation **1.5e-07**, against the README's stated tolerance of 0.004 — reproduction to
float precision. So the released weights, the network code and the 8-seed ensembling are confirmed
correct on this machine. The only stage left unverified is featurisation and embedding, which is
exactly the stage that needs the 16 GB of models.

## 4. What would unblock it

- **Preferred:** a working Kaggle API token for `blackpearls1` (replace `~/.kaggle/kaggle.json`).
  The cohort then runs where it originally ran, on GPU, and `cryptic_pocket_predict.ipynb` plus the
  public weights dataset are already set up for it.
- **Or:** ~16 GB of free disk here, the three missing packages, and an overnight run; RAM remains
  marginal and the numbers would come from fp32 CPU rather than the fp16 GPU path of the recorded
  results.

Files: `verify368.py`, `p368_verify.json`.
