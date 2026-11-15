#!/usr/bin/env python3
"""Phase 336d: the Phase 306 deployment-matched CV instrument with the mined cryptic chains added to the training pool.

Derived from build_nb322b.py, the instrument every recent phase is measured on, so training semantics are Phase 306's
exactly (stack3, Phase 266b checkpoints, 8 seeds by 4 folds, up to 40 epochs with inner early stopping on a random 8% of the
training pool, patience 8, best inner pooled-PR state kept) and held-out prediction is the deployed combination: apo plus
Phase 321a ligand-free PDB siblings plus the Phase 322a AlphaFold model. That is what Phases 327, 331, 334 and 335 scored, so
success@3 here is comparable to their numbers and to the stored baseline of 0.704.

Four changes, all of them pre-registered in prereg336.md:
 (a) the mined chains (Phase 336c graphs, Phase 336c2 frozen branches) are loaded as EXP_ALL and the primary supply EXP_PRIMARY;
 (b) the training pool of every fold becomes the three held-in CryptoBench folds PLUS the arm's extra chains;
 (c) the arms become base and expand, with stack3's dims fixed, rather than Phase 306's instrument-validation arms;
 (d) attributes stack3 never reads (Ankh, holo-state, hotspot, y_main) are deleted from every chain, because a PyG batch
     mixing CryptoBench chains with mined chains needs one key set, and dropping them also frees memory for the larger pool.
The held-out set is untouched: fold f of the 760 CryptoBench CV chains, predicted exactly as Phase 306 predicts it.
Output phase336d_cv_preds.pt. usage: build_nb336d.py <output_root>"""
import json, subprocess, sys, tempfile
from pathlib import Path

ROOT_OUT = Path(sys.argv[1]).resolve()
SLUG = "336d"
HERE = Path(__file__).resolve().parent

tmp = Path(tempfile.mkdtemp())
subprocess.run([sys.executable, str(HERE.parent / "phase322" / "build_nb322b.py"), str(tmp)], check=True, capture_output=True)
nb = json.load(open(tmp / "322b" / "phase322b_afdb_cv.ipynb"))
meta = json.load(open(tmp / "322b" / "kernel-metadata.json"))
cells = nb["cells"]


def src(i):
    return cells[i]["source"] if isinstance(cells[i]["source"], str) else "".join(cells[i]["source"])


def find(key):
    return next(i for i in range(len(cells)) if key in src(i))


def rep(s, old, new):
    assert s.count(old) == 1, (old, s.count(old))
    return s.replace(old, new)


cells[0]["source"] = ("# Phase 336d - the Phase 322b CV instrument with Phase 336's mined cryptic chains in the training pool\n\n"
                      "Arms `base` (three held-in CryptoBench folds) and `expand` (plus the 213 primary mined chains). Held-out "
                      "set, folds, fit semantics, seeds, checkpoints and the deployed apo + sibling + AlphaFold prediction are unchanged, so "
                      "the two arms differ in "
                      "exactly one variable. The mined chains are homology-clean at 30% identity against all 760 CV chains and "
                      "against every evaluation set, so they leak nothing into the held-out folds.\n")

EXTRA_CELL = r'''
# ---- Phase 336 mined cryptic chains: graphs, frozen branches, and the pre-registered supply definitions ----
mb = torch.load(locate("phase336c_graphs.pt"), map_location="cpu", weights_only=False)
EM = torch.load(locate("phase336c2_emb.pt"), map_location="cpu", weights_only=False)
JE = {k: j for j, k in enumerate(EM["keys"])}
ENT = {f"{e['apo']}_{e['apo_chain']}": e for e in mb["entries"]}
EXP_ALL = []
for d in mb["dataset"]:
    k = f"{d.pdb_id}_{d.chain_id}"
    if k not in JE: continue                     # dropped by the Phase 336c2 sequence check
    j = JE[k]
    d.plm_emb, d.plm2_emb, d.plm4_emb = EM["plm_emb"][j], EM["plm2_emb"][j], EM["plm4_emb"][j]
    assert d.plm_emb.shape == (d.num_nodes, 1280) and d.plm2_emb.shape == (d.num_nodes, 1024) \
        and d.plm4_emb.shape == (d.num_nodes, 1280)
    assert d.x.size(1) == N_PRE + SIDE_DIM, (d.x.shape, N_PRE, SIDE_DIM)
    e = ENT[k]
    d.fold, d.split = -1, "extra"
    d.flagged, d.n_site = bool(e["ambiguous_ligand"]), int(e["n_site_residues"])
    EXP_ALL.append(d)
# PRIMARY supply, supply336.py: unflagged ligand and at least 8 site residues (CryptoBench's own 25th percentile).
EXP_PRIMARY = [d for d in EXP_ALL if not d.flagged and d.n_site >= 8]
print(f"mined chains with features {len(EXP_ALL)} of {len(mb['dataset'])}; primary supply {len(EXP_PRIMARY)}")
assert len(EXP_PRIMARY) >= 180, len(EXP_PRIMARY)

# A PyG batch mixing CryptoBench chains with mined chains needs one key set. Keys stack3 actually reads are required on both
# sides and never dropped; everything else that only one side carries, or that belongs to an arm stack3 does not use, goes.
# Only CV and the mined chains ever enter a batch here, and only they are aligned: `fold` is set on CV chains alone, so the
# held-out test and val chains would not match and do not need to.
ESSENTIAL = {"x", "pos", "edge_index", "edge_attr", "y", "true_center", "num_nodes", "plm_emb", "plm2_emb", "plm4_emb",
             "fold", "pdb_id", "chain_id"}
BATCHED = list(CV) + EXP_ALL
kc, ke = set(CV[0].to_dict()), set(EXP_ALL[0].to_dict())
assert ESSENTIAL <= kc and ESSENTIAL <= ke, (ESSENTIAL - kc, ESSENTIAL - ke)
UNUSED = {"plm3_emb", "plm5_emb", "h3di", "hmask", "hot", "a3di", "y_main", "sa_seq", "hsa_seq"}
DROP = ((kc ^ ke) | (UNUSED & (kc | ke))) - ESSENTIAL
print("dropping", sorted(DROP))
for d in BATCHED:
    for a in DROP:
        if a in d: delattr(d, a)
ks = {tuple(sorted(d.to_dict())) for d in BATCHED}
assert len(ks) == 1, [sorted(set(a) ^ set(next(iter(ks)))) for a in ks]
print("one key set across CryptoBench and mined chains:", sorted(next(iter(ks))))
for nm, pool in (("CV 760", CV), ("mined primary", EXP_PRIMARY), ("mined all", EXP_ALL)):
    nres = sum(d.num_nodes for d in pool); npos = sum(int(d.y.sum()) for d in pool)
    print(f"  {nm:<14} {len(pool):4d} chains | {nres:7,} residues | {npos:6,} positives ({100*npos/max(nres,1):.2f}%)")
'''

cells.insert(find("Cell 8 - Arms"), {"cell_type": "markdown", "metadata": {},
                                     "source": "## Cell 7b - Phase 336 mined cryptic chains and the supply definitions"})
cells.insert(find("Cell 7b - Phase 336") + 1,
             {"cell_type": "code", "execution_count": None, "metadata": {}, "outputs": [], "source": EXTRA_CELL.strip("\n")})

# biopython 1.84 has no wheel on Kaggle's Python 3.13 image (Phase 333a hit this); 1.85 does. sentencepiece stays unpinned
# and is only installed if the image lacks it, because pinning it aborted the Phase 336c2 install line.
i = find("pip install -q torch-geometric")
cells[i]["source"] = rep(src(i), "!pip install -q torch-geometric==2.6.1 biopython==1.84 sentencepiece",
                         '!pip install -q torch-geometric==2.6.1 biopython==1.85\n'
                         '!python -c "import sentencepiece" 2>/dev/null || pip install -q sentencepiece')

i = find("KEEP_SIDE = list(range(TOPO_DIM))")
t = src(i)
t = rep(t, "for d in dataset: d.x[:, N_PRE:] = d.x[:, N_PRE:] * m_",
        "for d in BATCHED: d.x[:, N_PRE:] = d.x[:, N_PRE:] * m_")
# prereg336.md: base and expand only. expand_all (all 493 mined chains) runs later and only if expand moves.
t = rep(t, 'ARMS = [("stack3", S3, {}, "pretrain266_full_seed{seed}.pt")]',
        'ARMS = [("base", S3, {}, "pretrain266_full_seed{seed}.pt", []),\n'
        '        ("expand", S3, {}, "pretrain266_full_seed{seed}.pt", EXP_PRIMARY)]')
t = rep(t, "for name, dims, flags, ckf in ARMS:", "for name, dims, flags, ckf, extra in ARMS:")
t = rep(t, "            pool = [d for d in CV if d.fold != f]\n",
        "            pool = [d for d in CV if d.fold != f] + extra\n")
t = rep(t, 'WORK / "phase322b_cv_preds.pt"', 'WORK / "phase336d_cv_preds.pt"')
t = rep(t, 'ck = locate(ckf.format(seed=seed)); preds = {}',
        'ck = locate(ckf.format(seed=seed)); preds = {}\n'
        '        if seed == 0: print(f"  [{name}] training pool per fold about {len(CV)*3//4 + len(extra)} chains", flush=True)')
cells[i]["source"] = t

d = ROOT_OUT / SLUG
d.mkdir(parents=True, exist_ok=True)
o = d / "phase336d_expanded_cv.ipynb"
o.write_text(json.dumps(nb, indent=1) + "\n")
meta.update(id="blackpearls1/phase336d-expanded-cv", title="Phase336d Expanded Cv", code_file=o.name,
            kernel_sources=meta["kernel_sources"] + ["blackpearls1/phase336c-expansion-featurize",
                                                     "blackpearls1/phase336c2-frozen-emb"])
(d / "kernel-metadata.json").write_text(json.dumps(meta, indent=2) + "\n")
print("wrote", o)
