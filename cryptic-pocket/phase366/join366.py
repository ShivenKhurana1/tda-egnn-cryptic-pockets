"""Phase 366e: what fraction of our TRAINING data is actually cryptic?

The question was going to need ~1,770 structure downloads and a reimplementation of an unpublished
voxel method. It does not: the benchmark repo ships cryptic_benchmark.json, 2,401 screened apo/holo
pairs with apo_voxels, holo_voxels, site_residues and labels already computed -- 99 cryptic, against
the 17 in the test-split relabelling. Joining it to CryptoBench's folds by UniProt accession answers
the root-cause question with no downloads at all.

Gate, written before the numbers were seen: the join must reproduce the known test-split labels. If
the 17 known cryptic test chains do not come back cryptic through the accession join, the join is
not trustworthy and the training fraction is not reported.

usage: python3 -I join366.py
"""
import json, collections
from pathlib import Path

HERE = Path(__file__).resolve().parent
CP = HERE.parent
B = json.load(open(CP / "phase276/cryptic_benchmark.json"))
D = json.load(open(CP / "cryptobench_dataset.json"))
F = json.load(open(CP / "phase276/cryptobench_folds.json"))
L = json.load(open(CP / "phase276/phase276a_crypticity_labels.json"))

print(f"benchmark pairs: {len(B)}")
print("  labels:", dict(collections.Counter(r["label"] for r in B)))
print("  waves :", dict(collections.Counter(r["wave"] for r in B)))
print(f"  distinct accessions: {len({r['accession'] for r in B})}")

# a protein counts as cryptic if ANY of its screened pairs is cryptic (the rule the repo's own
# '71/99 cryptic proteins' count implies: it counts proteins, not pairs)
by_acc = collections.defaultdict(list)
for r in B:
    by_acc[r["accession"]].append(r)
acc_label = {}
for a, rs in by_acc.items():
    labs = {r["label"] for r in rs}
    acc_label[a] = "cryptic" if "cryptic" in labs else ("preformed" if "preformed" in labs else "neither")
print(f"  distinct proteins: {len(acc_label)}  ->",
      dict(collections.Counter(acc_label.values())))

# CryptoBench fold -> accession
def fold_acc(pdbs):
    out = {}
    for pdb in pdbs:
        for e in D.get(pdb, []):
            if e.get("is_main_holo_structure"):
                out[f"{pdb}_{e['apo_chain']}"] = e["uniprot_id"]
    return out

train_pdbs = set()
for k in ("train-0", "train-1", "train-2", "train-3"):
    train_pdbs |= set(F[k])
TR, TE = fold_acc(sorted(train_pdbs)), fold_acc(F["test"])

# ---- gate: does the accession join reproduce the test-split relabelling? ----
known = {k: v["label"] for k, v in L.items() if v["label"] is not None}
agree = dis = unseen = 0
conf = collections.Counter()
for k, lab in known.items():
    a = TE.get(k)
    j = acc_label.get(a)
    if j is None:
        unseen += 1; continue
    conf[(lab, j)] += 1
    agree += (lab == j); dis += (lab != j)
cov = agree + dis
print(f"\n--- gate: accession join vs the test-split voxel labels ---")
print(f"known-labelled test chains: {len(known)}  covered by the join: {cov}  not in benchmark: {unseen}")
if cov:
    print(f"agreement: {agree}/{cov} = {agree/cov*100:.1f}%")
    for (a, b), n in sorted(conf.items()):
        print(f"   test says {a:10s} -> join says {b:10s} : {n}")
kc = [k for k, v in known.items() if v == "cryptic"]
kc_j = [acc_label.get(TE.get(k)) for k in kc]
rec = sum(1 for x in kc_j if x == "cryptic")
print(f"of the {len(kc)} known cryptic test chains, the join recovers {rec} as cryptic "
      f"({sum(1 for x in kc_j if x is None)} absent from the benchmark)")

GATE = cov >= 20 and agree / max(cov, 1) >= 0.80
print(f"\nGATE {'PASSED' if GATE else 'FAILED'} (needs >=20 covered and >=80% agreement)")

out = dict(n_pairs=len(B), pair_labels=dict(collections.Counter(r["label"] for r in B)),
           n_proteins=len(acc_label),
           protein_labels=dict(collections.Counter(acc_label.values())),
           gate=dict(covered=cov, agree=agree, passed=bool(GATE),
                     cryptic_recovered=rec, cryptic_known=len(kc)))

print(f"\n--- coverage of CryptoBench by this benchmark ---")
for nm, M in (("train", TR), ("test", TE)):
    accs = {k: M[k] for k in M}
    seen = {k: acc_label[a] for k, a in accs.items() if a in acc_label}
    c = collections.Counter(seen.values())
    print(f"{nm:5s}: {len(M):4d} chains, {len({v for v in M.values()}):4d} accessions, "
          f"{len(seen):4d} chains covered ({len(seen)/len(M)*100:.1f}%) -> "
          f"cryptic {c['cryptic']}, preformed {c['preformed']}, neither {c['neither']}")
    if len(seen):
        print(f"       cryptic share of COVERED {nm} chains: {c['cryptic']/len(seen)*100:.1f}%")
    out[nm] = dict(chains=len(M), covered=len(seen), counts=dict(c))

# how many cryptic pairs sit on structures we already have predictions for
te_pdbch = {(k.split("_")[0].upper(), k.split("_")[1]) for k in TE}
cr_pairs = [r for r in B if r["label"] == "cryptic"]
on_test = [r for r in cr_pairs if (r["apo"].upper(), r["apo_chain"]) in te_pdbch]
print(f"\ncryptic pairs in the benchmark: {len(cr_pairs)}  "
      f"on an apo chain already in CryptoBench test: {len(on_test)}")
print(f"distinct cryptic proteins: {sum(1 for v in acc_label.values() if v=='cryptic')}")
out["cryptic_pairs"] = dict(total=len(cr_pairs), on_cryptobench_test=len(on_test))
json.dump(out, open(HERE / "p366_join.json", "w"), indent=1, default=float)
print("\nwrote p366_join.json")
