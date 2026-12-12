#!/usr/bin/env python3
"""Phase 327 data: one record per chain with the deployed 8-seed probabilities, site labels, residue heavy-atom centroids and atoms,
and the P2Rank apo pockets. Groups and labels exactly as Phase 326 (strict = 16 CryptoBench test + 98 benchmark cryptic chains;
test other = the remaining test chains, main-site labels; cv = held-out Phase 322b predictions, main-site labels).
usage: records327.py <phase322e_all_preds.pt> <phase322b_cv_preds.pt> <out.pkl>"""
import csv, json, pickle, sys, warnings
from pathlib import Path
import numpy as np, torch
CP = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(CP.parent / "tool"))
from crypticpocket.structure import chain_parse  # noqa: E402
warnings.filterwarnings("ignore")
E = torch.load(sys.argv[1], map_location="cpu", weights_only=False)["stack3"]["seeds"]
V = torch.load(sys.argv[2], map_location="cpu", weights_only=False)["preds"]["stack3"]
LAB = json.load(open(CP / "phase276/phase276a_crypticity_labels.json")); D = json.load(open(CP / "phase276/cryptobench_dataset.json"))
sys.path.insert(0, str(CP / "phase377"))
from homflags import load_flags, make_lookup, describe  # noqa: E402
# The benchmark chains' `clean` field used to come from phase277c_homology.json, whose csb_leak was screened
# against 7,339 pool chains when the shipped checkpoints trained on 7,004 (Phase 374). homflags merges the
# corrected flag files and raises on a chain it has no flag for, rather than defaulting it to leaked.
HOM = load_flags(); describe(HOM)
csb_leaked = make_lookup(HOM["csb_leak"], label="csb_leak")


def dep(v): return np.concatenate([v["p"][None]] + [np.asarray(v[f], np.float32) for f in ("ps", "pa") if f in v and len(v[f])]).mean(0)


def p2rank(path_csv, chain):
    R = {}
    for r in csv.DictReader(open(path_csv), skipinitialspace=True):
        r = {k.strip(): v.strip() for k, v in r.items()}
        if r["chain"] == chain: R[r["residue_label"]] = (float(r["probability"]), int(r["pocket"]))
    return R


def rec(group, key, p, y, cif, chain, p2csv, **extra):
    c = chain_parse(cif, chain); ids = [f"{i['resnum']}{i['icode']}" for i in c["ids"]]
    if y is None or len(ids) != len(y) or not 0 < y.sum() < len(y): return None
    R = p2rank(p2csv, chain)
    return dict(group=group, key=key, p=np.asarray(p, np.float32), y=np.asarray(y, bool), per=c["per"],
                cen=np.stack([a.mean(0) for a in c["per"]]).astype(np.float32), ca=c["ca"],
                p2r=np.array([R.get(i, (0.0, 0))[0] for i in ids], np.float32), p2k=np.array([R.get(i, (0.0, 0))[1] for i in ids]), **extra)


rows = []
for k in sorted(E[0]["test"]):
    p = np.mean([dep(E[s]["test"][k]) for s in E], 0); y = E[0]["test"][k]["y_main"].astype(int); key = f"{k[0]}_{k[1]}"
    lab = LAB.get(key, {}).get("label")
    r = rec("strict" if lab == "cryptic" else "test other", key, p, y, CP / f"phase325/stage/{k[0]}.cif", k[1],
            CP / f"phase325/p2rank_out/{k[0]}.cif_residues.csv", label=lab, source="CryptoBench test", clean=None)
    if r: rows.append(r)
for k in sorted(E[0]["csb_cryptic"]):
    p = np.mean([dep(E[s]["csb_cryptic"][k]) for s in E], 0); y = E[0]["csb_cryptic"][k]["y"].astype(int)
    r = rec("strict", f"{k[0]}_{k[1]}", p, y, CP / f"phase326/stage/{k[0].lower()}.cif", k[1], CP / f"phase326/p2rank_out/{k[0].lower()}.cif_residues.csv",
            label="cryptic", source="benchmark set", clean=not csb_leaked(f"{k[0]}_{k[1]}"))
    if r: rows.append(r)
for k in sorted(V[0]):
    pdb, ch = k; e = next(x for x in D[pdb] if x["is_main_holo_structure"] and x["apo_chain"] == ch)
    sel = {s.split("_", 1)[1] for s in e["apo_pocket_selection"] if s.split("_", 1)[0] == ch}
    c = chain_parse(CP / f"phase325/stage/{pdb}.cif", ch); y = np.array([f"{i['resnum']}{i['icode']}" in sel for i in c["ids"]], int)
    if len(y) != len(V[0][k]["y"]): continue
    p = np.mean([np.concatenate([V[s][k]["p"][None], V[s][k]["ps"].astype(np.float32), V[s][k]["pa"].astype(np.float32)]).mean(0) for s in range(8)], 0)
    r = rec("cv", f"{pdb}_{ch}", p, y, CP / f"phase325/stage/{pdb}.cif", ch, CP / f"phase325/p2rank_out/{pdb}.cif_residues.csv",
            label=None, source="CV", clean=None)
    if r: rows.append(r)
pickle.dump(rows, open(sys.argv[3], "wb"))
print("records", {g: sum(r["group"] == g for r in rows) for g in ("strict", "test other", "cv")})
csb_leaked.report()
print("benchmark cryptic clean:", sum(1 for r in rows if r.get("source") == "benchmark set" and r["clean"]),
      "of", sum(1 for r in rows if r.get("source") == "benchmark set"))
