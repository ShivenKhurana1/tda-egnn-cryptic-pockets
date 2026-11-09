#!/usr/bin/env python3
"""Phase 325a: P2Rank 2.5.1 on the apo structure and on the main holo structure of every CryptoBench chain the model uses (760 CV + 182
test). Writes, per chain, P2Rank's per-residue pocket probability averaged over the labelled site residues in apo (apo_pocket_selection
on the apo chain) and in holo (holo_pocket_selection on the holo chain), plus the fraction of site residues inside any P2Rank pocket.
These are the inputs of the strict-crypticity relabelling (calibrate325.py). P2Rank runs on the whole deposited entry with its default
model; it ignores hetero groups, so the holo run sees the protein without its ligand.
usage: p2rank_sites.py <out.json>"""
import csv, gzip, json, shutil, subprocess, sys, urllib.request
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import torch
CP = Path(__file__).resolve().parents[1]; HERE = Path(__file__).resolve().parent
RAW = HERE / "raw"; RAW.mkdir(exist_ok=True); OUT = HERE / "p2rank_out"
PRANK = CP / "tools/p2rank_2.5.1/prank"
d = json.load(open(CP / "phase276/cryptobench_dataset.json"))
cv = torch.load("/tmp/p306_out/phase306_cv_preds.pt", map_location="cpu", weights_only=False)["preds"]["stack3"][0]
test = torch.load("/tmp/p322e_out/phase322e_all_preds.pt", map_location="cpu", weights_only=False)["stack3"]["seeds"][0]["test"]
keys = [("cv", p, c) for p, c in sorted(cv)] + [("test", p, c) for p, c in sorted(test)]
ent = {}
for split, p, c in keys:
    e = [x for x in d[p] if x["is_main_holo_structure"] and x["apo_chain"] == c]
    assert len(e) == 1, (p, c, len(e)); ent[(p, c)] = e[0]
print("chains", len(keys), {s: sum(k[0] == s for k in keys) for s in ("cv", "test")})


def local(pid):
    for f in (RAW / f"{pid}.cif.gz", CP / f"phase283/raw/{pid}.cif.gz", CP / f"ensemble/raw/{pid}.cif.gz", CP / f"phase167_holo/{pid}.cif",
              CP / f"phase167_apo/{pid}.cif", CP / f"phase292/raw/{pid}.cif.gz"):
        if f.exists(): return f


def fetch(pid):
    if local(pid): return
    with urllib.request.urlopen(f"https://files.rcsb.org/download/{pid}.cif.gz", timeout=60) as r: (RAW / f"{pid}.cif.gz").write_bytes(r.read())


ids = sorted({p for _, p, _ in keys} | {e["holo_pdb_id"] for e in ent.values()})
with ThreadPoolExecutor(8) as ex: list(ex.map(fetch, ids))
miss = [i for i in ids if not local(i)]; print("structures", len(ids), "missing", miss)
# P2Rank wants plain files with distinct names; stage them as <id>.cif
STAGE = HERE / "stage"; STAGE.mkdir(exist_ok=True)
for i in ids:
    f = local(i); t = STAGE / f"{i}.cif"
    if not t.exists():
        t.write_bytes(gzip.open(f).read() if f.suffix == ".gz" else f.read_bytes())
todo = [i for i in ids if not (OUT / f"{i}.cif_residues.csv").exists()]
if todo:
    ds = HERE / "todo.ds"; ds.write_text("HEADER: protein\n" + "".join(f"{STAGE / i}.cif\n" for i in todo))
    subprocess.run([str(PRANK), "predict", str(ds), "-o", str(OUT), "-threads", "8", "-visualizations", "0"], check=True,
                   stdout=subprocess.DEVNULL)


def residues(pid, chain):
    R = {}
    for r in csv.DictReader(open(OUT / f"{pid}.cif_residues.csv"), skipinitialspace=True):
        r = {k.strip(): v.strip() for k, v in r.items()}
        if r["chain"] == chain: R[r["residue_label"]] = (float(r["probability"]), int(r["pocket"]))
    return R


def site_score(pid, chain, sel):
    R = residues(pid, chain); site = [s.split("_", 1)[1] for s in sel if s.split("_", 1)[0] == chain]
    hit = [R[s] for s in site if s in R]
    if not hit: return None
    return dict(mean_p=sum(h[0] for h in hit) / len(hit), frac_pocket=sum(h[1] > 0 for h in hit) / len(hit), n_site=len(site), n_found=len(hit))


res = {}
for split, p, c in keys:
    e = ent[(p, c)]
    res[f"{p}_{c}"] = dict(split=split, uniprot=e["uniprot_id"], holo=f"{e['holo_pdb_id']}_{e['holo_chain']}", prmsd=e["pRMSD"],
                           apo=site_score(p, c, e["apo_pocket_selection"]), holo_site=site_score(e["holo_pdb_id"], e["holo_chain"], e["holo_pocket_selection"]))
json.dump(res, open(sys.argv[1], "w"), indent=1)
print("scored", sum(v["apo"] is not None and v["holo_site"] is not None for v in res.values()), "of", len(res))
