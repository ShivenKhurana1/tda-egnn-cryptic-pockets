#!/usr/bin/env python3
"""Phase 333 stage 2d: which of the new pairs are strictly cryptic?
Phase 325 established that the apo side of the benchmark's strict rule is reproducible (P2Rank per-residue pocket probability averaged
over the site residues separates cryptic from pre-formed at AUC 0.86) while the holo side is not. For these mined pairs the holo side is
satisfied by construction, because a real ligand is bound at the site in the holo entry, so the apo score is the only discriminator
needed. Scoring and threshold are taken unchanged from phase325/p2rank_sites.py and phase327/p327b_threshold.json (p2r 0.06255).
Also checks that the new set's site-size distribution matches CryptoBench's, which is the gate on whether the 4.5 A rule replicated.
usage: strict333.py <sites333.json> <struct_dir> <work_dir> <out.json>"""
import csv, gzip, json, subprocess, sys
from pathlib import Path
import numpy as np
SITES, SDIR, WORK, OUT = Path(sys.argv[1]), Path(sys.argv[2]), Path(sys.argv[3]), Path(sys.argv[4])
CP = Path("/Users/shivenkhurana/bioproj/cryptic-pocket")
PRANK = CP / "tools/p2rank_2.5.1/prank"
THR = json.load(open(CP / "phase327/p327b_threshold.json"))["p2r"]
STAGE = WORK / "stage"; POUT = WORK / "p2rank_out"
STAGE.mkdir(parents=True, exist_ok=True); POUT.mkdir(parents=True, exist_ok=True)

rows = json.load(open(SITES))
print(f"labelled pairs {len(rows)} | open/closed threshold p2r {THR:.5f}", flush=True)
apos = sorted({r["apo"] for r in rows})
for a in apos:
    t = STAGE / f"{a}.cif"
    if not t.exists():
        src = SDIR / f"{a}.cif.gz"
        if src.exists(): t.write_bytes(gzip.open(src).read())
todo = [a for a in apos if (STAGE / f"{a}.cif").exists() and not (POUT / f"{a}.cif_residues.csv").exists()]
print(f"apo structures {len(apos)} staged, {len(todo)} to run through P2Rank", flush=True)
if todo:
    ds = WORK / "todo.ds"
    # P2Rank resolves dataset entries relative to the .ds file, so paths must be absolute
    ds.write_text("HEADER: protein\n" + "".join(f"{(STAGE / (a + '.cif')).resolve()}\n" for a in todo))
    subprocess.run([str(PRANK), "predict", str(ds), "-o", str(POUT), "-threads", "8", "-visualizations", "0"],
                   check=True, stdout=subprocess.DEVNULL)
    print("  P2Rank done", flush=True)

def residues(pid, chain):
    f = POUT / f"{pid}.cif_residues.csv"
    if not f.exists(): return None
    R = {}
    for r in csv.DictReader(open(f), skipinitialspace=True):
        r = {k.strip(): v.strip() for k, v in r.items()}
        if r.get("chain") == chain: R[r["residue_label"]] = (float(r["probability"]), int(r["pocket"]))
    return R

out, nomatch = [], 0
for r in rows:
    R = residues(r["apo"], r["apo_chain"])
    if not R: nomatch += 1; continue
    hit = [R[str(s)] for s in r["site_residues"] if str(s) in R]
    if not hit: nomatch += 1; continue
    mean_p = float(np.mean([h[0] for h in hit]))
    rec = dict(r); rec.update(apo_mean_p=round(mean_p, 6),
                              apo_frac_pocket=round(float(np.mean([h[1] > 0 for h in hit])), 4),
                              n_found=len(hit), strict_cryptic=bool(mean_p < THR))
    out.append(rec)
print(f"scored {len(out)} pairs ({nomatch} without a usable P2Rank match)", flush=True)
strict = [r for r in out if r["strict_cryptic"]]
print(f"\n   STRICTLY CRYPTIC (apo site mean p2rank < {THR:.5f}): {len(strict)} of {len(out)} ({len(strict)/max(len(out),1):.1%})", flush=True)

# replication check: site size against CryptoBench's own main-site selections
ds = json.load(open(CP / "phase276/cryptobench_dataset.json"))
cb = [len([s for s in e["apo_pocket_selection"] if s.startswith(e["apo_chain"] + "_")])
      for v in ds.values() for e in v if e.get("is_main_holo_structure")]
cb = [n for n in cb if n >= 3]
new = [r["n_site_residues"] for r in out]
def q(x): return f"median {np.median(x):.0f}, IQR {np.percentile(x,25):.0f}-{np.percentile(x,75):.0f}"
print(f"\n   site size, CryptoBench main sites (n={len(cb)}): {q(cb)}", flush=True)
print(f"   site size, new mined pairs  (n={len(new)}): {q(new)}", flush=True)
print(f"   apo site mean p2rank: all pairs median {np.median([r['apo_mean_p'] for r in out]):.4f}; "
      f"strict subset median {np.median([r['apo_mean_p'] for r in strict]) if strict else float('nan'):.4f}", flush=True)
print(f"   chain length median {np.median([r['apo_len'] for r in out]):.0f} | "
      f"holo release dates {min(r['holo_date'] for r in out)} to {max(r['holo_date'] for r in out)}", flush=True)
json.dump(out, open(OUT, "w"), indent=1)
json.dump(strict, open(str(OUT).replace(".json", "_strict.json"), "w"), indent=1)
print(f"\n-> {OUT} and {str(OUT).replace('.json','_strict.json')}", flush=True)
