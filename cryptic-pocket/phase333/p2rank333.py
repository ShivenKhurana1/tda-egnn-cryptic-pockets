"""Phase 333 stage 3 comparator: P2Rank 2.5.1 (default model) per-residue probabilities on the 65 prospective apo structures, in the
format analyze313.py reads (key -> {author residue number as string: probability}). The runs already exist: the stage 2 strict screen
(strict333.py) ran P2Rank on every candidate apo entry, so this only extracts and re-keys them. Fixed before any model output, as
prereg333.md requires. Falls back to running P2Rank itself for any apo entry missing from the output directory.
usage: p2rank333.py <final333_strict.json> <p2rank_out_dir> <out.json> [stage_dir]"""
import csv, json, subprocess, sys
from pathlib import Path
CP = Path(__file__).resolve().parents[1]; PRANK = CP / "tools" / "p2rank_2.5.1" / "prank"
M = json.load(open(sys.argv[1])); POUT = Path(sys.argv[2]); OUT = Path(sys.argv[3])
STAGE = Path(sys.argv[4]) if len(sys.argv) > 4 else POUT.parent / "stage"
missing = sorted({m["apo"] for m in M if not (POUT / f"{m['apo']}.cif_residues.csv").exists()})
if missing:
    print(f"P2Rank output missing for {len(missing)} entries, running them: {missing}")
    for a in missing: assert (STAGE / f"{a}.cif").exists(), f"no staged structure for {a}"
    ds = POUT.parent / "p333c.ds"
    # P2Rank resolves dataset entries relative to the .ds file, so the paths must be absolute
    ds.write_text("HEADER: protein\n" + "".join(f"{(STAGE / (a + '.cif')).resolve()}\n" for a in missing))
    subprocess.run([str(PRANK), "predict", str(ds), "-o", str(POUT), "-threads", "4", "-visualizations", "0"], check=True)
out, cov = {}, []
for m in M:
    key = f"{m['apo']}_{m['apo_chain']}"; probs = {}
    with open(POUT / f"{m['apo']}.cif_residues.csv") as h:
        for row in csv.DictReader(h, skipinitialspace=True):
            row = {k.strip(): (v or "").strip() for k, v in row.items()}
            if row["chain"] == m["apo_chain"]: probs[row["residue_label"]] = float(row["probability"])
    assert probs, key
    out[key] = probs
    cov.append(sum(str(r) in probs for r in m["site_residues"]) / len(m["site_residues"]))
json.dump(out, open(OUT, "w"))
n = len(cov)
print(f"P2Rank residue probabilities for {len(out)} chains -> {OUT}")
print(f"site-residue coverage: mean {sum(cov)/n:.3f}, min {min(cov):.3f}, chains fully covered {sum(c == 1.0 for c in cov)}/{n}")
