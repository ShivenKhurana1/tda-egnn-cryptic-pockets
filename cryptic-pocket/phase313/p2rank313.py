"""Phase 313: P2Rank 2.5.1 (default model) residue probabilities on the same apo structures as Phase 313c, as the comparator.
Structures are fetched from RCSB into <work>/pdb; P2Rank output goes to <work>/p2rank. Residues are matched by author residue number.
usage: python3 p2rank313.py <phase313b_manifest.json> <work_dir> <out.json>"""
import json, subprocess, sys, urllib.request
from pathlib import Path
import pandas as pd
CP = Path(__file__).resolve().parents[1]; PRANK = CP / "tools" / "p2rank_2.5.1" / "prank"
M = json.load(open(sys.argv[1])); W = Path(sys.argv[2]); (W / "pdb").mkdir(parents=True, exist_ok=True)
for m in M:
    p = W / "pdb" / f"{m['pdb_id']}.cif"
    if not p.exists(): p.write_bytes(__import__("gzip").decompress(urllib.request.urlopen(f"https://files.rcsb.org/download/{m['pdb_id']}.cif.gz", timeout=60).read()))
ds = W / "p313.ds"; ds.write_text("".join(f"pdb/{m['pdb_id']}.cif\n" for m in {m["pdb_id"]: m for m in M}.values()))
if not (W / "p2rank").exists():
    subprocess.run([str(PRANK), "predict", str(ds), "-o", str(W / "p2rank"), "-threads", "4"], check=True, cwd=W)
out = {}
for m in M:
    df = pd.read_csv(W / "p2rank" / f"{m['pdb_id']}.cif_residues.csv", skipinitialspace=True)
    df.columns = [c.strip() for c in df.columns]
    df = df[df["chain"].astype(str).str.strip() == m["chain"]]
    out[m["key"]] = {str(r).strip(): float(p) for r, p in zip(df["residue_label"], df["probability"])}
json.dump(out, open(sys.argv[3], "w")); print(f"P2Rank residue probabilities for {len(out)} chains -> {sys.argv[3]}")
