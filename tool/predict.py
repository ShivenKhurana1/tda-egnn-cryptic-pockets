#!/usr/bin/env python3
"""ECLIPSE: predict cryptic-pocket residues and candidate pockets for one protein chain.

  python predict.py --pdb 1ALB --chain A
  python predict.py --file my_protein.pdb --chain A --uniprot P15090

Writes <out>/<name>_<chain>_residues.csv (probability, rank and candidate pocket of every residue), <name>_<chain>_pockets.csv (the
candidate pockets), <name>_<chain>_summary.json (the structures averaged over, the top 20 residues, the pockets) and
<name>_<chain>_pocket.pdb (probability x 100 in the B-factor column).

  python predict.py --pdb 1ALB --chain A --p2rank /path/to/p2rank_2.5.1/prank    # also call each pocket open or closed"""
import argparse
import warnings
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from crypticpocket import predict, write_outputs  # noqa: E402
from crypticpocket.fetch import fetch_entry  # noqa: E402
from crypticpocket.structure import chain_ids  # noqa: E402


def main():
    warnings.filterwarnings("ignore")
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    src = ap.add_mutually_exclusive_group(required=True)
    src.add_argument("--pdb", help="PDB ID, downloaded from RCSB")
    src.add_argument("--file", help="local PDB or mmCIF file (.gz accepted)")
    ap.add_argument("--chain", help="author chain ID (default: the first chain)")
    ap.add_argument("--uniprot", help="UniProt accession, used to find other structures of the protein (looked up for --pdb)")
    ap.add_argument("--siblings", choices=["ligand-free", "all", "none"], default="ligand-free",
                    help="other X-ray structures of the protein to average over (default: ligand-free)")
    ap.add_argument("--no-alphafold", action="store_true", help="do not average over the AlphaFold DB model")
    ap.add_argument("--weights", help="directory with tool_assets.json and stack3_seed0-7.pt (default: Kaggle dataset)")
    ap.add_argument("--out", default="cryptic_pocket_out", help="output directory")
    ap.add_argument("--device", help="cuda or cpu (default: cuda when available)")
    ap.add_argument("--cache", default="~/.cache/cryptic-pocket", help="download cache")
    ap.add_argument("--foldseek", help="path to the foldseek binary (default: PATH, else downloaded)")
    ap.add_argument("--top", type=int, default=20, help="residues to print")
    ap.add_argument("--pockets", type=int, default=3, help="candidate pockets to report")
    ap.add_argument("--p2rank", help="P2Rank launcher (needs Java); calls each pocket open or closed in the input structure")
    a = ap.parse_args()

    if a.pdb:
        path = fetch_entry(a.pdb, Path(a.cache).expanduser())
        if path is None:
            sys.exit(f"could not download {a.pdb} from RCSB")
        name = a.pdb.lower()
    else:
        path = Path(a.file)
        name = path.name.split(".")[0]
    chain = a.chain or chain_ids(path)[0]
    res = predict(path, chain, a.weights, pdb_id=a.pdb, uniprot=a.uniprot, siblings=a.siblings, alphafold=not a.no_alphafold,
                  device=a.device, cache=a.cache, foldseek=a.foldseek, n_pockets=a.pockets, p2rank=a.p2rank)
    files = write_outputs(res, a.out, f"{name}_{chain}", structure_path=path)
    s = res["summary"]
    print(f"\n{name} chain {chain}: {s['n_residues']} residues averaged over {len(s['structures'])} structure(s); "
          f"{s['n_above_threshold']} residues at or above the threshold {s['threshold']:.2f}")
    print(f"{'rank':>4}  {'residue':<10} probability  calibrated")
    for r in sorted(res["rows"], key=lambda r: r["rank"])[:a.top]:
        print(f"{r['rank']:>4}  {r['resname'] + str(r['resnum']) + r['icode']:<10} {r['probability']:.3f}        {r['calibrated_probability']:.3f}")
    print("\ncandidate pockets (ranked by summed probability)" + ("; open = P2Rank already sees a pocket in the input structure" if a.p2rank else ""))
    for q in res["pockets"]:
        st = f"  {q['state']:6s} (P2Rank {q['p2rank_mean']:.2f})" if "state" in q else ""
        print(f"  {q['pocket']}. score {q['score']:.2f} (confidence {q['confidence']:.2f}), {q['n_residues']} residues, mean probability {q['mean_probability']:.2f}{st}")
        print("     " + " ".join(q["residues"]))
    print("\nwrote " + ", ".join(str(f) for f in files))


if __name__ == "__main__":
    main()
