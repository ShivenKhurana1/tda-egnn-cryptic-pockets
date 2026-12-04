"""Phase 357 stage 0b: recount the 13 CryptoBench rows that powered340.py miscounted.

powered340.py sets hc = e["holo_chain"] and counts a ligand contact as "own" when the Biopython chain id equals hc. 13 of the
940 records carry a multi-chain label such as "A-B", which never equals a one-character chain id, so own is 0 and the external
fraction is 1.0 by construction. All 13 were classified interfacial, out of a total of 15.

The fix: resolve which holo chain the labelled apo chain actually corresponds to, by sequence identity, and recount against that
chain. The label's own chain set is reported beside it, because if CryptoBench names two holo chains because the site spans
both, then the resolved-chain count is the one that answers Phase 340's question ("residues contacted by the ligand that lie on
a chain other than the labelled one") and the label-set count is the more generous reading.

usage: python3 recount357.py <apostagedir> <holocache> <out.json>
"""
import gzip
import json
import sys
import urllib.request
from pathlib import Path

import numpy as np
from Bio import Align
from Bio.PDB import MMCIFParser
from Bio.PDB.Polypeptide import is_aa
from scipy.spatial import cKDTree

HERE = Path(__file__).resolve().parent
P340 = HERE.parent / "phase340"
sys.path.insert(0, str(HERE.parents[1] / "tool"))
from crypticpocket.structure import AA1, chain_parse        # noqa: E402

APO, HOLO, OUT = Path(sys.argv[1]), Path(sys.argv[2]), sys.argv[3]
HOLO.mkdir(parents=True, exist_ok=True)
CUT, SPLIT = 4.5, 0.25

al = Align.PairwiseAligner(mode="global", open_gap_score=-10, extend_gap_score=-0.5, substitution_matrix=None,
                           match_score=1, mismatch_score=0)
R = json.load(open(P340 / "phase340_powered.json"))["rows"]
hy = [r for r in R if "-" in r["holo"].split("_", 1)[1]]
assert len(hy) == 13, len(hy)
par = MMCIFParser(QUIET=True)


def holo_path(pid):
    f = HOLO / f"{pid}.cif.gz"
    if not f.exists():
        urllib.request.urlretrieve(f"https://files.rcsb.org/download/{pid.upper()}.cif.gz", f)
    return f


def seq_of(ch):
    return "".join(AA1.get(r.get_resname().strip().upper(), "X") for r in ch if is_aa(r) and "CA" in r)


out = []
for r in hy:
    key = r["key"]; apid, acid = key.split("_")
    hpid, label = r["holo"].split("_", 1)
    label_set = set(label.split("-"))
    lig = r["ligand"]
    ap = next((x for x in (APO / f"{apid}.cif", APO / f"{apid}.cif.gz") if x.exists()), None)
    if ap is None:
        out.append(dict(key=key, skip="apo_missing")); print(f"{key}: apo missing"); continue
    aseq = chain_parse(ap, acid)["seq"]
    with gzip.open(holo_path(hpid), "rt") as fh:
        st = par.get_structure(hpid, fh)[0]

    # which holo chain is the labelled apo chain
    best_id, best_frac = None, -1.0
    for ch in st:
        s = seq_of(ch)
        if len(s) < 20:
            continue
        a = al.align(aseq, s)[0]
        frac = a.score / max(len(aseq), 1)
        if frac > best_frac:
            best_id, best_frac = ch.id, frac

    coords, owner = [], []
    for ch in st:
        for res in ch:
            if not is_aa(res) or res.get_resname().strip() == lig:
                continue
            for a in res:
                if a.element != "H":
                    coords.append(a.coord); owner.append((ch.id, res.id))
    copies = [res for ch in st for res in ch if res.get_resname().strip() == lig]
    if not coords or not copies:
        out.append(dict(key=key, skip="no_ligand_or_protein")); print(f"{key}: no ligand copy"); continue
    tree = cKDTree(np.asarray(coords))

    def split_counts(own_chains):
        best = None
        for res in copies:
            L = np.array([a.coord for a in res if a.element != "H"])
            got = {owner[j] for q in tree.query_ball_point(L, CUT) for j in q}
            own = sum(1 for c, _ in got if c in own_chains)
            if best is None or own > best[0]:
                best = (own, len(got) - own, sorted({c for c, _ in got if c not in own_chains}))
        return best

    own_r, oth_r, ch_r = split_counts({best_id})
    own_l, oth_l, ch_l = split_counts(label_set)
    ext_r = oth_r / (own_r + oth_r) if own_r + oth_r else None
    ext_l = oth_l / (own_l + oth_l) if own_l + oth_l else None
    out.append(dict(key=key, holo=hpid, label=label, resolved_chain=best_id, identity=round(best_frac, 3), ligand=lig,
                    hit3=r["hit3"], p340_external_fraction=r["external_fraction"],
                    resolved=dict(own=own_r, other=oth_r, external_fraction=None if ext_r is None else round(ext_r, 3),
                                  partner_chains=ch_r),
                    label_set=dict(own=own_l, other=oth_l, external_fraction=None if ext_l is None else round(ext_l, 3),
                                   partner_chains=ch_l)))
    print(f"{key:8s} label {label:5s} -> chain {best_id} (id {best_frac:.2f})  resolved ext "
          f"{'n/a' if ext_r is None else f'{ext_r:.3f}'} ({own_r} own, {oth_r} other)  label-set ext "
          f"{'n/a' if ext_l is None else f'{ext_l:.3f}'}  hit3 {r['hit3']}")

ok = [o for o in out if "skip" not in o]
inter_r = [o for o in ok if (o["resolved"]["external_fraction"] or 0) >= SPLIT]
inter_l = [o for o in ok if (o["label_set"]["external_fraction"] or 0) >= SPLIT]
clean = [r for r in R if "-" not in r["holo"].split("_", 1)[1] and r["external_fraction"] >= SPLIT]
print(f"\nrecounted {len(ok)} of 13")
print(f"  still interfacial, resolved-chain reading: {len(inter_r)} {[o['key'] for o in inter_r]}")
print(f"  still interfacial, label-set reading:     {len(inter_l)} {[o['key'] for o in inter_l]}")
print(f"  correctly measured interfacial elsewhere in the 940: {len(clean)} {[r['key'] for r in clean]}")
for name, sel in (("resolved", inter_r), ("label_set", inter_l)):
    n = len(sel) + len(clean)
    print(f"  CORRECTED CryptoBench interfacial count ({name}): {n}/940 = {100*n/940:.2f}%  "
          f"(Phase 340 reported 15/940 = 1.60%); prospective 12/65 = 18.5%")
    hits = [bool(o["hit3"]) for o in sel] + [bool(r["hit3"]) for r in clean]
    if hits:
        print(f"    top-3 success on them: {sum(hits)}/{len(hits)} = {sum(hits)/len(hits):.3f} (the rest: 0.711)")
json.dump(dict(cut=CUT, split=SPLIT, rows=out, n_clean_interfacial=len(clean),
               clean_interfacial=[r["key"] for r in clean]), open(OUT, "w"), indent=1)
print("wrote", OUT)
