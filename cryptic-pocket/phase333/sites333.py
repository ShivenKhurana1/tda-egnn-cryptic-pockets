#!/usr/bin/env python3
"""Phase 333 stage 2c: download each pair's structures and label the site with CryptoBench's own rule.
The 4.5 A heavy-atom cutoff was recovered empirically in stage 2a (88% exact reproduction of CryptoBench's holo_pocket_selection
over 295 of its entries, mean Jaccard 0.982). Site = holo-chain residues within 4.5 A of the chosen ligand copy, transferred onto
the apo chain by global sequence alignment. The ligand is the real-ligand copy contacting the most chain residues.
usage: sites333.py <cache_dir> <struct_dir> <out_json>"""
import gzip, json, sys, urllib.request, urllib.error, warnings
from concurrent.futures import ProcessPoolExecutor, ThreadPoolExecutor
from pathlib import Path
import numpy as np
warnings.filterwarnings("ignore")
CACHE, SDIR, OUT = Path(sys.argv[1]), Path(sys.argv[2]), Path(sys.argv[3])
SDIR.mkdir(parents=True, exist_ok=True)
CUT, MINMW = 4.5, 150.0
JUNK = set("""HOH DOD GOL EDO PEG PG4 PGE 1PE 2PE P6G P33 XPE 7PE 12P 15P PE4 PE8 MPD IPA MOH EOH ETH ACN DMS DMF
SO4 PO4 PI NA CL K MG CA ZN MN FE FE2 NI CO CU CU1 CD HG CS RB SR BA BR IOD F IUM NO3 CO3 NH4 AZI SCN CN UNX UNK UNL
ACT ACY FMT OXL CIT FLC TLA TAR MLA SIN MES TRS EPE IMD BME DTT DTU TCE BU1 BU2 BU3 PDO MRD OCT HEX C8E BOG LDA
SPD SPM EEE ACE NAG NDG BMA MAN FUC GAL BGC GLC XYS SIA PLM MYR OLA STE""".split())
AA = {"ALA":"A","ARG":"R","ASN":"N","ASP":"D","CYS":"C","GLN":"Q","GLU":"E","GLY":"G","HIS":"H","ILE":"I","LEU":"L",
      "LYS":"K","MET":"M","PHE":"F","PRO":"P","SER":"S","THR":"T","TRP":"W","TYR":"Y","VAL":"V","MSE":"M","SEC":"U","PYL":"O"}

def fetch(pdb):
    f = SDIR / f"{pdb}.cif.gz"
    if f.exists() and f.stat().st_size > 500: return pdb, True
    try:
        with urllib.request.urlopen(f"https://files.rcsb.org/download/{pdb.upper()}.cif.gz", timeout=120) as r:
            f.write_bytes(r.read())
        return pdb, True
    except Exception:
        return pdb, False

def chains(path):
    """auth chain -> (residue ids, one-letter seq, heavy-atom coord arrays); plus hetero residues as (chain,name,seq,coords)."""
    from Bio.PDB import MMCIFParser
    with gzip.open(path, "rt") as h:                     # MMCIFParser needs a TEXT handle for a .cif.gz, not its path
        st = MMCIFParser(QUIET=True).get_structure("s", h)[0]
    prot, het = {}, []
    for ch in st:
        ids, seq, crd = [], [], []
        for res in ch:
            nm = res.get_resname().strip()
            hf = res.id[0].strip()
            at = np.asarray([a.coord for a in res if a.element != "H"], dtype=np.float32)
            if len(at) == 0: continue
            if (hf == "" or nm in ("MSE",)) and nm in AA:
                ids.append(res.id[1]); seq.append(AA[nm]); crd.append(at)
            elif hf and nm not in ("HOH", "DOD"):
                het.append((ch.id, nm, res.id[1], at))
        if ids: prot[ch.id] = (ids, "".join(seq), crd)
    return prot, het

def align_map(sa, sb):
    """map index in sb -> index in sa by global alignment; returns (dict, identity)."""
    from Bio import Align
    al = Align.PairwiseAligner(mode="global", substitution_matrix=Align.substitution_matrices.load("BLOSUM62"),
                               open_gap_score=-11, extend_gap_score=-1)
    a = al.align(sa, sb)[0]
    m, same, tot = {}, 0, 0
    for (s1, e1), (s2, e2) in zip(a.aligned[0], a.aligned[1]):
        for k in range(e1 - s1):
            m[s2 + k] = s1 + k; tot += 1
            same += int(sa[s1 + k] == sb[s2 + k])
    return m, (same / tot if tot else 0.0), tot

W = None
def load(f):
    global W
    W = json.load(open(f))

def one(i):
    p = W[i]
    try:
        ap, _ = chains(SDIR / f"{p['apo']}.cif.gz")
        hp, het = chains(SDIR / f"{p['holo']}.cif.gz")
    except Exception as e:
        return {"accession": p["accession"], "skip": f"parse: {type(e).__name__}"}
    if p["apo_chain"] not in ap or p["holo_chain"] not in hp:
        return {"accession": p["accession"], "skip": "chain missing"}
    aids, aseq, _ = ap[p["apo_chain"]]
    hids, hseq, hcrd = hp[p["holo_chain"]]
    if len(aseq) < 50 or len(hseq) < 50:
        return {"accession": p["accession"], "skip": "chain too short"}
    cands = [(c, nm, ri, at) for c, nm, ri, at in het if nm in p["ligands"]]
    if not cands: return {"accession": p["accession"], "skip": "ligand absent in file"}
    best = None
    for c, nm, ri, at in cands:
        d = np.array([np.sqrt(((x[:, None, :] - at[None, :, :]) ** 2).sum(-1)).min() for x in hcrd])
        idx = [k for k, v in enumerate(d) if v <= CUT]
        if best is None or len(idx) > len(best[0]): best = (idx, nm, ri, c)
    idx, nm, ri, lc = best
    if len(idx) < 3: return {"accession": p["accession"], "skip": f"site too small ({len(idx)})"}
    m, ident, tot = align_map(aseq, hseq)
    if ident < 0.90 or tot < 50:
        return {"accession": p["accession"], "skip": f"apo/holo identity {ident:.2f} over {tot}"}
    site_apo = sorted({aids[m[k]] for k in idx if k in m})
    if len(site_apo) < 3: return {"accession": p["accession"], "skip": "site did not transfer"}
    return {"accession": p["accession"], "apo": p["apo"], "apo_chain": p["apo_chain"], "holo": p["holo"],
            "holo_chain": p["holo_chain"], "ligand": nm, "ligand_index": ri, "ligand_chain": lc,
            "apo_res": p["apo_res"], "holo_res": p["holo_res"], "holo_date": p["holo_date"], "apo_date": p["apo_date"],
            "identity": round(ident, 4), "apo_len": len(aseq), "n_site_holo": len(idx),
            "n_site_residues": len(site_apo), "site_residues": site_apo}

if __name__ == "__main__":
    pairs = json.load(open(CACHE / "pairs333.json"))
    need = sorted({p[k] for p in pairs for k in ("apo", "holo")})
    print(f"{len(pairs)} pairs, {len(need)} structures to fetch", flush=True)
    ok = 0
    with ThreadPoolExecutor(16) as ex:
        for k, (pdb, good) in enumerate(ex.map(fetch, need)):
            ok += good
            if k % 200 == 0: print(f"  fetched {k}/{len(need)} (ok {ok})", flush=True)
    print(f"  fetched {len(need)} (ok {ok})", flush=True)
    wf = CACHE / "_pairs_worker.json"; json.dump(pairs, open(wf, "w"))
    res = []
    with ProcessPoolExecutor(8, initializer=load, initargs=(str(wf),)) as ex:
        for k, r in enumerate(ex.map(one, range(len(pairs)), chunksize=4)):
            res.append(r)
            if k % 50 == 0: print(f"  labelled {k}/{len(pairs)}", flush=True)
    good = [r for r in res if "skip" not in r]
    from collections import Counter
    print(f"\nlabelled {len(good)} of {len(pairs)} pairs", flush=True)
    print("skips:", Counter(r["skip"].split(" (")[0].split(":")[0] for r in res if "skip" in r).most_common(), flush=True)
    if good:
        ns = np.array([r["n_site_residues"] for r in good])
        print(f"site size: median {np.median(ns):.0f}, IQR {np.percentile(ns,25):.0f}-{np.percentile(ns,75):.0f}", flush=True)
        print(f"apo/holo identity: median {np.median([r['identity'] for r in good]):.3f}", flush=True)
        print(f"chain length: median {np.median([r['apo_len'] for r in good]):.0f}", flush=True)
    json.dump(good, open(OUT, "w"), indent=1)
    json.dump(res, open(str(OUT).replace(".json", "_all.json"), "w"))
    print(f"-> {OUT}", flush=True)
