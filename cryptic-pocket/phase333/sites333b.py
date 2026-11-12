#!/usr/bin/env python3
"""Phase 333 stage 2e: rebuild the mined pairs with three corrections found by inspecting stage 2c's output.
 (a) Ligand filtering. A 150 Da floor plus the first additive list still admitted bis-tris, bicine, MOPS, CHES, six PEGs, a crown
     ether and three heavy-atom phasing agents into 14 of 84 strict pairs, which would plant fake cryptic sites at surface additive
     positions. RCSB's own SUBJECT_OF_INVESTIGATION flag is not sufficient on its own either: it misses a real GDP in 9D8B and flags
     bicine in 9G0J. A ligand is therefore kept when it is not a hard additive AND (it is flagged, or it clears the weight floor).
     Ligands that may or may not be biological (free amino acids, bare monosaccharides, oxyanions) are kept but marked ambiguous.
 (b) Chain choice. Stage 2c took the accession entity's first author chain, so 117 pairs were dropped as "site too small" when the
     ligand actually sits on another copy of the same chain. Every author chain of that entity is now tried and the one with the most
     ligand contacts wins.
 (c) The ligand is chosen per pair as the kept copy contacting the most residues of the best chain.
Site rule unchanged: 4.5 A heavy atom, recovered in stage 2a.
usage: sites333b.py <cache_dir> <struct_dir> <out_json>"""
import gzip, json, sys, urllib.request, warnings
from concurrent.futures import ProcessPoolExecutor, ThreadPoolExecutor
from pathlib import Path
import numpy as np
warnings.filterwarnings("ignore")
CACHE, SDIR, OUT = Path(sys.argv[1]), Path(sys.argv[2]), Path(sys.argv[3])
CUT, MINMW, CUTOFF = 4.5, 150.0, "2024-05-08"
BUFFER = """BTB BCN MPO NHE TRS EPE MES IMD B3P TAM CAC ADA BIS TAPS EPES MOPS HEPS POP TRIS 2HT MLI"""
PEGS = """1PG ETE FWN P4K PG6 TOE O4B PGO PE3 PE5 PGR PGQ DIO 2PE P33 XPE 7PE 1PE PEG PG4 PGE P6G PE4 PE8 12P 15P
         SUC TRE MPD MRD BU1 BU2 BU3 PDO IPA MOH EOH ETH GOL EDO"""
HEAVY = """HO3 IR0 TEW MOO WO4 PT PT4 AU AU3 EMC SM YB LU EU GD TB PB OS IR TA 4MO 6MO HG CD CS RB SR BA IUM UNX UNK UNL"""
IONS = """HOH DOD SO4 PO4 PI NA CL K MG CA ZN MN FE FE2 NI CO CU CU1 F BR IOD NO3 CO3 NH4 AZI SCN CN ACT ACY FMT OXL
          CIT FLC TLA TAR SIN BME DTT DTU TCE ACN DMS DMF GFX"""
LIPID = """OCT HEX C8E BOG LDA PLM MYR OLA STE SPD SPM EEE ACE"""
HARD = set((BUFFER + " " + PEGS + " " + HEAVY + " " + IONS + " " + LIPID).split())
AMBIG = set("""ALA ARG ASN ASP CYS GLN GLU GLY HIS ILE LEU LYS MET PHE PRO SER THR TRP TYR VAL
               NAG NDG BMA MAN FUC FUL GAL GLA BGC GLC XYS SIA ASC API HC4""".split())
AA = {"ALA":"A","ARG":"R","ASN":"N","ASP":"D","CYS":"C","GLN":"Q","GLU":"E","GLY":"G","HIS":"H","ILE":"I","LEU":"L",
      "LYS":"K","MET":"M","PHE":"F","PRO":"P","SER":"S","THR":"T","TRP":"W","TYR":"Y","VAL":"V","MSE":"M","SEC":"U","PYL":"O"}
G = "https://data.rcsb.org/graphql"

def post(p, tries=4):
    import time
    for i in range(tries):
        try:
            req = urllib.request.Request(G, json.dumps(p).encode(), {"Content-Type": "application/json"})
            with urllib.request.urlopen(req, timeout=240) as r: return json.load(r)
        except Exception:
            if i == tries - 1: raise
            time.sleep(2 * (i + 1))

def chains(path):
    from Bio.PDB import MMCIFParser
    with gzip.open(path, "rt") as h:
        st = MMCIFParser(QUIET=True).get_structure("s", h)[0]
    prot, het = {}, []
    for ch in st:
        ids, seq, crd = [], [], []
        for res in ch:
            nm = res.get_resname().strip(); hf = res.id[0].strip()
            at = np.asarray([a.coord for a in res if a.element != "H"], dtype=np.float32)
            if len(at) == 0: continue
            if (hf == "" or nm == "MSE") and nm in AA:
                ids.append(res.id[1]); seq.append(AA[nm]); crd.append(at)
            elif hf and nm not in ("HOH", "DOD"):
                het.append((ch.id, nm, res.id[1], at))
        if ids: prot[ch.id] = (ids, "".join(seq), crd)
    return prot, het

def align_map(sa, sb):
    from Bio import Align
    al = Align.PairwiseAligner(mode="global", substitution_matrix=Align.substitution_matrices.load("BLOSUM62"),
                               open_gap_score=-11, extend_gap_score=-1)
    a = al.align(sa, sb)[0]
    m, same, tot = {}, 0, 0
    for (s1, e1), (s2, e2) in zip(a.aligned[0], a.aligned[1]):
        for k in range(e1 - s1):
            m[s2 + k] = s1 + k; tot += 1; same += int(sa[s1 + k] == sb[s2 + k])
    return m, (same / tot if tot else 0.0), tot

W = None
def load(f):
    global W
    W = json.load(open(f))

def one(i):
    p = W[i]
    acc = p["accession"]
    try:
        ap, _ = chains(SDIR / f"{p['apo']}.cif.gz")
        hp, het = chains(SDIR / f"{p['holo']}.cif.gz")
    except Exception as e:
        return {"accession": acc, "skip": f"parse {type(e).__name__}"}
    hchains = [c for c in p["holo_chains"] if c in hp]
    achains = [c for c in p["apo_chains"] if c in ap]
    if not hchains or not achains: return {"accession": acc, "skip": "chain missing"}
    keep = set(p["keep_ligands"])
    cands = [(c, nm, ri, at) for c, nm, ri, at in het if nm in keep]
    if not cands: return {"accession": acc, "skip": "no kept ligand in file"}
    best = None                                     # (n_contacts, holo_chain, idx, ligand)
    for hc in hchains:
        hids, hseq, hcrd = hp[hc]
        if len(hseq) < 50: continue
        for c, nm, ri, at in cands:
            d = np.array([np.sqrt(((x[:, None, :] - at[None, :, :]) ** 2).sum(-1)).min() for x in hcrd])
            idx = [k for k, v in enumerate(d) if v <= CUT]
            if best is None or len(idx) > best[0]: best = (len(idx), hc, idx, nm, ri, c)
    if best is None: return {"accession": acc, "skip": "no usable holo chain"}
    n, hc, idx, nm, ri, lc = best
    if n < 3: return {"accession": acc, "skip": f"site too small ({n})"}
    hids, hseq, _ = hp[hc]
    bestap = None
    for ac in achains:
        aids, aseq, _ = ap[ac]
        if len(aseq) < 50: continue
        m, ident, tot = align_map(aseq, hseq)
        if bestap is None or ident > bestap[1]: bestap = (ac, ident, tot, m, aids, len(aseq))
    if bestap is None: return {"accession": acc, "skip": "apo chain too short"}
    ac, ident, tot, m, aids, alen = bestap
    if ident < 0.90 or tot < 50: return {"accession": acc, "skip": f"identity {ident:.2f}/{tot}"}
    site = sorted({aids[m[k]] for k in idx if k in m})
    if len(site) < 3: return {"accession": acc, "skip": "site did not transfer"}
    return {"accession": acc, "apo": p["apo"], "apo_chain": ac, "holo": p["holo"], "holo_chain": hc,
            "ligand": nm, "ligand_index": ri, "ligand_chain": lc, "ambiguous_ligand": nm in AMBIG,
            "apo_res": p["apo_res"], "holo_res": p["holo_res"], "apo_date": p["apo_date"], "holo_date": p["holo_date"],
            "identity": round(ident, 4), "apo_len": alen, "n_site_holo": n,
            "n_site_residues": len(site), "site_residues": site}

if __name__ == "__main__":
    cand = set(json.load(open(CACHE / "census333c_result.json"))["any_order"]["candidates"])
    D = json.load(open(CACHE / "target_detail.json")); C = json.load(open(CACHE / "entry_comps.json"))
    M = json.load(open(CACHE / "cand_entity_meta.json"))
    ents = {e: v for e, v in D.items() if set(v["acc"]) & cand}
    pdbs = sorted({e.split("_")[0] for e in ents})
    print(f"candidates {len(cand)} | entities {len(ents)} | entries {len(pdbs)}", flush=True)
    # RCSB subject-of-investigation flags per entry
    pf = CACHE / "soi_flags.json"
    if pf.exists(): SOI = json.load(open(pf))
    else:
        Q = """query($ids:[String!]!){entries(entry_ids:$ids){rcsb_id nonpolymer_entities{
          rcsb_nonpolymer_entity_container_identifiers{nonpolymer_comp_id}
          rcsb_nonpolymer_entity_annotation{type}}}}"""
        SOI = {}
        def one_soi(i):
            r = post({"query": Q, "variables": {"ids": pdbs[i:i + 50]}}); got = {}
            for e in ((r or {}).get("data", {}).get("entries") or []):
                if not e: continue
                fl = []
                for n in (e.get("nonpolymer_entities") or []):
                    cid = (n.get("rcsb_nonpolymer_entity_container_identifiers") or {}).get("nonpolymer_comp_id")
                    if cid and any(a.get("type") == "SUBJECT_OF_INVESTIGATION" for a in (n.get("rcsb_nonpolymer_entity_annotation") or [])):
                        fl.append(cid)
                got[e["rcsb_id"]] = fl
            return got
        with ThreadPoolExecutor(8) as ex:
            for k, got in enumerate(ex.map(one_soi, range(0, len(pdbs), 50))):
                SOI.update(got)
                if k % 50 == 0: print(f"  soi {len(SOI)}/{len(pdbs)}", flush=True)
        json.dump(SOI, open(pf, "w")); print(f"  cached soi_flags ({len(SOI)})", flush=True)

    def kept(pdb):
        fl = set(SOI.get(pdb, []))
        out = []
        for c, mw in C.get(pdb, []):
            if c in HARD: continue
            if c in fl or (mw or 0) >= MINMW: out.append(c)
        return out
    APO, HOL = {}, {}
    for eid, v in ents.items():
        pdb = eid.split("_")[0]; m = M.get(eid)
        if not m or not m["ch"] or not v["d"]: continue
        k = kept(pdb)
        rec = (m["res"], v["d"], pdb, list(m["ch"]), sorted(k))
        for a in (set(v["acc"]) & cand):
            if not k: APO.setdefault(a, []).append(rec)
            elif v["d"] > CUTOFF: HOL.setdefault(a, []).append(rec)
    pairs = []
    for a in sorted(set(APO) & set(HOL)):
        ap = sorted(APO[a], key=lambda r: (r[0], r[1]))[0]
        ho = sorted(HOL[a], key=lambda r: (r[0], r[1]))[0]
        pairs.append({"accession": a, "apo": ap[2], "apo_chains": ap[3], "apo_res": ap[0], "apo_date": ap[1],
                      "holo": ho[2], "holo_chains": ho[3], "holo_res": ho[0], "holo_date": ho[1], "keep_ligands": ho[4]})
    print(f"pairs with a kept ligand on the holo side: {len(pairs)}", flush=True)
    need = sorted({p[k] for p in pairs for k in ("apo", "holo")})
    def fetch(pdb):
        f = SDIR / f"{pdb}.cif.gz"
        if f.exists() and f.stat().st_size > 500: return True
        try:
            with urllib.request.urlopen(f"https://files.rcsb.org/download/{pdb.upper()}.cif.gz", timeout=120) as r:
                f.write_bytes(r.read())
            return True
        except Exception: return False
    with ThreadPoolExecutor(16) as ex: ok = sum(ex.map(fetch, need))
    print(f"structures {len(need)} available {ok}", flush=True)
    wf = CACHE / "_pairs_worker_b.json"; json.dump(pairs, open(wf, "w"))
    res = []
    with ProcessPoolExecutor(8, initializer=load, initargs=(str(wf),)) as ex:
        for k, r in enumerate(ex.map(one, range(len(pairs)), chunksize=4)):
            res.append(r)
            if k % 100 == 0: print(f"  labelled {k}/{len(pairs)}", flush=True)
    good = [r for r in res if "skip" not in r]
    from collections import Counter
    print(f"\nlabelled {len(good)} of {len(pairs)}", flush=True)
    print("skips:", Counter(r["skip"].split(" (")[0].split("/")[0] for r in res if "skip" in r).most_common(8), flush=True)
    ns = [r["n_site_residues"] for r in good]
    print(f"site size median {np.median(ns):.0f} IQR {np.percentile(ns,25):.0f}-{np.percentile(ns,75):.0f} | "
          f"ambiguous ligand {sum(r['ambiguous_ligand'] for r in good)}", flush=True)
    json.dump(good, open(OUT, "w"), indent=1)
    print(f"-> {OUT}", flush=True)
