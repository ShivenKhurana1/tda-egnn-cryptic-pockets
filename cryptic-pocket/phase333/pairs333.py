#!/usr/bin/env python3
"""Phase 333 stage 2b: choose one apo-holo pair per candidate accession.
Apo = an entry whose non-polymer components are all crystallisation additives or below the weight floor. Holo = an entry released
after CryptoBench's cutoff holding a real ligand. Both must be X-ray at 3.0 A or better and carry the accession's own chain.
Best resolution wins on each side; ties go to the earlier apo and the earlier holo.
usage: pairs333.py <cache_dir>"""
import json, sys, time, urllib.request, urllib.error
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
CACHE = Path(sys.argv[1]); CUTOFF = "2024-05-08"; MINMW = 150.0
G = "https://data.rcsb.org/graphql"
JUNK = set("""HOH DOD GOL EDO PEG PG4 PGE 1PE 2PE P6G P33 XPE 7PE 12P 15P PE4 PE8 MPD IPA MOH EOH ETH ACN DMS DMF
SO4 PO4 PI NA CL K MG CA ZN MN FE FE2 NI CO CU CU1 CD HG CS RB SR BA BR IOD F IUM NO3 CO3 NH4 AZI SCN CN UNX UNK UNL
ACT ACY FMT OXL CIT FLC TLA TAR MLA SIN MES TRS EPE IMD BME DTT DTU TCE BU1 BU2 BU3 PDO MRD OCT HEX C8E BOG LDA
SPD SPM EEE ACE NAG NDG BMA MAN FUC GAL BGC GLC XYS SIA PLM MYR OLA STE""".split())
def post(p, tries=4):
    for i in range(tries):
        try:
            req = urllib.request.Request(G, json.dumps(p).encode(), {"Content-Type": "application/json"})
            with urllib.request.urlopen(req, timeout=240) as r: return json.load(r)
        except urllib.error.HTTPError as e:
            if e.code == 204: return None
            if i == tries - 1: raise RuntimeError(f"{e.code} {e.read().decode()[:200]}")
        except Exception:
            if i == tries - 1: raise
        time.sleep(2 * (i + 1))

cand = set(json.load(open(CACHE / "census333c_result.json"))["any_order"]["candidates"])
D = json.load(open(CACHE / "target_detail.json")); C = json.load(open(CACHE / "entry_comps.json"))
ents = {e: v for e, v in D.items() if set(v["acc"]) & cand}
print(f"candidates {len(cand):,} | their entities {len(ents):,}", flush=True)

def real_ligs(pdb): return [c for c, mw in C.get(pdb, []) if c not in JUNK and (mw or 0) >= MINMW]

Q = """query($ids:[String!]!){polymer_entities(entity_ids:$ids){rcsb_id
  rcsb_polymer_entity_container_identifiers{auth_asym_ids}
  entry{rcsb_entry_info{resolution_combined}}}}"""
def meta(ids):
    out = {}
    def one(i):
        r = post({"query": Q, "variables": {"ids": ids[i:i + 100]}})
        got = {}
        for e in ((r or {}).get("data", {}).get("polymer_entities") or []):
            if not e: continue
            ch = (e["rcsb_polymer_entity_container_identifiers"] or {}).get("auth_asym_ids") or []
            res = (((e.get("entry") or {}).get("rcsb_entry_info") or {}).get("resolution_combined") or [None])[0]
            got[e["rcsb_id"]] = {"ch": ch, "res": float(res) if res else 9.9}
        return got
    chunks = list(range(0, len(ids), 100))
    with ThreadPoolExecutor(8) as ex:
        for k, got in enumerate(ex.map(one, chunks)):
            out.update(got)
            if k % 20 == 0: print(f"    meta {len(out):,}/{len(ids):,}", flush=True)
    return out
p = CACHE / "cand_entity_meta.json"
M = json.load(open(p)) if p.exists() else None
if M is None:
    M = meta(sorted(ents)); json.dump(M, open(p, "w")); print(f"  cached cand_entity_meta ({len(M)})", flush=True)

APO, HOL = {}, {}
for eid, v in ents.items():
    pdb = eid.split("_")[0]; m = M.get(eid)
    if not m or not m["ch"] or not v["d"]: continue
    rl = real_ligs(pdb)
    rec = (m["res"], v["d"], pdb, m["ch"][0], sorted(rl))
    for a in (set(v["acc"]) & cand):
        if not rl: APO.setdefault(a, []).append(rec)
        elif v["d"] > CUTOFF: HOL.setdefault(a, []).append(rec)
pairs = []
for a in sorted(set(APO) & set(HOL)):
    ap = sorted(APO[a], key=lambda r: (r[0], r[1]))[0]
    ho = sorted(HOL[a], key=lambda r: (r[0], r[1]))[0]
    pairs.append({"accession": a, "apo": ap[2], "apo_chain": ap[3], "apo_res": ap[0], "apo_date": ap[1],
                  "holo": ho[2], "holo_chain": ho[3], "holo_res": ho[0], "holo_date": ho[1], "ligands": ho[4]})
print(f"\naccessions with an apo entity {len(APO):,} | with a post-cutoff holo entity {len(HOL):,} | with BOTH {len(pairs):,}", flush=True)
import numpy as np
print(f"apo resolution  median {np.median([p['apo_res'] for p in pairs]):.2f} A", flush=True)
print(f"holo resolution median {np.median([p['holo_res'] for p in pairs]):.2f} A", flush=True)
print(f"ligands per holo entry median {np.median([len(p['ligands']) for p in pairs]):.0f}", flush=True)
json.dump(pairs, open(CACHE / "pairs333.json", "w"), indent=1)
print(f"-> {CACHE/'pairs333.json'}", flush=True)
