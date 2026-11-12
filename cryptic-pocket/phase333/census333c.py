#!/usr/bin/env python3
"""Phase 333 stage 1c: the census with both earlier errors fixed.
 (a) RCSB's nonpolymer_bound_components flag misses real ligands (entity 10AX_1 is flagged bound=[ZN] while the entry holds
     sinefungin at 381 Da), so apo/holo is reclassified from the entry's actual non-polymer composition: a real ligand is a
     component that is not a curated additive and has formula weight >= MINMW.
 (b) rcsb_cluster_membership comes back null from the GraphQL API, so homology uses RCSB's precomputed 30% identity cluster file
     (clusters-by-entity-30.txt), mapping entity ids to clusters locally.
Reports the candidate count with and without requiring the apo entry to predate the new holo entry.
usage: census333c.py <cache_dir> <bioproj_root> <clusters-by-entity-30.txt> [MINMW]"""
import json, sys, time, urllib.request, urllib.error
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

CACHE = Path(sys.argv[1]); ROOT = Path(sys.argv[2]); CLUST = Path(sys.argv[3])
MINMW = float(sys.argv[4]) if len(sys.argv) > 4 else 150.0
CP = ROOT / "cryptic-pocket"; CUTOFF = "2024-05-08"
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
def cached(name, fn):
    p = CACHE / f"{name}.json"
    if p.exists(): return json.load(open(p))
    v = fn(); json.dump(v, open(p, "w")); print(f"  cached {name} ({len(v)})", flush=True); return v

t0 = time.time()
D = json.load(open(CACHE / "target_detail.json"))          # entity -> acc, date (from stage 1b)
entries = sorted({k.split("_")[0] for k in D})
print(f"entities {len(D):,} over {len(entries):,} entries", flush=True)

print("1. true non-polymer composition per entry", flush=True)
QC = """query($ids:[String!]!){entries(entry_ids:$ids){rcsb_id
  nonpolymer_entities{nonpolymer_comp{chem_comp{id formula_weight}}}}}"""
def comps(pdbs):
    out = {}
    def one(i):
        r = post({"query": QC, "variables": {"ids": pdbs[i:i + 50]}})
        got = {}
        for e in ((r or {}).get("data", {}).get("entries") or []):
            if not e: continue
            cs = []
            for n in (e.get("nonpolymer_entities") or []):
                cc = ((n or {}).get("nonpolymer_comp") or {}).get("chem_comp") or {}
                if cc.get("id"): cs.append([cc["id"], cc.get("formula_weight") or 0])
            got[e["rcsb_id"]] = cs
        return got
    chunks = list(range(0, len(pdbs), 50))
    with ThreadPoolExecutor(8) as ex:
        for k, got in enumerate(ex.map(one, chunks)):
            out.update(got)
            if k % 100 == 0: print(f"    comps {len(out):,}/{len(pdbs):,}", flush=True)
    return out
C = cached("entry_comps", lambda: comps(entries))
print(f"   composition for {len(C):,} entries [{time.time()-t0:.0f}s]", flush=True)

def real_ligands(pdb):
    return [c for c, mw in C.get(pdb, []) if c not in JUNK and (mw or 0) >= MINMW]

print("2. apo / holo per accession from real composition", flush=True)
apo, holo_new = {}, {}
for eid, v in D.items():
    pdb, d, accs = eid.split("_")[0], v["d"], v["acc"]
    if not d or not accs: continue
    rl = real_ligands(pdb)
    for a in accs:
        if not rl and (a not in apo or d < apo[a]): apo[a] = d
        if rl and d > CUTOFF and (a not in holo_new or d < holo_new[a]): holo_new[a] = d
print(f"   accessions with a real-ligand entry released after {CUTOFF}: {len(holo_new):,}", flush=True)
print(f"   accessions with a ligand-free entry (additives allowed): {len(apo):,}", flush=True)

print("3. exclusions", flush=True)
CBI = json.load(open(CACHE / "cb_entry_info.json")); EVI = json.load(open(CACHE / "eval_entry_info.json"))
csb = json.load(open(CP / "phase277/cryptic_benchmark.json")); csb99 = json.load(open(CP / "phase277/cryptic_entries.json"))
pros = json.load(open(CP / "phase313/phase313b_manifest.json"))
cb_acc = {a for v in CBI.values() for a in v["acc"]}
ev_acc = ({a for v in EVI.values() for a in v["acc"]} | {r["uniprot"] for r in pros if r.get("uniprot")}
          | {r["accession"] for r in (csb + csb99) if r.get("accession")})
BAD_ACC = cb_acc | ev_acc
bad_pdbs = {p.upper() for p in CBI} | {p.upper() for p in EVI}
print(f"   CryptoBench+eval accessions {len(BAD_ACC):,} | their entries {len(bad_pdbs):,}", flush=True)

print("4. 30% identity clusters", flush=True)
ent2cl, cl = {}, 0
for line in open(CLUST):
    ids = line.split()
    if not ids: continue
    for e in ids: ent2cl[e.strip().upper()] = cl
    cl += 1
print(f"   cluster file: {len(ent2cl):,} entities in {cl:,} clusters", flush=True)
BAD_CL = {ent2cl[e] for e in ent2cl if e.split("_")[0] in bad_pdbs}
print(f"   contaminated clusters (any entity of a CryptoBench or evaluation entry) {len(BAD_CL):,}", flush=True)
acc_cl = {}
for eid, v in D.items():
    c = ent2cl.get(eid.upper())
    if c is None: continue
    for a in v["acc"]: acc_cl.setdefault(a, set()).add(c)
cov = sum(1 for a in holo_new if a in acc_cl) / max(len(holo_new), 1)
print(f"   cluster coverage of candidate accessions {cov:.0%}", flush=True)

print("5. census", flush=True)
def report(require_apo_first, lbl):
    both = set(holo_new) & set(apo)
    sel = {a for a in both if apo[a] < holo_new[a]} if require_apo_first else set(both)
    noacc = sel - BAD_ACC
    nohom = {a for a in noacc if not (acc_cl.get(a, set()) & BAD_CL)}
    rows = [("accessions with a post-cutoff real ligand", len(holo_new)),
            ("  ... that also have a ligand-free entry", len(both)),
            (f"  ... {lbl}", len(sel)),
            ("  ... minus CryptoBench and evaluation accessions", len(noacc)),
            ("  ... minus 30% homologs of either (CANDIDATES)", len(nohom))]
    w = max(len(r[0]) for r in rows)
    print(f"\n   === {lbl} ===", flush=True)
    for k, v in rows: print(f"   {k:<{w}} {v:>7,}", flush=True)
    print(f"   homology screen removed {len(noacc)-len(nohom):,} of {len(noacc):,} "
          f"({(len(noacc)-len(nohom))/max(len(noacc),1):.0%})", flush=True)
    print(f"   projected strictly cryptic at CryptoBench's 8.8-13%: "
          f"{len(nohom)*0.088:,.0f} to {len(nohom)*0.13:,.0f} chains", flush=True)
    return sorted(nohom), dict(rows)
ca, ra = report(False, "no date requirement (training data only needs a pair)")
cb, rb = report(True, "apo predates the new holo (prospective-style)")
json.dump({"minmw": MINMW, "any_order": {"counts": ra, "candidates": ca},
           "apo_first": {"counts": rb, "candidates": cb}},
          open(CACHE / "census333c_result.json", "w"))
print(f"\ndone [{(time.time()-t0)/60:.1f} min] -> {CACHE/'census333c_result.json'}", flush=True)
