#!/usr/bin/env python3
"""Phase 333 stage 1b: fix the two weak points of the first census.
 (a) apo definition. "nonpolymer_entity_count == 0" discards any structure holding a crystallisation additive, which is most of them.
     Apo is redefined as "every bound non-polymer component is in a curated additive list"; both definitions are reported.
 (b) homology. Exact accession exclusion does not remove homologs. RCSB's own precomputed sequence clusters at 30% identity are used
     to drop any candidate sharing a cluster with CryptoBench or with any reported evaluation set.
usage: census333b.py <cache_dir> <bioproj_root>"""
import json, sys, time, urllib.request, urllib.error
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

CACHE = Path(sys.argv[1]); ROOT = Path(sys.argv[2]); CP = ROOT / "cryptic-pocket"
CUTOFF = "2024-05-08"
SEARCH, GRAPHQL = "https://search.rcsb.org/rcsbsearch/v2/query", "https://data.rcsb.org/graphql"
# crystallisation additives, cryoprotectants, buffers and lone ions: present in an "apo" structure without being its ligand
JUNK = set("""HOH DOD GOL EDO PEG PG4 PGE 1PE 2PE P6G P33 XPE 7PE 12P 15P PE4 PE8 EDT MPD IPA MOH EOH ETH ACN DMS DMF
SO4 PO4 PI NA CL K MG CA ZN MN FE FE2 NI CO CU CU1 CD HG CS RB SR BA BR IOD F IUM NO3 CO3 NH4 AZI SCN CN
ACT ACY FMT OXL CIT FLC TLA TAR MLA SIN MES TRS EPE IMD BME DTT DTU TCE BU1 BU2 BU3 PDO MRD OCT HEX C8E BOG LDA
SPD SPM EEE ACE NAG NDG BMA MAN FUC GAL BGC GLC XYS SIA""".split())
def post(url, payload, tries=4):
    for i in range(tries):
        try:
            req = urllib.request.Request(url, json.dumps(payload).encode(), {"Content-Type": "application/json"})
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
def N(a, o, v): return {"type": "terminal", "service": "text", "parameters": {"attribute": a, "operator": o, "value": v}}
ACC = "rcsb_polymer_entity_container_identifiers.reference_sequence_identifiers.database_accession"
BASE = [N("exptl.method", "exact_match", "X-RAY DIFFRACTION"),
        N("rcsb_entry_info.resolution_combined", "less_or_equal", 3.0),
        N("rcsb_entry_info.polymer_entity_count_protein", "greater", 0)]

t0 = time.time()
prev = json.load(open(CACHE / "census333_result.json"))
NH = json.load(open(CACHE / "new_holo_resolved.json"))
holo_date = {}
for accs, d in NH.values():
    for a in accs:
        if d and (a not in holo_date or d < holo_date[a]): holo_date[a] = d
TARGET = sorted(holo_date)                                   # 5,676 accessions with a post-cutoff ligand-bound entry
print(f"target accessions {len(TARGET):,}", flush=True)

print("1. every X-ray <=3.0A protein entity of those accessions", flush=True)
def ents_for(accs):
    q = {"query": {"type": "group", "logical_operator": "and",
                   "nodes": BASE + [N(ACC, "in", accs)]},
         "return_type": "polymer_entity",
         "request_options": {"paginate": {"start": 0, "rows": 10000}, "results_content_type": ["experimental"]}}
    out, start = [], 0
    while True:
        q["request_options"]["paginate"]["start"] = start
        r = post(SEARCH, q)
        if not r: break
        ids = [h["identifier"] for h in r.get("result_set", [])]
        out += ids; total = r.get("total_count", 0); start += 10000
        if start >= total or not ids: break
    return out
def all_ents():
    out = []
    chunks = [TARGET[i:i + 400] for i in range(0, len(TARGET), 400)]
    with ThreadPoolExecutor(6) as ex:
        for k, v in enumerate(ex.map(ents_for, chunks)):
            out += v; print(f"    batch {k+1}/{len(chunks)}: {len(out):,} entities", flush=True)
    return sorted(set(out))
TE = cached("target_entities", all_ents)
print(f"   entities {len(TE):,} [{time.time()-t0:.0f}s]", flush=True)

print("2. per entity: accession, release date, bound components, 30% cluster", flush=True)
Q = """query($ids:[String!]!){polymer_entities(entity_ids:$ids){
  rcsb_id
  rcsb_polymer_entity_container_identifiers{reference_sequence_identifiers{database_name database_accession}}
  rcsb_cluster_membership{cluster_id identity}
  entry{rcsb_id rcsb_accession_info{initial_release_date}
        rcsb_entry_info{nonpolymer_bound_components nonpolymer_entity_count}}}}"""
def detail(ids, label):
    out = {}
    def one(i):
        r = post(GRAPHQL, {"query": Q, "variables": {"ids": ids[i:i + 100]}})
        got = {}
        for e in ((r or {}).get("data", {}).get("polymer_entities") or []):
            if not e: continue
            ref = (e["rcsb_polymer_entity_container_identifiers"] or {}).get("reference_sequence_identifiers") or []
            accs = sorted({x["database_accession"] for x in ref if x and x.get("database_name") == "UniProt"})
            cl = [c["cluster_id"] for c in (e.get("rcsb_cluster_membership") or []) if c and c.get("identity") == 30]
            en = e.get("entry") or {}
            ei = en.get("rcsb_entry_info") or {}
            got[e["rcsb_id"]] = {"acc": accs, "d": ((en.get("rcsb_accession_info") or {}).get("initial_release_date") or "")[:10],
                                 "bound": ei.get("nonpolymer_bound_components") or [],
                                 "nnp": ei.get("nonpolymer_entity_count") or 0,
                                 "c30": cl[0] if cl else None}
        return got
    chunks = list(range(0, len(ids), 100))
    with ThreadPoolExecutor(8) as ex:
        for k, got in enumerate(ex.map(one, chunks)):
            out.update(got)
            if k % 50 == 0: print(f"    {label} {len(out):,}/{len(ids):,}", flush=True)
    return out
D = cached("target_detail", lambda: detail(TE, "detail"))
print(f"   detailed {len(D):,} [{time.time()-t0:.0f}s]", flush=True)

print("3. apo under both definitions, per accession", flush=True)
def is_apo_strict(v): return v["nnp"] == 0
def is_apo_relaxed(v): return all(b in JUNK for b in v["bound"])
apo_s, apo_r, holo_new = {}, {}, {}
for v in D.values():
    for a in v["acc"]:
        d = v["d"]
        if not d: continue
        if is_apo_strict(v) and (a not in apo_s or d < apo_s[a]): apo_s[a] = d
        if is_apo_relaxed(v) and (a not in apo_r or d < apo_r[a]): apo_r[a] = d
        if (not is_apo_relaxed(v)) and d > CUTOFF and (a not in holo_new or d < holo_new[a]): holo_new[a] = d
print(f"   accessions with a strict apo {len(apo_s):,} | with a relaxed apo {len(apo_r):,} | with a post-cutoff real-ligand holo {len(holo_new):,}", flush=True)

print("4. exclusion sets, including 30% sequence clusters", flush=True)
folds = json.load(open(CP / "phase276/cryptobench_folds.json"))
cb_pdbs = sorted({p.lower() for v in folds.values() for p in v})
csb = json.load(open(CP / "phase277/cryptic_benchmark.json")); csb99 = json.load(open(CP / "phase277/cryptic_entries.json"))
pros = json.load(open(CP / "phase313/phase313b_manifest.json"))
pm_pdbs = sorted({l.strip()[:4].lower() for l in open(CACHE.parent / "pm_chains.txt") if l.strip()})
eval_pdbs = sorted({str(r[k]).lower() for r in (csb + csb99) for k in ("apo", "holo") if r.get(k)} |
                   {str(r["pdb_id"]).lower() for r in pros if r.get("pdb_id")} | set(pm_pdbs))
print(f"   CryptoBench entries {len(cb_pdbs)} | evaluation entries {len(eval_pdbs)}", flush=True)
QE = """query($ids:[String!]!){entries(entry_ids:$ids){rcsb_id polymer_entities{
  rcsb_polymer_entity_container_identifiers{reference_sequence_identifiers{database_name database_accession}}
  rcsb_cluster_membership{cluster_id identity}}}}"""
def entry_info(pdbs, label):
    out = {}
    def one(i):
        r = post(GRAPHQL, {"query": QE, "variables": {"ids": [p.upper() for p in pdbs[i:i + 50]]}})
        got = {}
        for e in ((r or {}).get("data", {}).get("entries") or []):
            if not e: continue
            accs, cls = set(), set()
            for pe in (e.get("polymer_entities") or []):
                ref = (pe.get("rcsb_polymer_entity_container_identifiers") or {}).get("reference_sequence_identifiers") or []
                accs |= {x["database_accession"] for x in ref if x and x.get("database_name") == "UniProt"}
                cls |= {c["cluster_id"] for c in (pe.get("rcsb_cluster_membership") or []) if c and c.get("identity") == 30}
            got[e["rcsb_id"].lower()] = {"acc": sorted(accs), "c30": sorted(cls)}
        return got
    with ThreadPoolExecutor(8) as ex:
        for got in ex.map(one, range(0, len(pdbs), 50)): out.update(got)
    print(f"    {label}: {len(out)}/{len(pdbs)}", flush=True)
    return out
CBI = cached("cb_entry_info", lambda: entry_info(cb_pdbs, "CryptoBench"))
EVI = cached("eval_entry_info", lambda: entry_info(eval_pdbs, "evaluation"))
cb_acc = {a for v in CBI.values() for a in v["acc"]}; cb_c30 = {c for v in CBI.values() for c in v["c30"]}
ev_acc = {a for v in EVI.values() for a in v["acc"]} | {r["uniprot"] for r in pros if r.get("uniprot")} \
         | {r["accession"] for r in (csb + csb99) if r.get("accession")}
ev_c30 = {c for v in EVI.values() for c in v["c30"]}
print(f"   CryptoBench: {len(cb_acc):,} accessions, {len(cb_c30):,} clusters | evaluation: {len(ev_acc):,} accessions, {len(ev_c30):,} clusters", flush=True)

print("5. census", flush=True)
acc_c30 = {}
for v in D.values():
    for a in v["acc"]:
        if v["c30"]: acc_c30.setdefault(a, set()).add(v["c30"])
BAD_ACC, BAD_C30 = cb_acc | ev_acc, cb_c30 | ev_c30
def run(apo, lbl):
    A = set(holo_new); both = A & set(apo)
    first = {a for a in both if apo[a] < holo_new[a]}
    noacc = first - BAD_ACC
    nohom = {a for a in noacc if not (acc_c30.get(a, set()) & BAD_C30)}
    rows = [("accessions with a post-cutoff real-ligand holo entry", len(A)),
            (f"  ... that also have an apo entry ({lbl})", len(both)),
            ("  ... whose apo predates that holo", len(first)),
            ("  ... minus CryptoBench and evaluation accessions", len(noacc)),
            ("  ... minus 30% sequence-cluster homologs (CANDIDATES)", len(nohom))]
    w = max(len(r[0]) for r in rows)
    print(f"\n   --- apo definition: {lbl} ---", flush=True)
    for k, v in rows: print(f"   {k:<{w}} {v:>7,}", flush=True)
    print(f"   homology screen removed {len(noacc)-len(nohom):,} of {len(noacc):,} ({(len(noacc)-len(nohom))/max(len(noacc),1):.0%})", flush=True)
    print(f"   projected strictly cryptic at CryptoBench's 8.8-13%: {len(nohom)*0.088:,.0f} to {len(nohom)*0.13:,.0f}", flush=True)
    return sorted(nohom), dict(rows)
cs, rs = run(apo_s, "zero non-polymer entities, strict")
cr, rr = run(apo_r, "additives only, realistic")
json.dump({"strict": {"counts": rs, "candidates": cs}, "relaxed": {"counts": rr, "candidates": cr},
           "junk_list": sorted(JUNK)}, open(CACHE / "census333b_result.json", "w"))
print(f"\ndone [{(time.time()-t0)/60:.1f} min] -> {CACHE/'census333b_result.json'}", flush=True)
