#!/usr/bin/env python3
"""Phase 333 stage 1: supply census for a cryptic-data expansion. Read-only RCSB queries, no training.
Counts UniProt accessions that (a) gained a ligand-bound X-ray entry after CryptoBench's newest entry (2024-05-08),
(b) also have a ligand-free X-ray entry released EARLIER than that holo entry (the apo-first pattern Phase 313 used),
and (c) are not CryptoBench and not any reported evaluation set. Caches every RCSB stage to disk so it can resume.
usage: census333.py <cache_dir> <bioproj_root>"""
import json, sys, time, urllib.request, urllib.error
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

CACHE = Path(sys.argv[1]); CACHE.mkdir(parents=True, exist_ok=True)
ROOT = Path(sys.argv[2]); CP = ROOT / "cryptic-pocket"
CUTOFF = "2024-05-08"
SEARCH, GRAPHQL = "https://search.rcsb.org/rcsbsearch/v2/query", "https://data.rcsb.org/graphql"

def post(url, payload, tries=4):
    for i in range(tries):
        try:
            req = urllib.request.Request(url, json.dumps(payload).encode(), {"Content-Type": "application/json"})
            with urllib.request.urlopen(req, timeout=180) as r: return json.load(r)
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
BASE = [N("exptl.method", "exact_match", "X-RAY DIFFRACTION"),
        N("rcsb_entry_info.resolution_combined", "less_or_equal", 3.0),
        N("rcsb_entry_info.polymer_entity_count_protein", "greater", 0)]

def entities(nodes, label):
    """every polymer_entity id matching the query, paged."""
    out, start, PAGE = [], 0, 10000
    while True:
        q = {"query": {"type": "group", "logical_operator": "and", "nodes": nodes}, "return_type": "polymer_entity",
             "request_options": {"paginate": {"start": start, "rows": PAGE}, "results_content_type": ["experimental"]}}
        r = post(SEARCH, q)
        if not r: break
        ids = [h["identifier"] for h in r.get("result_set", [])]
        out += ids; total = r.get("total_count", 0)
        print(f"    {label}: {len(out)}/{total}", flush=True)
        start += PAGE
        if start >= total or not ids: break
    return out

Q = """query($ids:[String!]!){polymer_entities(entity_ids:$ids){
  rcsb_id
  rcsb_polymer_entity_container_identifiers{reference_sequence_identifiers{database_name database_accession}}
  entry{rcsb_accession_info{initial_release_date}}}}"""

def resolve(ids, label):
    """entity id -> (accessions, release date). batched GraphQL."""
    out = {}
    def one(i):
        r = post(GRAPHQL, {"query": Q, "variables": {"ids": ids[i:i + 100]}})
        got = {}
        for e in ((r or {}).get("data", {}).get("polymer_entities") or []):
            if not e: continue
            ref = (e["rcsb_polymer_entity_container_identifiers"] or {}).get("reference_sequence_identifiers") or []
            accs = sorted({x["database_accession"] for x in ref if x and x.get("database_name") == "UniProt"})
            d = ((e.get("entry") or {}).get("rcsb_accession_info") or {}).get("initial_release_date") or ""
            got[e["rcsb_id"]] = [accs, d[:10]]
        return got
    chunks = list(range(0, len(ids), 100))
    with ThreadPoolExecutor(8) as ex:
        for k, got in enumerate(ex.map(one, chunks)):
            out.update(got)
            if k % 40 == 0: print(f"    {label} resolved {len(out)}/{len(ids)}", flush=True)
    return out

t0 = time.time()
print("1. enumerating RCSB", flush=True)
new_holo_ids = cached("new_holo_ids", lambda: entities(
    BASE + [N("rcsb_entry_info.nonpolymer_entity_count", "greater", 0),
            N("rcsb_accession_info.initial_release_date", "greater", CUTOFF)], "new holo"))
apo_ids = cached("apo_ids", lambda: entities(
    BASE + [N("rcsb_entry_info.nonpolymer_entity_count", "equals", 0)], "apo (any date)"))
print(f"   new holo entities {len(new_holo_ids):,} | apo entities {len(apo_ids):,} [{time.time()-t0:.0f}s]", flush=True)

print("2. resolving accessions", flush=True)
NH = cached("new_holo_resolved", lambda: resolve(new_holo_ids, "new holo"))
AP = cached("apo_resolved", lambda: resolve(apo_ids, "apo"))

# accession -> earliest new-holo date, and accession -> earliest apo date
holo_date, apo_date = {}, {}
for accs, d in NH.values():
    for a in accs:
        if d and (a not in holo_date or d < holo_date[a]): holo_date[a] = d
for accs, d in AP.values():
    for a in accs:
        if d and (a not in apo_date or d < apo_date[a]): apo_date[a] = d
print(f"   accessions with a post-cutoff holo entry {len(holo_date):,} | with any apo entry {len(apo_date):,}", flush=True)

print("3. exclusion lists", flush=True)
folds = json.load(open(CP / "phase276/cryptobench_folds.json"))
cb_pdbs = sorted({p.lower() for v in folds.values() for p in v})
pm_chains = [l.strip() for l in open(CACHE.parent / "pm_chains.txt") if l.strip()]
pm_pdbs = sorted({c[:4].lower() for c in pm_chains})
QE = """query($ids:[String!]!){entries(entry_ids:$ids){rcsb_id polymer_entities{
  rcsb_polymer_entity_container_identifiers{reference_sequence_identifiers{database_name database_accession}}}}}"""
def entry_accs(pdbs, label):
    out = {}
    def one(i):
        r = post(GRAPHQL, {"query": QE, "variables": {"ids": [p.upper() for p in pdbs[i:i + 50]]}})
        got = {}
        for e in ((r or {}).get("data", {}).get("entries") or []):
            if not e: continue
            s = set()
            for pe in (e.get("polymer_entities") or []):
                ref = (pe.get("rcsb_polymer_entity_container_identifiers") or {}).get("reference_sequence_identifiers") or []
                s |= {x["database_accession"] for x in ref if x and x.get("database_name") == "UniProt"}
            got[e["rcsb_id"].lower()] = sorted(s)
        return got
    with ThreadPoolExecutor(8) as ex:
        for got in ex.map(one, range(0, len(pdbs), 50)): out.update(got)
    print(f"    {label}: {len(out)}/{len(pdbs)} entries resolved", flush=True)
    return out
CBA = cached("cb_entry_accs", lambda: entry_accs(cb_pdbs, "CryptoBench"))
PMA = cached("pm_entry_accs", lambda: entry_accs(pm_pdbs, "PocketMiner"))

cb_acc = {a for v in CBA.values() for a in v}
pm_acc = {a for v in PMA.values() for a in v}
csb_all = {r["accession"] for r in json.load(open(CP / "phase277/cryptic_benchmark.json")) if r.get("accession")}
csb_99 = {r["accession"] for r in json.load(open(CP / "phase277/cryptic_entries.json")) if r.get("accession")}
pros = {r["uniprot"] for r in json.load(open(CP / "phase313/phase313b_manifest.json")) if r.get("uniprot")}
EVAL = csb_all | csb_99 | pros | pm_acc
print(f"   CryptoBench accessions {len(cb_acc):,} (from {len(CBA)} entries)", flush=True)
print(f"   eval accessions {len(EVAL):,} = csb2401 {len(csb_all)} + csb99 {len(csb_99)} + prospective {len(pros)} + pocketminer {len(pm_acc)}", flush=True)

print("4. census", flush=True)
A = set(holo_date)
B = set(apo_date)
both = A & B
apo_first = {a for a in both if apo_date[a] < holo_date[a]}
cand = apo_first - cb_acc - EVAL
rows = [("accessions with a post-cutoff holo entry", len(A)),
        ("  ... that also have a ligand-free entry", len(both)),
        ("  ... whose apo predates the new holo", len(apo_first)),
        ("  ... minus CryptoBench accessions", len(apo_first - cb_acc)),
        ("  ... minus every evaluation accession (CANDIDATES)", len(cand))]
w = max(len(r[0]) for r in rows)
for k, v in rows: print(f"   {k:<{w}} {v:>7,}", flush=True)
print(f"   overlap check: CryptoBench accessions among the apo-first pool {len(apo_first & cb_acc):,}; "
      f"eval accessions among it {len(apo_first & EVAL):,}", flush=True)
for lo, hi, lbl in [(0.088, 0.13, "CryptoBench strict rate 8.8-13%")]:
    print(f"   projected strictly cryptic at {lbl}: {len(cand)*lo:,.0f} to {len(cand)*hi:,.0f} chains", flush=True)
json.dump({"candidates": sorted(cand), "apo_date": {a: apo_date[a] for a in cand},
           "holo_date": {a: holo_date[a] for a in cand},
           "counts": dict(rows), "cb_acc": len(cb_acc), "eval_acc": len(EVAL)},
          open(CACHE / "census333_result.json", "w"))
print(f"done [{(time.time()-t0)/60:.1f} min] -> {CACHE/'census333_result.json'}", flush=True)
