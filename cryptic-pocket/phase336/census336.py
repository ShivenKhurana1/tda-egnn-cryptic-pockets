#!/usr/bin/env python3
"""Phase 336a: how much strictly cryptic training supply exists in the whole PDB, not just the post-CryptoBench window.

Phase 333 stage 1 counted only accessions whose ligand-bound entry was released after 2024-05-08, because it was framed as
"new data since CryptoBench" and its candidates later became the prospective TEST set. Training data has no date requirement:
it needs a verified apo-holo pair and homology cleanliness against the evaluations. This census drops the date requirement and
counts the whole X-ray <= 3.0 A protein PDB.

GATE A, fixed in scope336.md before this ran: candidate accessions surviving every exclusion must project at least 100 strictly
cryptic chains at CryptoBench's own 8.8% floor, so at least 1,136 accessions. Below that, STOP, because an instrument whose
retrain margin is 0.02 cannot resolve less.

Exclusions, by accession and by 30% identity cluster, both directions: CryptoBench train and test, the 2,401 benchmark pairs,
the 99 cryptic-site chains, Phase 313's 48, PocketMiner, and all 731 Phase 333 accessions (which protects the 65 prospective
chains). CryptoBench training homologs are excluded too, although evaluation cleanliness does not require it, because
CryptoBench's folds were clustered by its own method and a fold assignment made from RCSB clusters could leak across folds.

A real ligand here is a component that is not on the stage 2e hard additive list and weighs 150 to 1200 Da. The mining stage
applies the full stage 2e rule, which also rescues flagged sub-floor ligands, so this count is the conservative one.
usage: census336.py <cache_dir> <bioproj_root> <clusters-by-entity-30.txt>"""
import json, sys, time, urllib.request, urllib.error
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

CACHE, ROOT, CLUST = Path(sys.argv[1]), Path(sys.argv[2]), Path(sys.argv[3])
CP = ROOT / "cryptic-pocket"
SHARDS = CACHE / "shards336"; SHARDS.mkdir(parents=True, exist_ok=True)
SEARCH, G = "https://search.rcsb.org/rcsbsearch/v2/query", "https://data.rcsb.org/graphql"
MINMW, MAXMW = 150.0, 1200.0
GATE_A = 1136

# stage 2e hard additive list, verbatim from phase333/sites333b.py: buffers, PEGs and cryoprotectants, phasing agents, ions and
# small acids, lipids and detergents. A component on this list is never a ligand however it is flagged.
BUFFER = """BTB BCN MPO NHE TRS EPE MES IMD B3P TAM CAC ADA BIS TAPS EPES MOPS HEPS POP TRIS 2HT MLI"""
PEGS = """1PG ETE FWN P4K PG6 TOE O4B PGO PE3 PE5 PGR PGQ DIO 2PE P33 XPE 7PE 1PE PEG PG4 PGE P6G PE4 PE8 12P 15P
         SUC TRE MPD MRD BU1 BU2 BU3 PDO IPA MOH EOH ETH GOL EDO"""
HEAVY = """HO3 IR0 TEW MOO WO4 PT PT4 AU AU3 EMC SM YB LU EU GD TB PB OS IR TA 4MO 6MO HG CD CS RB SR BA IUM UNX UNK UNL"""
IONS = """HOH DOD SO4 PO4 PI NA CL K MG CA ZN MN FE FE2 NI CO CU CU1 F BR IOD NO3 CO3 NH4 AZI SCN CN ACT ACY FMT OXL
          CIT FLC TLA TAR SIN BME DTT DTU TCE ACN DMS DMF GFX"""
LIPID = """OCT HEX C8E BOG LDA PLM MYR OLA STE SPD SPM EEE ACE"""
HARD = set((BUFFER + " " + PEGS + " " + HEAVY + " " + IONS + " " + LIPID).split())


def post(url, payload, tries=5):
    for i in range(tries):
        try:
            req = urllib.request.Request(url, json.dumps(payload).encode(), {"Content-Type": "application/json"})
            with urllib.request.urlopen(req, timeout=300) as r:
                return json.load(r)
        except urllib.error.HTTPError as e:
            if e.code == 204:
                return None
            if i == tries - 1:
                raise RuntimeError(f"{e.code} {e.read().decode()[:200]}")
        except Exception:
            if i == tries - 1:
                raise
        time.sleep(2 * (i + 1))


def N(a, o, v):
    return {"type": "terminal", "service": "text", "parameters": {"attribute": a, "operator": o, "value": v}}


BASE = [N("exptl.method", "exact_match", "X-RAY DIFFRACTION"),
        N("rcsb_entry_info.resolution_combined", "less_or_equal", 3.0),
        N("rcsb_entry_info.polymer_entity_count_protein", "greater", 0)]
DATE = "rcsb_accession_info.initial_release_date"


def window(lo, hi):
    """Entry ids released in [lo, hi). The search API cannot paginate past 10,000, so a window that holds more is split."""
    q = {"query": {"type": "group", "logical_operator": "and",
                   "nodes": BASE + [N(DATE, "range", {"from": lo, "to": hi, "include_lower": True, "include_upper": False})]},
         "return_type": "entry",
         "request_options": {"paginate": {"start": 0, "rows": 1}, "results_content_type": ["experimental"]}}
    r = post(SEARCH, q)
    total = (r or {}).get("total_count", 0)
    if total == 0:
        return []
    if total > 9000:
        mid = midpoint(lo, hi)
        if mid in (lo, hi):
            raise RuntimeError(f"cannot split {lo}..{hi} holding {total}")
        return window(lo, mid) + window(mid, hi)
    out, start = [], 0
    while True:
        q["request_options"]["paginate"] = {"start": start, "rows": 10000}
        r = post(SEARCH, q)
        ids = [h["identifier"] for h in (r or {}).get("result_set", [])]
        out += ids
        start += 10000
        if not ids or start >= total:
            break
    print(f"    {lo}..{hi}: {len(out):,}", flush=True)
    return out


def midpoint(lo, hi):
    from datetime import date
    a, b = date.fromisoformat(lo), date.fromisoformat(hi)
    return (a + (b - a) / 2).isoformat()


Q = """query($ids:[String!]!){entries(entry_ids:$ids){rcsb_id
  rcsb_accession_info{initial_release_date}
  nonpolymer_entities{nonpolymer_comp{chem_comp{id formula_weight}}}
  polymer_entities{rcsb_id
    rcsb_polymer_entity_container_identifiers{reference_sequence_identifiers{database_name database_accession}}}}}"""


def reduce_entry(e):
    """[date, has_real_ligand, {entity_suffix: [uniprot accessions]}]"""
    comps = []
    for n in (e.get("nonpolymer_entities") or []):
        cc = ((n or {}).get("nonpolymer_comp") or {}).get("chem_comp") or {}
        if cc.get("id"):
            comps.append((cc["id"], cc.get("formula_weight") or 0))
    real = any(c not in HARD and MINMW <= (mw or 0) <= MAXMW for c, mw in comps)
    ents = {}
    for p in (e.get("polymer_entities") or []):
        if not p:
            continue
        refs = ((p.get("rcsb_polymer_entity_container_identifiers") or {}).get("reference_sequence_identifiers")) or []
        accs = sorted({r["database_accession"] for r in refs
                       if (r.get("database_name") or "").lower().startswith("uniprot") and r.get("database_accession")})
        ents[p["rcsb_id"].split("_")[-1]] = accs
    return [(e.get("rcsb_accession_info") or {}).get("initial_release_date"), real, ents]


def fetch(entries):
    """Entry detail in 50-entry shards, each cached on disk so a stall costs one shard, not the run."""
    chunks = [entries[i:i + 50] for i in range(0, len(entries), 50)]
    todo = [i for i in range(len(chunks)) if not (SHARDS / f"{i:05d}.json").exists()]
    print(f"   {len(chunks):,} shards, {len(todo):,} to fetch", flush=True)

    def one(i):
        r = post(G, {"query": Q, "variables": {"ids": chunks[i]}})
        got = {e["rcsb_id"]: reduce_entry(e) for e in ((r or {}).get("data", {}).get("entries") or []) if e}
        json.dump(got, open(SHARDS / f"{i:05d}.json", "w"))
        return i

    if todo:
        with ThreadPoolExecutor(8) as ex:
            for k, _ in enumerate(ex.map(one, todo)):
                if k % 200 == 0:
                    print(f"    shard {k:,}/{len(todo):,}", flush=True)
    D = {}
    for i in range(len(chunks)):
        D.update(json.load(open(SHARDS / f"{i:05d}.json")))
    return D


t0 = time.time()
print("1. every X-ray <= 3.0 A protein entry, by release-date window", flush=True)
E = CACHE / "entries336.json"
if E.exists():
    entries = json.load(open(E))
else:
    entries = sorted(set(window("1970-01-01", "2027-01-01")))
    json.dump(entries, open(E, "w"))
print(f"   entries {len(entries):,} [{time.time()-t0:.0f}s]", flush=True)

print("2. per entry: release date, real-ligand composition, entity accessions", flush=True)
D = fetch(entries)
print(f"   detail for {len(D):,} entries [{time.time()-t0:.0f}s]", flush=True)

print("3. apo / holo per accession", flush=True)
apo, holo = {}, {}
acc_ents = {}
for pdb, (d, real, ents) in D.items():
    for suf, accs in ents.items():
        for a in accs:
            acc_ents.setdefault(a, set()).add(f"{pdb}_{suf}".upper())
    if not d:
        continue
    accs = {a for v in ents.values() for a in v}
    for a in accs:
        if real:
            if a not in holo or d < holo[a]:
                holo[a] = d
        else:
            if a not in apo or d < apo[a]:
                apo[a] = d
print(f"   accessions with a real-ligand entry {len(holo):,}", flush=True)
print(f"   accessions with a ligand-free entry {len(apo):,}", flush=True)
print(f"   accessions seen at all {len(acc_ents):,}", flush=True)

print("4. protected accessions", flush=True)
CBI = json.load(open(CACHE / "cb_entry_info.json"))
EVI = json.load(open(CACHE / "eval_entry_info.json"))
csb = json.load(open(CP / "phase277/cryptic_benchmark.json"))
csb99 = json.load(open(CP / "phase277/cryptic_entries.json"))
pros = json.load(open(CP / "phase313/phase313b_manifest.json"))
p333 = json.load(open(CP / "phase333/census333c_result.json"))["any_order"]["candidates"]
p333s = [r["accession"] for r in json.load(open(CP / "phase333/final333_strict.json"))]
cb_acc = {a for v in CBI.values() for a in v["acc"]}
ev_acc = ({a for v in EVI.values() for a in v["acc"]} | {r["uniprot"] for r in pros if r.get("uniprot")}
          | {r["accession"] for r in (csb + csb99) if r.get("accession")} | set(p333) | set(p333s))
BAD_ACC = cb_acc | ev_acc
bad_pdbs = {p.upper() for p in CBI} | {p.upper() for p in EVI}
assert set(p333s) <= set(p333), "the 65 prospective chains must sit inside the 731 accessions"
print(f"   CryptoBench {len(cb_acc):,} | evaluations and Phase 333 {len(ev_acc):,} | union {len(BAD_ACC):,}", flush=True)

print("5. 30% identity clusters", flush=True)
ent2cl, ncl = {}, 0
for line in open(CLUST):
    ids = line.split()
    if not ids:
        continue
    for e in ids:
        ent2cl[e.strip().upper()] = ncl
    ncl += 1
print(f"   cluster file: {len(ent2cl):,} entities in {ncl:,} clusters", flush=True)
bad_ents = {e for a in BAD_ACC for e in acc_ents.get(a, ())} | {e for e in ent2cl if e.split("_")[0] in bad_pdbs}
BAD_CL = {ent2cl[e] for e in bad_ents if e in ent2cl}
acc_cl = {a: {ent2cl[e] for e in es if e in ent2cl} for a, es in acc_ents.items()}
print(f"   protected entities {len(bad_ents):,} -> contaminated clusters {len(BAD_CL):,}", flush=True)
both = set(holo) & set(apo)
cov = sum(1 for a in both if acc_cl.get(a)) / max(len(both), 1)
print(f"   cluster coverage of paired accessions {cov:.0%}", flush=True)

print("6. census", flush=True)
noacc = both - BAD_ACC
nohom = {a for a in noacc if not (acc_cl.get(a, set()) & BAD_CL)}
rows = [("accessions with a real-ligand entry", len(holo)),
        ("  ... that also have a ligand-free entry", len(both)),
        ("  ... minus CryptoBench, evaluation and Phase 333 accessions", len(noacc)),
        ("  ... minus 30% homologs of any of them (CANDIDATES)", len(nohom))]
w = max(len(r[0]) for r in rows)
for k, v in rows:
    print(f"   {k:<{w}} {v:>8,}", flush=True)
print(f"   homology screen removed {len(noacc)-len(nohom):,} of {len(noacc):,} "
      f"({(len(noacc)-len(nohom))/max(len(noacc),1):.0%}), Phase 333 saw 38%", flush=True)
lo, hi = len(nohom) * 0.088, len(nohom) * 0.13
print(f"   projected strictly cryptic at CryptoBench's 8.8-13%: {lo:,.0f} to {hi:,.0f} chains", flush=True)
print(f"   at the Phase 333 realised yield of 9.0% of candidate accessions: {len(nohom)*0.090:,.0f} chains", flush=True)
# post-cutoff candidates are the Phase 333 universe and stay out of training; reported to show what the date drop bought
post = {a for a in nohom if holo[a] > "2024-05-08"}
print(f"   of the candidates, {len(post):,} have their first real ligand after 2024-05-08 "
      f"and {len(nohom)-len(post):,} are pre-cutoff supply Phase 333 never counted", flush=True)
verdict = "PASS" if lo >= 100 else "STOP"
print(f"\n   GATE A ({GATE_A:,} accessions needed for 100 chains at the 8.8% floor): {verdict}", flush=True)
json.dump({"gate_a": GATE_A, "verdict": verdict, "counts": dict(rows),
           "projected_low": lo, "projected_high": hi, "post_cutoff": len(post),
           "candidates": sorted(nohom), "apo_date": {a: apo[a] for a in sorted(nohom)},
           "holo_date": {a: holo[a] for a in sorted(nohom)}},
          open(CACHE / "census336_result.json", "w"))
print(f"\ndone [{(time.time()-t0)/60:.1f} min] -> {CACHE/'census336_result.json'}", flush=True)
