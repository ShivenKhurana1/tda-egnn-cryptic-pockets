#!/usr/bin/env python3
"""Phase 336b prep: the three inputs the Phase 333 stage 2e labeller expects, rebuilt for the Phase 336 candidates.

sites333b.py reads an entity table, an entry composition table and an entity metadata table that Phase 333 built only for
accessions with a post-cutoff ligand entry. This writes the same three files for the 3,719 Phase 336 candidates, so the
labelling code itself can be reused without a line changed.
  ents336.json             entity -> {acc, d}            from the census shards
  entry_comps336.json      entry  -> [[comp, weight]]    fetched here, needed for the stage 2e kept-ligand rule
  cand_entity_meta336.json entity -> {ch, res}           fetched here
usage: prep336.py <cache_dir>"""
import json, sys, time, urllib.request, urllib.error
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

CACHE = Path(sys.argv[1]); SHARDS = CACHE / "shards336"
G = "https://data.rcsb.org/graphql"


def post(p, tries=5):
    for i in range(tries):
        try:
            req = urllib.request.Request(G, json.dumps(p).encode(), {"Content-Type": "application/json"})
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


def threaded(ids, q, parse, step, label):
    out = {}
    chunks = list(range(0, len(ids), step))

    def one(i):
        r = post({"query": q, "variables": {"ids": ids[i:i + step]}})
        return parse(r)
    with ThreadPoolExecutor(8) as ex:
        for k, got in enumerate(ex.map(one, chunks)):
            out.update(got)
            if k % 100 == 0:
                print(f"    {label} {len(out):,}/{len(ids):,}", flush=True)
    return out


t0 = time.time()
cand = set(json.load(open(CACHE / "census336_result.json"))["candidates"])
print(f"candidates {len(cand):,}", flush=True)

print("1. candidate entities from the census shards", flush=True)
ents = {}
for p in sorted(SHARDS.glob("*.json")):
    for pdb, (d, _real, es) in json.load(open(p)).items():
        for suf, accs in es.items():
            keep = sorted(set(accs) & cand)
            if keep:
                ents[f"{pdb}_{suf}"] = {"acc": keep, "d": d}
entries = sorted({e.split("_")[0] for e in ents})
print(f"   entities {len(ents):,} over {len(entries):,} entries [{time.time()-t0:.0f}s]", flush=True)
json.dump(ents, open(CACHE / "ents336.json", "w"))

print("2. non-polymer composition per candidate entry", flush=True)
f = CACHE / "entry_comps336.json"
if f.exists():
    print("   cached", flush=True)
else:
    QC = """query($ids:[String!]!){entries(entry_ids:$ids){rcsb_id
      nonpolymer_entities{nonpolymer_comp{chem_comp{id formula_weight}}}}}"""

    def pc(r):
        got = {}
        for e in ((r or {}).get("data", {}).get("entries") or []):
            if not e:
                continue
            cs = []
            for n in (e.get("nonpolymer_entities") or []):
                cc = ((n or {}).get("nonpolymer_comp") or {}).get("chem_comp") or {}
                if cc.get("id"):
                    cs.append([cc["id"], cc.get("formula_weight") or 0])
            got[e["rcsb_id"]] = cs
        return got
    json.dump(threaded(entries, QC, pc, 50, "comps"), open(f, "w"))
print(f"   [{time.time()-t0:.0f}s]", flush=True)

print("3. author chains and resolution per candidate entity", flush=True)
f = CACHE / "cand_entity_meta336.json"
if f.exists():
    print("   cached", flush=True)
else:
    QM = """query($ids:[String!]!){polymer_entities(entity_ids:$ids){rcsb_id
      rcsb_polymer_entity_container_identifiers{auth_asym_ids}
      entry{rcsb_entry_info{resolution_combined}}}}"""

    def pm(r):
        got = {}
        for e in ((r or {}).get("data", {}).get("polymer_entities") or []):
            if not e:
                continue
            ch = (e["rcsb_polymer_entity_container_identifiers"] or {}).get("auth_asym_ids") or []
            res = (((e.get("entry") or {}).get("rcsb_entry_info") or {}).get("resolution_combined") or [None])[0]
            got[e["rcsb_id"]] = {"ch": ch, "res": float(res) if res else 9.9}
        return got
    json.dump(threaded(sorted(ents), QM, pm, 100, "meta"), open(f, "w"))
print(f"   [{time.time()-t0:.0f}s]", flush=True)
print(f"done [{(time.time()-t0)/60:.1f} min]", flush=True)
