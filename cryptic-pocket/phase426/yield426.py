#!/usr/bin/env python3
"""Phase 426 measurement 4: the pairing-only yield, measured on a random sample rather than
extrapolated from CryptoBench's 0.91%.

scope426.md section 13 projected ~313 pairs from CryptoBench's own yield, which bundled a crypticity
filter and a decade of curation decisions. A pairing-only rebuild has a different funnel, so this
measures it directly: draw a random sample of post-cutoff X-ray protein entries carrying a ligand, and
run the pairing logic on metadata alone.

Per sampled holo entry, in order:
  1. does it carry a non-trivial ligand?  (weight >= 150, not a buffer/ion/sugar)
  2. does it map to exactly one UniProt accession?
  3. does that accession have an APO sibling -- an entry with no non-trivial ligand, any date?
  4. is it sibling-clean -- no PRE-cutoff sibling with a non-trivial ligand?
Also records the distinct-accession count, because a population of N pairs drawn from far fewer
proteins has an effective size of the protein count, not N.

Conservative by construction: "apo" here means ligand-free ANYWHERE, while a real pair only needs the
SITE to be free, so the measured pairing rate is a lower bound.

usage: yield426.py <n_sample> <seed> <out.json>
"""
import json, sys, time, urllib.error, urllib.request
from pathlib import Path
import numpy as np

N_SAMPLE, SEED, OUT_P = int(sys.argv[1]), int(sys.argv[2]), Path(sys.argv[3])
CUTOFF = "2023-06-01"
SEARCH = "https://search.rcsb.org/rcsbsearch/v2/query"
GQL = "https://data.rcsb.org/graphql"
UA = {"User-Agent": "research-script/1.0", "Content-Type": "application/json"}
IGNORE = set(json.loads((Path(__file__).resolve().parent / "out" /
                         "phase426_siblings.json").read_text())["ignore"])


def post(url, body, tries=4):
    req = urllib.request.Request(url, data=json.dumps(body).encode(), headers=UA)
    for t in range(tries):
        try:
            with urllib.request.urlopen(req, timeout=120) as r:
                raw = r.read()
            return json.loads(raw) if raw.strip() else {}
        except urllib.error.HTTPError as e:
            if e.code == 204:
                return {}
            if t == tries - 1 or e.code < 500:
                raise
        except (urllib.error.URLError, TimeoutError):
            if t == tries - 1:
                raise
        time.sleep(1.5 * (t + 1))
    return {}


def term(attr, op, val):
    return {"type": "terminal", "service": "text",
            "parameters": {"attribute": attr, "operator": op, "value": val}}


POOL = {"query": {"type": "group", "logical_operator": "and", "nodes": [
            term("entity_poly.rcsb_entity_polymer_type", "exact_match", "Protein"),
            term("exptl.method", "exact_match", "X-RAY DIFFRACTION"),
            term("rcsb_accession_info.initial_release_date", "greater", CUTOFF),
            term("rcsb_entry_info.nonpolymer_entity_count", "greater", 0)]},
        "return_type": "entry",
        "request_options": {"paginate": {"start": 0, "rows": 10000},
                            "results_content_type": ["experimental"]}}

ids, start = [], 0
while True:
    POOL["request_options"]["paginate"]["start"] = start
    d = post(SEARCH, POOL)
    hits = [h["identifier"] for h in d.get("result_set", [])]
    ids += hits
    if not hits or len(ids) >= d.get("total_count", 0):
        break
    start += len(hits)
    time.sleep(0.2)
print("post-cutoff X-ray protein entries with a non-polymer entity: %d" % len(ids), flush=True)

rng = np.random.RandomState(SEED)
samp = sorted(rng.choice(sorted(set(ids)), size=min(N_SAMPLE, len(set(ids))), replace=False).tolist())
print("random sample of %d (seed %d)" % (len(samp), SEED), flush=True)

GQ = ('query($ids:[String!]!){entries(entry_ids:$ids){rcsb_id '
      'rcsb_accession_info{initial_release_date} '
      'nonpolymer_entities{nonpolymer_comp{chem_comp{id formula_weight}}} '
      'polymer_entities{rcsb_polymer_entity_container_identifiers{'
      'reference_sequence_identifiers{database_name database_accession}}}}}')


def details(idlist):
    out = {}
    for i in range(0, len(idlist), 120):
        d = post(GQL, {"query": GQ, "variables": {"ids": idlist[i:i + 120]}})
        assert "errors" not in d, d["errors"][:1]
        for e in (d["data"]["entries"] or []):
            comps = []
            for ne in (e.get("nonpolymer_entities") or []):
                cc = ((ne or {}).get("nonpolymer_comp") or {}).get("chem_comp") or {}
                if cc.get("id"):
                    comps.append((cc["id"], cc.get("formula_weight") or 0.0))
            accs = set()
            for pe in (e.get("polymer_entities") or []):
                for rs in (((pe.get("rcsb_polymer_entity_container_identifiers") or {})
                            .get("reference_sequence_identifiers")) or []):
                    if (rs or {}).get("database_name") == "UniProt" and rs.get("database_accession"):
                        accs.add(rs["database_accession"])
            out[e["rcsb_id"]] = dict(
                release=((e["rcsb_accession_info"] or {}).get("initial_release_date") or "")[:10],
                comps=comps, accs=sorted(accs))
        time.sleep(0.2)
    return out


def heavy(comps):
    return [c for c, w in comps if c not in IGNORE and (w or 0) >= 150]


DET = details(samp)
print("details fetched for %d of %d" % (len(DET), len(samp)), flush=True)

rows, SIBCACHE = [], {}
for n, pid in enumerate(samp, 1):
    v = DET.get(pid)
    if v is None:
        rows.append(dict(pdb=pid, stage="no_details")); continue
    lig = heavy(v["comps"])
    if not lig:
        rows.append(dict(pdb=pid, stage="no_real_ligand", comps=[c for c, _ in v["comps"]][:6]))
        continue
    if len(v["accs"]) != 1:
        rows.append(dict(pdb=pid, stage="accs_%d" % len(v["accs"]), ligand=lig[:3]))
        continue
    acc = v["accs"][0]
    if acc not in SIBCACHE:
        q = {"query": term("rcsb_polymer_entity_container_identifiers."
                           "reference_sequence_identifiers.database_accession", "exact_match", acc),
             "return_type": "entry",
             "request_options": {"paginate": {"start": 0, "rows": 500},
                                 "results_content_type": ["experimental"]}}
        sib_ids = [h["identifier"] for h in (post(SEARCH, q) or {}).get("result_set", [])]
        SIBCACHE[acc] = details(sib_ids) if sib_ids else {}
        time.sleep(0.15)
    sib = SIBCACHE[acc]
    apo = [s for s, sv in sib.items() if s != pid and not heavy(sv["comps"])]
    pre_lig = [s for s, sv in sib.items()
               if s != pid and sv["release"] and sv["release"] <= CUTOFF and heavy(sv["comps"])]
    rows.append(dict(pdb=pid, stage="paired" if apo else "no_apo_sibling", uniprot=acc,
                     ligand=lig[:3], n_sib=len(sib), n_apo=len(apo), apo=apo[:4],
                     n_pre_ligand=len(pre_lig), clean=bool(apo and not pre_lig)))
    if n % 25 == 0 or n == len(samp):
        print("  %3d/%d" % (n, len(samp)), flush=True)
        OUT_P.write_text(json.dumps(dict(cutoff=CUTOFF, pool=len(set(ids)), seed=SEED,
                                         sample=samp, rows=rows, complete=False), indent=1))

import collections
ST = collections.Counter(r["stage"] for r in rows)
paired = [r for r in rows if r["stage"] == "paired"]
clean = [r for r in paired if r["clean"]]
print("\nfunnel over the sample of %d:" % len(rows))
for k in ("no_details", "no_real_ligand", "accs_0", "accs_2", "accs_3", "no_apo_sibling", "paired"):
    if ST.get(k):
        print("   %-18s %4d  (%.1f%%)" % (k, ST[k], 100.0 * ST[k] / len(rows)))
mult = sum(v for k, v in ST.items() if k.startswith("accs_") and k != "accs_1")
if mult:
    print("   (multi/zero-accession entries counted above as accs_*: %d)" % mult)
print("\npairable: %d / %d = %.1f%%" % (len(paired), len(rows), 100.0 * len(paired) / len(rows)))
print("sibling-clean among pairable: %d / %d = %.1f%%"
      % (len(clean), len(paired), 100.0 * len(clean) / max(len(paired), 1)))
print("distinct UniProt accessions: pairable %d, clean %d"
      % (len({r["uniprot"] for r in paired}), len({r["uniprot"] for r in clean})))

p, n = len(paired) / len(rows), len(rows)
se = (p * (1 - p) / n) ** 0.5
pc = len(clean) / max(len(paired), 1)
print("\nPROJECTION onto the %d-entry pool:" % len(set(ids)))
print("   pairable  %6.0f  [95%% CI %.0f .. %.0f]"
      % (p * len(set(ids)), (p - 1.96 * se) * len(set(ids)), (p + 1.96 * se) * len(set(ids))))
print("   of those sibling-clean %.0f, contaminated %.0f"
      % (p * len(set(ids)) * pc, p * len(set(ids)) * (1 - pc)))

OUT_P.write_text(json.dumps(dict(cutoff=CUTOFF, pool=len(set(ids)), seed=SEED, n_sample=len(rows),
                                 stages=dict(ST), n_paired=len(paired), n_clean=len(clean),
                                 rate_paired=p, rate_clean_given_paired=pc, se_paired=se,
                                 distinct_uniprot_paired=len({r["uniprot"] for r in paired}),
                                 distinct_uniprot_clean=len({r["uniprot"] for r in clean}),
                                 sample=samp, rows=rows, complete=True), indent=1))
print("\nwrote %s" % OUT_P)
