#!/usr/bin/env python3
"""Phase 426 scoping measurement: release dates of every CryptoBench apo and holo entry.

The question a post-cutoff population build must answer first is whether one already exists inside
the data this project ships. CryptoBench's mapping carries 942 apo/holo pairs; this asks RCSB when
each entry was released and strata them against Boltz-2's 2023-06-01 training cutoff.

No token, no user data, generic User-Agent. RCSB's public GraphQL data API only.

usage: dates426.py <mapping.csv> <out.json>
"""
import csv, json, sys, time, urllib.request
from pathlib import Path

MAP_P, OUT_P = Path(sys.argv[1]), Path(sys.argv[2])
CUTOFF = "2023-06-01"                       # scope424.md, quoted twice from the Boltz-2 report
URL = "https://data.rcsb.org/graphql"
Q = ('query($ids:[String!]!){entries(entry_ids:$ids){rcsb_id '
     'rcsb_accession_info{initial_release_date deposit_date revision_date} '
     'rcsb_entry_info{resolution_combined experimental_method}}}')


def fetch(ids):
    body = json.dumps({"query": Q, "variables": {"ids": ids}}).encode()
    req = urllib.request.Request(URL, data=body, headers={
        "Content-Type": "application/json", "User-Agent": "research-script/1.0"})
    with urllib.request.urlopen(req, timeout=120) as r:
        d = json.load(r)
    assert "errors" not in d, d["errors"][:1]
    return d["data"]["entries"]


rows = list(csv.DictReader(open(MAP_P)))
ids = sorted({r["apo_pdb"].upper() for r in rows} | {r["holo_pdb"].upper() for r in rows})
print("%d pairs, %d distinct entries to date" % (len(rows), len(ids)), flush=True)

INFO = {}
for i in range(0, len(ids), 150):
    chunk = ids[i:i + 150]
    for e in fetch(chunk):
        ai = e["rcsb_accession_info"] or {}
        ei = e["rcsb_entry_info"] or {}
        rc = ei.get("resolution_combined") or []
        INFO[e["rcsb_id"]] = dict(release=(ai.get("initial_release_date") or "")[:10],
                                  deposit=(ai.get("deposit_date") or "")[:10],
                                  revision=(ai.get("revision_date") or "")[:10],
                                  method=ei.get("experimental_method"),
                                  resolution=(rc[0] if rc else None))
    print("  %d/%d" % (len(INFO), len(ids)), flush=True)
    time.sleep(0.3)

missing = [p for p in ids if p not in INFO]
print("missing from RCSB: %d %s" % (len(missing), missing[:6]), flush=True)

out = []
for r in rows:
    a, h = r["apo_pdb"].upper(), r["holo_pdb"].upper()
    ia, ih = INFO.get(a, {}), INFO.get(h, {})
    out.append(dict(apo="%s_%s" % (r["apo_pdb"], r["apo_chain"]), holo="%s_%s" % (r["holo_pdb"], r["holo_chain"]),
                    split=r["split"], ligand=r["ligand"], uniprot=r["uniprot_id"], pRMSD=r["pRMSD"],
                    apo_release=ia.get("release"), holo_release=ih.get("release"),
                    holo_deposit=ih.get("deposit"), holo_method=ih.get("method"),
                    holo_res=ih.get("resolution"),
                    post=bool(ih.get("release") and ih["release"] > CUTOFF)))

post = [q for q in out if q["post"]]
print()
print("holo entries released AFTER %s: %d of %d" % (CUTOFF, len(post), len(out)))
import collections
print("  by split:", dict(collections.Counter(q["split"] for q in post)))
print("  earliest/latest holo release overall: %s .. %s"
      % (min(q["holo_release"] for q in out if q["holo_release"]),
         max(q["holo_release"] for q in out if q["holo_release"])))
for q in sorted(post, key=lambda z: z["holo_release"]):
    print("   %-10s %-10s %-5s %-6s %s  (apo released %s)"
          % (q["apo"], q["holo"], q["split"], q["ligand"], q["holo_release"], q["apo_release"]))

OUT_P.write_text(json.dumps(dict(cutoff=CUTOFF, n_pairs=len(out), n_post=len(post),
                                 missing=missing, entries=INFO, pairs=out), indent=1))
print("\nwrote %s" % OUT_P)
