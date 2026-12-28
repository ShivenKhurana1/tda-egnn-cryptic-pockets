#!/usr/bin/env python3
"""Phase 426 fixup: two defects in siblings426.py's classification, plus the chain lengths.

DEFECT. Two accessions (Q6PVL0, A0A9W3L9M6) returned ZERO entries from the UniProt search -- not
even the pair's own apo and holo, which must map to that accession by construction. The screen
therefore saw nothing for them and marked them clean by default. "Clean" and "nothing was visible"
are different states, so they are reclassified `unscreened`. The original flags are kept under
`clean_v1_search_blind`.

Also records each apo chain's residue count, since 425b measured runtime and memory against length.

usage: fixup426.py <siblings.json> <dates.json>
"""
import json, sys, time, urllib.request
from pathlib import Path

S_P, D_P = Path(sys.argv[1]), Path(sys.argv[2])
S = json.loads(S_P.read_text())
GQL, UA = "https://data.rcsb.org/graphql", {"User-Agent": "research-script/1.0",
                                            "Content-Type": "application/json"}
GQ = ('query($ids:[String!]!){entries(entry_ids:$ids){rcsb_id polymer_entities{'
      'rcsb_polymer_entity_container_identifiers{auth_asym_ids} '
      'entity_poly{rcsb_sample_sequence_length}}}}')

ids = sorted({r["apo"].split("_")[0].upper() for r in S["rows"]})
LEN = {}
for i in range(0, len(ids), 150):
    req = urllib.request.Request(GQL, data=json.dumps(
        {"query": GQ, "variables": {"ids": ids[i:i + 150]}}).encode(), headers=UA)
    with urllib.request.urlopen(req, timeout=120) as r:
        d = json.load(r)
    assert "errors" not in d, d["errors"][:1]
    for e in d["data"]["entries"] or []:
        for pe in (e.get("polymer_entities") or []):
            n = ((pe.get("entity_poly") or {}).get("rcsb_sample_sequence_length"))
            for ch in ((pe.get("rcsb_polymer_entity_container_identifiers") or {})
                       .get("auth_asym_ids") or []):
                LEN["%s_%s" % (e["rcsb_id"], ch)] = n
    time.sleep(0.2)

n_fix = 0
for r in S["rows"]:
    r["clean_v1_search_blind"] = r["clean"]
    r["apo_len"] = LEN.get(r["apo"].upper())
    if r["n_entries"] < 2:                       # the pair's own two entries must be visible
        r["unscreened"] = True
        r["clean"] = False
        n_fix += 1
    else:
        r["unscreened"] = False

clean = [r for r in S["rows"] if r["clean"]]
unscr = [r for r in S["rows"] if r["unscreened"]]
S["n_clean"] = len(clean)
S["n_unscreened"] = len(unscr)
S["fixup"] = ("rows whose UniProt search returned fewer than the pair's own two entries are "
              "`unscreened`, not clean; original flags kept as clean_v1_search_blind")
S_P.write_text(json.dumps(S, indent=1))

import collections
print("reclassified %d rows from clean to unscreened: %s"
      % (n_fix, [r["holo"] for r in unscr]))
print("screened-clean: %d of %d | by split: %s"
      % (len(clean), len(S["rows"]), dict(collections.Counter(r["split"] for r in clean))))
print()
print("%-10s %-10s %-5s %-6s %-11s %-10s %6s %5s %s"
      % ("apo", "holo", "split", "lig", "uniprot", "holo rel", "pRMSD", "len", "apo rel"))
for r in sorted(clean, key=lambda z: (z["split"], z["holo_release"])):
    print("%-10s %-10s %-5s %-6s %-11s %-10s %6s %5s %s"
          % (r["apo"], r["holo"], r["split"], r["ligand"], r["uniprot"], r["holo_release"],
             r["pRMSD"], r["apo_len"], r["apo_release"]))
L = [r["apo_len"] for r in clean if r["apo_len"]]
print("\napo chain length over the screened-clean set: min %d  median %d  max %d  sum %d"
      % (min(L), sorted(L)[len(L) // 2], max(L), sum(L)))
print("both states post-cutoff (neither seen): %d"
      % sum(1 for r in clean if r["apo_release"] and r["apo_release"] > S["cutoff"]))
