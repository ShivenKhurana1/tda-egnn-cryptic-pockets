#!/usr/bin/env python3
"""Phase 426 scoping measurement 2: the sibling screen.

A holo entry released after the cutoff does NOT mean the open conformation was outside training.
If any OTHER entry of the same protein, released before the cutoff, has a ligand bound, the open
state was in the training set under a different accession. This asks RCSB, per UniProt, for every
entry of that protein, when it was released, and what non-polymer components it carries.

Decision this feeds: which of the 52 post-cutoff CryptoBench pairs are genuinely uncontaminated.

No token, no user data, generic User-Agent. RCSB public search + data APIs only.

usage: siblings426.py <dates.json> <out.json>
"""
import json, sys, time, urllib.request
from pathlib import Path

D_P, OUT_P = Path(sys.argv[1]), Path(sys.argv[2])
D = json.loads(D_P.read_text())
CUTOFF = D["cutoff"]
SEARCH = "https://search.rcsb.org/rcsbsearch/v2/query"
GQL = "https://data.rcsb.org/graphql"
UA = {"User-Agent": "research-script/1.0", "Content-Type": "application/json"}

# crystallisation additives and ions: present in apo structures too, so their presence is not
# evidence that a sibling shows a LIGANDED pocket. Fixed before the screen ran.
IGNORE = set("""HOH DOD SO4 PO4 GOL EDO PEG PGE 1PE 2PE P6G PG4 TRS MES EPE BTB BIS CIT FLC ACT
ACY FMT MPD DMS IMD AZI NO3 CL BR IOD F NA K MG CA MN ZN FE FE2 CU CU1 NI CO CD HG PT AU AG CS RB
SR BA LI PB TL SM GD EU YB LU IPA MOH EOH PGO BU3 TBU DTT BME GSH NH4 CAC SCN OXY O2 CO2 NH2 UNX
UNL UNK PEO XE KR AR NAG BMA MAN FUC GAL SIA XYS GLC""".split())


def post(url, body, tries=4):
    """A 204 / empty body means 'no results' at the search API, not an error."""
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


def entries_for(acc):
    q = {"query": {"type": "terminal", "service": "text", "parameters": {
            "attribute": "rcsb_polymer_entity_container_identifiers."
                         "reference_sequence_identifiers.database_accession",
            "operator": "exact_match", "value": acc}},
         "return_type": "entry",
         "request_options": {"paginate": {"start": 0, "rows": 500},
                             "results_content_type": ["experimental"]}}
    return [h["identifier"] for h in (post(SEARCH, q) or {}).get("result_set", [])]


GQ = ('query($ids:[String!]!){entries(entry_ids:$ids){rcsb_id '
      'rcsb_accession_info{initial_release_date} '
      'nonpolymer_entities{nonpolymer_comp{chem_comp{id formula_weight}}}}}')


def detail(ids):
    out = {}
    for i in range(0, len(ids), 150):
        d = post(GQL, {"query": GQ, "variables": {"ids": ids[i:i + 150]}})
        assert "errors" not in d, d["errors"][:1]
        for e in d["data"]["entries"] or []:
            comps = []
            for ne in (e.get("nonpolymer_entities") or []):
                cc = ((ne or {}).get("nonpolymer_comp") or {}).get("chem_comp") or {}
                if cc.get("id"):
                    comps.append((cc["id"], cc.get("formula_weight")))
            out[e["rcsb_id"]] = dict(
                release=((e["rcsb_accession_info"] or {}).get("initial_release_date") or "")[:10],
                comps=comps)
        time.sleep(0.2)
    return out


PAIRS = [q for q in D["pairs"] if q["post"]]
print("%d post-cutoff pairs, %d distinct UniProt accessions" % (len(PAIRS), len({q["uniprot"] for q in PAIRS})), flush=True)

SIB, res = {}, []
for n, q in enumerate(PAIRS, 1):
    acc = q["uniprot"]
    ids = entries_for(acc)
    info = detail(ids) if ids else {}
    SIB[acc] = info
    own = {q["apo"].split("_")[0].upper(), q["holo"].split("_")[0].upper()}
    pre_lig, pre_sameligand, pre_any = [], [], []
    for pid, v in info.items():
        if pid in own or not v["release"] or v["release"] > CUTOFF:
            continue
        pre_any.append(pid)
        heavy = [(c, w) for c, w in v["comps"] if c not in IGNORE and (w or 0) >= 150]
        if heavy:
            pre_lig.append((pid, v["release"], [c for c, _w in heavy]))
        if any(c == q["ligand"] for c, _w in v["comps"]):
            pre_sameligand.append(pid)
    res.append(dict(apo=q["apo"], holo=q["holo"], split=q["split"], ligand=q["ligand"],
                    uniprot=acc, pRMSD=q["pRMSD"], holo_release=q["holo_release"],
                    apo_release=q["apo_release"], n_entries=len(ids),
                    n_pre=len(pre_any), n_pre_ligand=len(pre_lig),
                    pre_same_ligand=pre_sameligand, pre_ligand=pre_lig[:8],
                    clean=bool(not pre_lig)))
    print("  %2d/%2d %-10s %-11s entries %3d | pre-cutoff %3d | pre-cutoff WITH ligand %3d | same ligand %d%s"
          % (n, len(PAIRS), q["holo"], acc, len(ids), len(pre_any), len(pre_lig),
             len(pre_sameligand), "   <- clean" if not pre_lig else ""), flush=True)
    OUT_P.write_text(json.dumps(dict(cutoff=CUTOFF, ignore=sorted(IGNORE), rows=res,
                                     n_clean=sum(1 for r in res if r["clean"]),
                                     complete=False, siblings=SIB), indent=1))

clean = [r for r in res if r["clean"]]
print()
print("GENUINELY UNCONTAMINATED (no pre-cutoff sibling entry with a non-trivial ligand): %d of %d"
      % (len(clean), len(res)))
import collections
print("  by split:", dict(collections.Counter(r["split"] for r in clean)))
for r in sorted(clean, key=lambda z: z["holo_release"]):
    print("   %-10s %-10s %-5s %-6s %-11s %s  pRMSD %s  (%d entries, %d pre-cutoff)"
          % (r["apo"], r["holo"], r["split"], r["ligand"], r["uniprot"], r["holo_release"],
             r["pRMSD"], r["n_entries"], r["n_pre"]))

OUT_P.write_text(json.dumps(dict(cutoff=CUTOFF, ignore=sorted(IGNORE), rows=res,
                                 n_clean=len(clean), complete=True, siblings=SIB), indent=1))
print("\nwrote %s" % OUT_P)
