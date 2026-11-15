#!/usr/bin/env python3
"""Phase 336b final: the Phase 333 stage 2f ligand audit over the Phase 336 scored pairs, then non-redundancy.

The curation lists are not copied. finalize333.py is parsed and only its PHASING, AMBIG, MINMW and MAXMW assignments are
evaluated, so the audit that survived three documented failures stays single-sourced. Two things are added:
 (a) the chem-comp lookup is chunked, because this set has thousands of distinct ligands rather than Phase 333's hundreds;
 (b) a non-redundancy pass at 30% identity using RCSB's precomputed entity clusters. Phase 333's 65 happened to fall in 62
     clusters so this did not matter there. Here it does: supply mined from the whole PDB will contain families sampled many
     times over, and an inflated count of near-duplicates would be a fake expansion. One chain per cluster is kept, the one
     with the best apo resolution, ties to the longer chain.
usage: finalize336.py <scored.json> <clusters-by-entity-30.txt> <ents336.json> <out.json>"""
import ast, json, sys, time, urllib.request
from collections import Counter
from pathlib import Path
import numpy as np

SRC, CLUST, ENTS, OUT = (Path(a) for a in sys.argv[1:5])
F333 = Path(__file__).resolve().parents[1] / "phase333/finalize333.py"

NEED = {"PHASING", "AMBIG", "MINMW", "MAXMW"}
ns = {}
def names(t):
    """MINMW and MAXMW are assigned as a tuple in finalize333.py, so a target can hold more than one name."""
    return [e.id for e in ast.walk(t) if isinstance(e, ast.Name)]


for node in ast.parse(F333.read_text()).body:
    nm = [n for t in getattr(node, "targets", []) for n in names(t)] if isinstance(node, ast.Assign) else []
    if nm and set(nm) <= NEED:
        exec(compile(ast.Module([node], []), str(F333), "exec"), ns)                                     # noqa: S102
missing = NEED - set(ns)
assert not missing, f"finalize333.py no longer defines {missing}"
PHASING, AMBIG, MINMW, MAXMW = ns["PHASING"], ns["AMBIG"], ns["MINMW"], ns["MAXMW"]
print(f"curation lists from {F333.name}: {len(PHASING)} phasing, {len(AMBIG)} ambiguous, window {MINMW}-{MAXMW} Da", flush=True)

rows = json.load(open(SRC))
ligs = sorted({r["ligand"] for r in rows})
Q = """query($ids:[String!]!){chem_comps(comp_ids:$ids){chem_comp{id name formula_weight type}}}"""
INFO = {}
for i in range(0, len(ligs), 200):
    req = urllib.request.Request("https://data.rcsb.org/graphql",
                                 json.dumps({"query": Q, "variables": {"ids": ligs[i:i + 200]}}).encode(),
                                 {"Content-Type": "application/json"})
    for _ in range(4):
        try:
            with urllib.request.urlopen(req, timeout=180) as r:
                d = json.load(r)
            break
        except Exception:
            time.sleep(3)
    else:
        raise RuntimeError(f"chem_comps failed at {i}")
    for c in (d.get("data", {}).get("chem_comps") or []):
        cc = (c or {}).get("chem_comp") or {}
        if cc.get("id"):
            INFO[cc["id"]] = (cc.get("name") or "", float(cc.get("formula_weight") or 0), (cc.get("type") or ""))
print(f"ligands {len(ligs):,} | metadata for {len(INFO):,}", flush=True)

out, dropped = [], []
for r in rows:
    nm, mw, ty = INFO.get(r["ligand"], ("", 0.0, ""))
    why = None
    if r["ligand"] in PHASING:
        why = "phasing agent or lone heavy ion"
    elif mw < MINMW:
        why = "weight below floor"
    elif mw > MAXMW:
        why = "weight above window"
    if why:
        dropped.append((r["ligand"], nm[:40], why))
        continue
    rec = dict(r)
    rec["ligand_name"] = nm[:80]
    rec["ligand_mw"] = round(mw, 1)
    rec["ambiguous_ligand"] = bool(r.get("ambiguous_ligand") or r["ligand"] in AMBIG)
    out.append(rec)
print(f"scored pairs in  {len(rows):,}", flush=True)
print(f"dropped          {len(dropped):,}", flush=True)
for why, n in Counter(w for _, _, w in dropped).most_common():
    print(f"   {why:<34} {n:,}", flush=True)

strict = [r for r in out if r["strict_cryptic"]]
print(f"kept pairs       {len(out):,}", flush=True)
print(f"STRICTLY CRYPTIC {len(strict):,}  (unambiguous ligand {sum(not r['ambiguous_ligand'] for r in strict):,})", flush=True)

print("\nnon-redundancy at 30% identity", flush=True)
ent2cl = {}
for k, line in enumerate(open(CLUST)):
    for e in line.split():
        ent2cl[e.strip().upper()] = k
E = json.load(open(ENTS))
acc_cl = {}
for eid, v in E.items():
    c = ent2cl.get(eid.upper())
    if c is None:
        continue
    for a in v["acc"]:
        acc_cl.setdefault(a, set()).add(c)
best = {}
unclustered = []
for r in sorted(strict, key=lambda r: (r["apo_res"], -r["apo_len"])):
    cls = acc_cl.get(r["accession"])
    if not cls:
        unclustered.append(r)
        continue
    key = min(cls)
    if key not in best:
        best[key] = r
nr = sorted(list(best.values()) + unclustered, key=lambda r: r["accession"])
print(f"   {len(strict):,} strict chains in {len(best):,} clusters plus {len(unclustered):,} unclustered "
      f"-> {len(nr):,} non-redundant", flush=True)
if nr:
    print(f"   apo resolution median {np.median([r['apo_res'] for r in nr]):.2f} A"
          f" | chain length median {np.median([r['apo_len'] for r in nr]):.0f}"
          f" | site size median {np.median([r['n_site_residues'] for r in nr]):.0f}", flush=True)
    print(f"   apo site mean p2rank median {np.median([r['apo_mean_p'] for r in nr]):.4f}", flush=True)
    print(f"   holo release dates {min(r['holo_date'] for r in nr)} to {max(r['holo_date'] for r in nr)}", flush=True)
    print(f"   distinct ligands {len({r['ligand'] for r in nr}):,}"
          f" | flagged ligands {sum(r['ambiguous_ligand'] for r in nr):,}", flush=True)
json.dump(out, open(OUT, "w"), indent=1)
json.dump(nr, open(str(OUT).replace(".json", "_strict.json"), "w"), indent=1)
print(f"\nGATE B (at least 100 verified non-redundant strictly cryptic chains): "
      f"{'PASS' if len(nr) >= 100 else 'STOP'} at {len(nr):,}", flush=True)
print(f"-> {OUT} and {str(OUT).replace('.json','_strict.json')}", flush=True)
