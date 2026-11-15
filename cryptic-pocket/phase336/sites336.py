#!/usr/bin/env python3
"""Phase 336b: label the Phase 336 candidates with the Phase 333 stage 2e code, unchanged.

The labelling itself is imported from phase333/sites333b.py rather than copied: the 4.5 A contact rule, the kept-ligand rule,
the all-author-chains search, the BLOSUM62 transfer at 90% identity and the ambiguous-ligand flag are the validated code and
stay byte-identical. sites333b.py reads its three paths from argv at import, so it is given the same three here.

Two things differ, both by design and both stated in scope336.md:
 (a) candidates and their entity, composition and metadata tables come from the Phase 336 census, not the Phase 333 one;
 (b) the holo entry has no release-date requirement. Phase 333 required it after 2024-05-08 because its candidates became a
     prospective test set. Training data needs a verified pair, not a recent one, and dropping the date is the whole point of
     this phase: 3,668 of the 3,719 candidates are pre-cutoff supply Phase 333 never counted.
usage: sites336.py <cache_dir> <struct_dir> <out_json>"""
import json, sys, urllib.request
from collections import Counter
from concurrent.futures import ProcessPoolExecutor, ThreadPoolExecutor
from pathlib import Path
import numpy as np

CP = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(CP / "phase333"))
import sites333b as S                                                                                    # noqa: E402

if __name__ == "__main__":
    CACHE, SDIR, OUT = Path(sys.argv[1]), Path(sys.argv[2]), Path(sys.argv[3])
    SDIR.mkdir(parents=True, exist_ok=True)
    assert (S.CACHE, S.SDIR, S.OUT) == (CACHE, SDIR, OUT), "the imported labeller must see the same paths"
    assert S.CUT == 4.5 and S.MINMW == 150.0, (S.CUT, S.MINMW)

    cand = set(json.load(open(CACHE / "census336_result.json"))["candidates"])
    D = json.load(open(CACHE / "ents336.json"))
    C = json.load(open(CACHE / "entry_comps336.json"))
    M = json.load(open(CACHE / "cand_entity_meta336.json"))
    pdbs = sorted({e.split("_")[0] for e in D})
    print(f"candidates {len(cand):,} | entities {len(D):,} | entries {len(pdbs):,}", flush=True)

    pf = CACHE / "soi_flags336.json"
    if pf.exists():
        SOI = json.load(open(pf))
        print(f"  cached soi_flags336 ({len(SOI):,})", flush=True)
    else:
        Q = """query($ids:[String!]!){entries(entry_ids:$ids){rcsb_id nonpolymer_entities{
          rcsb_nonpolymer_entity_container_identifiers{nonpolymer_comp_id}
          rcsb_nonpolymer_entity_annotation{type}}}}"""
        SOI = {}

        def one_soi(i):
            r = S.post({"query": Q, "variables": {"ids": pdbs[i:i + 50]}})
            got = {}
            for e in ((r or {}).get("data", {}).get("entries") or []):
                if not e:
                    continue
                fl = []
                for n in (e.get("nonpolymer_entities") or []):
                    cid = (n.get("rcsb_nonpolymer_entity_container_identifiers") or {}).get("nonpolymer_comp_id")
                    if cid and any(a.get("type") == "SUBJECT_OF_INVESTIGATION"
                                   for a in (n.get("rcsb_nonpolymer_entity_annotation") or [])):
                        fl.append(cid)
                got[e["rcsb_id"]] = fl
            return got
        with ThreadPoolExecutor(8) as ex:
            for k, got in enumerate(ex.map(one_soi, range(0, len(pdbs), 50))):
                SOI.update(got)
                if k % 100 == 0:
                    print(f"  soi {len(SOI):,}/{len(pdbs):,}", flush=True)
        json.dump(SOI, open(pf, "w"))
        print(f"  cached soi_flags336 ({len(SOI):,})", flush=True)


    def kept(pdb):
        """Stage 2e rule: not a hard additive, and either flagged as the subject of investigation or over the weight floor."""
        fl = set(SOI.get(pdb, []))
        return [c for c, mw in C.get(pdb, []) if c not in S.HARD and (c in fl or (mw or 0) >= S.MINMW)]


    APO, HOL = {}, {}
    for eid, v in D.items():
        pdb = eid.split("_")[0]
        m = M.get(eid)
        if not m or not m["ch"] or not v["d"]:
            continue
        k = kept(pdb)
        rec = (m["res"], v["d"], pdb, list(m["ch"]), sorted(k))
        for a in (set(v["acc"]) & cand):
            (HOL if k else APO).setdefault(a, []).append(rec)
    pairs = []
    for a in sorted(set(APO) & set(HOL)):
        ap = sorted(APO[a], key=lambda r: (r[0], r[1]))[0]
        ho = sorted(HOL[a], key=lambda r: (r[0], r[1]))[0]
        pairs.append({"accession": a, "apo": ap[2], "apo_chains": ap[3], "apo_res": ap[0], "apo_date": ap[1],
                      "holo": ho[2], "holo_chains": ho[3], "holo_res": ho[0], "holo_date": ho[1], "keep_ligands": ho[4]})
    print(f"accessions with an apo entity {len(APO):,} | with a kept-ligand holo entity {len(HOL):,} | "
          f"pairs {len(pairs):,}", flush=True)

    need = sorted({p[k] for p in pairs for k in ("apo", "holo")})


    def fetch(pdb):
        f = SDIR / f"{pdb}.cif.gz"
        if f.exists() and f.stat().st_size > 500:
            return True
        try:
            with urllib.request.urlopen(f"https://files.rcsb.org/download/{pdb.upper()}.cif.gz", timeout=180) as r:
                f.write_bytes(r.read())
            return True
        except Exception:
            return False


    with ThreadPoolExecutor(16) as ex:
        ok = sum(1 for _ in filter(None, ex.map(fetch, need)))
    print(f"structures {len(need):,} available {ok:,} [{sum(f.stat().st_size for f in SDIR.glob('*.cif.gz'))/2**30:.1f} GB]",
          flush=True)

    wf = CACHE / "_pairs_worker336.json"
    json.dump(pairs, open(wf, "w"))
    res = []
    with ProcessPoolExecutor(8, initializer=S.load, initargs=(str(wf),)) as ex:
        for k, r in enumerate(ex.map(S.one, range(len(pairs)), chunksize=4)):
            res.append(r)
            if k % 200 == 0:
                print(f"  labelled {k:,}/{len(pairs):,}", flush=True)
    good = [r for r in res if "skip" not in r]
    print(f"\nlabelled {len(good):,} of {len(pairs):,}", flush=True)
    print("skips:", Counter(r["skip"].split(" (")[0].split("/")[0] for r in res if "skip" in r).most_common(8), flush=True)
    ns = [r["n_site_residues"] for r in good]
    print(f"site size median {np.median(ns):.0f} IQR {np.percentile(ns,25):.0f}-{np.percentile(ns,75):.0f} | "
          f"ambiguous ligand {sum(r['ambiguous_ligand'] for r in good):,}", flush=True)
    print(f"holo release dates {min(r['holo_date'] for r in good)} to {max(r['holo_date'] for r in good)}", flush=True)
    json.dump(good, open(OUT, "w"), indent=1)
    print(f"-> {OUT}", flush=True)
