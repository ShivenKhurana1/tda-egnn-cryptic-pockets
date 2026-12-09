"""Phase 367: compute apo_vox / holo_vox for a manifest of chains, using vox.py.

usage: python3 -I run367.py <manifest.json> <pdb_dir> <out.json> [limit]
Resumable: existing entries in out.json are kept and skipped.
The pdb_dir holds downloaded structures (untrusted); this script lives outside it and takes its
path as an argument.
"""
import json, os, sys, time
# -I drops the script's own directory from sys.path, and -I is required here because this
# reads downloaded structures. Add THIS script's directory back (not the data directory).
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np
import vox

MAN, PDBD, OUT = sys.argv[1], sys.argv[2], sys.argv[3]
LIMIT = int(sys.argv[4]) if len(sys.argv) > 4 else None
rows = json.load(open(MAN))
done = json.load(open(OUT)) if os.path.exists(OUT) else {}
cache = {}


def recs_for(pdb, ligand=None):
    k = (pdb, ligand)
    if k not in cache:
        if len(cache) > 6:
            cache.clear()
        p = os.path.join(PDBD, pdb + ".cif.gz")
        cache[k] = vox.parse_cif(p)
    return cache[k]


def sel_pairs(tokens, chain_field):
    """CryptoBench's apo_chain can name several chains for a multi-chain binding site, e.g. 'A-B',
    and the selection tokens are per-chain ('A_67', 'B_12'). Accept every chain named."""
    chains = set(str(chain_field).split("-"))
    out = []
    for t in tokens:
        c, _, n = t.partition("_")
        if c in chains:
            out.append((c, n))
    return out


n_new = 0
t0 = time.time()
for r in rows:
    key = r["key"]
    if key in done:
        continue
    if LIMIT is not None and n_new >= LIMIT:
        break
    rec = dict(key=key, label=r.get("label"), ref_apo=r.get("apo_vox"), ref_holo=r.get("holo_vox"))
    try:
        ap = os.path.join(PDBD, r["apo"] + ".cif.gz")
        hp = os.path.join(PDBD, r["holo"] + ".cif.gz")
        if not (os.path.exists(ap) and os.path.exists(hp)):
            rec["error"] = "structure missing"
            done[key] = rec; continue
        # ---- apo: pocket voxels near the site residues, on the apo structure ----
        ra = vox.parse_cif(ap)
        site = vox.atoms_of_pairs(ra, sel_pairs(r["apo_sel"], r["apo_chain"]))
        if len(site) == 0:
            rec["error"] = "no apo site atoms"
            done[key] = rec; continue
        prot_a = vox.protein_atoms(ra)
        av, da = vox.pocket_voxels(prot_a, site)
        # ---- holo: pocket voxels near the ligand, ligand removed from the wall ----
        rh = vox.parse_cif(hp)
        lig = vox.atoms_of_ligand(rh, r["ligand"], r.get("ligand_chain"), r.get("ligand_index"))
        if len(lig) == 0:
            rec["error"] = "ligand %s not found in holo" % r["ligand"]
            done[key] = rec; continue
        prot_h = vox.protein_atoms(rh, exclude_ligand=r["ligand"])
        hv, dh = vox.pocket_voxels(prot_h, lig)
        rec.update(apo_vox=av, holo_vox=hv, n_site_atoms=int(len(site)),
                   n_lig_atoms=int(len(lig)), diag_apo=da, diag_holo=dh)
    except Exception as e:
        rec["error"] = "%s: %s" % (type(e).__name__, e)
    done[key] = rec
    n_new += 1
    if n_new % 10 == 0:
        json.dump(done, open(OUT, "w"), indent=1, default=float)
        print(f"  {n_new} computed, {time.time()-t0:.0f}s elapsed", flush=True)

json.dump(done, open(OUT, "w"), indent=1, default=float)
ok = [v for v in done.values() if "apo_vox" in v]
print(f"done: {len(done)} entries, {len(ok)} computed, "
      f"{len(done)-len(ok)} errored, {time.time()-t0:.0f}s")
if ok:
    print(f"{'key':10s}{'label':11s}{'ref_apo':>8s}{'mine':>7s}{'ref_holo':>10s}{'mine':>7s}")
    for v in ok[:25]:
        print(f"{v['key']:10s}{str(v['label']):11s}{str(v['ref_apo']):>8s}{v['apo_vox']:>7d}"
              f"{str(v['ref_holo']):>10s}{v['holo_vox']:>7d}")
errs = [v for v in done.values() if "error" in v]
if errs:
    import collections
    print("errors:", dict(collections.Counter(v["error"].split(":")[0] for v in errs)))
