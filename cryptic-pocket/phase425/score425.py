#!/usr/bin/env python3
"""Phase 425a scoring: the Boltz-2 ligand-conditioning probe, pre-registered in prereg425.md.

frac = (rmsd_site - pred_site) / rmsd_site, the fraction of the apo->holo site gap closed, in the same
units and with the same superposition as Phase 383a's ENM measurement (0.064 ENM, 0.036 random).

GATE S and GATE Q live here; GATE A, GATE B and GATE L were asserted in prep425.py; GATE I in the kernel.

usage: score425.py <inputs.json> <boltz.json> <struct_cache_dir> <out.json>
"""
import json, sys
from pathlib import Path
import numpy as np

CP = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(CP.parent / "tool"))
from crypticpocket.fetch import fetch_entry                                # noqa: E402
from crypticpocket.structure import chain_parse                            # noqa: E402

INP_P, BZ_P, CACHE, OUT_P = (Path(a) for a in sys.argv[1:5])
PLDDT_FLOOR = 50.0                 # prereg425.md section 3, fixed before any prediction
ENM, RAND383 = 0.0640, 0.0360      # Phase 383a's clean-12 comparators
RSEEDS = (4250, 4251, 4252, 4253, 4254)


def kabsch(P, Q):
    Pc, Qc = P - P.mean(0), Q - Q.mean(0)
    V, _S, Wt = np.linalg.svd(Pc.T @ Qc)
    D = np.diag([1.0, 1.0, np.sign(np.linalg.det(V @ Wt))])
    return (V @ D @ Wt).T, P.mean(0), Q.mean(0)


def fit_site(X, ii, jj, hca, site):
    """Superpose X's mapped residues on holo, then RMSD over all mapped and over the site."""
    R, pm, qm = kabsch(X[ii], hca[jj])
    fit = (X[ii] - pm) @ R.T + qm
    return (float(np.sqrt(((fit - hca[jj]) ** 2).sum(1).mean())),
            float(np.sqrt(((fit[site] - hca[jj][site]) ** 2).sum(1).mean())))


INP = json.loads(INP_P.read_text())
BZ = json.loads(BZ_P.read_text())
ROWS = {r["key"]: r for r in INP["rows"]}
assert INP["gates"]["A"] and INP["gates"]["B"] and INP["gates"]["L"], INP["gates"]
print("boltz %s | samples %d | msa %s | no_kernels %s"
      % (BZ["boltz"], BZ["samples"], BZ["msa"], BZ["no_kernels"]), flush=True)

fails, out, plddt_scale = [], {}, set()
for key in INP["probe"]:
    row = ROWS[key]
    hp, hc = row["holo"].split("_")
    hca = np.asarray(chain_parse(fetch_entry(hp.lower(), CACHE), hc)["ca"], float)
    apath = fetch_entry(key.split("_")[0].lower(), CACHE)
    aca = np.asarray(chain_parse(apath, key.split("_")[1])["ca"], float)
    ii = np.asarray(row["ii"], int); jj = np.asarray(row["jj"], int)
    site = np.asarray(row["site"]).astype(bool)

    # the apo baseline must reproduce prep425's stored value
    a_all, a_site = fit_site(aca, ii, jj, hca, site)
    if abs(a_site - row["rmsd_site"]) > 1e-6 or abs(a_all - row["rmsd_all"]) > 1e-6:
        fails.append("GATE Q: %s apo baseline %.6f/%.6f vs stored %.6f/%.6f"
                     % (key, a_all, a_site, row["rmsd_all"], row["rmsd_site"]))

    for arm in ("P0", "PL"):
        ent = BZ["runs"]["%s_%s" % (key, arm)]
        recs = []
        for s in ent.get("samples", []) or []:
            if not s or "ca" not in s:
                fails.append("GATE S: %s %s a sample carries no CA" % (key, arm)); continue
            X = np.asarray(s["ca"], float)
            if len(X) != row["n"]:                                   # ---- GATE S
                fails.append("GATE S: %s %s n %d vs record %d" % (key, arm, len(X), row["n"]))
                continue
            pl = np.asarray(s["plddt"], float)
            plddt_scale.add("0-100" if pl.max() > 1.5 else "0-1")
            p_all, p_site = fit_site(X, ii, jj, hca, site)
            # displacement of the prediction from the apo crystal, after superposing on apo
            R, pm, qm = kabsch(X[ii], aca[ii])
            dfit = (X[ii] - pm) @ R.T + qm
            dev = float(np.sqrt(((dfit - aca[ii]) ** 2).sum(1).mean()))
            recs.append(dict(file=s.get("file"), rmsd_all=p_all, pred_site=p_site,
                             frac=(row["rmsd_site"] - p_site) / row["rmsd_site"],
                             plddt_site=float(pl[ii][site].mean()), plddt_all=float(pl.mean()),
                             dev_from_apo=dev))
        if not recs:
            fails.append("GATE S: %s %s produced no usable sample" % (key, arm)); continue
        fr = np.array([q["frac"] for q in recs])
        out["%s|%s" % (key, arm)] = dict(
            key=key, arm=arm, ligand=ent.get("ligand"), seconds=ent.get("seconds"),
            n=row["n"], n_site=int(site.sum()), rmsd_site=row["rmsd_site"],
            best_frac=float(fr.max()), median_frac=float(np.median(fr)), worst_frac=float(fr.min()),
            best_pred_site=float(min(q["pred_site"] for q in recs)),
            plddt_site=float(np.mean([q["plddt_site"] for q in recs])),
            plddt_all=float(np.mean([q["plddt_all"] for q in recs])),
            rmsd_all=float(np.mean([q["rmsd_all"] for q in recs])),
            dev_from_apo=float(np.mean([q["dev_from_apo"] for q in recs])),
            samples=recs)

print("GATE S %s -- every sample carries one chain of exactly the record's residue count"
      % ("PASSED" if not any(f.startswith("GATE S") for f in fails) else "FAILED"), flush=True)
print("GATE Q %s -- the apo baseline reproduces prep425's stored rmsd_all and rmsd_site"
      % ("PASSED" if not any(f.startswith("GATE Q") for f in fails) else "FAILED"), flush=True)
print("pLDDT scale observed: %s" % sorted(plddt_scale), flush=True)

# ---------------------------------------------------------------- post-hoc: a matched random control
# Phase 415's lesson: a displacement that closes part of the gap must be compared against a random
# displacement of the SAME magnitude, or the number measures motion rather than direction.
RC = {}
for k, v in out.items():
    row = ROWS[v["key"]]
    hp, hc = row["holo"].split("_")
    hca = np.asarray(chain_parse(fetch_entry(hp.lower(), CACHE), hc)["ca"], float)
    aca = np.asarray(chain_parse(fetch_entry(v["key"].split("_")[0].lower(), CACHE),
                                 v["key"].split("_")[1])["ca"], float)
    ii = np.asarray(row["ii"], int); jj = np.asarray(row["jj"], int)
    site = np.asarray(row["site"]).astype(bool)
    vals = []
    for sd in RSEEDS:
        rng = np.random.RandomState(sd)
        d = rng.normal(size=aca.shape)
        d *= v["dev_from_apo"] / np.sqrt((d[ii] ** 2).sum(1).mean())
        _ra, rs = fit_site(aca + d, ii, jj, hca, site)
        vals.append((row["rmsd_site"] - rs) / row["rmsd_site"])
    RC[k] = dict(mean=float(np.mean(vals)), best=float(np.max(vals)), magnitude=v["dev_from_apo"])

# ---------------------------------------------------------------- verdicts
P0 = {k.split("|")[0]: v for k, v in out.items() if v["arm"] == "P0"}
PL = {k.split("|")[0]: v for k, v in out.items() if v["arm"] == "PL"}
keys = [k for k in INP["probe"] if k in P0 and k in PL]
wins = [k for k in keys if PL[k]["best_frac"] > P0[k]["best_frac"]]
above = [k for k in keys if PL[k]["best_frac"] > 0.25]
below_floor = [k for k in out if out[k]["plddt_site"] < PLDDT_FLOOR]
V = {
 "V1": dict(statement="PL beats P0 on at least 3 of 4 chains (best-of-5 frac)",
            wins=wins, held=bool(len(wins) >= 3)),
 "V2": dict(statement="PL's best frac exceeds 0.25 on at least two chains",
            chains=above, held=bool(len(above) >= 2)),
 "V3": dict(statement="P0's frac within [-0.10, +0.10]",
            vals={k: P0[k]["best_frac"] for k in keys},
            held=bool(all(-0.10 <= P0[k]["best_frac"] <= 0.10 for k in keys))),
 "V4": dict(statement="at least one chain fails the pLDDT floor",
            below=below_floor, floor=PLDDT_FLOOR, held=bool(len(below_floor) >= 1)),
 "V5": dict(statement="nothing adoptable (by construction)", held=True),
}
for k in sorted(V):
    print("  %s %-7s %s" % (k, "HELD" if V[k]["held"] else "REFUTED", V[k]["statement"]), flush=True)

OUT_P.write_text(json.dumps(dict(
    boltz=BZ["boltz"], samples=BZ["samples"], msa=BZ["msa"], no_kernels=BZ["no_kernels"],
    plddt_floor=PLDDT_FLOOR, comparators=dict(enm=ENM, random383=RAND383),
    plddt_scale=sorted(plddt_scale), runs=out, random_control=RC, verdicts=V,
    gates=dict(S=not any(f.startswith("GATE S") for f in fails),
               Q=not any(f.startswith("GATE Q") for f in fails), failures=fails)),
    indent=1, default=float))
print()
print("GATES %s" % ("ALL PASSED" if not fails else "FAILED :: " + "; ".join(fails[:4])))
print("wrote %s" % OUT_P)
