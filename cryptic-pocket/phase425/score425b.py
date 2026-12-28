#!/usr/bin/env python3
"""Phase 425b scoring: the Boltz-2 MSA arms, amended in prereg425.md section 8.

Arms are the scope's B1 (sequence + MSA) and B2 (sequence + MSA + holo ligand). The measurement,
the pLDDT floor and the gates are unchanged from 425a; `kabsch` and `fit_site` are LIFTED BY TEXT
from score425.py so the superposition cannot drift between the two stages.

Verdicts per section 8: V1 is withdrawn, V1b replaces it, V2 is read on the median as well as the
best, V3/V4/V5 stand. `7o1i_A` is scored and reported but excluded from every verdict.

ONE OPERATIONALISATION SECTION 8 LEFT OPEN, fixed here before the numbers were read: "the chain's
own matched random control spread" is taken as max - min over the five control seeds evaluated at
that chain's B2 displacement magnitude. Recorded as `spread` per chain; stated because the
amendment named the quantity without defining it numerically.

usage: score425b.py <probe_inputs.json> <explore_inputs.json> <boltz.json> <cache> <out.json>
"""
import json, re, sys
from pathlib import Path
import numpy as np

CP = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(CP.parent / "tool"))
from crypticpocket.fetch import fetch_entry                                # noqa: E402
from crypticpocket.structure import chain_parse                            # noqa: E402

PROBE_P, EXPL_P, BZ_P, CACHE, OUT_P = (Path(a) for a in sys.argv[1:6])
PLDDT_FLOOR = 50.0                 # prereg425.md section 3, fixed before any prediction
ENM, RAND383 = 0.0640, 0.0360      # Phase 383a's clean-12 comparators
RSEEDS = (4250, 4251, 4252, 4253, 4254)
ARMS = ("B1", "B2")

# ---- the superposition, lifted verbatim from score425.py (no re-implementation)
_SRC = (CP / "phase425" / "score425.py").read_text()
_span = _SRC[_SRC.index("def kabsch("):_SRC.index("INP = json.loads")]
assert "def fit_site(" in _span and len(_span) < 1400, len(_span)
_ns = {"np": np}
exec(compile(_span, "score425.py:kabsch+fit_site", "exec"), _ns)
kabsch, fit_site = _ns["kabsch"], _ns["fit_site"]

PI = json.loads(PROBE_P.read_text())
EI = json.loads(EXPL_P.read_text())
BZ = json.loads(BZ_P.read_text())
for g in (PI, EI):
    assert g["gates"]["A"] and g["gates"]["B"] and g["gates"]["L"], g["gates"]
ROWS = {r["key"]: r for r in PI["rows"]} | {r["key"]: r for r in EI["rows"]}
PROBE = list(PI["probe"])
EXPL = [k for k in EI["probe"] if k not in PROBE]
assert EXPL == ["7o1i_A"], EXPL
print("boltz %s | samples %d | msa %s | use_msa_server %s | no_kernels %s"
      % (BZ["boltz"], BZ["samples"], BZ["msa"], BZ["use_msa_server"], BZ["no_kernels"]), flush=True)

CACHED = {}


def geom(key):
    if key not in CACHED:
        row = ROWS[key]
        hp, hc = row["holo"].split("_")
        hca = np.asarray(chain_parse(fetch_entry(hp.lower(), CACHE), hc)["ca"], float)
        ap, ac = key.split("_")
        aca = np.asarray(chain_parse(fetch_entry(ap.lower(), CACHE), ac)["ca"], float)
        CACHED[key] = (aca, hca, np.asarray(row["ii"], int), np.asarray(row["jj"], int),
                       np.asarray(row["site"]).astype(bool))
    return CACHED[key]


fails, out, plddt_scale = [], {}, set()
for key in PROBE + EXPL:
    row = ROWS[key]
    aca, hca, ii, jj, site = geom(key)

    a_all, a_site = fit_site(aca, ii, jj, hca, site)                      # ---- GATE Q
    if abs(a_site - row["rmsd_site"]) > 1e-6 or abs(a_all - row["rmsd_all"]) > 1e-6:
        fails.append("GATE Q: %s apo baseline %.6f/%.6f vs stored %.6f/%.6f"
                     % (key, a_all, a_site, row["rmsd_all"], row["rmsd_site"]))

    for arm in ARMS:
        ent = BZ["runs"]["%s_%s" % (key, arm)]
        recs = []
        for s in ent.get("samples", []) or []:
            if not s or "ca" not in s:
                fails.append("GATE S: %s %s a sample carries no CA" % (key, arm)); continue
            X = np.asarray(s["ca"], float)
            if len(X) != row["n"]:                                        # ---- GATE S
                fails.append("GATE S: %s %s n %d vs record %d" % (key, arm, len(X), row["n"]))
                continue
            pl = np.asarray(s["plddt"], float)
            plddt_scale.add("0-100" if pl.max() > 1.5 else "0-1")
            p_all, p_site = fit_site(X, ii, jj, hca, site)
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
            peak_mib=ent.get("peak_mib"), exploratory=bool(ent.get("exploratory")),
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

# ---------------------------------------------------------------- the matched random control
RC = {}
for k, v in out.items():
    aca, hca, ii, jj, site = geom(v["key"])
    row, vals = ROWS[v["key"]], []
    for sd in RSEEDS:
        rng = np.random.RandomState(sd)
        d = rng.normal(size=aca.shape)
        d *= v["dev_from_apo"] / np.sqrt((d[ii] ** 2).sum(1).mean())
        _ra, rs = fit_site(aca + d, ii, jj, hca, site)
        vals.append((row["rmsd_site"] - rs) / row["rmsd_site"])
    RC[k] = dict(mean=float(np.mean(vals)), best=float(np.max(vals)),
                 spread=float(np.max(vals) - np.min(vals)), magnitude=v["dev_from_apo"])

# ---------------------------------------------------------------- verdicts (probe chains only)
A = {k.split("|")[0]: v for k, v in out.items() if v["arm"] == "B1"}
B = {k.split("|")[0]: v for k, v in out.items() if v["arm"] == "B2"}
keys = [k for k in PROBE if k in A and k in B]
qual = [k for k in keys if A[k]["plddt_site"] >= PLDDT_FLOOR and B[k]["plddt_site"] >= PLDDT_FLOOR]
excl = [k for k in keys if k not in qual]
marg = {k: B[k]["best_frac"] - A[k]["best_frac"] for k in qual}
spread = {k: RC["%s|B2" % k]["spread"] for k in qual}
v1b_wins = [k for k in qual if marg[k] > spread[k]]
above_best = [k for k in keys if B[k]["best_frac"] > 0.25]
above_med = [k for k in keys if B[k]["median_frac"] > 0.25]
below_floor = [k for k in out if not out[k]["exploratory"] and out[k]["plddt_site"] < PLDDT_FLOOR]

V = {
 "V1": dict(statement="WITHDRAWN in prereg425.md section 8 -- superseded by V1b", withdrawn=True),
 "V1b": dict(statement="among chains where BOTH arms clear the floor, B2's best frac exceeds B1's on "
                       "at least half, by more than that chain's matched random control spread",
             qualifying=qual, excluded_below_floor=excl, margin=marg, spread=spread, wins=v1b_wins,
             resolved=bool(len(qual) >= 2),
             held=bool(len(qual) >= 2 and len(v1b_wins) * 2 >= len(qual))),
 "V2": dict(statement="B2's frac exceeds 0.25 on at least two chains (read on best AND median)",
            best=above_best, median=above_med,
            held=bool(len(above_best) >= 2), held_on_median=bool(len(above_med) >= 2)),
 "V3": dict(statement="B1's frac within [-0.10, +0.10]",
            vals={k: A[k]["best_frac"] for k in keys},
            held=bool(all(-0.10 <= A[k]["best_frac"] <= 0.10 for k in keys))),
 "V4": dict(statement="at least one chain fails the pLDDT floor",
            below=below_floor, floor=PLDDT_FLOOR, held=bool(len(below_floor) >= 1)),
 "V5": dict(statement="nothing adoptable (by construction)", held=True),
}
for k in ("V1", "V1b", "V2", "V3", "V4", "V5"):
    e = V[k]
    lab = ("WITHDRAWN" if e.get("withdrawn") else
           "UNRESOLVED" if e.get("resolved") is False else
           "HELD" if e["held"] else "REFUTED")
    print("  %-4s %-10s %s" % (k, lab, e["statement"][:84]), flush=True)

OUT_P.write_text(json.dumps(dict(
    stage="425b", boltz=BZ["boltz"], samples=BZ["samples"], msa=BZ["msa"],
    use_msa_server=BZ["use_msa_server"], no_kernels=BZ["no_kernels"], arms=list(ARMS),
    plddt_floor=PLDDT_FLOOR, comparators=dict(enm=ENM, random383=RAND383),
    spread_definition="max - min over the five control seeds at that chain's B2 displacement magnitude",
    probe=PROBE, exploratory=EXPL, plddt_scale=sorted(plddt_scale),
    runs=out, random_control=RC, verdicts=V,
    gates=dict(S=not any(f.startswith("GATE S") for f in fails),
               Q=not any(f.startswith("GATE Q") for f in fails), failures=fails)),
    indent=1, default=float))
print()
print("GATES %s" % ("ALL PASSED" if not fails else "FAILED :: " + "; ".join(fails[:4])))
print("wrote %s" % OUT_P)
