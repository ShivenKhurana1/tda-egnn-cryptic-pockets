#!/usr/bin/env python3
"""Phase 358: read Phase 312's holo oracle through the pocket metric. No GPU: the predictions are recovered from the Phase 312
kernel output and only the coordinates are rebuilt, from the deposited structures, with Phase 312's own mapping.
Stage 0 reproduces the stored holo_stats before any arm is read; the script exits non-zero if it does not.
usage: score358.py <phase312_holo_preds.pt> <struct_cache_dir> <out.json>"""
import json
import sys
from pathlib import Path

import numpy as np
import torch
from Bio import Align
from scipy.stats import binomtest

CP = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(CP.parent / "tool"))
from crypticpocket.fetch import fetch_entry            # noqa: E402
from crypticpocket.pockets import group_pockets        # noqa: E402
from crypticpocket.structure import chain_parse        # noqa: E402

PRED, CACHE, OUT = Path(sys.argv[1]), Path(sys.argv[2]), Path(sys.argv[3])
HITR, NBOOT, MOVED, STILL = 8.0, 4000, 2.0, 1.0
rng = np.random.default_rng(358)

al = Align.PairwiseAligner()                            # Phase 312's aligner, verbatim
al.mode = "global"; al.match_score = 2; al.mismatch_score = -1; al.open_gap_score = -6; al.extend_gap_score = -1


def kabsch(P, Q):
    """R, t minimising |P R^T + t - Q|. Phase 312, verbatim."""
    pc, qc = P.mean(0), Q.mean(0)
    U, S, Vt = np.linalg.svd((P - pc).T @ (Q - qc))
    D = np.diag([1.0, 1.0, np.sign(np.linalg.det(Vt.T @ U.T))])
    R = Vt.T @ D @ U.T
    return R, qc - R @ pc


def centroids(per):
    return np.stack([z.mean(0) for z in per])


def top3(p, cen, site_centre):
    """The shipped grouper at release defaults, then Phase 327's hit rule. Returns hit, distance of the nearest top-3 centre."""
    pk = group_pockets(p, cen)[:3]
    if not pk:
        return False, float("inf")
    d = min(float(np.linalg.norm(z["centre"] - site_centre)) for z in pk)
    return bool(d < HITR), d


def main():
    ALL = torch.load(PRED, map_location="cpu", weights_only=False)
    A, HS = ALL["stack3"]["seeds"], ALL["holo_stats"]
    seeds = sorted(A)
    assert seeds == list(range(8)), seeds
    T = A[0]["test"]
    keys = sorted(k for k in T if k in A[0]["holo"]["holo_all"])
    assert len(keys) == len(HS), (len(keys), len(HS))
    L276 = json.load(open(CP / "phase276" / "phase276a_crypticity_labels.json"))

    ens = lambda v, k: np.mean([A[s]["test"][k]["p"] if v == "apo_stored" else A[s]["holo"][v][k] for s in seeds], 0)

    rows, bad = [], []
    for n_done, k in enumerate(keys, 1):
        pid, cid = k
        hp, hc = HS[k]["holo"].split("_")
        apath, hpath = fetch_entry(pid, CACHE), fetch_entry(hp, CACHE)
        if apath is None or hpath is None:
            bad.append((k, "fetch failed")); continue
        ac = chain_parse(apath, cid); aseq, aca, aper = ac["seq"], ac["ca"], ac["per"]
        hcp = chain_parse(hpath, hc); hseq, hca, hper = hcp["seq"], hcp["ca"], hcp["per"]
        n_pred = len(A[0]["holo"]["holo_all"][k])
        if len(aseq) != n_pred:
            bad.append((k, f"apo parse {len(aseq)} != stored {n_pred}")); continue

        a = al.align(aseq, hseq)[0]
        mp = {}
        for (s0, s1), (q0, q1) in zip(*a.aligned):
            for i_, j_ in zip(range(s0, s1), range(q0, q1)):
                if aseq[i_] == hseq[j_]:
                    mp[i_] = j_
        ii = np.array(sorted(mp)); jj = np.array([mp[x] for x in ii])
        R, t = kabsch(aca[ii].astype(np.float64), hca[jj].astype(np.float64))
        per_h = [(z @ R.T + t).astype(np.float32) for z in aper]
        for i_, j_ in mp.items():
            per_h[i_] = hper[j_]
        dev = np.linalg.norm((aca[ii] @ R.T + t) - hca[jj], axis=1)

        y_main, y_off = T[k]["y_main"], T[k]["y"]
        pk_site = y_main[ii] > 0
        got = dict(n=len(aseq), n_map=len(ii), rmsd_all=float(np.sqrt((dev ** 2).mean())),
                   rmsd_site=float(np.sqrt((dev[pk_site] ** 2).mean())) if pk_site.any() else float("nan"))
        st = HS[k]
        mism = [f"{f}: got {got[f]} stored {st[f]}" for f in ("n", "n_map") if got[f] != st[f]]
        for f in ("rmsd_all", "rmsd_site"):
            if not (np.isnan(got[f]) and np.isnan(st[f])) and abs(got[f] - float(st[f])) > 1e-3:
                mism.append(f"{f}: got {got[f]:.6f} stored {float(st[f]):.6f}")
        if mism:
            bad.append((k, "; ".join(mism))); continue

        cen_a, cen_h = centroids(aper), centroids(per_h)
        cryptic = L276.get(f"{pid}_{cid}", {}).get("label") == "cryptic"
        lab = y_main if cryptic else y_off
        if not (0 < lab.sum() < len(lab)):
            bad.append((k, "degenerate labels")); continue
        sc_a, sc_h = cen_a[lab > 0].mean(0), cen_h[lab > 0].mean(0)

        r = dict(key=f"{pid}_{cid}", holo=st["holo"], n=len(aseq), n_map=len(ii), cryptic=cryptic,
                 rmsd_all=got["rmsd_all"], rmsd_site=got["rmsd_site"], n_site=int(lab.sum()))
        for arm, v, cen, scen in (("apo", "apo_re", cen_a, sc_a), ("holo_probs", "holo_all", cen_a, sc_a),
                                  ("holo_frame", "apo_re", cen_h, sc_h), ("holo_both", "holo_all", cen_h, sc_h),
                                  ("holo_struct", "holo_struct", cen_h, sc_h), ("holo_3di", "holo_3di", cen_a, sc_a)):
            hit, d = top3(ens(v, k), cen, scen)
            r[arm] = dict(hit3=hit, dmin=d)
        rows.append(r)
        if n_done % 20 == 0:
            print(f"  {n_done}/{len(keys)} parsed, {len(rows)} scored, {len(bad)} rejected", flush=True)

    print(f"\nSTAGE 0: {len(rows)} of {len(keys)} chains reproduce Phase 312's stored holo_stats; {len(bad)} rejected")
    for k, why in bad:
        print(f"  reject {k}: {why}")
    if len(rows) < len(keys):
        print("\nSTAGE 0 FAILED: the mapping does not reproduce Phase 312 on every chain, so no arm is read.")
        json.dump(dict(stage0="FAIL", n_ok=len(rows), rejected=[[list(k), w] for k, w in bad]), open(OUT, "w"), indent=1)
        return 1
    print("STAGE 0 PASSED: counts exact and RMSDs within 1e-3 A on all chains; arms may be read.\n")

    ARMS = ["apo", "holo_probs", "holo_frame", "holo_both", "holo_struct", "holo_3di"]
    POPS = dict(P1_cryptic=[r for r in rows if r["cryptic"]],
                P2_moved=[r for r in rows if r["rmsd_site"] > MOVED],
                P3_all=rows,
                control_still=[r for r in rows if r["rmsd_site"] <= STILL])

    def paired(sel, arm, field="hit3"):
        d = np.array([float(r[arm][field]) - float(r["apo"][field]) for r in sel])
        d = d[np.isfinite(d)]
        bs = np.array([d[rng.integers(0, len(d), len(d))].mean() for _ in range(NBOOT)])
        up, dn = int((d > 0).sum()), int((d < 0).sum())
        return dict(n=len(d), delta=float(d.mean()), ci=[float(np.percentile(bs, 2.5)), float(np.percentile(bs, 97.5))],
                    up=up, down=dn, sign_p=float(binomtest(up, up + dn, 0.5).pvalue) if up + dn else 1.0)

    res = dict(stage0="PASS", n=len(rows), hit_radius=HITR, nboot=NBOOT, moved_cut=MOVED, still_cut=STILL, pops={}, rows=rows)
    for pname, sel in POPS.items():
        base = sum(r["apo"]["hit3"] for r in sel)
        print(f"{pname}: n {len(sel)}, apo baseline {base}/{len(sel)} = {base / max(1, len(sel)):.4f}")
        e = {"n": len(sel), "base_hits": base, "base_rate": base / max(1, len(sel))}
        for arm in ARMS:
            if arm == "apo":
                continue
            e[arm] = dict(hit3=paired(sel, arm), dmin=paired(sel, arm, "dmin"))
            h = e[arm]["hit3"]; dm = e[arm]["dmin"]
            print(f"  {arm:12s} top-3 {h['delta']:+.4f} [{h['ci'][0]:+.4f}, {h['ci'][1]:+.4f}] "
                  f"gained {h['up']} lost {h['down']} p {h['sign_p']:.3f} | dist {dm['delta']:+.2f} A")
        res["pops"][pname] = e
        print()

    p1, p2 = res["pops"]["P1_cryptic"]["holo_both"]["hit3"], res["pops"]["P2_moved"]["holo_both"]["hit3"]
    ctl = res["pops"]["control_still"]["holo_both"]["hit3"]
    opened = p1["ci"][0] > 0.05 or p2["ci"][0] > 0.05
    res["gate"] = dict(bar=0.05, P1_lower=p1["ci"][0], P2_lower=p2["ci"][0], control_delta=ctl["delta"], opened=bool(opened))
    print(f"GATE: P1 lower {p1['ci'][0]:+.4f}, P2 lower {p2['ci'][0]:+.4f}, bar +0.0500 -> "
          f"{'OPEN the conformational route' if opened else 'CLOSED'}")
    print(f"CONTROL (site moves <= {STILL} A, n {ctl['n']}): holo_both {ctl['delta']:+.4f} "
          f"[{ctl['ci'][0]:+.4f}, {ctl['ci'][1]:+.4f}]  (should be near zero; a large gain invalidates the setup)")
    json.dump(res, open(OUT, "w"), indent=1)
    print(f"\nwrote {OUT}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
