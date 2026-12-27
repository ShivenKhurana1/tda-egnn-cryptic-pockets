#!/usr/bin/env python3
"""Phase 383a: can the elastic network REACH the open state? Pre-registered in prereg383a.md.

Nothing is trained and no model is run. This is geometry: the apo->holo displacement of each strictly cryptic
CryptoBench test chain, against the conformers Phase 350's elastic network would generate.

Code is lifted by text from the published scripts so it cannot drift:
  hessian, modes, msf, burial   phase350/enm350.py
  amplitudes                    phase350/open350.py
and the structure path is the validated local package (tool/crypticpocket): fetch_entry, chain_parse, kabsch.

usage: reach383.py <p327_records.pkl> <struct_cache_dir> <out.json>
"""
import json
import pickle
import sys
from pathlib import Path

import numpy as np
from Bio import Align
from scipy.stats import spearmanr, wilcoxon

CP = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(CP.parent / "tool"))
from crypticpocket.fetch import fetch_entry          # noqa: E402
from crypticpocket.structure import chain_parse      # noqa: E402

REC_P, CACHE, OUT = Path(sys.argv[1]), Path(sys.argv[2]), Path(sys.argv[3])
NMODE = 10
RAND_SEEDS = (3830, 3831, 3832, 3833, 3834)
LEAKED = ("1bzj_A", "2rfj_B", "6n5j_B", "7f2m_B")     # Phase 374 flags, quoted in scope383.md section 6

al = Align.PairwiseAligner()                          # Phase 312's aligner, verbatim (phase358/score358.py:25)
al.mode = "global"; al.match_score = 2; al.mismatch_score = -1; al.open_gap_score = -6; al.extend_gap_score = -1


# ---------------------------------------------------------------- lift the elastic network from Phase 350
def _lift(path, head, tail):
    s = (CP / path).read_text()
    i = s.index(head)
    return s[i:s.index(tail, i)]


B350 = _lift("phase350/enm350.py", "def hessian(", "def stage_0a(")
NS = {"np": np, "spearmanr": spearmanr}
exec(compile("from scipy.spatial import cKDTree\nCUT = 13.0\nNMODE = 10\nBURIAL_R = 10.0\n" + B350,
             "enm350.py::network", "exec"), NS)
hessian, modes, msf, burial = NS["hessian"], NS["modes"], NS["msf"], NS["burial"]

B350b = _lift("phase350/open350.py", "def amplitudes(", "def pocket_volume(")
NS2 = {"np": np}
exec(compile("RMSD1 = 1.5\n" + B350b, "open350.py::amplitudes", "exec"), NS2)
amplitudes = NS2["amplitudes"]
print("lifted %d chars from enm350.py and %d from open350.py" % (len(B350), len(B350b)))


def kabsch(P, Q):
    """R, t minimising |P R^T + t - Q|. Phase 312, verbatim."""
    pc, qc = P.mean(0), Q.mean(0)
    U, S, Vt = np.linalg.svd((P - pc).T @ (Q - qc))
    D = np.diag([1.0, 1.0, np.sign(np.linalg.det(Vt.T @ U.T))])
    R = Vt.T @ D @ U.T
    return R, qc - R @ pc


def fit_site(ca_def, ii, jj, hca, site):
    """Superpose a conformer on holo by Phase 312's rule -- Kabsch on the mapped CA -- then read the site RMSD."""
    R, t = kabsch(ca_def[ii].astype(np.float64), hca[jj].astype(np.float64))
    dev = np.linalg.norm((ca_def[ii] @ R.T + t) - hca[jj], axis=1)
    return (float(np.sqrt((dev ** 2).mean())),
            float(np.sqrt((dev[site] ** 2).mean())) if site.any() else float("nan"))


def overlaps(U, D, idx):
    """Per-mode overlap |u.D|/(|u||D|) over the residues in idx, and the cumulative overlap."""
    d = D.ravel()
    nd = np.linalg.norm(d)
    if nd <= 0:
        return np.zeros(len(U)), 0.0
    o = []
    for k in range(len(U)):
        u = U[k][idx].ravel()
        nu = np.linalg.norm(u)
        o.append(abs(float(u @ d)) / (nu * nd) if nu > 0 else 0.0)
    o = np.asarray(o)
    return o, float(np.sqrt((o ** 2).sum()))


def main():
    R = pickle.load(open(REC_P, "rb"))
    by = {r["key"]: r for r in R}
    stored = {x["chain"]: x for x in json.load(open(CP / "phase384" / "out" / "p384_arm_a.json"))["cryptic16_rows"]}
    CACHE.mkdir(parents=True, exist_ok=True)

    failA, failB, failD, failE, rows, degenerate = [], [], [], [], [], []
    rho_all = []
    for key in sorted(stored):
        st = stored[key]
        pid, cid = key.split("_")
        hp, hc = st["holo"].split("_")
        rec = by[key]
        apath, hpath = fetch_entry(pid.lower(), CACHE), fetch_entry(hp.lower(), CACHE)
        assert apath is not None and hpath is not None, "fetch failed for %s" % key
        ac, hcp = chain_parse(apath, cid), chain_parse(hpath, hc)
        aseq, aca, aper = ac["seq"], np.asarray(ac["ca"], float), [np.asarray(z, float) for z in ac["per"]]
        hseq, hca = hcp["seq"], np.asarray(hcp["ca"], float)

        # ---- GATE A: the parse reproduces the Phase 327 records
        rca = np.asarray(rec["ca"], float)
        rcen = np.asarray(rec["cen"], float)
        cen = np.stack([z.mean(0) for z in aper])
        dca = float(np.abs(aca - rca).max()) if aca.shape == rca.shape else float("inf")
        dcen = float(np.abs(cen - rcen).max()) if cen.shape == rcen.shape else float("inf")
        if not (dca <= 1e-3 and dcen <= 1e-3):
            failA.append("%s max|ca| %.3e max|cen| %.3e" % (key, dca, dcen))
            continue

        # ---- map onto holo, Phase 312's rule
        a = al.align(aseq, hseq)[0]
        mp = {}
        for (s0, s1), (q0, q1) in zip(*a.aligned):
            for i_, j_ in zip(range(s0, s1), range(q0, q1)):
                if aseq[i_] == hseq[j_]:
                    mp[i_] = j_
        ii = np.array(sorted(mp)); jj = np.array([mp[x] for x in ii])
        y = np.asarray(rec["y"]).astype(bool)
        site = y[ii]
        rmsd_all, rmsd_site = fit_site(aca, ii, jj, hca, site)

        # ---- GATE B: reproduce Phase 384's stored mapping
        mism = []
        if len(aseq) != st["n"]:
            mism.append("n %d vs %d" % (len(aseq), st["n"]))
        if len(ii) != st["n_map"]:
            mism.append("n_map %d vs %d" % (len(ii), st["n_map"]))
        for nm, got in (("rmsd_all", rmsd_all), ("rmsd_site", rmsd_site)):
            if abs(got - float(st[nm])) > 1e-6:
                mism.append("%s %.9f vs %.9f" % (nm, got, float(st[nm])))
        if mism:
            failB.append("%s %s" % (key, "; ".join(mism)))

        # ---- the elastic network on the apo residue centres
        lam, U = modes(cen, NMODE)
        # Phase 350's own guard, carried over verbatim in sense from enm350.py:68 -- a non-positive eigenvalue
        # makes the equal-energy amplitude undefined. p350_feats.log already records 2rfj_B as degenerate.
        if not (np.isfinite(lam).all() and (lam > 1e-9).all()):
            degenerate.append(key)
            continue
        rho = float(spearmanr(msf(lam, U), burial(aper, cen)).statistic)
        rho_all.append(rho)
        amp = amplitudes(lam, len(cen))

        # ---- the conformers this project would generate
        # The displacement the generator would have to produce, expressed in the APO frame. Version 1 compared
        # eigenvectors (apo frame) against a displacement measured in the holo frame, which is a frame error.
        # Kabsch gives apo @ R.T + t ~ holo, so a mode displacement d becomes d @ R.T after superposition, and
        # |Dholo - d @ R.T| = |Dholo @ R - d| because R is orthogonal. Both the overlaps and the subspace fit
        # therefore run against Dholo @ R. The best-conformer and control figures use fit_site, which
        # re-superposes each deformed structure and was never affected.
        Rsup, tsup = kabsch(aca[ii], hca[jj])
        Dfield = (hca[jj] - (aca[ii] @ Rsup.T + tsup)) @ Rsup
        o_all, cum_all = overlaps(U, Dfield, ii)
        o_site, cum_site = overlaps(U, Dfield[site], ii[site]) if site.any() else (np.zeros(NMODE), float("nan"))
        # the overlap null: random unit directions in place of the eigenvectors, same count, same restriction
        cum_all_r, cum_site_r = [], []
        for sd in RAND_SEEDS:
            g = np.random.default_rng(sd + 7919 + abs(hash(key)) % 1000)
            V = g.standard_normal((NMODE, len(cen), 3))
            V /= np.linalg.norm(V.reshape(NMODE, -1), axis=1)[:, None, None]
            cum_all_r.append(overlaps(V, Dfield, ii)[1])
            if site.any():
                cum_site_r.append(overlaps(V, Dfield[site], ii[site])[1])
        cum_all_rand = float(np.mean(cum_all_r))
        cum_site_rand = float(np.mean(cum_site_r)) if cum_site_r else float("nan")

        best, amps_seen = (rmsd_all, rmsd_site), []
        best_site = rmsd_site
        for k in range(NMODE):
            for sgn in (+1.0, -1.0):
                d = sgn * amp[k] * U[k]
                cad = aca + d
                amps_seen.append(float(np.sqrt((np.linalg.norm(d, axis=1) ** 2).mean())))
                ra, rs = fit_site(cad, ii, jj, hca, site)
                if rs < best_site:
                    best_site, best = rs, (ra, rs)
        # GATE E: the softest mode sits at 1.5 A and each mode at its equal-energy amplitude
        want = np.repeat(amp / np.sqrt(len(cen)), 2)
        if float(np.abs(np.asarray(amps_seen) - want).max()) > 1e-6 or abs(amps_seen[0] - 1.5) > 1e-6:
            failE.append("%s amplitude drift %.3e" % (key, float(np.abs(np.asarray(amps_seen) - want).max())))

        # ---- the subspace ceiling: unconstrained least squares in the 10-mode subspace
        M = np.stack([U[k][ii].ravel() for k in range(NMODE)], 1)
        c, *_ = np.linalg.lstsq(M, Dfield.ravel(), rcond=None)
        dfit = np.tensordot(c, U, axes=(0, 0))
        ceil_all, ceil_site = fit_site(aca + dfit, ii, jj, hca, site)

        # ---- the matched-random control
        rnd = []
        for sd in RAND_SEEDS:
            g = np.random.default_rng(sd + abs(hash(key)) % 1000)
            bs, seen = rmsd_site, []
            for k in range(NMODE):
                for sgn in (+1.0, -1.0):
                    v = g.standard_normal((len(cen), 3))
                    v /= np.linalg.norm(v)                      # unit Frobenius norm, as the eigenvectors are
                    d = sgn * amp[k] * v
                    seen.append(float(np.sqrt((np.linalg.norm(d, axis=1) ** 2).mean())))
                    bs = min(bs, fit_site(aca + d, ii, jj, hca, site)[1])
            if float(np.abs(np.asarray(seen) - want).max()) > 1e-6:
                failD.append("%s seed %d amplitude not matched" % (key, sd))
            rnd.append(bs)

        frac = lambda v: float((rmsd_site - v) / rmsd_site) if rmsd_site > 0 else 0.0
        rows.append(dict(key=key, holo=st["holo"], clean=key not in LEAKED, n=len(aseq), n_map=len(ii),
                         n_site=int(site.sum()), rmsd_all=rmsd_all, rmsd_site=rmsd_site,
                         rho_msf_burial=rho, lam1=float(lam[0]), amp1=float(amp[0]),
                         o_all=[float(x) for x in o_all], cum_all=cum_all, cum_all_rand=cum_all_rand,
                         o_site=[float(x) for x in o_site], cum_site=cum_site, cum_site_rand=cum_site_rand,
                         best_site=best_site, best_all=best[0], frac_best=frac(best_site),
                         ceil_site=ceil_site, ceil_all=ceil_all, frac_ceil=frac(ceil_site),
                         rand_site=[float(x) for x in rnd], frac_rand=float(np.mean([frac(x) for x in rnd]))))
        print("  %-8s n %4d map %4d site %2d | rmsd site %.2f -> best %.2f (frac %+.3f) ceil %.2f (frac %+.3f) "
              "rand %.2f (frac %+.3f) | cum overlap all %.3f (null %.3f) site %.3f (null %.3f)"
              % (key, len(aseq), len(ii), int(site.sum()), rmsd_site, best_site, frac(best_site),
                 ceil_site, frac(ceil_site), float(np.mean(rnd)), float(np.mean([frac(x) for x in rnd])),
                 cum_all, cum_all_rand, cum_site, cum_site_rand), flush=True)

    # ---------------------------------------------------------------- gates
    print()
    print("GATE A %s -- the apo parse reproduces the Phase 327 records (%d chains)%s"
          % ("PASSED" if not failA else "FAILED", len(rows), "" if not failA else " :: " + "; ".join(failA)))
    print("GATE B %s -- n, n_map, rmsd_all, rmsd_site against Phase 384's stored rows%s"
          % ("PASSED" if not failB else "FAILED", "" if not failB else " :: " + "; ".join(failB[:6])))
    med_rho = float(np.median(rho_all))
    print("GATE C %s -- median rho(MSF, burial) %+.3f <= -0.30" % ("PASSED" if med_rho <= -0.30 else "FAILED", med_rho))
    print("GATE D %s -- every random draw matches the mode amplitudes%s"
          % ("PASSED" if not failD else "FAILED", "" if not failD else " :: " + "; ".join(failD[:4])))
    print("GATE E %s -- softest mode at 1.5 A, every mode at its equal-energy amplitude%s"
          % ("PASSED" if not failE else "FAILED", "" if not failE else " :: " + "; ".join(failE[:4])))
    ok = not (failA or failB or failD or failE) and med_rho <= -0.30
    print("GATES %s" % ("ALL PASSED" if ok else "NOT ALL PASSED"))
    print("degenerate spectrum, skipped (Phase 350's own guard): %s" % (degenerate or "none"))

    # ---------------------------------------------------------------- the pre-registered readout
    print()
    POPS = (("clean12", [r for r in rows if r["clean"]]), ("cryptic16", rows))
    summ = {}
    for nm, rs in POPS:
        med = lambda f: float(np.median([r[f] for r in rs]))
        pm = np.array([r["frac_best"] - r["frac_rand"] for r in rs])
        s = dict(n=len(rs), rmsd_site=med("rmsd_site"), best_site=med("best_site"), ceil_site=med("ceil_site"),
                 frac_best=med("frac_best"), frac_ceil=med("frac_ceil"), frac_rand=med("frac_rand"),
                 paired_margin_median=float(np.median(pm)), paired_margin_wins=int((pm > 0).sum()),
                 paired_margin_p=float(wilcoxon(pm).pvalue) if np.any(pm != 0) else 1.0,
                 cum_all=med("cum_all"), cum_site=med("cum_site"),
                 cum_all_rand=med("cum_all_rand"), cum_site_rand=med("cum_site_rand"),
                 margin=med("frac_best") - med("frac_rand"))
        summ[nm] = s
        print("  %-10s n %2d | site rmsd %.2f -> best %.2f ceil %.2f | frac best %+.4f rand %+.4f margin %+.4f "
              "ceil %+.4f | cum overlap all %.3f (null %.3f) site %.3f (null %.3f)"
              % (nm, s["n"], s["rmsd_site"], s["best_site"], s["ceil_site"], s["frac_best"], s["frac_rand"],
                 s["margin"], s["frac_ceil"], s["cum_all"], s["cum_all_rand"], s["cum_site"], s["cum_site_rand"]))

    m = summ["clean12"]["margin"]
    verdict = "PROCEED" if m >= 0.25 else ("CLOSED" if m <= 0.10 else "MARGINAL")
    print()
    print("DECISION (prereg383a section 5, on clean12): margin %+.4f -> %s" % (m, verdict))
    c = summ["clean12"]
    print("  POST-HOC, not the pre-registered statistic: section 5 fixes the margin as a difference of medians.")
    print("  The paired median of the per-chain differences is %+.4f, positive on %d of %d chains, Wilcoxon p=%.4f."
          % (c["paired_margin_median"], c["paired_margin_wins"], c["n"], c["paired_margin_p"]))
    print("  subspace ceiling (bounds any sampling scheme on these modes): frac %+.4f"
          % summ["clean12"]["frac_ceil"])

    OUT.parent.mkdir(parents=True, exist_ok=True)
    json.dump(dict(nmode=NMODE, rand_seeds=list(RAND_SEEDS), leaked=list(LEAKED),
                   gates=dict(A=not failA, B=not failB, C=med_rho <= -0.30, D=not failD, E=not failE,
                              median_rho=med_rho, failA=failA, failB=failB, failD=failD, failE=failE),
                   rows=rows, summary=summ, margin_clean12=m, verdict=verdict, degenerate=degenerate),
              open(OUT, "w"), indent=1)
    print("wrote", OUT)


if __name__ == "__main__":
    main()
