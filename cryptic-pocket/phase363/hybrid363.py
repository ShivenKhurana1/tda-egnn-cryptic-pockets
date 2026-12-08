#!/usr/bin/env python3
"""Phase 363: does the union of ECLIPSE's and lacuna's candidates beat either alone?

Protocol fixed in scope363.md before any number existed. Parameter-free by necessity: lacuna has
0/60 coverage of the val split, so nothing can be tuned and test is a single clean evaluation.

Arms: A = ECLIPSE only / sum ranking (Phase 361 baseline)
      B = ECLIPSE only / mean ranking   (isolates the scoring change)
      C = ECLIPSE u lacuna / mean ranking (the hybrid)
C - B is the contribution of lacuna's candidates; C - A is end-to-end.

usage: python3 -I hybrid363.py <lacuna_sf_dir> <out.json>
"""
import json, sys
from pathlib import Path
import numpy as np

HERE = Path(__file__).resolve().parent
CP = HERE.parent
sys.path.insert(0, str(CP / "phase361")); sys.path.insert(0, str(CP / "phase359")); sys.path.insert(0, str(CP.parent / "tool"))
from extract361 import load, grow, hits, KS, DCC_T, JAC_T, N_BOOT
from crypticpocket import structure as S
from cofactors359 import STAGE

ECL_R, ECL_N = 14.0, 10          # Phase 361's selected config, fixed
SEEDS = (363, 1363, 2363)        # all three must agree for a claim of significance


def ecl_candidates(p, ca):
    """Phase 361's extractor: grow at r, trim each pocket to its N best residues."""
    out = []
    for mem in grow(p, ca, ECL_R):
        if len(mem) > ECL_N:
            mem = mem[np.argsort(-p[mem])[:ECL_N]]
        out.append(set(mem.tolist()))
    return out


def lac_candidates(rep, num_to_i):
    """lacuna's pockets, lining residues mapped onto ECLIPSE's residue indices."""
    out = []
    for q in json.load(open(rep)).get("pockets", []):
        mem = set()
        for tag in q.get("lining_residues", []):
            try:
                num = int("".join(c for c in tag.split(":")[0][3:] if c.isdigit() or c == "-"))
            except ValueError:
                continue
            if num in num_to_i:
                mem.add(num_to_i[num])
        if mem:
            out.append(mem)
    return out


def rank(cands, p, ca, how):
    """Score each candidate and return it ranked. 'sum' or 'mean' of member probabilities."""
    sc = []
    for mem in cands:
        idx = np.fromiter(mem, int, len(mem))
        q = p[idx]
        s = float(q.sum()) if how == "sum" else float(q.mean())
        ctr = (q[:, None] * ca[idx]).sum(0) / max(q.sum(), 1e-9)
        sc.append((s, ctr, mem))
    sc.sort(key=lambda c: -c[0])
    return sc


def hit_flags(ranked, tc, lab):
    dcc = [float(np.linalg.norm(c[1] - tc)) <= DCC_T for c in ranked]
    jac = [(len(c[2] & lab) / len(c[2] | lab) if (c[2] | lab) else 0.0) >= JAC_T for c in ranked]
    return dcc, jac


def boot3(a, b):
    """Paired bootstrap under all three seeds; significant only if all agree."""
    a, b = np.asarray(a, float), np.asarray(b, float)
    cis = []
    for sd in SEEDS:
        rng = np.random.default_rng(sd)
        i = rng.integers(0, len(a), size=(N_BOOT, len(a)))
        d = (a[i] - b[i]).mean(1)
        cis.append((float(np.percentile(d, 2.5)), float(np.percentile(d, 97.5))))
    sig = all(lo > 0 for lo, _ in cis) or all(hi < 0 for _, hi in cis)
    return float(a.mean() - b.mean()), cis, bool(sig)


def fmt(d, cis, sig):
    lo = min(c[0] for c in cis); hi = max(c[1] for c in cis)
    return f"{d:+.3f} [{lo:+.3f}, {hi:+.3f}]{' *' if sig else '  '}"


def main():
    lac_dir = Path(sys.argv[1]); out_path = Path(sys.argv[2])
    test = load("test")
    S.set_residue_map(1)

    rows = []
    dup_tot = dup_n = 0
    for (pdb, chain), (p, y, c, tc_centred) in sorted(test.items()):
        rep = lac_dir / f"{pdb}_{chain}" / "pocket_report.json"
        if not rep.exists():
            raise SystemExit(f"missing lacuna report for {pdb}_{chain}")
        parsed = S.chain_parse(str(STAGE / f"{pdb}.cif"), chain)
        ca = parsed["ca"].astype(float)
        assert len(ca) == len(p), f"{pdb}_{chain}: {len(ca)} CA vs {len(p)} preds"
        num_to_i = {}
        for i, idd in enumerate(parsed["ids"]):
            num_to_i.setdefault(idd["resnum"], i)
        y = y.astype(bool)
        tc = ca[y].mean(0)
        assert np.linalg.norm((tc - ca.mean(0)) - tc_centred) < 1e-3, f"{pdb}_{chain}: frame"
        lab = set(np.flatnonzero(y).tolist())

        E = ecl_candidates(p, ca)
        L = lac_candidates(rep, num_to_i)
        U = E + L
        # duplicate rate: a lacuna candidate whose members overlap an ECLIPSE one by Jaccard > 0.5
        for m in L:
            dup_tot += 1
            if any(len(m & e) / len(m | e) > 0.5 for e in E):
                dup_n += 1

        r = dict(key=f"{pdb}_{chain}", n_ecl=len(E), n_lac=len(L))
        for nm, cands, how in (("A", E, "sum"), ("B", E, "mean"), ("C", U, "mean"),
                               ("LAC", L, "mean")):
            dcc, jac = hit_flags(rank(cands, p, ca, how), tc, lab)
            r[f"{nm}_dcc"] = {k: bool(any(dcc[:k])) for k in KS}
            r[f"{nm}_jac"] = {k: bool(any(jac[:k])) for k in KS}
            r[f"{nm}_dcc_oracle"] = bool(any(dcc))
            r[f"{nm}_jac_oracle"] = bool(any(jac))
        rows.append(r)

    n = len(rows)
    print(f"scored {n} chains; ECLIPSE cands/chain "
          f"{np.mean([r['n_ecl'] for r in rows]):.1f}, lacuna {np.mean([r['n_lac'] for r in rows]):.1f}")
    print(f"lacuna candidates duplicating an ECLIPSE one (Jaccard>0.5): {dup_n}/{dup_tot} "
          f"= {dup_n/max(dup_tot,1):.1%}")

    res = dict(n=n, config=dict(r=ECL_R, N=ECL_N), seeds=list(SEEDS),
               dup_rate=dup_n / max(dup_tot, 1))

    # ---- KILL SWITCH: union oracle
    print("\n=== KILL SWITCH: oracle over all candidates (does the union contain the site more often?)")
    for crit in ("dcc", "jac"):
        a = [r[f"A_{crit}_oracle"] for r in rows]
        l = [r[f"LAC_{crit}_oracle"] for r in rows]
        u = [r[f"C_{crit}_oracle"] for r in rows]
        d, cis, sig = boot3(u, a)
        print(f"  {crit}: ECLIPSE {np.mean(a):.3f}  lacuna {np.mean(l):.3f}  union {np.mean(u):.3f}"
              f"   union-ECLIPSE {fmt(d, cis, sig)}")
        res[f"oracle_{crit}"] = dict(eclipse=float(np.mean(a)), lacuna=float(np.mean(l)),
                                     union=float(np.mean(u)), diff=d, cis=cis, significant=sig)
    ks_dcc = res["oracle_dcc"]["significant"] and res["oracle_dcc"]["diff"] > 0
    ks_jac = res["oracle_jac"]["significant"] and res["oracle_jac"]["diff"] > 0
    print(f"\n  kill switch: {'PASSED' if (ks_dcc or ks_jac) else 'FAILED'} "
          f"(dcc {'pass' if ks_dcc else 'fail'}, jac {'pass' if ks_jac else 'fail'})")
    res["kill_switch_passed"] = bool(ks_dcc or ks_jac)

    # ---- ranked comparison
    for crit, lbl in (("dcc", f"DCC <= {DCC_T:g} A"), ("jac", f"Jaccard >= {JAC_T}")):
        print(f"\n=== {lbl}  (* = all three bootstrap seeds agree)")
        print("  k      A(sum)  B(mean)  LAC    C(union)      C-B (lacuna's candidates)        C-A")
        blk = {}
        for k in KS:
            A = [r[f"A_{crit}"][k] for r in rows]; B = [r[f"B_{crit}"][k] for r in rows]
            L = [r[f"LAC_{crit}"][k] for r in rows]; C = [r[f"C_{crit}"][k] for r in rows]
            dcb, cicb, scb = boot3(C, B)
            dca, cica, sca = boot3(C, A)
            dcl, cicl, scl = boot3(C, L)
            blk[k] = dict(A=float(np.mean(A)), B=float(np.mean(B)), LAC=float(np.mean(L)),
                          C=float(np.mean(C)),
                          C_minus_B=dict(diff=dcb, cis=cicb, significant=scb),
                          C_minus_A=dict(diff=dca, cis=cica, significant=sca),
                          C_minus_LAC=dict(diff=dcl, cis=cicl, significant=scl))
            print(f" {k:2d}      {np.mean(A):.3f}   {np.mean(B):.3f}  {np.mean(L):.3f}  "
                  f"{np.mean(C):.3f}    {fmt(dcb, cicb, scb)}  {fmt(dca, cica, sca)}")
        res[crit] = blk

    res["rows"] = [{kk: (vv if not isinstance(vv, dict) else {str(a_): b_ for a_, b_ in vv.items()})
                    for kk, vv in r.items()} for r in rows]
    json.dump(res, open(out_path, "w"), indent=1)
    print(f"\nwrote {out_path}")


if __name__ == "__main__":
    main()
