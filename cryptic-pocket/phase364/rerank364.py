#!/usr/bin/env python3
"""Phase 364: a learned re-ranker over candidate pockets. Protocol fixed in scope364.md.

Fit on the 60 val chains, score test ONCE. Five features, all defined for both candidate sources:
mean_p, max_p, log n, source_is_lacuna, within_source_rank.

usage: python3 -I rerank364.py <lacuna_val_dir> <lacuna_test_dir> <out.json>
"""
import json, sys
from pathlib import Path
import numpy as np

HERE = Path(__file__).resolve().parent
CP = HERE.parent
sys.path.insert(0, str(CP / "phase361")); sys.path.insert(0, str(CP / "phase359")); sys.path.insert(0, str(CP.parent / "tool"))
from extract361 import load, grow, KS, DCC_T, JAC_T, N_BOOT
from crypticpocket import structure as S
from cofactors359 import STAGE

from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import GroupKFold

ECL_R, ECL_N = 14.0, 10
SEEDS = (364, 1364, 2364)
RRF_K = 60
FEATS = ("mean_p", "max_p", "log_n", "src_lac", "within_rank")


def build(split, lac_dir):
    """Per chain: list of candidate dicts with features, members, centre, and hit labels."""
    data = load(split)
    S.set_residue_map(1)
    out = {}
    for (pdb, chain), (p, y, c, tc_centred) in sorted(data.items()):
        rep = Path(lac_dir) / f"{pdb}_{chain}" / "pocket_report.json"
        if not rep.exists(): raise SystemExit(f"missing lacuna report: {pdb}_{chain}")
        parsed = S.chain_parse(str(STAGE / f"{pdb}.cif"), chain)
        ca = parsed["ca"].astype(float)
        assert len(ca) == len(p), f"{pdb}_{chain}: {len(ca)} CA vs {len(p)}"
        num_to_i = {}
        for i, idd in enumerate(parsed["ids"]):
            num_to_i.setdefault(idd["resnum"], i)
        yb = y.astype(bool); tc = ca[yb].mean(0)
        assert np.linalg.norm((tc - ca.mean(0)) - tc_centred) < 1e-3, f"{pdb}_{chain}: frame"
        lab = set(np.flatnonzero(yb).tolist())

        cands = []

        def mk(mem, src, src_order):
            idx = np.fromiter(mem, int, len(mem)); q = p[idx]
            ctr = (q[:, None] * ca[idx]).sum(0) / max(q.sum(), 1e-9)
            return dict(src=src, members=mem, centre=ctr, src_order=src_order,
                        mean_p=float(q.mean()), max_p=float(q.max()), sum_p=float(q.sum()),
                        log_n=float(np.log(len(mem))), src_lac=1.0 if src == "lac" else 0.0,
                        dcc_hit=bool(np.linalg.norm(ctr - tc) <= DCC_T),
                        jac=(len(mem & lab) / len(mem | lab) if (mem | lab) else 0.0))

        # ECLIPSE: its own order is by summed probability (Phase 361's ranking)
        ecl = []
        for mem in grow(p, ca, ECL_R):
            if len(mem) > ECL_N: mem = mem[np.argsort(-p[mem])[:ECL_N]]
            ecl.append(set(mem.tolist()))
        tmp = [mk(m, "ecl", 0) for m in ecl]
        for r_, cd in enumerate(sorted(tmp, key=lambda d: -d["sum_p"])): cd["src_order"] = r_ + 1
        cands += tmp
        # lacuna: its own published rank
        for q_ in json.load(open(rep)).get("pockets", []):
            mem = set()
            for tag in q_.get("lining_residues", []):
                try: num = int("".join(ch for ch in tag.split(":")[0][3:] if ch.isdigit() or ch == "-"))
                except ValueError: continue
                if num in num_to_i: mem.add(num_to_i[num])
            if mem:
                cd = mk(mem, "lac", int(q_.get("rank", 999)))
                cands.append(cd)
        for cd in cands:
            cd["within_rank"] = float(cd["src_order"])
        out[(pdb, chain)] = cands
    return out


def X(cands):
    return np.array([[c[f] for f in FEATS] for c in cands], float)


def hits_from(ranked):
    d = [c["dcc_hit"] for c in ranked]
    j = [c["jac"] >= JAC_T for c in ranked]
    return {k: any(d[:k]) for k in KS}, {k: any(j[:k]) for k in KS}


def rank_by(cands, key):
    return sorted(cands, key=key)


def rrf(cands):
    """Reciprocal rank fusion of the two source orderings. No fitting."""
    return sorted(cands, key=lambda c: -1.0 / (RRF_K + c["within_rank"]))


def boot3(a, b):
    a, b = np.asarray(a, float), np.asarray(b, float)
    cis = []
    for sd in SEEDS:
        rng = np.random.default_rng(sd)
        i = rng.integers(0, len(a), size=(N_BOOT, len(a)))
        dd = (a[i] - b[i]).mean(1)
        cis.append((float(np.percentile(dd, 2.5)), float(np.percentile(dd, 97.5))))
    sig = all(lo > 0 for lo, _ in cis) or all(hi < 0 for _, hi in cis)
    return float(a.mean() - b.mean()), cis, bool(sig)


def fmt(d, cis, sig):
    lo = min(c[0] for c in cis); hi = max(c[1] for c in cis)
    return f"{d:+.3f} [{lo:+.3f}, {hi:+.3f}]{' *' if sig else '  '}"


def main():
    lac_val, lac_test, out_path = sys.argv[1], sys.argv[2], Path(sys.argv[3])
    print("building val"); V = build("val", lac_val)
    print("building test"); T = build("test", lac_test)
    print(f"val {len(V)} chains, test {len(T)} chains, overlap {len(set(V) & set(T))}")

    vc = [c for cs in V.values() for c in cs]
    groups = [k for k, cs in V.items() for _ in cs]
    Xv, yv = X(vc), np.array([c["dcc_hit"] for c in vc])
    print(f"val candidates {len(vc)}, hit rate {yv.mean():.3f}")

    # --- honest generalisation estimate first: grouped-by-chain CV on val
    gkf = GroupKFold(n_splits=5)
    gi = {k: i for i, k in enumerate(sorted(set(groups)))}
    gidx = np.array([gi[g] for g in groups])
    aucs = []
    for tr, te in gkf.split(Xv, yv, groups=gidx):
        sc = StandardScaler().fit(Xv[tr])
        m = LogisticRegression(max_iter=2000, class_weight="balanced").fit(sc.transform(Xv[tr]), yv[tr])
        s = m.predict_proba(sc.transform(Xv[te]))[:, 1]
        yt = yv[te]
        if yt.all() or not yt.any(): continue
        r = np.argsort(np.argsort(s)) + 1.0
        n1, n0 = yt.sum(), (~yt).sum()
        aucs.append((r[yt].sum() - n1 * (n1 + 1) / 2) / (n1 * n0))
    print(f"\nval grouped-5-fold CV AUC: {np.mean(aucs):.3f} +/- {np.std(aucs):.3f}")

    # --- fit on all of val
    scaler = StandardScaler().fit(Xv)
    model = LogisticRegression(max_iter=2000, class_weight="balanced").fit(scaler.transform(Xv), yv)
    print("coefficients (standardised):")
    for f, w in zip(FEATS, model.coef_[0]):
        print(f"  {f:14s} {w:+.3f}")

    # D1 is fit on ECLIPSE candidates only, to be a deployable arm
    ve = [c for c in vc if c["src"] == "ecl"]
    Xe, ye = X(ve), np.array([c["dcc_hit"] for c in ve])
    sc_e = StandardScaler().fit(Xe)
    model_e = LogisticRegression(max_iter=2000, class_weight="balanced").fit(sc_e.transform(Xe), ye)

    def learned(cands, m, sc):
        s = m.predict_proba(sc.transform(X(cands)))[:, 1]
        return [c for _, c in sorted(zip(-s, range(len(cands))), key=lambda t: t[0])
                ] and [cands[i] for i in np.argsort(-s)]

    ARMS = {}
    for key, chains in (("test", T),):
        acc = {a: {"dcc": {k: [] for k in KS}, "jac": {k: [] for k in KS}}
               for a in ("A", "B", "C", "RRF", "D1", "D2")}
        for ch, cands in sorted(chains.items()):
            E = [c for c in cands if c["src"] == "ecl"]
            U = cands
            orders = dict(
                A=rank_by(E, lambda c: -c["sum_p"]),
                B=rank_by(E, lambda c: -c["mean_p"]),
                C=rank_by(U, lambda c: -c["mean_p"]),
                RRF=rrf(U),
                D1=learned(E, model_e, sc_e),
                D2=learned(U, model, scaler),
            )
            for a, o in orders.items():
                d, j = hits_from(o)
                for k in KS:
                    acc[a]["dcc"][k].append(d[k]); acc[a]["jac"][k].append(j[k])
        ARMS[key] = acc

    acc = ARMS["test"]
    res = dict(val_cv_auc=float(np.mean(aucs)), val_cv_sd=float(np.std(aucs)),
               coefs={f: float(w) for f, w in zip(FEATS, model.coef_[0])},
               n_test=len(T), seeds=list(SEEDS))
    for crit, lbl in (("dcc", f"DCC <= {DCC_T:g} A"), ("jac", f"Jaccard >= {JAC_T}")):
        print(f"\n=== TEST, scored once: {lbl}   (* = all three seeds agree)")
        print("  k     A      B      C     RRF     D1     D2      D1-A                    D2-A")
        blk = {}
        for k in KS:
            m = {a: float(np.mean(acc[a][crit][k])) for a in acc}
            d1, c1, s1 = boot3(acc["D1"][crit][k], acc["A"][crit][k])
            d2, c2, s2 = boot3(acc["D2"][crit][k], acc["A"][crit][k])
            blk[k] = dict(means=m, D1_minus_A=dict(diff=d1, cis=c1, significant=s1),
                          D2_minus_A=dict(diff=d2, cis=c2, significant=s2))
            print(f" {k:2d}   {m['A']:.3f}  {m['B']:.3f}  {m['C']:.3f}  {m['RRF']:.3f}  "
                  f"{m['D1']:.3f}  {m['D2']:.3f}   {fmt(d1,c1,s1)}  {fmt(d2,c2,s2)}")
        res[crit] = blk

    ok = (res["dcc"][1]["D1_minus_A"]["significant"] and res["dcc"][1]["D1_minus_A"]["diff"] > 0
          and res["dcc"][3]["D1_minus_A"]["significant"] and res["dcc"][3]["D1_minus_A"]["diff"] > 0)
    res["criterion_met"] = bool(ok)
    print(f"\npre-registered criterion (D1 beats A at k=1 AND k=3, all seeds): "
          f"{'MET' if ok else 'NOT MET'}")
    json.dump(res, open(out_path, "w"), indent=1)
    print(f"wrote {out_path}")


if __name__ == "__main__":
    main()
