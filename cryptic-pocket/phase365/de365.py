"""Phase 365: measure the design effect of pooled residue-level ROC-AUC on the CryptoBench test
split, instead of assuming it. Pre-registered in scope365.md.

Rebuilds CryptoBench's official union-of-pockets labels for the 182 test chains (the routine in
pocket_level/common.py, which /tmp loss made unrunnable), applies them to every 8-seed prediction
set on disk, and compares three standard errors for the same statistic: Hanley-McNeil analytic,
residue bootstrap, chain (cluster) bootstrap. DE = (SE_chain / SE_HM)^2.

usage: python3 -I de365.py            (run from phase365/, writes p365_de.json)
"""
import json, sys
from pathlib import Path
import numpy as np, torch
from scipy.stats import rankdata, norm

CP = Path(__file__).resolve().parent.parent
REPS, SEEDS = 4000, (365, 1365, 2365)

# prediction sets in a fixed order, declared before any number was seen
PREDS = [
    ("phase284w1", "phase284/results/phase284w1_full_preds.pt"),
    ("phase284w2", "phase284/results/phase284w2_full_preds.pt"),
    ("phase286",   "phase286/results/phase286_full_preds.pt"),
    ("phase287base",   "phase287/results/phase287_base_preds.pt"),
    ("phase287globattn", "phase287/results/phase287_global_attn_preds.pt"),
]

COORDS = json.load(open(CP / "site/coords.json"))
DS = json.load(open(CP / "cryptobench_dataset.json"))


def official_y(pdb, chain, resi, n):
    """Union of every holo pairing's apo_pocket_selection on this apo chain -- CryptoBench's
    released label definition, as create-annotations.py builds it."""
    idx = {r: i for i, r in enumerate(resi)}
    y = np.zeros(n, int)
    for e in DS.get(pdb, []):
        if e.get("apo_chain") != chain:
            continue
        for t in e["apo_pocket_selection"]:
            c, _, num = t.partition("_")
            if c != chain:
                continue
            try:
                num = int(num)
            except ValueError:
                continue
            if num in idx:
                y[idx[num]] = 1
    return y


def fast_auc(p, y):
    """Mann-Whitney AUC with average ranks for ties."""
    npos = int(y.sum()); nneg = len(y) - npos
    if npos == 0 or nneg == 0:
        return np.nan
    r = rankdata(p)
    return (r[y == 1].sum() - npos * (npos + 1) / 2.0) / (npos * nneg)


def fast_ap(p, y):
    """Average precision (PR-AUC), step interpolation, as sklearn computes it."""
    o = np.argsort(-p, kind="mergesort")
    yt = y[o]
    tp = np.cumsum(yt); fp = np.cumsum(1 - yt)
    prec = tp / (tp + fp); rec = tp / yt.sum()
    return float(np.sum(np.diff(np.r_[0.0, rec]) * prec))


def hanley_mcneil_se(auc, npos, nneg):
    q1 = auc / (2.0 - auc)
    q2 = 2.0 * auc * auc / (1.0 + auc)
    v = (auc * (1 - auc) + (npos - 1) * (q1 - auc ** 2) + (nneg - 1) * (q2 - auc ** 2)) / (npos * nneg)
    return float(np.sqrt(v))


def load(rel):
    S = torch.load(CP / rel, map_location="cpu", weights_only=False)["seeds"]
    chains = []
    for k in sorted(S[0]["test"]):
        key = f"{k[0]}_{k[1]}"
        if key not in COORDS:
            continue
        p = np.mean([S[s]["test"][k]["p"] for s in S], 0).astype(np.float64)
        resi = COORDS[key]["resi"]
        if len(resi) != len(p):
            continue
        chains.append((key, p, official_y(k[0], k[1], resi, len(p)),
                       S[0]["test"][k]["y"].astype(int)))
    return chains


def boot(chains, p_all, y_all, starts, lens, seed):
    """Chain bootstrap and residue bootstrap of pooled AUC, same replicate count and seed."""
    rng = np.random.default_rng(seed)
    n_ch, n_res = len(chains), len(y_all)
    ch_auc = np.empty(REPS); res_auc = np.empty(REPS)
    for b in range(REPS):
        pick = rng.integers(0, n_ch, n_ch)
        idx = np.concatenate([np.arange(starts[i], starts[i] + lens[i]) for i in pick])
        ch_auc[b] = fast_auc(p_all[idx], y_all[idx])
        ridx = rng.integers(0, n_res, n_res)
        res_auc[b] = fast_auc(p_all[ridx], y_all[ridx])
    return ch_auc, res_auc


rows = []
for name, rel in PREDS:
    if not (CP / rel).exists():
        print(f"{name}: MISSING {rel}", file=sys.stderr)
        continue
    chains = load(rel)
    p_all = np.concatenate([c[1] for c in chains])
    y_all = np.concatenate([c[2] for c in chains])
    y_main = np.concatenate([c[3] for c in chains])
    lens = np.array([len(c[1]) for c in chains])
    starts = np.r_[0, np.cumsum(lens)[:-1]]
    npos, nneg = int(y_all.sum()), int(len(y_all) - y_all.sum())

    auc = fast_auc(p_all, y_all); ap = fast_ap(p_all, y_all)
    se_hm = hanley_mcneil_se(auc, npos, nneg)

    per_chain = np.array([fast_auc(c[1], c[2]) for c in chains], dtype=float)
    ok = ~np.isnan(per_chain)

    seed_out = []
    for sd in SEEDS:
        ca, ra = boot(chains, p_all, y_all, starts, lens, sd)
        seed_out.append(dict(
            seed=sd,
            se_chain=float(ca.std(ddof=1)), se_res=float(ra.std(ddof=1)),
            lo=float(np.percentile(ca, 2.5)), hi=float(np.percentile(ca, 97.5)),
            de_vs_hm=float((ca.std(ddof=1) / se_hm) ** 2),
            de_vs_res=float((ca.std(ddof=1) / ra.std(ddof=1)) ** 2)))

    se_chain = float(np.mean([s["se_chain"] for s in seed_out]))
    se_res = float(np.mean([s["se_res"] for s in seed_out]))
    de_hm = float(np.mean([s["de_vs_hm"] for s in seed_out]))
    de_spread = float(max(s["de_vs_hm"] for s in seed_out) - min(s["de_vs_hm"] for s in seed_out))
    mbar = len(y_all) / len(chains)
    icc = (de_hm - 1.0) / (mbar - 1.0)

    rows.append(dict(name=name, n_chains=len(chains), n_res=int(len(y_all)), pos=npos,
                     pos_rate=npos / len(y_all), pos_rate_main=float(y_main.mean()),
                     auc=auc, ap=ap, se_hm=se_hm, se_res=se_res, se_chain=se_chain,
                     ci=[float(np.mean([s["lo"] for s in seed_out])),
                         float(np.mean([s["hi"] for s in seed_out]))],
                     de_vs_hm=de_hm, de_vs_res=float(np.mean([s["de_vs_res"] for s in seed_out])),
                     de_seed_spread=de_spread, implied_icc=float(icc), mbar=float(mbar),
                     macro_auc=float(per_chain[ok].mean()), macro_sd=float(per_chain[ok].std(ddof=1)),
                     n_macro=int(ok.sum()), seeds=seed_out))

    print(f"{name:18s} n={len(chains)} res={len(y_all)} pos={npos} ({npos/len(y_all)*100:.2f}%) "
          f"AUC {auc:.4f} PR {ap:.4f} | SE_HM {se_hm:.5f} SE_res {se_res:.5f} SE_chain {se_chain:.5f} "
          f"| DE {de_hm:.2f} (spread {de_spread:.2f}) ICC {icc:.4f} | CI "
          f"[{np.mean([s['lo'] for s in seed_out]):.4f}, {np.mean([s['hi'] for s in seed_out]):.4f}]")

# ---- apply the measured DE to the report's own margins -------------------------------------
MARGINS = [("PAM, 184-chain pooled", 0.008), ("PAM, CB-full pooled", 0.011),
           ("Seq2Pocket", 0.020), ("Crypsis", 0.022)]
de_lo = min(r["de_vs_hm"] for r in rows); de_hi = max(r["de_vs_hm"] for r in rows)
se_lo = min(r["se_chain"] for r in rows); se_hi = max(r["se_chain"] for r in rows)
print(f"\nmeasured DE across {len(rows)} runs: {de_lo:.2f} to {de_hi:.2f}   "
      f"SE_chain {se_lo:.5f} to {se_hi:.5f}")
print(f"{'comparison':26s} {'margin':>7s} {'SE_diff':>8s} {'z':>6s} {'p':>9s} "
      f"{'95% CI':>20s} {'MDE80':>7s}")
verdicts = []
for label, m in MARGINS:
    for tag, se in (("optimistic", se_lo), ("conservative", se_hi)):
        sd = np.sqrt(2) * se
        z = m / sd; p = 2 * (1 - norm.cdf(abs(z))); mde = 2.802 * sd
        print(f"{label + ' (' + tag + ')':26s} {m:+.3f} {sd:8.5f} {z:6.2f} {p:9.2e} "
              f"[{m - 1.96 * sd:+.4f},{m + 1.96 * sd:+.4f}] {mde:7.4f}")
        verdicts.append(dict(comparison=label, arm=tag, margin=m, se_diff=float(sd), z=float(z),
                             p=float(p), ci=[float(m - 1.96 * sd), float(m + 1.96 * sd)],
                             mde80=float(mde)))

json.dump(dict(reps=REPS, seeds=list(SEEDS), runs=rows,
               de_range=[de_lo, de_hi], se_chain_range=[se_lo, se_hi], margins=verdicts),
          open(Path(__file__).resolve().parent / "p365_de.json", "w"), indent=1, default=float)
print("\nwrote p365_de.json")
