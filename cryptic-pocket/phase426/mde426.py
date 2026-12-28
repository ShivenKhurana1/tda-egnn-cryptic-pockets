#!/usr/bin/env python3
"""Phase 426 power calculation: can 21 clean against 29 contaminated carry the comparison?

scope426.md section 9 requires the minimum detectable effect BEFORE the GPU spend, and section 10's
Y3 predicts it will exceed 0.10. This computes it, for four candidate test statistics, from the only
variance data that exists: Phase 425b's ten runs (5 chains x 5 diffusion samples x 2 arms) and Phase
383a's 15-chain ENM distribution.

The variance estimate rests on FIVE chains (df = 4), so a point MDE would be false precision. Every
figure is therefore reported with the chi-square interval on the standard deviation, and the headline
is an MDE curve over a plausible SD range rather than one number.

usage: mde426.py <phase425b_scored.json> <phase383a_reach.json> <siblings.json> <out.json>
"""
import json, sys
from pathlib import Path
import numpy as np
from scipy.stats import norm, t as tdist, chi2

B_P, R_P, S_P, OUT_P = (Path(a) for a in sys.argv[1:5])
B, R, S = (json.loads(p.read_text()) for p in (B_P, R_P, S_P))

ALPHA, POWER = 0.05, 0.80
ZA, ZB = norm.ppf(1 - ALPHA / 2), norm.ppf(POWER)
N1 = sum(1 for r in S["rows"] if r["clean"])                    # screened-clean
N2 = sum(1 for r in S["rows"] if not r["clean"] and not r["unscreened"])
M = B["samples"]                                                # diffusion samples per chain
print("strata from phase426_siblings.json: clean n1=%d, contaminated n2=%d, %d samples per chain"
      % (N1, N2, M), flush=True)

# ---------------------------------------------------------------- variance components, per arm
VC = {}
for arm in ("B1", "B2"):
    rows = [v for k, v in B["runs"].items() if v["arm"] == arm]
    g = [np.array([s["frac"] for s in v["samples"]], float) for v in rows]
    k, m = len(g), M
    gm = np.array([x.mean() for x in g])
    msb = m * ((gm - gm.mean()) ** 2).sum() / (k - 1)            # one-way random effects
    msw = sum(((x - x.mean()) ** 2).sum() for x in g) / (k * (m - 1))
    s2b = max((msb - msw) / m, 0.0)
    icc = s2b / (s2b + msw) if (s2b + msw) > 0 else 0.0
    de = 1 + (m - 1) * icc
    sd_chain = float(np.std([v["best_frac"] for v in rows], ddof=1))
    sd_med = float(np.std([v["median_frac"] for v in rows], ddof=1))
    VC[arm] = dict(k=k, sd_between=float(np.sqrt(s2b)), sd_within=float(np.sqrt(msw)),
                   icc=float(icc), design_effect=float(de),
                   sd_chain_best=sd_chain, sd_chain_median=sd_med,
                   mean_best=float(np.mean([v["best_frac"] for v in rows])))
    print("  %s: sd_between %.4f  sd_within %.4f  ICC %.4f  design effect %.2f  |  "
          "chain-level SD: best %.4f median %.4f" % (arm, VC[arm]["sd_between"], VC[arm]["sd_within"],
                                                     icc, de, sd_chain, sd_med), flush=True)

SD = VC["B1"]["sd_chain_best"]          # the pre-registered outcome: B1's best-of-5 frac per chain
DF = VC["B1"]["k"] - 1
lo = SD * np.sqrt(DF / chi2.ppf(0.975, DF))
hi = SD * np.sqrt(DF / chi2.ppf(0.025, DF))
sd383 = float(np.std([r["frac_best"] for r in R["rows"] if r["clean"]], ddof=1))
print("\nSD of chain-level best frac (B1, 5 chains): %.4f   95%% CI [%.4f, %.4f]  (df %d)"
      % (SD, lo, hi, DF))
print("SD of the ENM's frac_best over 383a's clean 12: %.4f  (a different generator, lower bound)"
      % sd383, flush=True)


def mde_t(sd, n1=N1, n2=N2):
    se = sd * np.sqrt(1 / n1 + 1 / n2)
    zt = tdist.ppf(1 - ALPHA / 2, n1 + n2 - 2)
    return (ZA + ZB) * se, (zt + ZB) * se


def mde_welch(s1, s2, n1=N1, n2=N2):
    return (ZA + ZB) * np.sqrt(s1 ** 2 / n1 + s2 ** 2 / n2)


def mde_prop(p2, n1=N1, n2=N2):
    """smallest |p1-p2| with >= POWER, normal approximation, grid over p1 below p2"""
    for p1 in np.arange(p2, -0.0001, -0.002):
        se = np.sqrt(max(p1 * (1 - p1) / n1 + p2 * (1 - p2) / n2, 1e-12))
        if norm.cdf(abs(p1 - p2) / se - ZA) >= POWER:
            return float(p2 - p1), float(p1)
    return float(p2), 0.0


c = N1 / (N1 + N2)
theta = 0.5 + np.sqrt((ZA + ZB) ** 2 / (12 * c * (1 - c) * (N1 + N2)))      # Noether
p2_obs = float(np.mean([v["best_frac"] > 0.25 for v in B["runs"].values()
                        if v["arm"] == "B1" and not v["exploratory"]]))
dprop, p1_at = mde_prop(p2_obs)

print("\n%-52s %s" % ("TEST STATISTIC", "MINIMUM DETECTABLE EFFECT (alpha .05 two-sided, power .80)"))
z_, t_ = mde_t(SD)
print("%-52s %.4f  (t-based %.4f)" % ("two-sample t on chain-level best frac", z_, t_))
print("%-52s %.4f .. %.4f" % ("   same, across the SD's own 95% CI", mde_t(lo)[0], mde_t(hi)[0]))
print("%-52s %.4f" % ("two-sample t on chain-level median frac", mde_t(VC["B1"]["sd_chain_median"])[0]))
print("%-52s %.4f" % ("Welch, clean SD 0.10 vs contaminated SD %.2f" % SD, mde_welch(0.10, SD)))
print("%-52s %.4f (%.2f -> %.2f)" % ("two-proportion on frac > 0.25", dprop, p2_obs, p1_at))
print("%-52s theta = %.4f" % ("Mann-Whitney, probability of superiority", theta))

print("\nMDE curve over the plausible SD range:")
for sd in (0.10, 0.15, 0.20, 0.30, 0.40, 0.52, 0.60):
    print("   SD %.2f -> MDE %.4f%s" % (sd, mde_t(sd)[0], "   <- the measured point estimate"
                                        if abs(sd - round(SD, 2)) < 1e-9 else ""))

need = {}
for target in (0.10, 0.20, 0.26, 0.30):
    n = int(np.ceil(2 * (SD * (ZA + ZB) / target) ** 2))
    need[target] = n
    print("to detect a difference of %.2f at SD %.4f: %d chains PER stratum (have %d / %d)"
          % (target, SD, n, N1, N2))

# the scenario section 7 is actually testing: full recall -> clean looks like the ENM
full = VC["B1"]["mean_best"] - float(np.mean([r["frac_best"] for r in R["rows"] if r["clean"]]))
se_w = np.sqrt(sd383 ** 2 / N1 + SD ** 2 / N2)
pow_full = float(norm.cdf(abs(full) / se_w - ZA))
print("\nFULL-RECALL SCENARIO: clean stratum behaves like the ENM (mean %.4f, SD %.4f),"
      % (float(np.mean([r['frac_best'] for r in R['rows'] if r['clean']])), sd383))
print("  contaminated like 425b's B1 (mean %.4f, SD %.4f) -> true difference %.4f, Welch SE %.4f,"
      % (VC["B1"]["mean_best"], SD, full, se_w))
print("  power %.3f at alpha .05 two-sided." % pow_full)

OUT_P.write_text(json.dumps(dict(
    alpha=ALPHA, power=POWER, n_clean=N1, n_contaminated=N2, samples_per_chain=M,
    variance_components=VC, sd_used=SD, sd_ci=[float(lo), float(hi)], sd_df=DF, sd_enm383=sd383,
    mde=dict(t_best=float(z_), t_best_tdist=float(t_),
             t_best_sd_lo=float(mde_t(lo)[0]), t_best_sd_hi=float(mde_t(hi)[0]),
             t_median=float(mde_t(VC["B1"]["sd_chain_median"])[0]),
             welch_heteroscedastic=float(mde_welch(0.10, SD)),
             two_proportion=dprop, two_proportion_from=p2_obs, two_proportion_to=p1_at,
             mann_whitney_theta=float(theta)),
    n_needed_per_stratum=need,
    full_recall_scenario=dict(true_difference=float(full), welch_se=float(se_w), power=pow_full)),
    indent=1, default=float))
print("\nwrote %s" % OUT_P)
