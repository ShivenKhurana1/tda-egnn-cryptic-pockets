"""Phase 352 analysis: merge the three shards, compute the paired deltas over thirty
fine-tuning seeds, the naive and checkpoint-clustered bootstrap intervals, and the
pre-registered between/within-checkpoint variance decomposition.

Usage: python3 -I analyze352.py <dir holding phase352_metrics_shard{0,1,2}.json>

Everything reported here is fixed by prereg352.md. The primary is tri_split against
base on pocket success@1, paired per seed, with the clustered 95 percent lower bound
as the adoption criterion. Guards are success@3 not below -0.01 and pooled PR not
below -0.01, both as the mean paired delta over seeds.
"""
import json, sys, pathlib
import numpy as np

D = pathlib.Path(sys.argv[1])
NBOOT = 20000
BAR = 0.02
rng = np.random.default_rng(352)

shards = []
for s in (0, 1, 2):
    f = D / f"phase352_metrics_shard{s}.json"
    if not f.exists():
        sys.exit(f"missing {f}")
    shards.append(json.load(open(f)))

NCK = shards[0]["nck"]
assert all(sh["nck"] == NCK for sh in shards), "checkpoint count differs between shards"
assert NCK == 8, f"expected 8 pretrainings, got {NCK}"

# merge: metrics[arm][seed] -> record
M = {}
for sh in shards:
    for arm, per in sh["metrics"].items():
        for seed, rec in per.items():
            M.setdefault(arm, {})[int(seed)] = rec

ARMS = [a for a in ("aux", "tri_split", "aux_mean") if a in M]
SEEDS = sorted(M["base"])
print(f"seeds {len(SEEDS)}  {SEEDS[0]}..{SEEDS[-1]}  arms {['base'] + ARMS}")
assert len(SEEDS) == 30, f"expected 30 seeds, got {len(SEEDS)}"
assert SEEDS == list(range(30)), "seeds are not 0..29"
for arm in ARMS:
    assert sorted(M[arm]) == SEEDS, f"{arm} is missing seeds"

CK = np.array([s % NCK for s in SEEDS])


def delta(arm, key):
    return np.array([M[arm][s][key] - M["base"][s][key] for s in SEEDS], float)


def boot_naive(d):
    idx = rng.integers(0, len(d), (NBOOT, len(d)))
    m = d[idx].mean(1)
    return float(np.percentile(m, 2.5)), float(np.percentile(m, 97.5))


def boot_clustered(d):
    """Resample the eight checkpoints with replacement, keep every delta in a drawn
    checkpoint. Conservative when deltas sharing a pretraining are correlated."""
    groups = [d[CK == c] for c in range(NCK)]
    out = np.empty(NBOOT)
    for b in range(NBOOT):
        pick = rng.integers(0, NCK, NCK)
        out[b] = np.concatenate([groups[p] for p in pick]).mean()
    return float(np.percentile(out, 2.5)), float(np.percentile(out, 97.5))


def decompose(d):
    """One-way random-effects split of the paired delta's variance by checkpoint.
    sigma_b2 can come out negative when the between component is indistinguishable
    from zero; it is reported as computed and clipped only for the ICC."""
    means = np.array([d[CK == c].mean() for c in range(NCK)])
    ns = np.array([(CK == c).sum() for c in range(NCK)])
    grand = d.mean()
    k, N = NCK, len(d)
    msb = float((ns * (means - grand) ** 2).sum() / (k - 1))
    msw = float(sum(((d[CK == c] - means[c]) ** 2).sum() for c in range(NCK)) / (N - k))
    nbar = (N - (ns ** 2).sum() / N) / (k - 1)
    sb2 = (msb - msw) / nbar
    icc = max(sb2, 0.0) / (max(sb2, 0.0) + msw) if (max(sb2, 0.0) + msw) > 0 else 0.0
    return dict(msb=msb, msw=msw, nbar=float(nbar), sigma_b2=float(sb2),
                sigma_w2=msw, sd_between=float(np.sqrt(max(sb2, 0.0))),
                sd_within=float(np.sqrt(msw)), icc=float(icc),
                ck_means={int(c): float(means[c]) for c in range(NCK)})


base1 = np.array([M["base"][s]["success1"] for s in SEEDS])
base3 = np.array([M["base"][s]["success3"] for s in SEEDS])
print(f"\nbase success@1 over 30 seeds: mean {base1.mean():.4f}  sd {base1.std(ddof=1):.4f}"
      f"  min {base1.min():.4f}  max {base1.max():.4f}")
print(f"base success@3 over 30 seeds: mean {base3.mean():.4f}  sd {base3.std(ddof=1):.4f}")

R = {"seeds": SEEDS, "nck": NCK, "nboot": NBOOT, "bar": BAR,
     "base": {"success1_mean": float(base1.mean()), "success1_sd": float(base1.std(ddof=1)),
              "success3_mean": float(base3.mean()), "success3_sd": float(base3.std(ddof=1))},
     "arms": {}}

for arm in ARMS:
    d1 = delta(arm, "success1")
    d3 = delta(arm, "success3")
    dpr = delta(arm, "pooled_pr")
    sd = float(d1.std(ddof=1))
    nl, nh = boot_naive(d1)
    cl, ch = boot_clustered(d1)
    dec = decompose(d1)
    g3 = float(d3.mean())
    gpr = float(dpr.mean())
    ok3, okpr = g3 >= -0.01, gpr >= -0.01
    R["arms"][arm] = dict(
        success1_delta=float(d1.mean()), success1_sd=sd,
        success1_sem_naive=sd / np.sqrt(len(d1)),
        success1_per_seed=[round(float(x), 4) for x in d1],
        ci_naive=[nl, nh], ci_clustered=[cl, ch],
        success3_delta=g3, pooled_pr_delta=gpr,
        guard_success3=ok3, guard_pooled_pr=okpr,
        clears_zero=cl > 0, clears_bar=cl > BAR,
        decomposition=dec)
    print(f"\n{arm} vs base")
    print(f"  success@1 delta {d1.mean():+.4f}  sd {sd:.4f}  naive sem {sd/np.sqrt(len(d1)):.4f}")
    print(f"    naive     95% [{nl:+.4f}, {nh:+.4f}]")
    print(f"    clustered 95% [{cl:+.4f}, {ch:+.4f}]   <- primary interval")
    print(f"  guards: success@3 {g3:+.4f} {'PASS' if ok3 else 'FAIL'}"
          f" | pooled PR {gpr:+.4f} {'PASS' if okpr else 'FAIL'}")
    print(f"  variance: sd total {sd:.4f}  between-ck {dec['sd_between']:.4f}"
          f"  within-ck {dec['sd_within']:.4f}  ICC {dec['icc']:.3f}")
    print(f"  clustered lower bound > 0: {cl > 0}   > bar {BAR}: {cl > BAR}")

prim = R["arms"]["tri_split"]
R["verdict"] = dict(
    primary="tri_split",
    adopted=bool(prim["clears_zero"] and prim["guard_success3"] and prim["guard_pooled_pr"]),
    reason=("guard failure" if not (prim["guard_success3"] and prim["guard_pooled_pr"])
            else ("clustered lower bound excludes zero" if prim["clears_zero"]
                  else "clustered interval includes zero")))
print(f"\nPRIMARY tri_split: adopted {R['verdict']['adopted']} ({R['verdict']['reason']})")

json.dump(R, open(D / "phase352_result.json", "w"), indent=1)
print(f"\nwrote {D / 'phase352_result.json'}")
