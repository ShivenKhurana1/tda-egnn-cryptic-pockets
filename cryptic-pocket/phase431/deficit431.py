#!/usr/bin/env python3
"""Phase 431: what separates the 14 clean-37 misses from the 23 hits.

Pre-registered in prereg431.md. No GPU, no network, nothing trained.

usage: deficit431.py <records.pkl> <out.json>
  records.pkl MUST be argv[1]: pockets327.py loads it from sys.argv[1] at import time.
"""
import json, sys
from pathlib import Path
import numpy as np
from scipy.stats import mannwhitneyu

CP = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(CP / "phase327")); sys.path.insert(0, str(CP / "phase377"))
from pockets327 import pockets, judge, G                                   # noqa: E402
from homflags import load_flags, make_lookup, describe                     # noqa: E402

REC_P, OUT_P = (Path(a) for a in sys.argv[1:3])
CUT = 8.0
GEOM, MIN_SIZE, D, K = "grow", 3, 12.0, 30
DEPTH = 3
NVAR = 10
BONF = 0.05 / NVAR
TC = 414

INPUT_VARS = ("n_res", "n_site", "site_frac", "site_burial", "site_rg", "site_segs", "crypt_apo")
MODEL_VARS = ("p_site_mean", "p_site_max", "rank_best")
VARS = INPUT_VARS + MODEL_VARS
assert len(VARS) == NVAR, len(VARS)

# ---- GATE B: the adopted constants are Phase 419's own
_REF = json.load(open(CP / "phase419" / "out" / "phase419_cavity_scorer.json"))
_cfg = _REF["config"]
assert _cfg["adopted"] == [GEOM, K, D, MIN_SIZE] or tuple(_cfg["adopted"]) == (GEOM, K, D, MIN_SIZE), _cfg["adopted"]
# depth is not a config entry: it is the top-3 rule measure() itself applies, so pin it there
_P327 = (CP / "phase327" / "pockets327.py").read_text(encoding="utf-8")
assert 'any(j["dcc"] <= 8 for j in judge(r, pockets(r["p"], r["cen"], *best))[:3])' in _P327
assert DEPTH == 3
print("GATE B PASSED -- adopted tuple (%s, K=%d, d=%.1f, min_size=%d) from Phase 419's own config; "
      "depth %d is the [:3] slice in pockets327.py" % (GEOM, K, D, MIN_SIZE, DEPTH), flush=True)

REF = _REF["reference"]


def hit3(J):
    """measure()'s own top-3 rule, so this phase and the reference table cannot disagree."""
    return bool(any(j["dcc"] <= CUT for j in J[:DEPTH]))


def run(r):
    return hit3(judge(r, pockets(r["p"], r["cen"], GEOM, K, D, MIN_SIZE)))


# ---- the input-side variables, each from the apo structure and y alone
def site_idx(r):
    return np.flatnonzero(np.asarray(r["y"]) > 0)


def burial(r, idx):
    ca = np.asarray(r["ca"], float)
    d = np.linalg.norm(ca[idx][:, None, :] - ca[None, :, :], axis=2)
    return float(((d <= 10.0).sum(1) - 1).mean())


def rg(r, idx):
    x = np.asarray(r["ca"], float)[idx]
    return float(np.sqrt(((x - x.mean(0)) ** 2).sum(1).mean()))


def segs(idx):
    return int(1 + (np.diff(np.sort(idx)) > 1).sum()) if len(idx) else 0


def features(r, C):
    idx = site_idx(r)
    p = np.asarray(r["p"], float)
    order = np.argsort(-p, kind="stable")
    rank = np.empty(len(p), int)
    rank[order] = np.arange(1, len(p) + 1)
    f = dict(
        key=r["key"],
        n_res=float(len(p)),
        n_site=float(len(idx)),
        site_frac=float(len(idx) / max(len(p), 1)),
        site_burial=burial(r, idx),
        site_rg=rg(r, idx),
        site_segs=float(segs(idx)),
        p_site_mean=float(p[idx].mean()),
        p_site_max=float(p[idx].max()),
        rank_best=float(rank[idx].min()),
    )
    f["crypt_apo"] = float(C[r["key"]]["apo"]) if r["key"] in C else None
    return f


def test_family(rows, label):
    """Mann-Whitney U per variable, hit vs miss, with rank-biserial effect size."""
    out = {}
    for v in VARS:
        a = [x[v] for x in rows if x["hit"] and x[v] is not None]
        b = [x[v] for x in rows if not x["hit"] and x[v] is not None]
        miss_na = sum(1 for x in rows if x[v] is None)
        if len(a) < 3 or len(b) < 3:
            out[v] = dict(p=None, note="too few with a value", n_hit=len(a), n_miss=len(b), n_na=miss_na)
            continue
        u, p = mannwhitneyu(a, b, alternative="two-sided")
        rb = 2.0 * u / (len(a) * len(b)) - 1.0          # rank-biserial: +1 hit > miss
        out[v] = dict(p=float(p), rank_biserial=float(rb), n_hit=len(a), n_miss=len(b),
                      n_na=miss_na, mean_hit=float(np.mean(a)), mean_miss=float(np.mean(b)),
                      median_hit=float(np.median(a)), median_miss=float(np.median(b)),
                      separating=bool(p < BONF), block="input" if v in INPUT_VARS else "model")
    print("\n--- %s (Bonferroni %.4f over %d variables) ---" % (label, BONF, NVAR), flush=True)
    print("%-13s %-6s %9s %7s %11s %11s %s" % ("variable", "block", "p", "r_rb", "median hit", "median miss", "separating"))
    for v in VARS:
        o = out[v]
        if o.get("p") is None:
            print("%-13s %-6s %9s  %s" % (v, "-", "-", o["note"])); continue
        print("%-13s %-6s %9.2e %7.3f %11.3f %11.3f %s"
              % (v, o["block"], o["p"], o["rank_biserial"], o["median_hit"],
                 o["median_miss"], "YES" if o["separating"] else "no"))
    return out


def main():
    C = json.load(open(CP / "phase300" / "crypticity_counts.json"))

    # The clean 37 comes from Phase 377's CORRECTED flags, exactly as Phase 430 built it.
    # The records' own r["clean"] field is the SUPERSEDED legacy flag (Phase 374) and gives 25,
    # not 37 -- this assertion exists so that defect cannot come back silently.
    HOM = load_flags(); describe(HOM)
    LK = {"benchmark set": make_lookup(HOM["csb_leak"], label="csb_leak", verbose=False),
          "CryptoBench test": make_lookup(HOM["cbtest_leak"], label="cbtest_leak", verbose=False)}
    is_clean = lambda r: not LK[r["source"]](r["key"])                     # noqa: E731
    legacy = sum(1 for r in G["strict"] if r["clean"])
    assert legacy != 37, legacy
    pops = {"clean37": [r for r in G["strict"] if is_clean(r)], "cv760": list(G["cv"])}
    print("clean 37 built from Phase 377's corrected flags (the records' legacy r['clean'] "
          "field would give %d)" % legacy, flush=True)
    print("populations: " + ", ".join("%s n=%d" % (k, len(v)) for k, v in pops.items()), flush=True)

    rows, counts = {}, {}
    for pop, rs in pops.items():
        rr = []
        for r in rs:
            f = features(r, C)
            f["hit"] = run(r)
            rr.append(f)
        rows[pop] = rr
        nh = sum(1 for x in rr if x["hit"])
        counts[pop] = (nh, len(rr))

    # ---- GATE A: the split reproduces the stored reference, from integer counts
    exp = {"clean37": REF["clean37"]["s3"], "cv760": REF["cv"]["s3"]}
    for pop, (nh, n) in counts.items():
        got, want = nh / n, exp[pop]
        assert abs(got - want) < 1e-9, (pop, nh, n, got, want)
        print("GATE A PASSED -- %-8s %d/%d = %.6f matches the stored reference s3" % (pop, nh, n, got), flush=True)

    # ---- GATE C: three named chains recomputed by an independent path
    names = [x["key"] for x in rows["clean37"][:3]]
    for nm in names:
        r = [x for x in pops["clean37"] if x["key"] == nm][0]
        f = [x for x in rows["clean37"] if x["key"] == nm][0]
        ca = np.asarray(r["ca"], float); yy = np.asarray(r["y"]) > 0
        si = [i for i in range(len(yy)) if yy[i]]
        nb = []
        for i in si:
            c = 0
            for j in range(len(ca)):
                if j != i and float(np.sqrt(((ca[i] - ca[j]) ** 2).sum())) <= 10.0: c += 1
            nb.append(c)
        bur = sum(nb) / len(nb)
        xs = ca[si]; mu = xs.sum(0) / len(xs)
        rg2 = sum(float(((x - mu) ** 2).sum()) for x in xs) / len(xs)
        sg = 1 + sum(1 for a, b in zip(si, si[1:]) if b - a > 1)
        assert abs(bur - f["site_burial"]) < 1e-9, (nm, bur, f["site_burial"])
        assert abs(rg2 ** 0.5 - f["site_rg"]) < 1e-9, (nm, rg2 ** 0.5, f["site_rg"])
        assert sg == int(f["site_segs"]), (nm, sg, f["site_segs"])
    print("GATE C PASSED -- burial, Rg and segment count reproduced by an independent path on %s" % ", ".join(names), flush=True)

    # ---- GATE D: a hit chain must have a site residue near the top
    hr = [x["rank_best"] for x in rows["clean37"] if x["hit"]]
    ok = sum(1 for v in hr if v <= K)
    assert ok >= len(hr) - 1, (ok, len(hr), sorted(hr)[-4:])
    print("GATE D PASSED -- %d of %d hit chains have a site residue inside the top %d (max rank_best %.0f)"
          % (ok, len(hr), K, max(hr)), flush=True)

    res = {"config": dict(adopted=[GEOM, K, D, MIN_SIZE], depth=DEPTH, cut=CUT, bonferroni=BONF,
                          n_variables=NVAR, input_vars=list(INPUT_VARS), model_vars=list(MODEL_VARS), tc=TC),
           "counts": {k: dict(hit=v[0], n=v[1], s3=v[0] / v[1]) for k, v in counts.items()},
           "tests": {pop: test_family(rows[pop], pop) for pop in ("clean37", "cv760")},
           "per_chain_clean37": sorted(rows["clean37"], key=lambda x: (x["hit"], x["rank_best"]))}

    # ---- the per-chain table section 7 asks for
    print("\n--- the clean 37, miss first, by rank_best ---", flush=True)
    print("%-10s %4s %5s %6s %8s %8s %s" % ("key", "n", "site", "rank1", "p_max", "crypt", "hit"))
    for x in res["per_chain_clean37"]:
        print("%-10s %4.0f %5.0f %6.0f %8.4f %8s %s"
              % (x["key"], x["n_res"], x["n_site"], x["rank_best"], x["p_site_max"],
                 ("%.0f" % x["crypt_apo"]) if x["crypt_apo"] is not None else "-",
                 "HIT" if x["hit"] else "miss"))

    sep_in = [v for v in INPUT_VARS if res["tests"]["clean37"].get(v, {}).get("separating")]
    sep_md = [v for v in MODEL_VARS if res["tests"]["clean37"].get(v, {}).get("separating")]
    res["verdicts"] = {
        "A1": {"held": bool({"p_site_mean", "p_site_max"} <= set(sep_md)), "sep_model": sep_md},
        "A2": {"held": "rank_best" in sep_md},
        "A3": {"held": not sep_in, "sep_input": sep_in},
        "A4": {"held": bool(res["tests"]["cv760"].get("n_site", {}).get("separating"))},
        "A5": {"held": "crypt_apo" not in sep_in},
    }
    res["decision"] = ("input-side variable separates: %s -- names a modelling target" % ", ".join(sep_in)
                       if sep_in else
                       "no input-side variable separates on the clean 37 -- the deficit is not an "
                       "unexploited input feature; the remaining levers are the training signal and new data")
    print("\n--- verdicts (prereg431.md section 5) ---", flush=True)
    for k, v in res["verdicts"].items():
        print("  %s %s" % (k, "HELD" if v["held"] else "REFUTED"))
    print("\nDECISION: " + res["decision"], flush=True)

    OUT_P.parent.mkdir(parents=True, exist_ok=True)
    json.dump(res, open(OUT_P, "w"), indent=1)
    print("\nwrote %s" % OUT_P, flush=True)


main()
