#!/usr/bin/env python3
"""Phase 432a: where the rank-1 pocket actually lands on the chains we miss, and what put it there.

Pre-registered in prereg432a.md. No GPU, no network, nothing trained.

usage: locate432.py <records.pkl> <out.json>
  records.pkl MUST be argv[1]: pockets327.py loads it from sys.argv[1] at import time.
"""
import json, sys
from pathlib import Path
import numpy as np
from scipy.stats import wilcoxon, mannwhitneyu

CP = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(CP / "phase327")); sys.path.insert(0, str(CP / "phase377"))
sys.path.insert(0, str(CP / "phase416"))
from pockets327 import pockets, judge, G                                   # noqa: E402
from homflags import load_flags, make_lookup                               # noqa: E402
import cavity416 as CAV                                                    # noqa: E402

OUT_P = Path(sys.argv[2])
GEOM, MIN_SIZE, D, K, CUT, DEPTH = "grow", 3, 12.0, 30, 8.0, 3
PACK_R, SPH_R = 12.0, 5.0
NTEST = 4
BONF = 0.05 / NTEST

# ---- GATE B: cavity416's published constants, read as literals so they cannot drift
_C416 = (CP / "phase416" / "cavity416.py").read_text(encoding="utf-8")
for lit in ("R_MIN, R_MAX = 3.4, 6.2", "BURY_RADIUS = 8.0"):
    assert lit in _C416, lit
assert (CAV.R_MIN, CAV.R_MAX, CAV.BURY_RADIUS) == (3.4, 6.2, 8.0)
print("GATE B PASSED -- cavity416 window R_MIN/R_MAX 3.4/6.2, BURY_RADIUS 8.0, its published values",
      flush=True)

REF = json.load(open(CP / "phase419" / "out" / "phase419_cavity_scorer.json"))["reference"]

HOM = load_flags()
LK = {"benchmark set": make_lookup(HOM["csb_leak"], label="csb_leak", verbose=False),
      "CryptoBench test": make_lookup(HOM["cbtest_leak"], label="cbtest_leak", verbose=False)}
_legacy = sum(1 for r in G["strict"] if r["clean"])
assert _legacy != 37, _legacy          # Phase 431's defect: the records' r["clean"] is superseded
CLEAN = [r for r in G["strict"] if not LK[r["source"]](r["key"])]
assert len(CLEAN) == 37, len(CLEAN)


def hit3(J):
    return bool(any(j["dcc"] <= CUT for j in J[:DEPTH]))


def pack_of(r, idx, A=None):
    """Mean heavy-atom count within PACK_R of each residue's CA -- Phase 164's burial feature."""
    if A is None:
        A = np.concatenate([np.asarray(a, float) for a in r["per"]], 0)
    ca = np.asarray(r["ca"], float)[idx]
    d = np.linalg.norm(ca[:, None, :] - A[None, :, :], axis=2)
    return float((d <= PACK_R).sum(1).mean())


def sph_of(r, idx, c=None):
    """Mean alpha-sphere centres within SPH_R of each residue's CA -- apo cavity volume there."""
    if c is None:
        c = CAV.spheres(r)[0]
    ca = np.asarray(r["ca"], float)[idx]
    if len(c) == 0:
        return 0.0
    d = np.linalg.norm(ca[:, None, :] - np.asarray(c, float)[None, :, :], axis=2)
    return float((d <= SPH_R).sum(1).mean())


rows = []
for r in CLEAN:
    pk = pockets(r["p"], r["cen"], GEOM, K, D, MIN_SIZE)
    J = judge(r, pk)
    hit = hit3(J)
    site = np.flatnonzero(np.asarray(r["y"]) > 0)
    A = np.concatenate([np.asarray(a, float) for a in r["per"]], 0)
    c = CAV.spheres(r)[0]
    pred = np.asarray(pk[0]["idx"], int) if pk else np.array([], int)
    nsph_per_pocket = [sph_of(r, np.asarray(q["idx"], int), c) * len(q["idx"]) for q in pk]
    rows.append(dict(
        key=r["key"], hit=hit, n_pockets=len(pk), n_site=int(len(site)), n_pred=int(len(pred)),
        dcc1=float(J[0]["dcc"]) if J else None,
        sph_pred=sph_of(r, pred, c) if len(pred) else 0.0, sph_site=sph_of(r, site, c),
        pack_pred=pack_of(r, pred, A) if len(pred) else 0.0, pack_site=pack_of(r, site, A),
        pred_is_largest_cavity=bool(nsph_per_pocket and
                                    int(np.argmax(nsph_per_pocket)) == 0),
        n_spheres_chain=int(len(c))))

miss = [x for x in rows if not x["hit"]]
hits = [x for x in rows if x["hit"]]

# ---- GATE A
assert (len(hits), len(rows)) == (23, 37), (len(hits), len(rows))
assert abs(len(hits) / len(rows) - REF["clean37"]["s3"]) < 1e-9
print("GATE A PASSED -- 23/37 = %.6f matches Phase 419's stored reference (corrected flags; the "
      "records' legacy r['clean'] would give %d)" % (len(hits) / len(rows), _legacy), flush=True)

# ---- GATE C
for nm in (rows[0]["key"], rows[-1]["key"]):
    r = [x for x in CLEAN if x["key"] == nm][0]
    x = [z for z in rows if z["key"] == nm][0]
    site = [i for i in range(len(r["y"])) if r["y"][i] > 0]
    A = np.concatenate([np.asarray(a, float) for a in r["per"]], 0)
    ca = np.asarray(r["ca"], float)
    cnt = [sum(1 for a in A if float(np.sqrt(((ca[i] - a) ** 2).sum())) <= PACK_R) for i in site]
    assert abs(sum(cnt) / len(cnt) - x["pack_site"]) < 1e-9, (nm, sum(cnt) / len(cnt), x["pack_site"])
    cc = np.asarray(CAV.spheres(r)[0], float)
    sc = [sum(1 for q in cc if float(np.sqrt(((ca[i] - q) ** 2).sum())) <= SPH_R) for i in site]
    assert abs(sum(sc) / len(sc) - x["sph_site"]) < 1e-9, (nm, sum(sc) / len(sc), x["sph_site"])
print("GATE C PASSED -- pack and sph reproduced by an independent path on %s, %s"
      % (rows[0]["key"], rows[-1]["key"]), flush=True)

# ---- GATE D: rank-1 must be within 8 A on exactly as many chains as the stored success@1 says,
# and every one of them must be a hit. v1 of this gate guessed ">= 20 of 23" instead of reading
# the artifact; the stored s1 is 0.4595 = 17/37, so at most 17 hits can be carried by rank 1 and
# the guess was arithmetically impossible. Phase 430's GATE C failed the same way.
near1 = sum(1 for x in rows if x["dcc1"] is not None and x["dcc1"] <= CUT)
exp1 = int(round(REF["clean37"]["s1"] * len(rows)))
assert near1 == exp1, (near1, exp1)
assert all(x["hit"] for x in rows if x["dcc1"] is not None and x["dcc1"] <= CUT)
print("GATE D PASSED -- rank-1 is within %.0f A on %d of %d chains, exactly the stored success@1 "
      "(%.4f), and all %d are hits; the other %d hits are carried by rank 2 or 3"
      % (CUT, near1, len(rows), REF["clean37"]["s1"], near1, len(hits) - near1), flush=True)


def paired(rs, a, b, label):
    d = np.array([x[a] - x[b] for x in rs], float)
    w = wilcoxon(d) if np.any(d != 0) else None
    o = dict(n=len(d), median_diff=float(np.median(d)), mean_diff=float(d.mean()),
             up=int((d > 0).sum()), down=int((d < 0).sum()),
             p=float(w.pvalue) if w else None,
             median_a=float(np.median([x[a] for x in rs])),
             median_b=float(np.median([x[b] for x in rs])))
    o["clears"] = bool(o["p"] is not None and o["p"] < BONF)
    print("  %-34s n=%2d  median %s %7.3f  vs %s %7.3f  diff %+7.3f  +%d/-%d  p %s %s"
          % (label, o["n"], a, o["median_a"], b, o["median_b"], o["median_diff"],
             o["up"], o["down"], ("%.2e" % o["p"]) if o["p"] else "-",
             "CLEARS" if o["clears"] else ""), flush=True)
    return o


print("\n--- the four pre-registered tests (Bonferroni %.4f) ---" % BONF, flush=True)
T = {"T1": paired(miss, "sph_pred", "sph_site", "T1 cavity, PRED vs SITE (misses)"),
     "T2": paired(miss, "pack_pred", "pack_site", "T2 packing, PRED vs SITE (misses)"),
     "T3": paired(hits, "sph_pred", "sph_site", "T3 cavity, PRED vs SITE (hits)"),
     "T4": paired(hits, "pack_pred", "pack_site", "T4 packing, PRED vs SITE (hits)")}

u = mannwhitneyu([x["pack_site"] for x in miss], [x["pack_site"] for x in hits], alternative="two-sided")
B5 = dict(p=float(u.pvalue), median_miss=float(np.median([x["pack_site"] for x in miss])),
          median_hit=float(np.median([x["pack_site"] for x in hits])))
B5["held"] = bool(B5["median_miss"] > B5["median_hit"])
print("\nB5 (reported, not one of the four): site packing  miss %.3f  vs hit %.3f  p %.3e -> %s"
      % (B5["median_miss"], B5["median_hit"], B5["p"], "held" if B5["held"] else "REFUTED"), flush=True)

nlarge = sum(1 for x in miss if x["pred_is_largest_cavity"])
print("B4: rank-1 is the largest cavity among the generated pockets on %d of %d misses "
      "(and %d of %d hits)" % (nlarge, len(miss), sum(1 for x in hits if x["pred_is_largest_cavity"]),
                               len(hits)), flush=True)

print("\n--- the 14 misses: where the rank-1 pocket went ---", flush=True)
print("%-10s %5s %5s %7s %9s %9s %10s %10s %s"
      % ("key", "site", "pred", "dcc1", "sph PRED", "sph SITE", "pack PRED", "pack SITE", "largest?"))
for x in sorted(miss, key=lambda z: -(z["sph_pred"] - z["sph_site"])):
    print("%-10s %5d %5d %7.2f %9.2f %9.2f %10.1f %10.1f %s"
          % (x["key"], x["n_site"], x["n_pred"], x["dcc1"], x["sph_pred"], x["sph_site"],
             x["pack_pred"], x["pack_site"], "yes" if x["pred_is_largest_cavity"] else "no"))

V = {"B1": {"held": bool(T["T1"]["clears"] and T["T1"]["median_diff"] > 0)},
     "B2": {"held": bool(T["T2"]["clears"] and T["T2"]["median_diff"] < 0)},
     "B3": {"held": not (T["T3"]["clears"] or T["T4"]["clears"])},
     "B4": {"held": nlarge >= 8, "n_largest": nlarge},
     "B5": B5}
print("\n--- verdicts (prereg432a.md section 3) ---", flush=True)
for k, v in V.items():
    print("  %s %s" % (k, "HELD" if v["held"] else "REFUTED"))

res = dict(config=dict(adopted=[GEOM, K, D, MIN_SIZE], depth=DEPTH, cut=CUT, pack_r=PACK_R,
                       sph_r=SPH_R, bonferroni=BONF),
           tests=T, verdicts=V, rows=rows)
OUT_P.parent.mkdir(parents=True, exist_ok=True)
json.dump(res, open(OUT_P, "w"), indent=1)
print("\nwrote %s" % OUT_P, flush=True)
