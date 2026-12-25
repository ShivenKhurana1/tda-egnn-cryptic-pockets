#!/usr/bin/env python3
"""Phase 411: the pocket-truncation sweep pre-registered in prereg411.md.

No model is trained. The Phase 327 pocket generator, hit rule and summariser are imported verbatim;
the only new code is truncate() and the grid over (K, m, mode).

usage: sweep411.py <records.pkl> <out.json>
"""
import json, sys
from pathlib import Path
import numpy as np

CP = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(CP / "phase327")); sys.path.insert(0, str(CP / "phase377"))
from pockets327 import pockets, judge, summarise, G                       # noqa: E402
from homflags import load_flags, make_lookup, describe                    # noqa: E402

CUT, METHOD, D, MIN_SIZE, TOP = 8.0, "grow", 12.0, 3, 3
KS = (30, 40, 60, 80, 120)
MS = (None, 25, 20, 15, 12, 10, 8)
MODES = ("after", "before")
SIZE_CAP, PREC_FRAC = 25.0, 0.8

HOM = load_flags(); describe(HOM)
LK = {"benchmark set": make_lookup(HOM["csb_leak"], label="csb_leak", verbose=False),
      "CryptoBench test": make_lookup(HOM["cbtest_leak"], label="cbtest_leak", verbose=False)}
clean = lambda r: not LK[r["source"]](r["key"])                           # noqa: E731

POP = {"cv760": G["cv"], "strict114": G["strict"],
       "clean37": [r for r in G["strict"] if clean(r)], "testother166": G["test other"]}
print("populations " + " | ".join("%s %d" % (k, len(v)) for k, v in POP.items()), flush=True)


def p20_threshold(rows):
    """Phase 327's guard reference, verbatim in form: precision of the 20 most probable residues."""
    return sum(float(r["y"][np.argsort(-r["p"], kind="stable")[:20]].sum()) for r in rows) / (20.0 * len(rows))


def truncate(r, q, m):
    """Keep a pocket's m most probable residues and recompute Phase 327's probability-weighted centre."""
    g = q["idx"]
    if m is None or len(g) <= m:
        return q
    gg = g[np.argsort(-r["p"][g], kind="stable")[:m]]
    w = r["p"][gg]
    return dict(idx=gg, score=float(w.sum()), centre=(r["cen"][gg] * w[:, None]).sum(0) / w.sum())


# ------------------------------------------------------------------ build the full pockets once
FULL = {}
for K in KS:
    for pname, rows in POP.items():
        FULL[(K, pname)] = [pockets(r["p"], r["cen"], METHOD, K, D, MIN_SIZE) for r in rows]
    print("  built K=%d" % K, flush=True)

REF408_RAW = json.load(open(CP / "phase408" / "out" / "phase408_coverage.json"))["d1"]
THR = {pname: p20_threshold(rows) for pname, rows in POP.items()}

# ------------------------------------------------------------------ G3: the guard thresholds
# Version 1 of this gate hardcoded four reference constants and compared them against the RAW p20.
# Two of the four were wrong: I had written full-precision digits for values I only knew to 4 dp, which
# is fabrication, and the comparison was against p20 rather than 0.8 * p20. The thresholds are now read
# from Phase 408's own artifact at full stored precision, so no constant is retyped at all.
REF_THR = {p: float(REF408_RAW[p][0]["guard_prec_threshold"]) for p in THR}
fails = []
g3 = [p for p in THR if abs(PREC_FRAC * THR[p] - REF_THR[p]) > 1e-12]
print("G3 %s -- 0.8 * p20 equals Phase 408's stored guard threshold at every population, to 1e-12"
      % ("PASSED" if not g3 else "FAILED"), flush=True)
for p in ("cv760", "strict114", "clean37", "testother166"):
    print("  %-13s p20 %.16f   0.8*p20 %.16f   phase408 %.16f"
          % (p, THR[p], PREC_FRAC * THR[p], REF_THR[p]), flush=True)
if g3:
    fails.append("G3")

# ------------------------------------------------------------------ the grid
REF408 = {p: {e["K"]: e for e in REF408_RAW[p]} for p in ("cv760", "strict114", "clean37", "testother166")}

RES, g1, g2 = {}, [], []
for mode in MODES:
    for K in KS:
        for m in MS:
            for pname, rows in POP.items():
                pk_full = FULL[(K, pname)]
                pk = []
                for r, qs in zip(rows, pk_full):
                    t = [truncate(r, q, m) for q in qs]
                    if mode == "before":
                        t = sorted(t, key=lambda q: -q["score"])
                    pk.append(t)
                mt = summarise([judge(r, t) for r, t in zip(rows, pk)], top=TOP, cut=CUT)
                size_ok = mt["size"] <= SIZE_CAP
                prec_ok = mt["prec"] >= PREC_FRAC * THR[pname]
                RES["%s|K%d|m%s|%s" % (mode, K, m if m else "none", pname)] = dict(
                    s1=mt["s1"], s3=mt["s3"], prec=mt["prec"], size=mt["size"], shown=mt["shown"],
                    npk=mt["npk"], size_ok=bool(size_ok), prec_ok=bool(prec_ok),
                    guard=bool(size_ok and prec_ok), thr=PREC_FRAC * THR[pname])

                # G1: m=none, mode after, must reproduce Phase 408 exactly
                if mode == "after" and m is None:
                    want = REF408[pname][K]["hit3"]
                    if abs(mt["s3"] - want) > 1e-12:
                        g1.append((pname, K, mt["s3"], want))
                # G2: truncation is a restriction, and mode after preserves the selection order
                if m is not None:
                    for r, qs, t in zip(rows, pk_full, pk):
                        if mode == "after":
                            if len(t) != len(qs) or any(not set(b["idx"]).issubset(set(a["idx"]))
                                                        or len(b["idx"]) != min(m, len(a["idx"]))
                                                        for a, b in zip(qs, t)):
                                g2.append((mode, K, m, pname, str(r["key"]))); break
                        else:
                            full_sets = [frozenset(a["idx"]) for a in qs]
                            if len(t) != len(qs) or any(not any(set(b["idx"]).issubset(f) for f in full_sets)
                                                        for b in t):
                                g2.append((mode, K, m, pname, str(r["key"]))); break
        print("  swept %s K=%d" % (mode, K), flush=True)

print("G1 %s -- m=none reproduces Phase 408 depth-3 at every K and population"
      % ("PASSED" if not g1 else "FAILED"), flush=True)
for e in g1[:8]:
    print("  G1 MISMATCH %s K=%d %.13f vs %.13f" % e)
if g1:
    fails.append("G1")
print("G2 %s -- truncation is a subset, sizes are min(m, full), order preserved in mode after (%d violations)"
      % ("PASSED" if not g2 else "FAILED", len(g2)), flush=True)
for e in g2[:6]:
    print("  G2 VIOLATION", e)
if g2:
    fails.append("G2")

# ------------------------------------------------------------------ report
BASE = {p: RES["after|K30|mnone|%s" % p]["s3"] for p in POP}
print("\nbaseline (shipped grow K30 d12 m3): " + "  ".join("%s %.4f" % (p, BASE[p]) for p in BASE), flush=True)

for mode in MODES:
    print("\n=== mode %s -- CV 760, the selection instrument ===" % mode, flush=True)
    print("   K     m   succ@3    delta   succ@1    prec      thr   size  shown  guard")
    for K in KS:
        for m in MS:
            e = RES["%s|K%d|m%s|cv760" % (mode, K, m if m else "none")]
            print("  %3d %5s   %.4f  %+.4f   %.4f   %.4f   %.4f  %5.1f  %5.1f  %s"
                  % (K, m if m else "-", e["s3"], e["s3"] - BASE["cv760"], e["s1"], e["prec"], e["thr"],
                     e["size"], e["shown"], "PASS" if e["guard"] else
                     ("size" if not e["size_ok"] else "prec")), flush=True)

ADOPT = [k for k, e in RES.items() if k.endswith("|cv760") and e["guard"]
         and e["s3"] - BASE["cv760"] >= 0.02]
GUARDOK = sorted([k for k, e in RES.items() if k.endswith("|cv760") and e["guard"]
                  and not k.endswith("|K30|mnone|cv760")],
                 key=lambda k: -RES[k]["s3"])
print("\nCV cells clearing +0.02 with the guard: %s" % (ADOPT if ADOPT else "none"), flush=True)
print("best guard-passing CV cells beyond the shipped one:", flush=True)
for k in GUARDOK[:8]:
    e = RES[k]
    print("  %-34s succ@3 %.4f (%+.4f) prec %.4f shown %.1f" % (k, e["s3"], e["s3"] - BASE["cv760"],
                                                               e["prec"], e["shown"]), flush=True)

print("\n=== the cryptic populations at the best guard-passing CV cell ===", flush=True)
if GUARDOK:
    tag = GUARDOK[0].rsplit("|", 1)[0]
    for p in ("strict114", "clean37", "testother166"):
        e = RES["%s|%s" % (tag, p)]
        print("  %-14s %-26s succ@3 %.4f (%+.4f vs %.4f) guard %s"
              % (p, tag, e["s3"], e["s3"] - BASE[p], BASE[p], "PASS" if e["guard"] else "out"), flush=True)

json.dump(dict(config=dict(ks=list(KS), ms=[m if m else "none" for m in MS], modes=list(MODES),
                           method=METHOD, d=D, min_size=MIN_SIZE, top=TOP, cut=CUT),
               n={k: len(v) for k, v in POP.items()}, thresholds=THR, baseline=BASE,
               results=RES, adoptable=ADOPT,
               gates=dict(failures=fails, passed=not fails)),
          open(sys.argv[2], "w"), indent=1, sort_keys=True)
print("\nwrote " + sys.argv[2], flush=True)
