#!/usr/bin/env python3
"""Phase 417, POST-HOC: is the adopted cell's CV gain resolvable, and is its cryptic loss?

This was NOT pre-registered. `prereg417.md` fixes an adoption rule on an unpaired success@3
difference against a +0.02 bar, and three cells cleared it -- the first time in this chain of
phases. Before anything is adopted on that basis the paired question has to be asked: the two
configurations are scored on the SAME chains, so the discordant pairs, not the two rates, carry
the evidence. An exact McNemar test on the discordant pairs is reported for every population and
for each of the three cells the rule selected.

usage: paired417.py <p327_records.pkl> <out.json>
"""
import json, pickle, sys
from math import comb
from pathlib import Path
import numpy as np

CP = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(CP / "phase327"))
sys.path.insert(0, str(CP / "phase377"))
sys.path.insert(0, str(CP / "phase416"))
from pockets327 import pockets, judge, G                                    # noqa: E402
from homflags import load_flags, make_lookup                                # noqa: E402
import cavity416 as CAV                                                     # noqa: E402

CUT, ADOPTED, DEDUP_THR = 8.0, ("grow", 30, 12.0, 3), 0.5
CELLS = (("b55_l3_m12_s4", 8), ("b55_l4_m10_s4", 9), ("b55_l4_m10_s4", 8))

SRC411 = (CP / "phase411" / "sweep411.py").read_text()
B411 = SRC411[SRC411.index("def truncate(r, q, m):"):SRC411.index(
    "# ------------------------------------------------------------------ build the full pockets once")]
NS411 = {"np": np}
exec(compile(B411, "sweep411.py::truncate", "exec"), NS411)
truncate = NS411["truncate"]

SRC416 = (CP / "phase416" / "sweep416.py").read_text()
H = "# ---------------------------------------------------------------- helpers"
T = "# ---------------------------------------------------------------- the reference"
NS416 = {"np": np, "CUT": CUT, "DEPTHS": (1, 3, 6, 12), "DEDUP_THR": DEDUP_THR}
exec(compile(SRC416[SRC416.index(H) + len(H):SRC416.index(T)], "h", "exec"), NS416)
dedup, by_stack = NS416["dedup"], NS416["by_stack"]

HOM = load_flags()
LK = {"benchmark set": make_lookup(HOM["csb_leak"], label="csb_leak", verbose=False),
      "CryptoBench test": make_lookup(HOM["cbtest_leak"], label="cbtest_leak", verbose=False)}
POP = {"cv": G["cv"], "strict114": G["strict"], "testother166": G["test other"]}
POP["clean37"] = [r for r in G["strict"] if not LK[r["source"]](r["key"])]

CACHE = pickle.loads(Path("/private/tmp/claude-502/s/015024508289/scratchpad/"
                          "phase416_spheres.pkl").read_bytes())["cache"]


def hits(rows, pk_lists, m, dd=True):
    out = []
    for r, pk in zip(rows, pk_lists):
        q = by_stack(list(pk), r)
        if dd:
            q = dedup(q)
        J = judge(r, [truncate(r, x, m) for x in q])
        out.append(bool(any(j["dcc"] <= CUT for j in J[:3])))
    return out


def mcnemar(a, b):
    """Exact two-sided McNemar on the discordant pairs: b wins where a lost and vice versa."""
    b01 = sum(1 for x, y in zip(a, b) if not x and y)      # shipped missed, candidate found
    b10 = sum(1 for x, y in zip(a, b) if x and not y)      # shipped found, candidate missed
    n = b01 + b10
    if n == 0:
        return dict(gained=0, lost=0, n_discordant=0, p=1.0)
    k = min(b01, b10)
    p = min(1.0, 2.0 * sum(comb(n, i) for i in range(k + 1)) / 2.0 ** n)
    return dict(gained=b01, lost=b10, n_discordant=n, p=p)


OUT = {"declared": "POST-HOC: not in prereg417.md. The adoption rule there is unpaired; this is "
                   "the paired test of the same three cells it selected.",
       "cells": {}}
BASE = {}
for nm, rows in POP.items():
    BASE[nm] = {}
    stk = [pockets(r["p"], r["cen"], *ADOPTED) for r in rows]
    BASE[nm]["shipped"] = hits(rows, stk, None)
    BASE[nm]["_stk"] = stk
    print("%-13s shipped success@3 %.4f  (n=%d)"
          % (nm, float(np.mean(BASE[nm]["shipped"])), len(rows)), flush=True)

for tag, m in CELLS:
    bury, link, mm, minsph = (int(tag.split("_")[0][1:]), float(tag.split("_")[1][1:]),
                              int(tag.split("_")[2][1:]), int(tag.split("_")[3][1:]))
    rec = {}
    print("\n== %s at m=%d  (bury %d, link %.0f, cavity m %d, minsph %d)"
          % (tag, m, bury, link, mm, minsph), flush=True)
    for nm, rows in POP.items():
        grp = [CAV.cluster(*CACHE[r["key"]], bury, link, minsph) for r in rows]
        gp = [CAV.to_pockets(r["cen"], g, mm) for r, g in zip(rows, grp)]
        uni = [list(a) + list(b) for a, b in zip(BASE[nm]["_stk"], gp)]
        h = hits(rows, uni, m)
        # the truncated stack at the same m, which is the like-for-like output-budget comparator
        hs = hits(rows, BASE[nm]["_stk"], m)
        mc = mcnemar(BASE[nm]["shipped"], h)
        mct = mcnemar(hs, h)
        rec[nm] = dict(n=len(rows), union=float(np.mean(h)),
                       shipped=float(np.mean(BASE[nm]["shipped"])),
                       trunc_stack=float(np.mean(hs)),
                       vs_shipped=mc, vs_trunc_stack=mct)
        print("   %-13s union %.4f  shipped %.4f  trunc-stack %.4f | vs shipped: +%d/-%d "
              "discordant %d  p=%.4f | vs trunc-stack: +%d/-%d  p=%.4f"
              % (nm, rec[nm]["union"], rec[nm]["shipped"], rec[nm]["trunc_stack"],
                 mc["gained"], mc["lost"], mc["n_discordant"], mc["p"],
                 mct["gained"], mct["lost"], mct["p"]), flush=True)
    OUT["cells"]["%s|m%d" % (tag, m)] = rec

Path(sys.argv[2]).write_text(json.dumps(OUT, indent=1, default=float))
print("\nwrote %s" % sys.argv[2], flush=True)
