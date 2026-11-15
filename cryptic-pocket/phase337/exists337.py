"""Phase 337 stage 1, as prereg337.md fixes it: does a candidate generator that does not read the model's probabilities raise the
existence ceiling? Pools are the Phase 327 grown pockets, P2Rank 2.5.1's own apo pockets, and their union; the endpoint is existence,
meaning any pocket in the pool centres within 8 A of the site centre at any rank. Nothing is retrained and nothing is adopted here.
usage: python3 exists337.py <p327_records.pkl> [out.json]
"""
import json, pickle, sys
from pathlib import Path
import numpy as np

CP = Path(__file__).resolve().parents[1]
# pockets327.py is a script: importing it would run its two top-level lines, which read a records pickle from sys.argv[1].
# Execute the source with exactly those two lines dropped, so the grouping, the P2Rank pockets and the hit rule stay Phase 327 verbatim.
_src = (CP / "phase327/pockets327.py").read_text().splitlines()
_keep = [l for l in _src if not l.startswith("R = pickle.load(") and not l.startswith("G = {g:")]
assert len(_src) - len(_keep) == 2, len(_src) - len(_keep)
_ns = {}
exec(compile("\n".join(_keep), "pockets327.py", "exec"), _ns)    # noqa: S102
pockets, judge, p2rank_pockets = _ns["pockets"], _ns["judge"], _ns["p2rank_pockets"]

REC = sys.argv[1]; OUT = sys.argv[2] if len(sys.argv) > 2 else None
R = pickle.load(open(REC, "rb"))
GROUPS = ("strict", "cv")
G = {g: [r for r in R if r["group"] == g] for g in GROUPS}
assert len(G["strict"]) == 114 and len(G["cv"]) == 760, {k: len(v) for k, v in G.items()}

hit = lambda J, top=None: float(any(j["dcc"] <= 8.0 for j in (J if top is None else J[:top])))


def pool(r, arm):
    """The candidate pockets of one arm. grown* read the model probabilities; p2rank does not; union is both."""
    if arm == "grown30": return pockets(r["p"], r["cen"], "grow", 30, 12.0)
    if arm == "grown100": return pockets(r["p"], r["cen"], "grow", 100, 12.0)
    if arm == "p2rank": return p2rank_pockets(r, False)
    if arm == "union": return pockets(r["p"], r["cen"], "grow", 100, 12.0) + p2rank_pockets(r, False)
    raise KeyError(arm)


ARMS = ("grown30", "grown100", "p2rank", "union")
E, S3, N = {}, {}, {}
for g in GROUPS:
    for a in ARMS:
        J = [judge(r, pool(r, a)) for r in G[g]]
        E[g, a] = np.array([hit(j) for j in J])
        S3[g, a] = np.array([hit(j, 3) for j in J])
        N[g, a] = np.array([len(j) for j in J], float)

rng = np.random.default_rng(0)
res = {}
for g in GROUPS:
    print(f"\n{g} ({len(G[g])} chains)")
    for a in ARMS:
        print(f"  {a:9s} existence {E[g, a].mean():.3f} | success@3 {S3[g, a].mean():.3f} | pool {N[g, a].mean():5.1f} pockets")
    base, un = E[g, "grown100"], E[g, "union"]
    d = un - base
    bs = [d[rng.integers(0, len(d), len(d))].mean() for _ in range(2000)]
    lo, hi = np.percentile(bs, [2.5, 97.5])
    miss = base < 0.5
    cov = float(E[g, "p2rank"][miss].mean()) if miss.any() else float("nan")
    print(f"  union minus grown100 existence {d.mean():+.3f} [{lo:+.3f}, {hi:+.3f}]")
    print(f"  grown100 misses {int(miss.sum())}, of which P2Rank covers {int(E[g, 'p2rank'][miss].sum())} ({cov:.3f})")
    print(f"  pool growth {N[g, 'union'].mean() / N[g, 'grown100'].mean():.2f}x")
    res[g] = dict(n=len(G[g]), existence={a: float(E[g, a].mean()) for a in ARMS},
                  success3={a: float(S3[g, a].mean()) for a in ARMS}, pool={a: float(N[g, a].mean()) for a in ARMS},
                  union_minus_grown100=[float(d.mean()), float(lo), float(hi)],
                  grown100_misses=int(miss.sum()), p2rank_covers_of_misses=cov)

s = res["strict"]
need = 0.80 / (0.693 / s["existence"]["grown100"])
print(f"\nstrict conversion existence -> top-3 is {0.693 / s['existence']['grown100']:.3f}, so 0.80 needs existence {need:.3f}")
print(f"GATE (prereg337.md) stage 2 runs only if strict union existence >= 0.875: {s['existence']['union']:.3f} "
      f"{'PASS' if s['existence']['union'] >= 0.875 else 'FAIL'}")
if OUT:
    json.dump(dict(groups=res, gate=0.875, passed=bool(s["existence"]["union"] >= 0.875), existence_needed_for_080=float(need)),
              open(OUT, "w"), indent=1)
    print("wrote", OUT)
