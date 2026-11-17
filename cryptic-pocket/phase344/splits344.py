"""Phase 344 post-hoc analysis. Everything here was computed after the pre-registered
result, so it is exploratory and labelled that way in the write-up. Run from this directory."""
import json
from pathlib import Path
import numpy as np

H = Path(__file__).resolve().parents[1]
R = json.load(open(Path(__file__).parent / "phase344_result.json"))["rows"]
O343 = {o["key"]: o for o in json.load(open(H / "phase343/phase343_result.json"))["rows"]}
CONF = {c["key"]: c for c in json.load(open(H / "phase339/phase339_confidence.json"))["rows"]}
rng = np.random.default_rng(0)

def diff(a, b, n=20000):
    d = np.asarray(a, float) - np.asarray(b, float)
    s = [d[rng.integers(0, len(d), len(d))].mean() for _ in range(n)]
    return dict(diff=round(float(d.mean()), 3), ci=[round(float(np.percentile(s, 2.5)), 3),
                                                    round(float(np.percentile(s, 97.5)), 3)])

def rates(sub):
    a = np.array([[r["hit_best"], r["hit_any"], r["eclipse1"], r["eclipse3"]] for r in sub], float)
    return dict(n=len(sub), probe_best=round(a[:, 0].mean(), 3), probe_any=round(a[:, 1].mean(), 3),
                eclipse1=round(a[:, 2].mean(), 3), eclipse3=round(a[:, 3].mean(), 3),
                any_vs_e3=diff(a[:, 1], a[:, 3], 8000))

out = {}

# 1. complementarity: how often each method is right where the other is wrong
pa = np.array([r["hit_any"] for r in R], float); e3 = np.array([r["eclipse3"] for r in R], float)
out["complementarity"] = dict(
    both_right=int(((pa == 1) & (e3 == 1)).sum()), probe_only=int(((pa == 1) & (e3 == 0)).sum()),
    eclipse_only=int(((pa == 0) & (e3 == 1)).sum()), both_wrong=int(((pa == 0) & (e3 == 0)).sum()),
    agreement=round(float((pa == e3).mean()), 3), union=round(float(np.maximum(pa, e3).mean()), 3),
    union_vs_eclipse3=diff(np.maximum(pa, e3), e3))

# 2. does the Phase 343 effect survive outside the chains Phase 343 ran on
out["by_set"] = {"p343_overlap": rates([r for r in R if r["key"] in O343]),
                 "the_other_44": rates([r for r in R if r["key"] not in O343])}

# 3. length bands. Phase 343's own cap meant none of its chains exceeded 225 residues.
out["by_length"] = {f"{lo}_{hi}": rates([r for r in R if lo < r["n"] <= hi])
                    for lo, hi in ((0, 120), (120, 200), (200, 280), (280, 600))}
out["p343_lengths"] = sorted(r["n"] for r in R if r["key"] in O343)

# 4. what knowing the true ligand was actually worth, on the 20 chains that have both
pair = [(O343[r["key"]]["hit"], r["hit_best"], r["hit_any"]) for r in R if r["key"] in O343]
a = np.array(pair, float)
out["ligand_value"] = dict(n=len(pair), oracle=round(a[:, 0].mean(), 3), probe_best=round(a[:, 1].mean(), 3),
                           probe_any=round(a[:, 2].mean(), 3), oracle_vs_best=diff(a[:, 0], a[:, 1]),
                           oracle_vs_any=diff(a[:, 0], a[:, 2]))

# 5. a selector. 0.40 is the only threshold fixed in advance (Phase 339); the rest are a sweep.
sel = {}
for thr in (0.30, 0.35, 0.40, 0.45, 0.50):
    low = np.array([CONF[r["key"]]["top_pocket"] < thr for r in R])
    s3 = np.where(low, pa, e3)
    s1 = np.where(low, [r["hit_best"] for r in R], [r["eclipse1"] for r in R])
    sel[f"{thr:.2f}"] = dict(switched=int(low.sum()), selector3=round(float(s3.mean()), 3),
                             selector1=round(float(s1.mean()), 3), vs_eclipse3=diff(s3, e3, 8000),
                             prereg=thr == 0.40)
out["selector"] = sel

json.dump(out, open(Path(__file__).parent / "phase344_splits.json", "w"), indent=1)
print(json.dumps(out, indent=1))
