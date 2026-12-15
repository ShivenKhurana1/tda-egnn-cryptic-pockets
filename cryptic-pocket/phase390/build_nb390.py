#!/usr/bin/env python3
"""Phase 390: rescore the 32 Phase 253 checkpoints on the homology-clean COACH420 subset.

Cells 1-5 are spliced VERBATIM from Phase 254's own notebook, so the scoring path -- the model, the
checkpoint loading, centers_for, the hit test -- is not reimplemented. Only the statistics cells are
replaced, with a clean/leaked split keyed on Phase 389's flags.
"""
import json
from pathlib import Path

HERE = Path(__file__).resolve().parent
nb254 = json.load(open(HERE.parents[0] / "phase254/phase254_loc_score_scale3.ipynb"))
s254 = lambda i: "".join(nb254["cells"][i]["source"])

C = []
md = lambda s: C.append({"cell_type": "markdown", "metadata": {}, "source": s.strip("\n")})
code = lambda s: C.append({"cell_type": "code", "execution_count": None, "metadata": {}, "outputs": [], "source": s.strip("\n")})

md(r'''
# Phase 390 - COACH420 localization rescored on the homology-clean subset

`phase254_summary.json` stores only aggregates, so the clean subset cannot be read off disk. This re-runs
Phase 254's scoring (cells 1-5 **verbatim** from its notebook) and splits by Phase 389's flags.

The applicable column is **`pool7178_leak`**: the Phase 253/254 line trains on Phase 251's 7,178-chain
list and touches CryptoBench nowhere. 53 of 420 entries leaked, 367 clean.

Gates: G1 reproduce all 32 published per-seed DCC values and 4 ensemble rates; G2 the flag join is a
bijection over 420 keys with 0 unresolved; G3 420 cached / 413 with a ligand / n_train 7178;
G4 the partition is exhaustive. See `phase390/prereg390.md`.
''')

md("## Cell 1 - Install (Phase 254, verbatim)")
code(s254(2))
md("## Cell 2 - Load benchmark cache, geometry, standardization, checkpoints (Phase 254, verbatim)")
code(s254(4))
md("## Cell 3 - Model (Phase 53 via Phase 254, verbatim)")
code(s254(6))
md("## Cell 4 - Load all 32 checkpoints (Phase 254, verbatim)")
code(s254(8))
md("## Cell 5 - Score every arm and seed; centers per (structure, seed) (Phase 254, verbatim)")
code(s254(10))

md("## Cell 6 - GATE 1: reproduce Phase 254's published per-seed and ensemble figures")
code(r'''
import numpy as np, json
from pathlib import Path

# full stored precision, read from phase254/results/phase254_summary.json -- NOT transcribed from a
# rounded console display, which cost Phase 379 a gate (half-ulp mismatch on a printed figure).
PUB_PER_SEED = {"no-topo": [0.41646489104116224, 0.43825665859564167, 0.43825665859564167, 0.4092009685230024, 0.4430992736077482, 0.5012106537530266, 0.4430992736077482, 0.43099273607748184], "full": [0.559322033898305, 0.4939467312348668, 0.5060532687651331, 0.5690072639225182, 0.549636803874092, 0.5157384987893463, 0.5375302663438256, 0.5423728813559322], "geom": [0.549636803874092, 0.6004842615012107, 0.5738498789346247, 0.5811138014527845, 0.5472154963680388, 0.5714285714285714, 0.5690072639225182, 0.5520581113801453], "geom+topo": [0.5326876513317191, 0.5012106537530266, 0.5641646489104116, 0.5569007263922519, 0.5399515738498789, 0.5278450363196125, 0.5641646489104116, 0.5641646489104116]}
PUB_ENS = {"no-topo": 0.5012106537530266, "full": 0.585956416464891, "geom": 0.6198547215496368, "geom+topo": 0.5883777239709443}

per_seed = {a: np.array([rate(hits(a, (s,))) for s in range(8)]) for a in ARMS}
ens = {a: hits(a, range(8)) for a in ARMS}

bad = []
for a in ARMS:
    for s in range(8):
        if abs(per_seed[a][s] - PUB_PER_SEED[a][s]) > 1e-9:
            bad.append(("per_seed", a, s, float(per_seed[a][s]), PUB_PER_SEED[a][s]))
    if abs(rate(ens[a]) - PUB_ENS[a]) > 1e-9:
        bad.append(("ensemble", a, None, float(rate(ens[a])), PUB_ENS[a]))
gate1 = (len(bad) == 0)
print("per-seed and ensemble reproduction, 36 checks:", "all match" if gate1 else bad[:8])
print("GATE 1", "PASSED" if gate1 else "FAILED")

gate3 = (len(raw_cache) == 420) and (int(has_lig.sum()) == 413) and (int(sa["n_train"]) == 7178)
print("cached %d (expect 420) | with ligand %d (expect 413) | n_train %d (expect 7178)"
      % (len(raw_cache), int(has_lig.sum()), int(sa["n_train"])))
print("GATE 3", "PASSED" if gate3 else "FAILED")
''')

md("## Cell 7 - GATE 2: join Phase 389's flags onto the cache keys, raising on any failure")
code(r'''
F = json.load(open(locate("phase389_coach420.json")))
for g in ("gate1", "gate2", "gate3", "gate4"):
    assert F[g] is True, "Phase 389 gate %s did not pass; its flags are not adopted" % g
COLS = ["blob_leak", "pool7178_leak", "pool7004_leak", "cbtrain_leak"]
flag_keys = sorted(F["blob_leak"])
assert len(flag_keys) == 420

# cache keys are tuples (pdb_id, chain); flag keys are "PDBID_CHAIN". Resolve explicitly, never default.
norm = lambda pid, ch: "%s_%s" % (str(pid).upper(), str(ch).upper())
cache_norm = {}
for k in valid_keys:
    pid, ch = (k if isinstance(k, (tuple, list)) else (str(k)[:4], str(k)[4:]))
    n = norm(pid, ch)
    assert n not in cache_norm, "two cache keys normalise to %s" % n
    cache_norm[n] = k

unresolved_flag = [k for k in flag_keys if k.upper() not in cache_norm]
uncovered_cache = [n for n in cache_norm if n not in {k.upper() for k in flag_keys}]
gate2 = (not unresolved_flag) and (not uncovered_cache) and len(cache_norm) == 420
print("cache keys %d | flag keys %d | unresolved flags %d | uncovered cache keys %d"
      % (len(cache_norm), len(flag_keys), len(unresolved_flag), len(uncovered_cache)))
if unresolved_flag: print("  unresolved:", unresolved_flag[:10])
if uncovered_cache: print("  uncovered:", uncovered_cache[:10])
print("GATE 2", "PASSED" if gate2 else "FAILED")
assert gate2, "the flag join is not a bijection; no corrected figure is adopted (prereg390.md section 4)"

# index masks, aligned to valid_keys order
pos = {k: i for i, k in enumerate(valid_keys)}
LEAK = {}
for c in COLS:
    m = np.zeros(len(valid_keys), dtype=bool)
    for fk in flag_keys:
        if F[c][fk]: m[pos[cache_norm[fk.upper()]]] = True
    LEAK[c] = m
    print("%-15s leaked %3d of 420 | with a ligand: leaked %3d clean %3d"
          % (c, int(m.sum()), int((m & has_lig).sum()), int((~m & has_lig).sum())))
CLEAN_ALL = np.zeros(len(valid_keys), dtype=bool)
for fk in F["clean_every_side"]: CLEAN_ALL[pos[cache_norm[fk.upper()]]] = True
print("clean on every side: %d of 420 | with a ligand %d" % (int(CLEAN_ALL.sum()), int((CLEAN_ALL & has_lig).sum())))

gate4 = all(int((LEAK[c] & has_lig).sum()) + int((~LEAK[c] & has_lig).sum()) == 413 for c in COLS)
print("GATE 4", "PASSED" if gate4 else "FAILED")
''')

md("## Cell 8 - V1/V2/V3: the arms and the contrasts on each subset")
code(r'''
from itertools import combinations
import pandas as pd

def rate_on(h, mask):
    """pooled DCC over the structures in `mask` that have a ligand"""
    ok = mask & has_lig
    return float(np.nanmean(h[ok])) if ok.sum() else float("nan")

ALLM = np.ones(len(valid_keys), dtype=bool)
SUBSETS = [("all420", ALLM),
           ("clean_7178", ~LEAK["pool7178_leak"]),
           ("leaked_7178", LEAK["pool7178_leak"]),
           ("clean_blob", ~LEAK["blob_leak"]),
           ("clean_every_side", CLEAN_ALL)]
COMPS = [("full", "no-topo"), ("geom", "no-topo"), ("geom", "full"), ("geom+topo", "geom"), ("geom+topo", "full")]

rng = np.random.default_rng(254)
arm_rows, comp_rows = [], []
print("%-18s%6s   %s" % ("subset", "n", "  ".join("%12s" % a for a in ARMS)))
for name, m in SUBSETS:
    n = int((m & has_lig).sum())
    ps = {a: np.array([rate_on(hits(a, (s,)), m) for s in range(8)]) for a in ARMS}
    es = {a: rate_on(ens[a], m) for a in ARMS}
    for a in ARMS:
        arm_rows.append(dict(subset=name, arm=a, n=n, per_seed_mean=float(ps[a].mean()),
                             per_seed_sd=float(ps[a].std()), ensemble=es[a],
                             per_seed=[float(x) for x in ps[a]]))
    print("%-18s%6d   %s" % (name, n, "  ".join("%12.4f" % es[a] for a in ARMS)))
    for a, b in COMPS:
        d = ps[a] - ps[b]
        ok = m & has_lig
        ha, hb = ens[a][ok], ens[b][ok]
        idx = rng.integers(0, len(ha), size=(5000, len(ha)))
        bs = ha[idx].mean(1) - hb[idx].mean(1)
        lo, hi = np.percentile(bs, [2.5, 97.5])
        comp_rows.append(dict(subset=name, a=a, b=b, n=n, mean_seed_delta=float(d.mean()),
                              wins=int((d > 0).sum()), ens_delta=float(ha.mean() - hb.mean()),
                              ens_lo=float(lo), ens_hi=float(hi)))

print()
print("%-18s%-22s%6s%16s%10s   %s" % ("subset", "comparison (a - b)", "n", "per-seed delta", "wins", "ensemble delta [95% bootstrap over structures]"))
for r in comp_rows:
    print("%-18s%-22s%6d%+16.4f%8d/8   %+.4f [%+.4f, %+.4f]"
          % (r["subset"], r["a"] + " - " + r["b"], r["n"], r["mean_seed_delta"], r["wins"],
             r["ens_delta"], r["ens_lo"], r["ens_hi"]))
pd.DataFrame(arm_rows).to_csv(WORK / "phase390_arms.csv", index=False)
pd.DataFrame(comp_rows).to_csv(WORK / "phase390_contrasts.csv", index=False)
''')

md("## Cell 9 - V4: clean versus leaked, per arm")
code(r'''
v4 = {}
print("%-12s%10s%10s%12s   %s" % ("arm", "clean", "leaked", "difference", "95% bootstrap on the difference"))
cm, lm = (~LEAK["pool7178_leak"]) & has_lig, LEAK["pool7178_leak"] & has_lig
nc, nl = int(cm.sum()), int(lm.sum())
rng2 = np.random.default_rng(390)
for a in ARMS:
    hc, hl = ens[a][cm], ens[a][lm]
    ic = rng2.integers(0, nc, size=(10000, nc)); il = rng2.integers(0, nl, size=(10000, nl))
    bs = hc[ic].mean(1) - hl[il].mean(1)
    lo, hi = np.percentile(bs, [2.5, 97.5])
    v4[a] = dict(clean=float(hc.mean()), leaked=float(hl.mean()), n_clean=nc, n_leaked=nl,
                 diff=float(hc.mean() - hl.mean()), lo=float(lo), hi=float(hi),
                 frac_pos=float((bs > 0).mean()))
    print("%-12s%10.4f%10.4f%+12.4f   [%+.4f, %+.4f]  P(diff>0) = %.3f"
          % (a, hc.mean(), hl.mean(), hc.mean() - hl.mean(), lo, hi, (bs > 0).mean()))
print("n clean %d | n leaked %d" % (nc, nl))

out = dict(gate1=bool(gate1), gate2=bool(gate2), gate3=bool(gate3), gate4=bool(gate4),
           n_cached=len(raw_cache), n_with_ligand=int(has_lig.sum()), n_train=int(sa["n_train"]),
           flag_column_applied="pool7178_leak",
           n_leaked={c: int(LEAK[c].sum()) for c in COLS},
           n_with_ligand_by_col={c: dict(leaked=int((LEAK[c] & has_lig).sum()),
                                         clean=int((~LEAK[c] & has_lig).sum())) for c in COLS},
           arms=arm_rows, contrasts=comp_rows, v4_clean_vs_leaked=v4,
           published_per_seed=PUB_PER_SEED, published_ensemble=PUB_ENS,
           unresolved_flag_keys=unresolved_flag, uncovered_cache_keys=uncovered_cache)
json.dump(out, open(WORK / "phase390_rescored.json", "w"), indent=1)
print("wrote phase390_rescored.json, phase390_arms.csv, phase390_contrasts.csv")
''')

nb = {"cells": C, "metadata": {"kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
      "language_info": {"name": "python", "version": "3.11"}}, "nbformat": 4, "nbformat_minor": 5}
D = HERE / "390"; D.mkdir(exist_ok=True)
o = D / "phase390.ipynb"
o.write_text(json.dumps(nb, indent=1) + "\n")

# every code cell must compile before the push (Phase 374 lost a run to `true` in a JSON dump)
import ast
for i, c in enumerate(C):
    if c["cell_type"] == "code" and not c["source"].lstrip().startswith("!"):
        try:
            ast.parse(c["source"])
        except SyntaxError as e:
            raise SystemExit("cell %d does not compile: %s" % (i, e))
print("all code cells compile")

meta = {"id": "blackpearls1/phase390-coach420-clean-rescore", "title": "Phase390 Coach420 Clean Rescore",
        "code_file": o.name, "language": "python", "kernel_type": "notebook", "is_private": True,
        "enable_gpu": True, "machine_shape": "NvidiaTeslaT4", "enable_tpu": False, "enable_internet": True,
        "dataset_sources": [], "competition_sources": [],
        "kernel_sources": ["blackpearls1/phase253a-loc-train-scale3", "blackpearls1/phase253b-loc-train-scale3",
                           "blackpearls1/tda-egnn-phase53-scaled3-coach420", "blackpearls1/phase252-coach-geometry",
                           "blackpearls1/tda-egnn-phase51-topology-scale3",
                           "blackpearls1/phase389-coach420-leak-flags"]}
(D / "kernel-metadata.json").write_text(json.dumps(meta, indent=2) + "\n")
print("wrote %s (%.1f KB, %d cells)" % (o, o.stat().st_size / 1024, len(C)))
