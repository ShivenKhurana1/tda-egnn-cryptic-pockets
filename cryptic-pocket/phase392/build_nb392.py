#!/usr/bin/env python3
"""Phase 392: rescore Phases 246 and 247 from their own saved checkpoints -- no retraining.

Every scoring cell is spliced VERBATIM from the phase's own notebook. The arm definitions are
extracted from that notebook's training cell (its preamble, up to where training begins) rather than
retyped, so KEEP/ARMS cannot drift from what trained the checkpoints.

usage: build_nb392.py <246|247>
"""
import ast, glob, json, sys
from pathlib import Path

PHASE = sys.argv[1]
assert PHASE in ("246", "247")
SCALE = "650m" if PHASE == "246" else "3b"
HERE = Path(__file__).resolve().parent
CP = HERE.parents[0]

nb = json.load(open(glob.glob(str(CP / ("phase%s/*.ipynb" % PHASE)))[0]))
s = lambda i: "".join(nb["cells"][i]["source"])
PUB = json.load(open(CP / ("phase%s/results/phase%s_summary.json" % (PHASE, PHASE))))
SRC = json.load(open(CP / ("phase%s/kernel-metadata.json" % PHASE)))

# --- the arm definitions, lifted out of the training cell rather than retyped -------------------
train_cell = s(12)
head = []
for ln in train_cell.split("\n"):
    if ln.startswith("ORIG_X"): break
    head.append(ln)
ARMDEF = "\n".join(head).strip()
for tok in ("WORK =", "ARMS =", "TOPO_COLS =", "GEOM_COLS =", "KEEP ="):
    assert tok in ARMDEF, "arm definition %r not found in phase %s cell 12" % (tok, PHASE)
assert "for arm in ARMS" not in ARMDEF, "the training loop leaked into the arm definitions"

C = []
md = lambda t: C.append({"cell_type": "markdown", "metadata": {}, "source": t.strip("\n")})
code = lambda t: C.append({"cell_type": "code", "execution_count": None, "metadata": {}, "outputs": [], "source": t.strip("\n")})

md('''
# Phase 392%s - Phase %s rescored on the residual-free benchmark, from its own checkpoints

Phase %s saved all 32 checkpoints as `cache/loc%s_{arm}_seed{seed}.pt` -- the save line is spliced
into its notebook from Phase 236's training cell, which is why a grep of `build_nb_loc_scale.py`
found nothing and why I wrongly reported that a retrain was the only option. This reloads them,
reproduces every published figure as a gate, and splits by Phase 391's residual-leak flags and by
benchmark. No retraining.

Every scoring cell below is verbatim from Phase %s's own notebook. See `phase392/prereg392.md`.
''' % ("a" if PHASE == "246" else "b", PHASE, PHASE, PHASE, PHASE))

md("## Cell 1 - Install (verbatim)")
code(s(2))
md("## Cell 2 - Training blob, geometry, device (Phase %s cell, verbatim)" % PHASE)
code(s(4))
md("## Cell 3 - Model (Phase 22, verbatim)")
code(s(8))
md("## Cell 4 - Arm definitions, lifted from Phase %s's training cell; then load the 32 checkpoints" % PHASE)
code(ARMDEF + '''

models = {a: {} for a in ARMS}
for arm in ARMS:
    for seed in range(8):
        st = torch.load(locate("loc%s_%%s_seed%%d.pt" %% (arm.replace("+", "_"), seed)), map_location=DEVICE)
        m = LocalizingEGNN(N_PRE, SIDE_DIM).to(DEVICE); m.load_state_dict(st); m.eval(); models[arm][seed] = m
print({a: len(v) for a, v in models.items()}, "checkpoints loaded")
''' % PHASE)
md("## Cell 5 - Re-embedded benchmark cache (Phase %s cell, verbatim)" % PHASE)
code(s(14))
md("## Cell 6 - Scoring (Phase 22/236 scoring via Phase %s, verbatim)" % PHASE)
code(s(16))

md("## Cell 7 - GATES: reproduce every published figure, and the set sizes")
code('PUB = json.loads(r"""%s""")' % json.dumps(PUB))
code(r'''
per_seed = {a: np.array([rate(hits_for(a, (s,))) for s in range(8)]) for a in ARMS}
ens_h = {a: hits_for(a, tuple(range(8))) for a in ARMS}
per_seed_bm = {(a, src): np.array([rate(hits_for(a, (s,), src)) for s in range(8)])
               for a in ARMS for src in ("coach420", "holo4k")}

bad = []
for a in ARMS:
    for s in range(8):
        if abs(per_seed[a][s] - PUB["per_seed"][a][s]) > 1e-9:
            bad.append(("per_seed", a, s, float(per_seed[a][s]), PUB["per_seed"][a][s]))
    if abs(rate(ens_h[a]) - PUB["ensemble_rate"][a]) > 1e-9:
        bad.append(("ensemble", a, None, float(rate(ens_h[a])), PUB["ensemble_rate"][a]))
    for src in ("coach420", "holo4k"):
        pb = PUB["per_seed_by_benchmark"]["%s|%s" % (a, src)]
        for s in range(8):
            if abs(per_seed_bm[(a, src)][s] - pb[s]) > 1e-9:
                bad.append(("by_bench", a + "|" + src, s, float(per_seed_bm[(a, src)][s]), pb[s]))
gate1 = (len(bad) == 0)
print("reproduction, 100 checks (32 per-seed + 4 ensemble + 64 per-benchmark): %s"
      % ("all match" if gate1 else bad[:8]))
print("GATE 1", "PASSED" if gate1 else "FAILED",
      "-- these ARE the published checkpoints" if gate1 else "-- NOT the published models")

scored = set(ens_h[ARMS[0]])
for a in ARMS: assert set(ens_h[a]) == scored, "the arms score different structure sets"
no_rate = sorted(set(by_structure) - scored)
n_c = sum(1 for k in scored if k[0] == "coach420"); n_h = sum(1 for k in scored if k[0] == "holo4k")
P391_NO_RATE = [("coach420", "2RKM"), ("coach420", "3CAG"), ("coach420", "3KV8"),
                ("holo4k", "1D2Z"), ("holo4k", "1FJJ"), ("holo4k", "1H0B"), ("holo4k", "1PBT")]
print("grouped %d | scored %d (coach420 %d + holo4k %d) | no rate %d"
      % (len(by_structure), len(scored), n_c, n_h, len(no_rate)))
print("  no-rate structures match Phase 391's:", sorted(no_rate) == sorted(P391_NO_RATE), sorted(no_rate))
gate2 = (n_c == 174 and n_h == 968 and len(scored) == 1142
         and len(by_structure) == PUB["n_structures"] and sorted(no_rate) == sorted(P391_NO_RATE))
print("GATE 2", "PASSED" if gate2 else "FAILED")
gate3 = (len(dataset) == 2055 and len(valid_keys) == PUB["n_bench_chains_valid"] == 2082)
print("pool %d (expect 2055) | benchmark chains %d (expect %d)"
      % (len(dataset), len(valid_keys), PUB["n_bench_chains_valid"]))
print("GATE 3", "PASSED" if gate3 else "FAILED")

# Phase 391's residual-leaked structures: the benchmark set and the pool are identical at every
# scale, so the screen is shared and is not re-run here (prereg392.md section 1).
P391_LEAKED = [("coach420", "3HIT"), ("holo4k", "1EQ9"), ("holo4k", "1H52"),
               ("holo4k", "1JTK"), ("holo4k", "1KRE"), ("holo4k", "1KRF")]
leaked_struct = set(P391_LEAKED)
missing_leaked = [k for k in P391_LEAKED if k not in scored]
gate4 = (len(missing_leaked) == 0)
print("Phase 391 residual-leaked structures present in the scored set: %d of 6" % (6 - len(missing_leaked)))
print("GATE 4", "PASSED" if gate4 else "FAILED", missing_leaked)
''')

md("## Cell 8 - V1-V4: the split, the contrasts, and the per-structure hits the original never saved")
code(r'''
def rate_on(h, keep):
    v = [x for k, x in h.items() if keep(k)]
    return float(np.mean(v)) if v else float("nan")

SUB = [("all_scored", lambda k: True),
       ("clean", lambda k: k not in leaked_struct),
       ("residual_leaked", lambda k: k in leaked_struct),
       ("clean_coach420", lambda k: k[0] == "coach420" and k not in leaked_struct),
       ("clean_holo4k", lambda k: k[0] == "holo4k" and k not in leaked_struct)]
COMPS = [("full", "no-topo"), ("geom", "no-topo"), ("geom", "full"),
         ("geom+topo", "geom"), ("geom+topo", "full")]

rng = np.random.default_rng(392)
arm_rows, comp_rows = [], []
print("%-18s%6s   %s" % ("subset", "n", "".join("%12s" % a for a in ARMS)))
for name, keep in SUB:
    n = sum(1 for k in scored if keep(k))
    ps = {a: np.array([rate_on(hits_for(a, (s,)), keep) for s in range(8)]) for a in ARMS}
    es = {a: rate_on(ens_h[a], keep) for a in ARMS}
    for a in ARMS:
        arm_rows.append(dict(subset=name, arm=a, n=n, per_seed_mean=float(ps[a].mean()),
                             per_seed_sd=float(ps[a].std()), ensemble=es[a],
                             per_seed=[float(x) for x in ps[a]]))
    print("%-18s%6d   %s" % (name, n, "".join("%12.4f" % es[a] for a in ARMS)))
    if n < 2: continue
    ks = sorted(k for k in scored if keep(k))
    for a, b in COMPS:
        d = ps[a] - ps[b]
        ha = np.array([ens_h[a][k] for k in ks], float); hb = np.array([ens_h[b][k] for k in ks], float)
        idx = rng.integers(0, len(ha), size=(5000, len(ha)))
        bs = ha[idx].mean(1) - hb[idx].mean(1); lo, hi = np.percentile(bs, [2.5, 97.5])
        comp_rows.append(dict(subset=name, a=a, b=b, n=n, mean_seed_delta=float(d.mean()),
                              wins=int((d > 0).sum()), ens_delta=float(ha.mean() - hb.mean()),
                              ens_lo=float(lo), ens_hi=float(hi)))

print("\n%-18s%-22s%6s%16s%7s   %s" % ("subset", "comparison (a - b)", "n", "per-seed delta", "wins", "ensemble delta [95%]"))
for r in comp_rows:
    star = "" if (r["ens_lo"] <= 0 <= r["ens_hi"]) else "  *"
    print("%-18s%-22s%6d%+16.4f%5d/8   %+.4f [%+.4f, %+.4f]%s"
          % (r["subset"], r["a"] + " - " + r["b"], r["n"], r["mean_seed_delta"], r["wins"],
             r["ens_delta"], r["ens_lo"], r["ens_hi"], star))

v4 = {}
ks_c = sorted(k for k in scored if k not in leaked_struct); ks_l = sorted(k for k in scored if k in leaked_struct)
if len(ks_l) >= 2:
    r2 = np.random.default_rng(3920)
    print("\n%-12s%9s%9s%12s   %s" % ("arm", "clean", "leaked", "difference", "95% bootstrap"))
    for a in ARMS:
        hc = np.array([ens_h[a][k] for k in ks_c], float); hl = np.array([ens_h[a][k] for k in ks_l], float)
        ic = r2.integers(0, len(hc), size=(10000, len(hc))); il = r2.integers(0, len(hl), size=(10000, len(hl)))
        bs = hc[ic].mean(1) - hl[il].mean(1); lo, hi = np.percentile(bs, [2.5, 97.5])
        v4[a] = dict(clean=float(hc.mean()), leaked=float(hl.mean()), n_clean=len(hc), n_leaked=len(hl),
                     diff=float(hc.mean() - hl.mean()), lo=float(lo), hi=float(hi), frac_pos=float((bs > 0).mean()))
        print("%-12s%9.4f%9.4f%+12.4f   [%+.4f, %+.4f]  P(>0) = %.3f"
              % (a, hc.mean(), hl.mean(), hc.mean() - hl.mean(), lo, hi, (bs > 0).mean()))
    print("  UNDERPOWERED: %d residual-leaked structures" % len(ks_l))

# --- what the original run never saved: per-structure hits, per arm, per seed and ensembled ------
keys_sorted = sorted(scored)
hits_store = dict(structures=["%s/%s" % k for k in keys_sorted],
                  ensemble={a: [int(ens_h[a][k]) for k in keys_sorted] for a in ARMS},
                  per_seed={a: {str(s): [int(hits_for(a, (s,))[k]) for k in keys_sorted] for s in range(8)}
                            for a in ARMS})
json.dump(hits_store, open(WORK / ("phase392_%s_per_structure_hits.json" % PHASE_TAG), "w"))
print("\nsaved per-structure hits for %d structures x %d arms x (8 seeds + ensemble)"
      % (len(keys_sorted), len(ARMS)))

out = dict(phase=int(PHASE_TAG), scale=SCALE_TAG,
           gate1=bool(gate1), gate2=bool(gate2), gate3=bool(gate3), gate4=bool(gate4),
           n_grouped=len(by_structure), n_scored=len(scored), n_scored_coach420=n_c, n_scored_holo4k=n_h,
           n_train_chains=len(dataset), n_bench_chains=len(valid_keys),
           structures_with_no_rate=[list(k) for k in no_rate],
           residual_leaked=[list(k) for k in P391_LEAKED], residual_leaked_missing=[list(k) for k in missing_leaked],
           arms=arm_rows, contrasts=comp_rows, v4_clean_vs_leaked=v4, published=PUB)
json.dump(out, open(WORK / ("phase392_%s_rescored.json" % PHASE_TAG), "w"), indent=1)
import pandas as pd
pd.DataFrame(arm_rows).to_csv(WORK / ("phase392_%s_arms.csv" % PHASE_TAG), index=False)
pd.DataFrame(comp_rows).to_csv(WORK / ("phase392_%s_contrasts.csv" % PHASE_TAG), index=False)
print("wrote phase392_%s_rescored.json, arms.csv, contrasts.csv, per_structure_hits.json" % PHASE_TAG)
'''.replace("PHASE_TAG", '"%s"' % PHASE).replace("SCALE_TAG", '"%s"' % SCALE))

out = {"cells": C, "metadata": {"kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
       "language_info": {"name": "python", "version": "3.11"}}, "nbformat": 4, "nbformat_minor": 5}
D = HERE / PHASE; D.mkdir(exist_ok=True)
o = D / ("phase392_%s.ipynb" % PHASE)
o.write_text(json.dumps(out, indent=1) + "\n")

for i, c in enumerate(C):
    if c["cell_type"] == "code" and not c["source"].lstrip().startswith("!"):
        try:
            ast.parse(c["source"])
        except SyntaxError as e:
            raise SystemExit("cell %d does not compile: %s" % (i, e))
print("all code cells compile")

meta = {"id": "blackpearls1/phase392-%s-rescore-%s" % (PHASE, SCALE),
        "title": "Phase392 %s Rescore %s" % (PHASE, SCALE.upper()),
        "code_file": o.name, "language": "python", "kernel_type": "notebook", "is_private": True,
        "enable_gpu": True, "machine_shape": "NvidiaTeslaT4", "enable_tpu": False, "enable_internet": True,
        "dataset_sources": [], "competition_sources": [],
        "kernel_sources": SRC["kernel_sources"] + [SRC["id"]]}
(D / "kernel-metadata.json").write_text(json.dumps(meta, indent=2) + "\n")
print("wrote %s (%.1f KB, %d cells); sources: %s" % (o, o.stat().st_size / 1024, len(C), meta["kernel_sources"]))
