#!/usr/bin/env python3
"""Phase 393: retrain Phases 246/247 with fresh seeds 8-15 and score all 16 seeds in one kernel.

Every cell except the analysis is spliced VERBATIM from the phase's own notebook; the training cell
is taken as-is with exactly two edits, both asserted: range(8) -> range(8, 16) for the seed loop,
and the checkpoint path, so the new files cannot collide with the published ones.

usage: build_nb393.py <246|247>
"""
import ast, glob, json, sys
from pathlib import Path

PHASE = sys.argv[1]
assert PHASE in ("236", "246", "247")
SCALE = {"236": "35m", "246": "650m", "247": "3b"}[PHASE]
HERE = Path(__file__).resolve().parent
CP = HERE.parents[0]

nb = json.load(open(glob.glob(str(CP / ("phase%s/*.ipynb" % PHASE)))[0]))
s = lambda i: "".join(nb["cells"][i]["source"])
PUB = json.load(open(CP / ("phase%s/results/phase%s_summary.json" % (PHASE, PHASE))))
SRC = json.load(open(CP / ("phase%s/kernel-metadata.json" % PHASE)))

# --- the training cell, with exactly two edits, each asserted ------------------------------------
train = s(12)
old_loop = "    for seed in range(8):"
old_save = 'torch.save(m.state_dict(), WORK/f"cache/loc%s_{arm.replace(\'+\',\'_\')}_seed{seed}.pt")' % PHASE
old_log = 'json.dump(train_log, open(WORK/"phase%s_train_log.json", "w"), indent=2)' % PHASE
for tok in (old_loop, old_save, old_log):
    assert train.count(tok) == 1, "expected exactly one %r in phase %s cell 12" % (tok[:40], PHASE)
train_new = (train
             .replace(old_loop, "    for seed in range(8, 16):            # Phase 393: fresh runs, disjoint from the published 0-7")
             .replace(old_save, 'torch.save(m.state_dict(), WORK/f"cache/loc393_%s_{arm.replace(\'+\',\'_\')}_seed{seed}.pt")' % SCALE)
             .replace(old_log, 'json.dump(train_log, open(WORK/"phase393_%s_train_log.json", "w"), indent=2)' % PHASE))
assert "range(8, 16)" in train_new and "loc393_%s_" % SCALE in train_new
assert "range(8):" not in train_new, "the original seed loop survived the edit"
# models{} from the training cell will hold ONLY 8-15; the old 8 are loaded in the next cell.
train_new = train_new.replace("models = {a: {} for a in ARMS}; train_log = []",
                              "models = {a: {} for a in ARMS}; train_log = []   # filled with 8-15 here, 0-7 loaded next cell")

C = []
md = lambda t: C.append({"cell_type": "markdown", "metadata": {}, "source": t.strip("\n")})
code = lambda t: C.append({"cell_type": "code", "execution_count": None, "metadata": {}, "outputs": [], "source": t.strip("\n")})

md('''
# Phase 393%s - Training-run variance at %s: Phase %s retrained with seeds 8-15

Every interval in Phases 391-392 is a **structure** bootstrap, and Phase 237's seed-subset sweep
reuses the same eight trained models, so nothing in this project has measured how far a contrast
moves when the same configuration is simply trained again. This trains 8 fresh models per arm
(seeds 8-15, independent of the published 0-7), **loads the published 8 as well**, and scores all
16 with one piece of code -- which keeps a hard reproduction gate on the old seeds even though this
is a retrain.

Decision rule, fixed in `phase393/prereg393.md` before any model existed: the cross-scale range of
pooled `geom+topo - geom` is 0.0193, so |new - old| >= 0.0193 at either scale means the
non-monotonicity is within run noise; < 0.0097 at both means it survives.
''' % ({"246": "a", "247": "b", "236": "c"}[PHASE], SCALE, PHASE))

md("## Cell 1 - Install (verbatim)")
code(s(2))
md("## Cell 2 - Training blob, geometry, device (verbatim)")
code(s(4))
md("## Cell 3 - True ligand centers and the 92/8 split, RandomState 42 (verbatim)")
code(s(6))
md("## Cell 4 - Model (verbatim)")
code(s(8))
md("## Cell 5 - Training machinery (verbatim)")
code(s(10))
md("## Cell 6 - Train 4 arms x 8 FRESH seeds (Phase %s cell 12, two edits: range(8, 16) and the save path)" % PHASE)
code(train_new)
md("## Cell 7 - Load the published 8 seeds alongside, so all 16 are scored by one code path")
code('''
old_models = {a: {} for a in ARMS}
for arm in ARMS:
    for seed in range(8):
        st = torch.load(locate("loc%s_%%s_seed%%d.pt" %% (arm.replace("+", "_"), seed)), map_location=DEVICE)
        m = LocalizingEGNN(N_PRE, SIDE_DIM, use_loc_head=True).to(DEVICE)
        m.load_state_dict(st); m.eval(); old_models[arm][seed] = m
for arm in ARMS:
    for seed, m in old_models[arm].items():
        assert seed not in models[arm], "seed %%d collides between the published and the fresh run" %% seed
        models[arm][seed] = m
print({a: sorted(v) for a, v in models.items()})
assert all(sorted(models[a]) == list(range(16)) for a in ARMS), "expected 16 seeds per arm"
OLD, NEW, ALL16 = tuple(range(8)), tuple(range(8, 16)), tuple(range(16))
''' % PHASE)
md("## Cell 8 - Benchmark cache (verbatim)")
code(s(14))
md("## Cell 9 - Scoring, all 16 seeds (verbatim)")
code(s(16))

md("## Cell 10 - GATES")
code('PUB = json.loads(r"""%s""")' % json.dumps(PUB))
code(r'''
per_seed_old = {a: np.array([rate(hits_for(a, (s,))) for s in OLD]) for a in ARMS}
ens_old = {a: hits_for(a, OLD) for a in ARMS}
bm_old = {(a, src): np.array([rate(hits_for(a, (s,), src)) for s in OLD])
          for a in ARMS for src in ("coach420", "holo4k")}
bad = []
for a in ARMS:
    for i in range(8):
        if abs(per_seed_old[a][i] - PUB["per_seed"][a][i]) > 1e-9:
            bad.append(("per_seed", a, i, float(per_seed_old[a][i]), PUB["per_seed"][a][i]))
    if abs(rate(ens_old[a]) - PUB["ensemble_rate"][a]) > 1e-9:
        bad.append(("ensemble", a, None, float(rate(ens_old[a])), PUB["ensemble_rate"][a]))
    for src in ("coach420", "holo4k"):
        pb = PUB["per_seed_by_benchmark"]["%s|%s" % (a, src)]
        for i in range(8):
            if abs(bm_old[(a, src)][i] - pb[i]) > 1e-9:
                bad.append(("by_bench", a + "|" + src, i, float(bm_old[(a, src)][i]), pb[i]))
gate1 = (len(bad) == 0)
print("OLD seeds 0-7, 100 checks against the published figures: %s" % ("all match" if gate1 else bad[:8]))
print("GATE 1", "PASSED -- this kernel's scoring IS the published one" if gate1 else "FAILED")

gate2 = all(sorted(models[a]) == list(range(16)) for a in ARMS)
print("GATE 2", "PASSED" if gate2 else "FAILED", {a: len(models[a]) for a in ARMS})

scored = set(ens_old[ARMS[0]])
no_rate = sorted(set(by_structure) - scored)
n_c = sum(1 for k in scored if k[0] == "coach420"); n_h = sum(1 for k in scored if k[0] == "holo4k")
P391_NO_RATE = [("coach420", "2RKM"), ("coach420", "3CAG"), ("coach420", "3KV8"),
                ("holo4k", "1D2Z"), ("holo4k", "1FJJ"), ("holo4k", "1H0B"), ("holo4k", "1PBT")]
P391_LEAKED = [("coach420", "3HIT"), ("holo4k", "1EQ9"), ("holo4k", "1H52"),
               ("holo4k", "1JTK"), ("holo4k", "1KRE"), ("holo4k", "1KRF")]
leaked_struct = set(P391_LEAKED)
gate3 = (len(dataset) == 2055 and len(valid_keys) == 2082 and len(by_structure) == 1149
         and len(scored) == 1142 and n_c == 174 and n_h == 968
         and sorted(no_rate) == sorted(P391_NO_RATE) and all(k in scored for k in P391_LEAKED))
print("pool %d | bench chains %d | grouped %d | scored %d (%d + %d) | no-rate match %s | 6 leaked present %s"
      % (len(dataset), len(valid_keys), len(by_structure), len(scored), n_c, n_h,
         sorted(no_rate) == sorted(P391_NO_RATE), all(k in scored for k in P391_LEAKED)))
print("GATE 3", "PASSED" if gate3 else "FAILED")

# diagnostic, NOT a gate (prereg393.md section 3)
per_seed_new = {a: np.array([rate(hits_for(a, (s,))) for s in NEW]) for a in ARMS}
print("\ndiagnostic -- new 8-seed mean vs old, in units of the OLD per-seed SD:")
for a in ARMS:
    sd = per_seed_old[a].std(ddof=1)
    z = (per_seed_new[a].mean() - per_seed_old[a].mean()) / sd if sd > 0 else float("nan")
    print("  %-10s old %.4f (sd %.4f) | new %.4f | %+.2f SD%s"
          % (a, per_seed_old[a].mean(), sd, per_seed_new[a].mean(), z, "   <-- >4 SD, investigate" if abs(z) > 4 else ""))
''')

md("## Cell 11 - V1-V4: run-to-run variance of every contrast")
code(r'''
from itertools import combinations
import pandas as pd

def rate_on(h, keep):
    v = [x for k, x in h.items() if keep(k)]
    return float(np.mean(v)) if v else float("nan")

CLEAN = lambda k: k not in leaked_struct
SUB = [("clean", CLEAN),
       ("clean_coach420", lambda k: k[0] == "coach420" and CLEAN(k)),
       ("clean_holo4k", lambda k: k[0] == "holo4k" and CLEAN(k))]
COMPS = [("geom+topo", "geom"), ("geom", "full"), ("full", "no-topo"), ("geom", "no-topo"),
         ("geom+topo", "full")]
RANGE_3SCALE = 0.0193   # prereg393.md section 4

ens = {(a, tag): hits_for(a, sd) for a in ARMS for tag, sd in (("old", OLD), ("new", NEW), ("all16", ALL16))}

arm_rows = []
print("8-seed ensemble pooled DCC, residual-free")
print("  %-10s%12s%12s%12s%12s" % ("arm", "old 0-7", "new 8-15", "new - old", "all 16"))
for a in ARMS:
    o = rate_on(ens[(a, "old")], CLEAN); n = rate_on(ens[(a, "new")], CLEAN); t = rate_on(ens[(a, "all16")], CLEAN)
    arm_rows.append(dict(subset="clean", arm=a, old=o, new=n, diff=n - o, all16=t))
    print("  %-10s%12.4f%12.4f%+12.4f%12.4f" % (a, o, n, n - o, t))

comp_rows = []
print("\ncontrasts: the run-to-run difference is the point of this phase")
print("  %-16s%-22s%6s%11s%11s%12s%11s" % ("subset", "comparison", "n", "old", "new", "new - old", "all 16"))
for name, keep in SUB:
    nn = sum(1 for k in scored if keep(k))
    for a, b in COMPS:
        o = rate_on(ens[(a, "old")], keep) - rate_on(ens[(b, "old")], keep)
        nw = rate_on(ens[(a, "new")], keep) - rate_on(ens[(b, "new")], keep)
        t = rate_on(ens[(a, "all16")], keep) - rate_on(ens[(b, "all16")], keep)
        flag = ""
        if name == "clean" and (a, b) == ("geom+topo", "geom"):
            flag = "   >= 0.0193: WITHIN RUN NOISE" if abs(nw - o) >= RANGE_3SCALE else (
                   "   < 0.0097: survives" if abs(nw - o) < RANGE_3SCALE / 2 else "   indeterminate")
        comp_rows.append(dict(subset=name, a=a, b=b, n=nn, old=o, new=nw, diff=nw - o, all16=t))
        print("  %-16s%-22s%6d%+11.4f%+11.4f%+12.4f%+11.4f%s"
              % (name, a + " - " + b, nn, o, nw, nw - o, t, flag))

# V2: every 8-of-16 subset. hits_for() is a Python loop over structures and would take ~45 min for
# 12,870 calls, so build padded arrays once and evaluate each subset in numpy -- then PROVE the fast
# path agrees with the verbatim scorer on the three canonical subsets before trusting it.
print("\nV2  all 8-of-16 subsets, geom+topo - geom on the residual-free 1136")
S_KEYS = sorted(scored)
NCH = max(len(out[ARMS[0]][k]) for k in S_KEYS)
NLIG = max(max(1, len(ligs_of[k])) for k in S_KEYS)
FAST = {}
for arm in ARMS:
    Cc = np.full((len(S_KEYS), NCH, 16, 3), np.nan)
    Ff = np.full((len(S_KEYS), NCH, 16), -np.inf)
    for i, k in enumerate(S_KEYS):
        for j, (cid, ps) in enumerate(out[arm][k]):
            for sd, rec in ps.items():
                Cc[i, j, sd] = rec["center"]; Ff[i, j, sd] = rec["prob_sum"]
    FAST[arm] = (Cc, Ff)
COMp = np.full((len(S_KEYS), NLIG, 3), np.nan)
for i, k in enumerate(S_KEYS):
    for j, lig in enumerate(ligs_of[k]):
        if len(lig): COMp[i, j] = np.asarray(lig).mean(axis=0)

def hits_fast(arm, seeds):
    Cc, Ff = FAST[arm]
    sl = list(seeds)
    c = np.nanmean(Cc[:, :, sl, :], axis=2)          # (K, NCH, 3)
    f = np.nanmean(np.where(np.isfinite(Ff[:, :, sl]), Ff[:, :, sl], np.nan), axis=2)
    f = np.where(np.isnan(f), -np.inf, f)
    best = np.argmax(f, axis=1)                      # (K,)
    pc = c[np.arange(len(S_KEYS)), best]             # (K, 3)
    dmin = np.nanmin(np.linalg.norm(COMp - pc[:, None, :], axis=2), axis=1)
    return (dmin < 4.0).astype(float)

CLEAN_MASK = np.array([CLEAN(k) for k in S_KEYS])
fast_rate = lambda arm, seeds: float(hits_fast(arm, seeds)[CLEAN_MASK].mean())
worst = 0.0
for arm in ARMS:
    for tag, sdset in (("old", OLD), ("new", NEW), ("all16", ALL16)):
        worst = max(worst, abs(fast_rate(arm, sdset) - rate_on(ens[(arm, tag)], CLEAN)))
print("  fast path vs the verbatim scorer, 12 checks: max |difference| %.2e" % worst)
assert worst < 1e-12, "the vectorised subset path does not match hits_for; V2 not reported"

subsets = list(combinations(range(16), 8))
vals = np.array([fast_rate("geom+topo", S) - fast_rate("geom", S) for S in subsets])
print("  %d subsets | mean %+.4f | sd %.4f | min %+.4f | max %+.4f | positive %.3f"
      % (len(vals), vals.mean(), vals.std(ddof=1), vals.min(), vals.max(), (vals > 0).mean()))
print("  disjoint halves: old %+.4f | new %+.4f | difference %+.4f"
      % (comp_rows[0]["old"], comp_rows[0]["new"], comp_rows[0]["diff"]))
print("  NOTE: subsets share trained models, so their sd UNDERSTATES true run variance.")

out = dict(phase=int(PHASE_TAG), scale=SCALE_TAG, gate1=bool(gate1), gate2=bool(gate2), gate3=bool(gate3),
           prereg_range=RANGE_3SCALE,
           per_seed_old={a: [float(x) for x in per_seed_old[a]] for a in ARMS},
           per_seed_new={a: [float(x) for x in per_seed_new[a]] for a in ARMS},
           arms=arm_rows, contrasts=comp_rows,
           subset_8of16=dict(n=len(vals), mean=float(vals.mean()), sd=float(vals.std(ddof=1)),
                             lo=float(vals.min()), hi=float(vals.max()), frac_pos=float((vals > 0).mean())),
           published=PUB)
json.dump(out, open(WORK / ("phase393_%s_variance.json" % PHASE_TAG), "w"), indent=1)
keys_sorted = sorted(scored)
json.dump(dict(structures=["%s/%s" % k for k in keys_sorted],
               ensemble={"%s|%s" % (a, t): [int(ens[(a, t)][k]) for k in keys_sorted]
                         for a in ARMS for t in ("old", "new", "all16")}),
          open(WORK / ("phase393_%s_per_structure_hits.json" % PHASE_TAG), "w"))
pd.DataFrame(comp_rows).to_csv(WORK / ("phase393_%s_contrasts.csv" % PHASE_TAG), index=False)
print("\nwrote phase393_%s_variance.json, per_structure_hits.json, contrasts.csv" % PHASE_TAG)
'''.replace("PHASE_TAG", '"%s"' % PHASE).replace("SCALE_TAG", '"%s"' % SCALE))

out = {"cells": C, "metadata": {"kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
       "language_info": {"name": "python", "version": "3.11"}}, "nbformat": 4, "nbformat_minor": 5}
D = HERE / PHASE; D.mkdir(exist_ok=True)
o = D / ("phase393_%s.ipynb" % PHASE)
o.write_text(json.dumps(out, indent=1) + "\n")

for i, c in enumerate(C):
    if c["cell_type"] == "code" and not c["source"].lstrip().startswith("!"):
        try:
            ast.parse(c["source"])
        except SyntaxError as e:
            raise SystemExit("cell %d does not compile: %s" % (i, e))
print("all code cells compile")

meta = {"id": "blackpearls1/phase393-%s-variance-%s" % (PHASE, SCALE),
        "title": "Phase393 %s Variance %s" % (PHASE, SCALE.upper()),
        "code_file": o.name, "language": "python", "kernel_type": "notebook", "is_private": True,
        "enable_gpu": True, "machine_shape": "NvidiaTeslaT4", "enable_tpu": False, "enable_internet": True,
        "dataset_sources": [], "competition_sources": [],
        "kernel_sources": SRC["kernel_sources"] + [SRC["id"]]}
(D / "kernel-metadata.json").write_text(json.dumps(meta, indent=2) + "\n")
print("wrote %s (%.1f KB, %d cells)" % (o, o.stat().st_size / 1024, len(C)))
