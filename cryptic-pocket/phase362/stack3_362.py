#!/usr/bin/env python3
"""Phase 362: run the Phase 361 extractor and the lacuna head-to-head against ANY prediction dump.

Built so the stack3 comparison is one command once the artifact is in hand. Accepts both dump
schemas seen in this repo:

  single-arm (phase286/287):  {"arm": "full", "seeds": {s: {split: {key: rec}}}}
  multi-arm  (stack3, 322x):  {"stack3": {"seeds": {s: {split: {key: rec}}}}, ...}

A record carries p (per-residue probability), c (loc-head centre), y (labels), tc (true centre), all
in the model's CA-centroid-centred frame for c/tc. Records with per-structure probabilities ("ps"
PDB siblings / "pa" AlphaFold) must be collapsed into "p" FIRST with phase321/sibavg_preds.py or
phase322/allavg_preds.py -- this script refuses them rather than silently scoring the apo-only
probability.

usage:
  python3 -I stack3_362.py --validate                       # reproduce Phase 361 from the 3 arms
  python3 -I stack3_362.py --dump <preds.pt> [--out o.json] [--retune]
"""
import argparse, json, sys, itertools
from pathlib import Path
import numpy as np

HERE = Path(__file__).resolve().parent
CP = HERE.parent
sys.path.insert(0, str(CP / "phase361")); sys.path.insert(0, str(CP / "phase359")); sys.path.insert(0, str(CP.parent / "tool"))
from extract361 import (geom, grow, finish, hits, boot, KS, DCC_T, JAC_T,
                        N_GRID, W_GRID, R_GRID, BASELINE)

SELECTED = (14.0, 10, 0.0)          # Phase 361, tuned on the arms' val split
ARMS = [("full", CP / "phase286" / "results" / "phase286_full_preds.pt"),
        ("base", CP / "phase287" / "results" / "phase287_base_preds.pt"),
        ("global_attn", CP / "phase287" / "results" / "phase287_global_attn_preds.pt")]
# Phase 361's own test numbers, for the validation gate
EXPECT = dict(loc1=0.610, dcc={1: 0.577, 3: 0.764, 5: 0.819, 10: 0.852})


def arm_containers(D, path):
    """[(name, seeds_dict)] for either schema."""
    if "seeds" in D:
        return [(str(D.get("arm", path.stem)), D["seeds"])]
    out = [(k, v["seeds"]) for k, v in D.items() if isinstance(v, dict) and "seeds" in v]
    if not out:
        raise SystemExit(f"{path}: no arm container found; top-level keys = {list(D)[:10]}")
    return out


def load_dump(paths, split):
    """{key: (p_consensus, y, loc_consensus, tc)} averaged over every arm x seed in `paths`."""
    import torch
    p_acc, c_acc, y_ref, tc_ref, prov = {}, {}, {}, {}, []
    for path in paths:
        D = torch.load(path, map_location="cpu", weights_only=False)
        for name, seeds in arm_containers(D, Path(path)):
            ss = sorted(seeds)
            prov.append(f"{Path(path).name}:{name}:{len(ss)} seeds")
            for s in ss:
                if split not in seeds[s]:
                    raise SystemExit(f"{path}:{name}:seed{s} has no '{split}' split "
                                     f"(has {[k for k in seeds[s] if isinstance(seeds[s][k], dict)]})")
                for k, rec in seeds[s][split].items():
                    if "ps" in rec or "pa" in rec:
                        raise SystemExit(
                            f"{path}: records still carry per-structure probabilities "
                            f"('ps'/'pa'). Collapse them first:\n"
                            f"  python3 phase322/allavg_preds.py {path} <out.pt>   (siblings + AFDB)\n"
                            f"  python3 phase321/sibavg_preds.py {path} <out.pt>   (siblings only)")
                    kk = (k[0].lower(), k[1])
                    p_acc.setdefault(kk, []).append(np.asarray(rec["p"], np.float64))
                    c_acc.setdefault(kk, []).append(np.asarray(rec["c"], np.float64))
                    y = np.asarray(rec["y"], np.int8)
                    if kk in y_ref: assert np.array_equal(y_ref[kk], y), f"label disagreement {kk}"
                    else: y_ref[kk] = y
                    tc_ref.setdefault(kk, np.asarray(rec["tc"], np.float64))
    n = {len(v) for v in p_acc.values()}
    if len(n) != 1:
        raise SystemExit(f"ragged ensemble: chains have {sorted(n)} members")
    print(f"  {split}: {len(p_acc)} chains x {n.pop()} models  [{'; '.join(prov)}]")
    return {k: (np.mean(np.stack(p_acc[k]), 0), y_ref[k].astype(bool),
                np.mean(np.stack(c_acc[k]), 0), tc_ref[k]) for k in p_acc}


def score(g, cfg):
    D = {k: [] for k in KS}; J = {k: [] for k in KS}
    for key, (p, ca, tc, lab, loc) in g.items():
        d, j = hits(finish(grow(p, ca, cfg[0]), p, ca, cfg[1], cfg[2], loc), tc, lab)
        for k in KS: D[k].append(d[k]); J[k].append(j[k])
    return D, J


def tune(g):
    grown = {r: {k: grow(v[0], v[1], r) for k, v in g.items()} for r in R_GRID}
    best = None
    for r, N, w in itertools.product(R_GRID, N_GRID, W_GRID):
        D = {k: [] for k in KS}; J = {k: [] for k in KS}
        for key, (p, ca, tc, lab, loc) in g.items():
            d, j = hits(finish(grown[r][key], p, ca, N, w, loc), tc, lab)
            for k in KS: D[k].append(d[k]); J[k].append(j[k])
        obj = float(np.mean([np.mean(D[1]), np.mean(D[3]), np.mean(J[1]), np.mean(J[3])]))
        if best is None or obj > best[0]: best = (obj, (r, N, w))
    return best


def run(paths, out_path, retune, validate):
    print("loading")
    test_g = geom(load_dump(paths, "test"))
    loc1 = float(np.mean([np.linalg.norm(loc - tc) <= DCC_T for _, _, tc, _, loc in test_g.values()]))
    print(f"\nloc head @1 DCC = {loc1:.3f}")

    cfg = SELECTED
    if retune:
        obj, cfg = tune(geom(load_dump(paths, "val")))
        print(f"re-tuned on this dump's own val: r={cfg[0]} N={cfg[1]} w={cfg[2]} (val obj {obj:.4f})")
    else:
        print(f"using Phase 361's config, tuned on the ARMS' val split: r={cfg[0]} N={cfg[1]} w={cfg[2]}")

    Db, Jb = score(test_g, BASELINE)
    Ds, Js = score(test_g, cfg)
    res = dict(dumps=[str(p) for p in paths], n_chains=len(test_g), loc_at1=loc1,
               config=list(cfg), retuned=bool(retune),
               dcc={k: float(np.mean(Ds[k])) for k in KS},
               jac={k: float(np.mean(Js[k])) for k in KS},
               dcc_baseline={k: float(np.mean(Db[k])) for k in KS})

    if validate:
        print("\n=== validation gate against Phase 361 ===")
        ok = abs(loc1 - EXPECT["loc1"]) < 0.02
        print(f"  loc@1 {loc1:.3f} vs {EXPECT['loc1']}  {'OK' if ok else 'MISMATCH'}")
        bad = [] if ok else ["loc1"]
        for k in KS:
            got, exp = float(np.mean(Ds[k])), EXPECT["dcc"][k]
            good = abs(got - exp) < 0.02
            print(f"  DCC@{k:<2d} {got:.3f} vs {exp}  {'OK' if good else 'MISMATCH'}")
            if not good: bad.append(f"DCC@{k}")
        if bad: raise SystemExit(f"validation FAILED: {bad}")
        print("  all gates passed -- the runner reproduces Phase 361")

    # head-to-head against lacuna surface-fusion, on whatever chains both cover
    sf_path = CP / "phase360" / "p360sf_scores.json"
    lac = {r["key"]: r for r in json.loads(sf_path.read_text())["rows"]}
    E = {c: {k: [] for k in KS} for c in ("dcc", "jac")}
    L = {c: {k: [] for k in KS} for c in ("dcc", "jac")}
    n = 0
    for i, (key, _) in enumerate(sorted(test_g.items())):
        kk = f"{key[0]}_{key[1]}"
        if kk not in lac: continue
        n += 1
    keys = [k for k in sorted(test_g) if f"{k[0]}_{k[1]}" in lac]
    for key in keys:
        p, ca, tc, lab, loc = test_g[key]
        ds, js = hits(finish(grow(p, ca, cfg[0]), p, ca, cfg[1], cfg[2], loc), tc, lab)
        kk = f"{key[0]}_{key[1]}"
        for k in KS:
            E["dcc"][k].append(ds[k]); E["jac"][k].append(js[k])
            L["dcc"][k].append(bool(lac[kk]["lac_dcc"][str(k)]))
            L["jac"][k].append(bool(lac[kk]["lac_jac"][str(k)]))
    print(f"\n=== vs lacuna surface-fusion, paired on {len(keys)} chains "
          f"({len(test_g) - len(keys)} test chains have no lacuna report) ===")
    rng = np.random.default_rng(362)
    for crit, lbl in (("dcc", f"DCC <= {DCC_T:g} A"), ("jac", f"Jaccard >= {JAC_T}")):
        print(f"\n  {lbl}")
        print("   k  lacuna   ours    ours - lacuna")
        blk = {}
        for k in KS:
            d, ci = boot(E[crit][k], L[crit][k], rng)
            star = "*" if (ci[0] > 0 or ci[1] < 0) else " "
            blk[k] = dict(lacuna=float(np.mean(L[crit][k])), ours=float(np.mean(E[crit][k])),
                          diff=d, ci=list(ci), significant=bool(ci[0] > 0 or ci[1] < 0))
            print(f"  {k:2d}   {np.mean(L[crit][k]):.3f}  {np.mean(E[crit][k]):.3f}   "
                  f"{d:+.3f} [{ci[0]:+.3f}, {ci[1]:+.3f}] {star}")
        res[f"vs_lacuna_{crit}"] = blk
    res["n_paired"] = len(keys)
    if out_path:
        json.dump(res, open(out_path, "w"), indent=1)
        print(f"\nwrote {out_path}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dump", action="append", default=[])
    ap.add_argument("--out")
    ap.add_argument("--retune", action="store_true",
                    help="re-tune extraction on this dump's own val split instead of reusing Phase 361's")
    ap.add_argument("--validate", action="store_true",
                    help="run on the 3 on-disk arms and assert Phase 361's numbers")
    a = ap.parse_args()
    if a.validate and not a.dump:
        run([p for _, p in ARMS], a.out, False, True)
    elif a.dump:
        run([Path(p) for p in a.dump], a.out, a.retune, a.validate)
    else:
        ap.error("give --dump or --validate")


if __name__ == "__main__":
    main()
