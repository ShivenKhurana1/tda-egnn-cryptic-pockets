#!/usr/bin/env python3
"""Phase 419: the learned cavity scorer pre-registered in prereg419.md.

Five arms over the same geometric cavity sets (cavity416.py, imported unchanged):
  G0  summed residue probability          -- the reproduction baseline (by_stack, lifted from sweep416.py)
  G1  the cavity's own nsph               -- the generator's published score, never used to rank
  G2  learned listwise, GEOMETRY only
  G3  learned listwise, geometry + Phase 382's 27 probability scalars (lifted verbatim)
  G4  learned listwise, message passing over the cavity's ALPHA SPHERES + geometric globals

Nothing published is rewritten. The per-residue probabilities are the published 8-seed ones.

usage: scorer419.py <records.pkl> <sphere_cache.pkl> <out.json>
"""
import json, re, sys, time, pickle
from math import comb
from pathlib import Path
import numpy as np
import torch
import torch.nn as nn
from sklearn.model_selection import GroupKFold

CP = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(CP / "phase327")); sys.path.insert(0, str(CP / "phase377"))
sys.path.insert(0, str(CP / "phase416"))
from pockets327 import pockets, judge, G                                   # noqa: E402
from homflags import load_flags, make_lookup, describe                     # noqa: E402
from cavity416 import spheres, cluster, cavities, random_pockets           # noqa: E402

CUT, FOLDS, EPOCHS = 8.0, 5, 20
SEEDS = (0, 1)
DEPTHS = (1, 3)
ADOPTED = ("grow", 30, 12.0, 3)
CELLS = {"b55_l3_m9_s4": (55, 3.0, 9, 4), "b55_l3_m10_s4": (55, 3.0, 10, 4)}
PRIMARY = "b55_l3_m9_s4"            # the budget-matched cell (27 residues vs the adopted 26.698684)
# G4's budget, set by measurement, not guesswork. The dense [P,S,S,H] message tensor makes the
# pre-registered cap=64, h=64, 20 epochs, 2 seeds grid cost 2.60 s per chain-step -- 176 hours for the two
# cells. Measured alternatives (34 cavities/chain, 2 threads, per chain-step and for the whole grid):
#     cap 64 h 64 ep 20 x2 seeds  2603.8 ms   175.9 h
#     cap 32 h 64 ep 20 x2 seeds   629.4 ms    42.5 h
#     cap 24 h 48 ep 12 x1 seed     77.0 ms     1.56 h
#     cap 24 h 32 ep 12 x1 seed     45.3 ms     0.92 h   <- chosen
#     cap 16 h 32 ep 12 x1 seed     23.3 ms     0.47 h
# Recorded, not hidden, as Phase 410 recorded dropping K=240 after its own timing probe. The cap sits above
# the median cavity (10 spheres) and truncates the top decile (p90 31); the discarded spheres still reach the
# head through the geometric globals, which carry nsph and the radius and buriedness statistics in full.
SPH_CAP = 24                        # G4: the most buried spheres kept per cavity (median 10, p90 31)
H_G4, EPOCHS_G4, SEEDS_G4 = 32, 12, (0,)
RAND_SEEDS = (4190, 4191, 4192, 4193, 4194)
torch.set_num_threads(4)

# ---------------------------------------------------------------- lifted verbatim, so it cannot drift
def _lift(path, head, tail):
    s = (CP / path).read_text(encoding="utf-8")
    i = s.index(head)
    return s[i:s.index(tail, i)]

_ns = {"np": np, "comb": comb}
exec(compile(_lift("phase416/sweep416.py", "def by_stack(", "def by_oracle("),
             "sweep416.py::by_stack", "exec"), _ns)                        # noqa: S102
exec(compile("CUT = 8.0\nDEPTHS = (1, 3)\n"
             + _lift("phase416/sweep416.py", "def measure(", "\n\n# ----"),
             "sweep416.py::measure", "exec"), _ns)                         # noqa: S102
exec(compile(_lift("phase417/paired417.py", "def mcnemar(", "\n\nOUT = {"),
             "paired417.py::mcnemar", "exec"), _ns)                        # noqa: S102
by_stack, measure, mcnemar = _ns["by_stack"], _ns["measure"], _ns["mcnemar"]

_src = (CP / "phase382" / "scorer382.py").read_text(encoding="utf-8")
_m = re.search(r"\nFEATS = \(.*?\n\ndef features\(p, cen, pk\):.*?\n    return X\n", _src, re.S)
assert _m, "could not locate Phase 382's FEATS + features() block"
_ns2 = {"np": np}
exec(compile(_m.group(0), "scorer382.py::features", "exec"), _ns2)         # noqa: S102
FEATS, pfeatures = _ns2["FEATS"], _ns2["features"]
assert len(FEATS) == 27, "expected Phase 382's 27 scalars, got %d" % len(FEATS)
print("lifted by_stack + measure (sweep416), mcnemar (paired417), %d probability scalars (scorer382)"
      % len(FEATS), flush=True)

# ---------------------------------------------------------------- populations
HOM = load_flags(); describe(HOM)
LK = {"benchmark set": make_lookup(HOM["csb_leak"], label="csb_leak", verbose=False),
      "CryptoBench test": make_lookup(HOM["cbtest_leak"], label="cbtest_leak", verbose=False)}
_clean = lambda r: not LK[r["source"]](r["key"])                           # noqa: E731
POP = {"cv": G["cv"], "strict114": G["strict"],
       "clean37": [r for r in G["strict"] if _clean(r)], "testother166": G["test other"]}
print("populations " + " | ".join("%s %d" % (k, len(v)) for k, v in POP.items()), flush=True)

GEO = ("nsph", "log_nsph", "rad_mean", "rad_max", "rad_min", "rad_std", "bury_mean", "bury_max",
       "cav_rg", "cav_vol", "depth_norm", "atoms8", "rank_nsph", "n_cav", "chain_len")


# ---------------------------------------------------------------- cavities, with their spheres kept
def build(r, cfg, sph):
    """Cavities for one chain, each carrying the spheres it was built from. idx matches cavity416."""
    bury, link, m, minsph = cfg
    c, rad, nb = sph
    sel = nb >= bury
    cs, rs, ns = c[sel], rad[sel], nb[sel]
    groups = cluster(c, nb, bury, link, minsph)
    cen = r["cen"]
    out = []
    for g in groups:
        ctr = g.mean(0)
        idx = np.argsort(np.linalg.norm(cen - ctr, axis=1), kind="stable")[:m]
        # recover this cluster's spheres by exact coordinate match against the filtered set
        d = np.linalg.norm(cs[:, None, :] - g[None, :, :], axis=2)
        mine = np.where((d < 1e-9).any(1))[0]
        out.append(dict(idx=idx, nsph=len(g), score=float(len(g)),
                        centre=cen[idx].mean(0), cavity_centre=ctr,
                        sph_c=cs[mine], sph_r=rs[mine], sph_b=ns[mine].astype(float)))
    out.sort(key=lambda q: -q["score"])
    return out


def geo_feats(r, pk, A):
    """Per-cavity geometric features. Reads coordinates and spheres only -- no probability, no y."""
    cen = r["cen"]
    gcen = cen.mean(0)
    rg = float(np.sqrt(((cen - gcen) ** 2).sum(1).mean())) or 1.0
    sums = np.array([q["nsph"] for q in pk], float)
    ordn = np.argsort(-sums, kind="stable")
    rnk = np.empty(len(pk), int); rnk[ordn] = np.arange(len(pk))
    from scipy.spatial import cKDTree
    tree = cKDTree(A)
    X = np.zeros((len(pk), len(GEO)), np.float32)
    for i, q in enumerate(pk):
        sr, sb, sc = q["sph_r"], q["sph_b"], q["sph_c"]
        ctr = q["cavity_centre"]
        X[i] = [q["nsph"], np.log1p(q["nsph"]),
                sr.mean() if len(sr) else 0.0, sr.max() if len(sr) else 0.0,
                sr.min() if len(sr) else 0.0, sr.std() if len(sr) else 0.0,
                sb.mean() if len(sb) else 0.0, sb.max() if len(sb) else 0.0,
                float(np.sqrt(((sc - ctr) ** 2).sum(1).mean())) if len(sc) > 1 else 0.0,
                float((4.0 / 3.0 * np.pi * sr ** 3).sum()) if len(sr) else 0.0,
                float(np.linalg.norm(ctr - gcen)) / rg,
                float(tree.query_ball_point(ctr, 8.0, return_length=True)),
                rnk[i], len(pk), len(cen)]
    return X


class SphereNet(nn.Module):
    """G4: three E(3)-invariant message-passing layers over a cavity's alpha spheres, then mean+max."""

    def __init__(self, din=3, dg=len(GEO), h=H_G4):
        super().__init__()
        self.inp = nn.Sequential(nn.Linear(din, h), nn.SiLU())
        self.msg = nn.ModuleList([nn.Sequential(nn.Linear(2 * h + 2, h), nn.SiLU(), nn.Linear(h, h))
                                  for _ in range(3)])
        self.upd = nn.ModuleList([nn.Sequential(nn.Linear(2 * h, h), nn.SiLU(), nn.Linear(h, h))
                                  for _ in range(3)])
        self.head = nn.Sequential(nn.Linear(2 * h + dg, h), nn.SiLU(), nn.Linear(h, 1))

    def forward(self, f, c, m, gl):
        d = torch.cdist(c, c)
        pair = m[:, :, None] * m[:, None, :]
        adj = (d <= 8.0).float() * pair
        adj = adj * (1.0 - torch.eye(f.shape[1])[None])
        e = torch.stack([d / 8.0, torch.exp(-d / 4.0)], -1)
        x = self.inp(f) * m[:, :, None]
        for mp, up in zip(self.msg, self.upd):
            P, S, H = x.shape
            xi = x[:, :, None, :].expand(P, S, S, H)
            xj = x[:, None, :, :].expand(P, S, S, H)
            mm = mp(torch.cat([xi, xj, e], -1)) * adj[:, :, :, None]
            agg = mm.sum(2) / adj.sum(2, keepdim=True).clamp(min=1.0)
            x = (x + up(torch.cat([x, agg], -1))) * m[:, :, None]
        cnt = m.sum(1, keepdim=True).clamp(min=1.0)
        mean = x.sum(1) / cnt
        mx = (x + (m[:, :, None] - 1.0) * 1e4).max(1).values
        return self.head(torch.cat([mean, mx, gl], -1)).squeeze(-1)


class ScalarNet(nn.Module):
    def __init__(self, din, h=64):
        super().__init__()
        self.f = nn.Sequential(nn.Linear(din, h), nn.SiLU(), nn.Linear(h, h), nn.SiLU(),
                               nn.Linear(h, 1))

    def forward(self, x):
        return self.f(x).squeeze(-1)


def listwise(scores, hit):
    t = torch.as_tensor(hit, dtype=torch.float32)
    if t.sum() == 0:
        return None
    return -(torch.log_softmax(scores, 0) * (t / t.sum())).sum()


def sphere_tensors(pk, cap=SPH_CAP):
    """A chain's cavities as padded sphere tensors: [P,S,3] features, [P,S,3] coords, [P,S] mask."""
    keep = []
    for q in pk:
        o = np.argsort(-q["sph_b"], kind="stable")[:cap]
        keep.append((q["sph_c"][o], q["sph_r"][o], q["sph_b"][o], q["cavity_centre"]))
    S = max(max(len(a) for a, _, _, _ in keep), 1)
    P = len(keep)
    F = np.zeros((P, S, 3), np.float32); C = np.zeros((P, S, 3), np.float32)
    M = np.zeros((P, S), np.float32)
    for i, (c, rr, bb, ctr) in enumerate(keep):
        n = len(c)
        if n:
            F[i, :n] = np.stack([rr, bb / 100.0, np.linalg.norm(c - ctr, axis=1)], 1)
            C[i, :n] = c; M[i, :n] = 1.0
    return F, C, M


# ================================================================ driver
t00 = time.time()
RECS = pickle.load(open(sys.argv[1], "rb"))
RECS = RECS if isinstance(RECS, list) else list(RECS.values())
CACHE_PATH = Path(sys.argv[2])
OUTPATH = Path(sys.argv[3])

# ---- spheres with radii (Phase 416's cache omits the radii, so it cannot be reused)
if CACHE_PATH.exists():
    SPH = pickle.load(open(CACHE_PATH, "rb"))
    print("sphere cache loaded: %d chains" % len(SPH), flush=True)
else:
    SPH, t0 = {}, time.time()
    for i, r in enumerate(RECS):
        c, rad, nb, _A = spheres(r)
        SPH[r["key"]] = (c.astype(np.float32), rad.astype(np.float32), nb.astype(np.int64))
        if (i + 1) % 250 == 0:
            print("  spheres %d/%d  %.0fs" % (i + 1, len(RECS), time.time() - t0), flush=True)
    pickle.dump(SPH, open(CACHE_PATH, "wb"), protocol=4)
    print("spheres built for %d chains in %.0fs" % (len(SPH), time.time() - t0), flush=True)
ATOMS = {r["key"]: np.vstack([np.asarray(a, np.float64) for a in r["per"]]) for r in RECS}

OUT = {"config": dict(cells={k: list(v) for k, v in CELLS.items()}, primary=PRIMARY, cut=CUT,
                      folds=FOLDS, epochs=EPOCHS, seeds=list(SEEDS), sph_cap=SPH_CAP,
                      g4=dict(h=H_G4, epochs=EPOCHS_G4, seeds=list(SEEDS_G4)),
                      geo=list(GEO), n_prob_scalars=len(FEATS), adopted=list(ADOPTED)),
       "n": {k: len(v) for k, v in POP.items()}, "gates": {}, "arms": {}, "paired": {}}

# ---- cavities + features for every population and cell
print("\nbuilding cavities", flush=True)
DATA = {}
for cell, cfg in CELLS.items():
    DATA[cell] = {}
    for nm, rows in POP.items():
        t0 = time.time(); ent = []
        for r in rows:
            pk = build(r, cfg, SPH[r["key"]])
            ent.append(dict(r=r, pk=pk,
                            X=geo_feats(r, pk, ATOMS[r["key"]]) if pk else np.zeros((0, len(GEO)), np.float32),
                            P=pfeatures(r["p"], r["cen"], pk) if pk else np.zeros((0, len(FEATS)), np.float32),
                            J=judge(r, pk)))
        DATA[cell][nm] = ent
        print("  %-14s %-13s %4d chains, %.1f cavities/chain, %.0fs"
              % (cell, nm, len(ent), np.mean([len(e["pk"]) for e in ent]), time.time() - t0), flush=True)

# ================================================================ gates
fails = []

# GATE C -- every cavity has exactly m residues
bad = sum(1 for cell, cfg in CELLS.items() for nm in POP for e in DATA[cell][nm]
          for q in e["pk"] if len(q["idx"]) != min(cfg[2], len(e["r"]["cen"])))
if bad:
    fails.append("GATE C: %d cavities do not have m residues" % bad)
print("GATE C %s -- every cavity has exactly m residues" % ("PASSED" if not bad else "FAILED"), flush=True)

# GATE C2 -- build() reproduces cavity416.cavities() exactly
mis = 0
for cell, cfg in CELLS.items():
    for e in DATA[cell]["cv"][:120]:
        ref = cavities(e["r"], cfg[0], cfg[1], cfg[2], cfg[3],
                       cache=(SPH[e["r"]["key"]][0], SPH[e["r"]["key"]][2]))
        if len(ref) != len(e["pk"]) or any(not np.array_equal(a["idx"], b["idx"])
                                           for a, b in zip(ref, e["pk"])):
            mis += 1
if mis:
    fails.append("GATE C2: build() differs from cavity416.cavities() on %d chains" % mis)
print("GATE C2 %s -- build() reproduces cavity416.cavities() on 240 chain-cells"
      % ("PASSED" if not mis else "FAILED"), flush=True)

# GATE A -- G0 and G1 reproduce Phase 416's stored geometry figures. Phase 416 swept THREE rankers over the
# cavities (geom|stack, geom|nsph, geom|oracle), so the nsph ranking is a reproduction target here, not a new
# measurement; prereg419.md section 0 said otherwise and is amended.
P416 = json.loads((CP / "phase416" / "out" / "phase416_cavity.json").read_text())["sweep"]
RANKER = {"G0": ("stack", lambda e: np.array([float(e["r"]["p"][q["idx"]].sum()) for q in e["pk"]])),
          "G1": ("nsph", lambda e: np.array([float(q["nsph"]) for q in e["pk"]]))}
failA, nA = [], 0
for arm, (tag, fn) in RANKER.items():
    for nm in POP:
        k = "%s|b55_l3_m10_s4|geom|%s" % (nm, tag)
        if k not in P416:
            failA.append("stored key missing: " + k); continue
        ref = P416[k]
        JS = [[e["J"][i] for i in np.argsort(-fn(e), kind="stable")]
              for e in DATA["b55_l3_m10_s4"][nm]]
        got = measure(JS)
        for f in ("s3", "s1", "prec3", "size3", "shown3", "reach"):
            nA += 1
            if abs(got[f] - ref[f]) > 1e-12:
                failA.append("%s %s %s %.13f vs stored %.13f" % (arm, nm, f, got[f], ref[f]))
assert nA == 48, "GATE A compared %d cells, expected 48 -- a silent no-op would otherwise pass" % nA
if failA:
    fails.append("GATE A: " + "; ".join(failA[:4]))
print("GATE A %s -- G0 and G1 against Phase 416's stored geom|stack and geom|nsph, %d cells"
      % ("PASSED" if not failA else "FAILED", nA), flush=True)
# the ranking ceiling on this cavity family, recorded with Phase 415's caveat: oracle@3 equals pool reach and
# pool reach rises with candidate count, so it bounds a ranker but is not trustworthy "headroom"
OUT["oracle"] = {nm: {k: P416["%s|b55_l3_m10_s4|geom|oracle" % nm][k]
                      for k in ("s1", "s3", "prec3", "reach", "n_pockets")} for nm in POP}
OUT["stored_geom"] = {nm: {t: {k: P416["%s|b55_l3_m10_s4|geom|%s" % (nm, t)][k] for k in ("s3", "prec3")}
                           for t in ("stack", "nsph", "oracle")} for nm in POP}

# GATE B -- the geometry-only arms never see a probability
nb_fail = 0
for e in DATA[PRIMARY]["cv"][:150]:
    r2 = dict(e["r"]); r2["p"] = e["r"]["p"][::-1].copy()
    pk2 = build(r2, CELLS[PRIMARY], SPH[r2["key"]])
    X2 = geo_feats(r2, pk2, ATOMS[r2["key"]])
    if not np.array_equal(X2, e["X"]) or [q["nsph"] for q in pk2] != [q["nsph"] for q in e["pk"]]:
        nb_fail += 1
if nb_fail:
    fails.append("GATE B: geometric features changed on %d chains under reversed probabilities" % nb_fail)
print("GATE B %s -- geometric features and nsph bit-identical under reversed probabilities, 150 chains"
      % ("PASSED" if not nb_fail else "FAILED"), flush=True)

# GATE E -- no feature is a function of y
ny_fail = 0
rng0 = np.random.RandomState(419)
for e in DATA[PRIMARY]["cv"][:150]:
    r2 = dict(e["r"]); y2 = e["r"]["y"].copy(); rng0.shuffle(y2); r2["y"] = y2
    pk2 = build(r2, CELLS[PRIMARY], SPH[r2["key"]])
    X2 = geo_feats(r2, pk2, ATOMS[r2["key"]])
    P2 = pfeatures(r2["p"], r2["cen"], pk2)
    if not (np.array_equal(X2, e["X"]) and np.array_equal(P2, e["P"])):
        ny_fail += 1
if ny_fail:
    fails.append("GATE E: features changed on %d chains under permuted y" % ny_fail)
print("GATE E %s -- geometric and probability features unchanged under permuted y, 150 chains"
      % ("PASSED" if not ny_fail else "FAILED"), flush=True)


# ================================================================ training
def feat_of(e, kind):
    """float32 always: Phase 382's lifted features() returns float64, so a bare concatenate with the
    float32 geometry gives float64 and torch refuses it against float32 weights."""
    if kind == "G3":
        X = np.concatenate([e["X"], e["P"]], 1) if len(e["pk"]) else \
            np.zeros((0, len(GEO) + len(FEATS)))
    else:
        X = e["X"]                                  # G2, and G4's globals; G4's spheres go in separately
    return np.ascontiguousarray(X, dtype=np.float32)


def train_arm(cell, kind):
    """5-fold GroupKFold on the CV 760, seeds averaged. Returns out-of-fold CV scores and, for the
    other populations, the fold ensemble's scores. The cryptic instruments are never fit on."""
    cv = DATA[cell]["cv"]
    hits = [[bool(j["dcc"] <= CUT) for j in e["J"]] for e in cv]
    groups = np.arange(len(cv))
    gk = GroupKFold(n_splits=FOLDS)
    EP = EPOCHS_G4 if kind == "G4" else EPOCHS      # see the measured timing table at the top
    SD = SEEDS_G4 if kind == "G4" else SEEDS
    oof = [None] * len(cv)
    ext = {nm: [np.zeros(len(e["pk"]), np.float64) for e in DATA[cell][nm]]
           for nm in POP if nm != "cv"}
    nmod = 0
    for tr, va in gk.split(np.zeros(len(cv)), groups=groups):
        Ftr = np.concatenate([feat_of(cv[i], kind) for i in tr if len(cv[i]["pk"])], 0)
        mu, sd = Ftr.mean(0), Ftr.std(0)
        sd[sd < 1e-8] = 1.0
        per_seed_va = [np.zeros(len(cv[i]["pk"])) for i in va]
        per_seed_ext = {nm: [np.zeros(len(e["pk"])) for e in DATA[cell][nm]]
                        for nm in POP if nm != "cv"}
        for seed in SD:
            torch.manual_seed(seed); rng = np.random.RandomState(1000 * seed + nmod)
            net = (SphereNet() if kind == "G4" else
                   ScalarNet(len(GEO) + (len(FEATS) if kind == "G3" else 0)))
            opt = torch.optim.AdamW(net.parameters(), lr=2e-3, weight_decay=1e-4)
            use = [i for i in tr if len(cv[i]["pk"]) and any(hits[i])]
            for ep in range(EP):
                rng.shuffle(use)
                net.train()
                for i in use:
                    e = cv[i]
                    gl = torch.as_tensor((feat_of(e, kind) - mu) / sd)
                    if kind == "G4":
                        f, c, m = sphere_tensors(e["pk"])
                        s = net(torch.as_tensor(f), torch.as_tensor(c), torch.as_tensor(m), gl)
                    else:
                        s = net(gl)
                    L = listwise(s, hits[i])
                    if L is None:
                        continue
                    opt.zero_grad(); L.backward(); opt.step()
            net.eval()
            with torch.no_grad():
                for k, i in enumerate(va):
                    e = cv[i]
                    if not len(e["pk"]):
                        continue
                    gl = torch.as_tensor((feat_of(e, kind) - mu) / sd)
                    s = net(*(list(map(torch.as_tensor, sphere_tensors(e["pk"]))) + [gl])) \
                        if kind == "G4" else net(gl)
                    per_seed_va[k] += s.numpy() / len(SD)
                for nm in ext:
                    for k, e in enumerate(DATA[cell][nm]):
                        if not len(e["pk"]):
                            continue
                        gl = torch.as_tensor((feat_of(e, kind) - mu) / sd)
                        s = net(*(list(map(torch.as_tensor, sphere_tensors(e["pk"]))) + [gl])) \
                            if kind == "G4" else net(gl)
                        per_seed_ext[nm][k] += s.numpy() / len(SD)
            del net, opt
        for k, i in enumerate(va):
            oof[i] = per_seed_va[k]
        for nm in ext:
            for k in range(len(ext[nm])):
                ext[nm][k] += per_seed_ext[nm][k] / FOLDS
        nmod += 1
    assert all(o is not None for o in oof), "GATE D: an out-of-fold prediction is missing"
    return oof, ext


def judged(e, order):
    """Re-judge one chain's cavities in a given order, reusing the stored per-cavity judgements."""
    return [e["J"][i] for i in order]


def arm_scores(cell, kind):
    """Per-chain score vectors for every population, for one arm."""
    if kind == "G0":
        return {nm: [np.array([float(e["r"]["p"][q["idx"]].sum()) for q in e["pk"]])
                     for e in DATA[cell][nm]] for nm in POP}
    if kind == "G1":
        return {nm: [np.array([float(q["nsph"]) for q in e["pk"]]) for e in DATA[cell][nm]]
                for nm in POP}
    oof, ext = train_arm(cell, kind)
    s = {"cv": [np.asarray(o, float) for o in oof]}
    s.update({nm: [np.asarray(v, float) for v in ext[nm]] for nm in ext})
    return s


def evaluate(cell, sc):
    """measure() over cavities ordered by the arm's scores, for every population."""
    out = {}
    for nm in POP:
        JS = []
        for e, v in zip(DATA[cell][nm], sc[nm]):
            order = np.argsort(-np.asarray(v), kind="stable")
            JS.append(judged(e, order))
        out[nm] = measure(JS)
    return out


def hit3(cell, sc, nm):
    """Per-chain boolean: a hit among the three best-scoring cavities."""
    out = []
    for e, v in zip(DATA[cell][nm], sc[nm]):
        order = np.argsort(-np.asarray(v), kind="stable")[:3]
        out.append(any(e["J"][i]["dcc"] <= CUT for i in order))
    return out


# ================================================================ reference, guard, control
PUB = {"cv": 0.6947368421052632, "strict114": 0.6929824561404,
       "clean37": 0.6216216216216216, "testother166": 0.7771084337349398}
REF = {}
for nm, rows in POP.items():
    REF[nm] = measure([judge(r, pockets(r["p"], r["cen"], *ADOPTED)) for r in rows])
    if abs(REF[nm]["s3"] - PUB[nm]) > 1e-12:
        fails.append("GATE A2: %s reference s3 %.13f vs published %.13f" % (nm, REF[nm]["s3"], PUB[nm]))
print("GATE A2 %s -- the adopted configuration against the four published figures"
      % ("PASSED" if not any(f.startswith("GATE A2") for f in fails) else "FAILED"), flush=True)
P408 = json.loads((CP / "phase408" / "out" / "phase408_coverage.json").read_text())
P408KEY = {"cv": "cv760", "strict114": "strict114", "clean37": "clean37", "testother166": "testother166"}
THR = {nm: float(P408["d1"][P408KEY[nm]][0]["guard_prec_threshold"]) for nm in POP}
OUT["reference"] = {nm: {k: REF[nm][k] for k in ("s1", "s3", "prec3", "size3", "shown3", "reach", "n_pockets")}
                    for nm in POP}
OUT["guard_threshold"] = THR
print("reference  " + " | ".join("%s s3 %.4f shown3 %.2f" % (nm, REF[nm]["s3"], REF[nm]["shown3"])
                                 for nm in POP), flush=True)

# GATE F -- a count- and size-matched random control on the primary cell (Phase 415's lesson)
rc = []
for sd in RAND_SEEDS:
    rng = np.random.RandomState(sd); JS = []
    for e in DATA[PRIMARY]["cv"]:
        pk = random_pockets(e["r"]["cen"], len(e["pk"]), CELLS[PRIMARY][2], rng)
        J = judge(e["r"], by_stack(pk, e["r"]))
        JS.append(J)
    rc.append(measure(JS))
cnt_ok = all(len(random_pockets(e["r"]["cen"], len(e["pk"]), CELLS[PRIMARY][2],
                                np.random.RandomState(0))) == min(len(e["pk"]), len(e["r"]["cen"]))
             for e in DATA[PRIMARY]["cv"][:200])
if not cnt_ok:
    fails.append("GATE F: the random control does not match the cavity count")
print("GATE F %s -- random control matched on count and size; s3 %s"
      % ("PASSED" if cnt_ok else "FAILED", " ".join("%.4f" % x["s3"] for x in rc)), flush=True)
OUT["random_control"] = {"seeds": list(RAND_SEEDS), "s3": [x["s3"] for x in rc],
                         "mean_s3": float(np.mean([x["s3"] for x in rc]))}

print("\nGATES " + ("ALL PASSED" if not fails else "FAILED"), flush=True)
for f in fails:
    print("  " + f, flush=True)

# ================================================================ the arms
ARMS = ("G0", "G1", "G2", "G3", "G4")
SC = {}
print("\n%-14s %-4s %8s %8s %8s %8s %8s %8s %7s"
      % ("cell", "arm", "cv_s3", "cv_s1", "strict", "clean37", "other", "prec3", "shown3"), flush=True)
for cell in CELLS:
    for kind in ARMS:
        t0 = time.time()
        sc = arm_scores(cell, kind)
        SC[(cell, kind)] = sc
        ev = evaluate(cell, sc)
        OUT["arms"]["%s|%s" % (cell, kind)] = {
            nm: {k: ev[nm][k] for k in ("s1", "s3", "prec3", "size3", "shown3", "reach", "n_pockets")}
            for nm in POP}
        OUT["arms"]["%s|%s" % (cell, kind)]["seconds"] = time.time() - t0
        print("%-14s %-4s %8.4f %8.4f %8.4f %8.4f %8.4f %8.4f %7.2f   [%.0fs]"
              % (cell, kind, ev["cv"]["s3"], ev["cv"]["s1"], ev["strict114"]["s3"],
                 ev["clean37"]["s3"], ev["testother166"]["s3"], ev["cv"]["prec3"],
                 ev["cv"]["shown3"], time.time() - t0), flush=True)

# ================================================================ paired tests
print("\npaired, exact two-sided McNemar", flush=True)
for cell in CELLS:
    base_g0 = {nm: hit3(cell, SC[(cell, "G0")], nm) for nm in POP}
    base_ad = {nm: [any(j["dcc"] <= CUT for j in judge(r, pockets(r["p"], r["cen"], *ADOPTED))[:3])
                    for r in POP[nm]] for nm in POP}
    for kind in ARMS:
        h = {nm: hit3(cell, SC[(cell, kind)], nm) for nm in POP}
        for ref_name, ref in (("vs_G0", base_g0), ("vs_adopted", base_ad)):
            key = "%s|%s|%s" % (cell, kind, ref_name)
            OUT["paired"][key] = {nm: mcnemar(ref[nm], h[nm]) for nm in POP}
        m = OUT["paired"]["%s|%s|vs_adopted" % (cell, kind)]["cv"]
        print("  %-14s %-4s vs adopted: +%d/-%d  p=%.4f" % (cell, kind, m["gained"], m["lost"], m["p"]),
              flush=True)

# ================================================================ the decision rule
best, verdict = None, {}
for cell in CELLS:
    for kind in ARMS:
        a = OUT["arms"]["%s|%s" % (cell, kind)]
        m = OUT["paired"]["%s|%s|vs_adopted" % (cell, kind)]["cv"]
        cond = dict(
            margin=bool(a["cv"]["s3"] - PUB["cv"] >= 0.02),
            paired=bool(m["p"] < 0.05 and m["gained"] > m["lost"]),
            guard=bool(a["cv"]["size3"] <= 25.0 and a["cv"]["prec3"] >= THR["cv"]),
            cryptic=bool(all(a[nm]["s3"] >= PUB[nm] for nm in ("strict114", "clean37", "testother166"))))
        cond["adoptable"] = all(cond.values())
        verdict["%s|%s" % (cell, kind)] = cond
        if cond["adoptable"]:
            best = "%s|%s" % (cell, kind)
OUT["decision"] = {"conditions": verdict, "adoptable": best,
                   "rule": "prereg419.md section 3: margin >= +0.02 AND paired p < 0.05 AND both guard "
                           "limbs AND no cryptic instrument down -- all four required"}
OUT["gates"] = {"failures": fails, "all_passed": not fails}

print("\nDECISION (prereg419.md section 3): %s" % (best or "nothing adoptable -- NULL"), flush=True)
for k, c in verdict.items():
    if c["margin"] or c["paired"]:
        print("   %-22s margin %s paired %s guard %s cryptic %s"
              % (k, c["margin"], c["paired"], c["guard"], c["cryptic"]), flush=True)

OUTPATH.parent.mkdir(parents=True, exist_ok=True)
OUTPATH.write_text(json.dumps(OUT, indent=1, sort_keys=True, default=float))
print("\nwrote %s  [%.1f min total]" % (OUTPATH, (time.time() - t00) / 60), flush=True)
