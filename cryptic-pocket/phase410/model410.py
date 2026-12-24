#!/usr/bin/env python3
"""Phase 410: the structural pocket ranker pre-registered in prereg410.md.

Three arms, so that representation and objective are separable:
  A  Phase 382's 27 scalars + per-pocket classification   (logreg / HGB, its code, lifted verbatim)
  B  Phase 382's 27 scalars + listwise softmax
  C  a geometric set of the pocket's residues + listwise softmax

No EGNN is retrained and no external tool is run: the per-residue probabilities are the published
8-seed ones, and the Phase 327 grouping code is imported verbatim.

usage: model410.py <records.pkl> <out.json>
"""
import json, re, sys, time
from pathlib import Path
import numpy as np
import torch
import torch.nn as nn
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.model_selection import GroupKFold

CP = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(CP / "phase327")); sys.path.insert(0, str(CP / "phase377"))
from pockets327 import pockets, judge, G                                  # noqa: E402
from homflags import load_flags, make_lookup, describe                    # noqa: E402

CUT, FOLDS = 8.0, 5
SEEDS_PRIMARY, SEEDS_OTHER, EPOCHS = (0, 1), (0,), 20   # two seeds where the headroom is;
# K=240 was dropped from the grid after a timing probe: ~7 CPU-hours for a geometry whose headroom
# (+0.1908 CV) and guard verdict (precision limb fails) are the same as K=120's. Recorded, not hidden.
GEOMS = {"grow_K30_d12_m3": ("grow", 30, 12.0, 3),
         "grow_K120_d12_m3": ("grow", 120, 12.0, 3)}
PRIMARY = "grow_K120_d12_m3"
DEPTHS = (1, 3)
torch.set_num_threads(4)

# ---------------------------------------------------------------- Phase 382's features, lifted verbatim
_src = (CP / "phase382" / "scorer382.py").read_text(encoding="utf-8")
_m = re.search(r"\nFEATS = \(.*?\n\ndef features\(p, cen, pk\):.*?\n    return X\n", _src, re.S)
assert _m, "could not locate Phase 382's FEATS + features() block"
_blk = _m.group(0)
assert _blk.count("def features(") == 1 and "y" not in re.findall(r"\bdef features\(([^)]*)\)", _blk)[0]
_ns = {"np": np}
exec(compile(_blk, "scorer382.py:features", "exec"), _ns)                 # noqa: S102
FEATS, features = _ns["FEATS"], _ns["features"]
assert len(FEATS) == 27, "expected Phase 382's 27 features, got %d" % len(FEATS)
print("lifted Phase 382 features verbatim: %d scalars" % len(FEATS), flush=True)

# ---------------------------------------------------------------- populations
HOM = load_flags(); describe(HOM)
LK = {"benchmark set": make_lookup(HOM["csb_leak"], label="csb_leak", verbose=False),
      "CryptoBench test": make_lookup(HOM["cbtest_leak"], label="cbtest_leak", verbose=False)}
clean = lambda r: not LK[r["source"]](r["key"])                           # noqa: E731
POP = {"cv": G["cv"], "strict114": G["strict"], "strict_clean": [r for r in G["strict"] if clean(r)],
       "testother166": G["test other"]}
print("populations " + " | ".join("%s %d" % (k, len(v)) for k, v in POP.items()), flush=True)

NODE = ("p", "p2r", "n_atoms", "atom_rg", "nb6", "nb8", "nb10", "nb12",
        "d_centre", "d_chain", "rank_frac", "p_minus_mean")
GLOB = ("n", "chain_len", "n_pockets", "rank_by_sum")


def node_feats(r, pk):
    """Per-residue node features and coordinates for every pocket of one chain."""
    cen = r["cen"]; p = r["p"]; nres = len(p)
    gcen = cen.mean(0)
    order = np.argsort(-p, kind="stable")
    rank = np.empty(nres, int); rank[order] = np.arange(nres)
    natoms = np.array([len(a) for a in r["per"]], float)
    arg = np.array([float(np.sqrt(((a - a.mean(0)) ** 2).sum(1).mean())) if len(a) > 1 else 0.0
                    for a in r["per"]], float)
    D = np.linalg.norm(cen[:, None, :] - cen[None, :, :], axis=2)
    nb = {t: (D <= t).sum(1).astype(float) for t in (6.0, 8.0, 10.0, 12.0)}
    sums = np.array([float(p[q["idx"]].sum()) for q in pk])
    ordp = np.argsort(-sums, kind="stable")
    rbs = np.empty(len(pk), int); rbs[ordp] = np.arange(len(pk))
    out = []
    for i, q in enumerate(pk):
        g = q["idx"]; c = cen[g]
        f = np.stack([p[g], r["p2r"][g], natoms[g], arg[g],
                      nb[6.0][g], nb[8.0][g], nb[10.0][g], nb[12.0][g],
                      np.linalg.norm(c - q["centre"], axis=1),
                      np.linalg.norm(c - gcen, axis=1),
                      rank[g] / float(nres),
                      p[g] - float(p[g].mean())], 1).astype(np.float32)
        gl = np.array([len(g), nres, len(pk), rbs[i]], np.float32)
        out.append((f, c.astype(np.float32), gl))
    return out


def pad_chain(ch, NFmu, NFsd, GLmu, GLsd):
    """A chain's pockets as padded, masked tensors."""
    S = max(len(f) for f, _, _ in ch)
    P = len(ch)
    F = np.zeros((P, S, len(NODE)), np.float32); C = np.zeros((P, S, 3), np.float32)
    M = np.zeros((P, S), np.float32); GL = np.zeros((P, len(GLOB)), np.float32)
    for i, (f, c, g) in enumerate(ch):
        n = len(f)
        F[i, :n] = (f - NFmu) / NFsd; C[i, :n] = c; M[i, :n] = 1.0
        GL[i] = (g - GLmu) / GLsd
    return (torch.as_tensor(F), torch.as_tensor(C), torch.as_tensor(M), torch.as_tensor(GL))


class PocketNet(nn.Module):
    """Three E(3)-invariant message-passing layers over a pocket's residues, then mean+max pooling.

    A whole chain's pockets go through in one call, padded to the chain's largest pocket and masked,
    so the score of a pocket depends only on its own residues."""

    def __init__(self, din=len(NODE), dg=len(GLOB), h=64):
        super().__init__()
        self.inp = nn.Sequential(nn.Linear(din, h), nn.SiLU())
        self.msg = nn.ModuleList([nn.Sequential(nn.Linear(2 * h + 2, h), nn.SiLU(), nn.Linear(h, h))
                                  for _ in range(3)])
        self.upd = nn.ModuleList([nn.Sequential(nn.Linear(2 * h, h), nn.SiLU(), nn.Linear(h, h))
                                  for _ in range(3)])
        self.head = nn.Sequential(nn.Linear(2 * h + dg, h), nn.SiLU(), nn.Linear(h, 1))

    def forward(self, f, c, m, gl):
        """f [P,S,din]  c [P,S,3]  m [P,S] 1 where a residue is real  gl [P,dg] -> [P]"""
        d = torch.cdist(c, c)                                   # [P,S,S]
        pair = m[:, :, None] * m[:, None, :]
        adj = ((d <= 10.0).float() * pair)
        adj = adj * (1.0 - torch.eye(f.shape[1])[None])
        e = torch.stack([d / 10.0, torch.exp(-d / 5.0)], -1)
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
    """Arm B: the same listwise objective over Phase 382's 27 scalars."""

    def __init__(self, din=27, h=64):
        super().__init__()
        self.f = nn.Sequential(nn.Linear(din, h), nn.SiLU(), nn.Linear(h, h), nn.SiLU(), nn.Linear(h, 1))

    def forward(self, x):
        return self.f(x).squeeze(-1)


def listwise_loss(scores, hit):
    """Softmax cross-entropy over one chain's pockets, target uniform over the hitting ones."""
    t = torch.as_tensor(hit, dtype=torch.float32)
    if t.sum() == 0:
        return None
    return -(torch.log_softmax(scores, 0) * (t / t.sum())).sum()


def success(order_scores, hits, k):
    """Fraction of chains with a hit among the k best-scoring pockets."""
    out = []
    for s, h in zip(order_scores, hits):
        if len(h) == 0:
            out.append(False); continue
        idx = np.argsort(-np.asarray(s), kind="stable")[:k]
        out.append(bool(np.asarray(h)[idx].any()))
    return float(np.mean(out))


t0 = time.time()
OUT = {"config": dict(geoms={k: list(v) for k, v in GEOMS.items()}, primary=PRIMARY,
                      seeds_primary=list(SEEDS_PRIMARY), seeds_other=list(SEEDS_OTHER), epochs=EPOCHS,
                      folds=FOLDS, node=list(NODE), glob=list(GLOB), depths=list(DEPTHS), cut=CUT),
       "n": {k: len(v) for k, v in POP.items()}}

DATA = {}
for gname, cfg in GEOMS.items():
    DATA[gname] = {}
    for pname, rows in POP.items():
        PK = [pockets(r["p"], r["cen"], *cfg) for r in rows]
        DATA[gname][pname] = dict(
            pk=PK,
            hits=[[j["dcc"] <= CUT for j in judge(r, pk)] for r, pk in zip(rows, PK)],
            X=[features(r["p"], r["cen"], pk) for r, pk in zip(rows, PK)],
            NF=[node_feats(r, pk) for r, pk in zip(rows, PK)],
            sums=[np.array([float(r["p"][q["idx"]].sum()) for q in pk]) for r, pk in zip(rows, PK)],
            orc=[np.array([-j["dcc"] for j in judge(r, pk)]) for r, pk in zip(rows, PK)],
            keys=[str(r["key"]) for r in rows])
        print("  built %s %s: %d chains, %d pockets [%.1f min]"
              % (gname, pname, len(rows), sum(len(x) for x in PK), (time.time() - t0) / 60), flush=True)

# ---------------------------------------------------------------- G1 / G4
fails = []
P409 = {"cv": {30: 0.6947368421052632, 120: 0.6921052631578947, 240: 0.6868421052631579},
        "strict114": {30: 0.6929824561403509, 120: 0.7017543859649122, 240: 0.7017543859649122},
        "strict_clean": {30: 0.6216216216216216, 120: 0.6486486486486487, 240: 0.6486486486486487},
        "testother166": {30: 0.7771084337349398, 120: 0.7710843373493976, 240: 0.7650602409638554}}
g1 = 0
for gname, cfg in GEOMS.items():
    for pname in POP:
        got = success(DATA[gname][pname]["sums"], DATA[gname][pname]["hits"], 3)
        want = P409[pname][cfg[1]]
        if abs(got - want) > 1e-12:
            g1 += 1; print("  G1 MISMATCH %s %s %.13f vs %.13f" % (gname, pname, got, want))
print("G1 %s -- the sum rule reproduces Phase 408/409 depth-3 at every K and population"
      % ("PASSED" if not g1 else "FAILED"), flush=True)
if g1:
    fails.append("G1")
g4 = 0
for gname in GEOMS:
    for pname in POP:
        o1 = success(DATA[gname][pname]["orc"], DATA[gname][pname]["hits"], 1)
        reach = float(np.mean([any(h) for h in DATA[gname][pname]["hits"]]))
        if abs(o1 - reach) > 1e-12:
            g4 += 1
print("G4 %s -- oracle@1 == pool reach at every geometry" % ("PASSED" if not g4 else "FAILED"), flush=True)
if g4:
    fails.append("G4")


def folds_of(gname):
    d = DATA[gname]["cv"]; nch = len(d["X"])
    gi = np.concatenate([[i] * len(d["X"][i]) for i in range(nch)])
    X = np.vstack(d["X"]); y = np.concatenate([np.array(h, int) for h in d["hits"]])
    fo = np.full(nch, -1, int)
    for f, (tr, te) in enumerate(GroupKFold(n_splits=FOLDS).split(X, y, groups=gi)):
        fo[np.unique(gi[te])] = f
    return fo, gi, X, y


def run_arm_scalar_cls(gname):
    """Arm A: Phase 382's protocol -- per-pocket classification on the 27 scalars."""
    fo, gi, X, y = folds_of(gname)
    oof = {"logreg": np.zeros(len(y)), "hgb": np.zeros(len(y))}
    for f in range(FOLDS):
        te = np.where(np.isin(gi, np.where(fo == f)[0]))[0]
        tr = np.where(~np.isin(gi, np.where(fo == f)[0]))[0]
        mu, sd = X[tr].mean(0), X[tr].std(0) + 1e-9
        oof["logreg"][te] = LogisticRegression(penalty="l2", C=1.0, max_iter=2000).fit(
            (X[tr] - mu) / sd, y[tr]).predict_proba((X[te] - mu) / sd)[:, 1]
        oof["hgb"][te] = HistGradientBoostingClassifier(
            max_depth=3, max_iter=200, learning_rate=0.05, min_samples_leaf=20,
            l2_regularization=1.0, random_state=0).fit(X[tr], y[tr]).predict_proba(X[te])[:, 1]
    out = {}
    for k, v in oof.items():
        out[k] = [v[gi == i] for i in range(len(DATA[gname]["cv"]["X"]))]
    return out, fo


def train_listwise(gname, arm, seed, fo, shuffle=False, epochs=EPOCHS, lr=2e-3):
    """Arms B and C: listwise softmax, out-of-fold by the same folds arm A uses."""
    d = DATA[gname]["cv"]; nch = len(d["X"])
    oof = [None] * nch
    rng = np.random.RandomState(1000 + seed)
    Xs = [x.astype(np.float32) for x in d["X"]]
    mu = np.vstack(Xs).mean(0); sd = np.vstack(Xs).std(0) + 1e-9
    NFmu = np.vstack([f for ch in d["NF"] for f, _, _ in ch]).mean(0)
    NFsd = np.vstack([f for ch in d["NF"] for f, _, _ in ch]).std(0) + 1e-9
    GLmu = np.vstack([g for ch in d["NF"] for _, _, g in ch]).mean(0)
    GLsd = np.vstack([g for ch in d["NF"] for _, _, g in ch]).std(0) + 1e-9

    def score_chain(net, i):
        if arm == "B":
            x = torch.as_tensor((Xs[i] - mu) / sd, dtype=torch.float32)
            return net(x)
        return net(*pad_chain(d["NF"][i], NFmu, NFsd, GLmu, GLsd))

    models = {}
    for f in (list(range(FOLDS)) if shuffle else list(range(FOLDS)) + ["full"]):
        torch.manual_seed(seed * 17 + (0 if f == "full" else f + 1))
        net = ScalarNet() if arm == "B" else PocketNet()
        opt = torch.optim.Adam(net.parameters(), lr=lr, weight_decay=1e-4)
        tr = [i for i in range(nch) if (f == "full" or fo[i] != f)]
        tgt = []
        for i in tr:
            h = np.array(d["hits"][i], int)
            if shuffle and len(h):
                h = h[rng.permutation(len(h))]
            tgt.append(h)
        for ep in range(epochs):
            order = rng.permutation(len(tr))
            net.train(); opt.zero_grad(); acc = 0; nb = 0
            for jj, j in enumerate(order):
                i = tr[j]
                if len(d["NF"][i]) < 2 or tgt[j].sum() == 0:
                    continue
                L = listwise_loss(score_chain(net, i), tgt[j])
                if L is None:
                    continue
                (L / 16.0).backward(); acc += float(L); nb += 1
                if nb % 16 == 0:
                    opt.step(); opt.zero_grad()
            opt.step(); opt.zero_grad()
        net.eval()
        if f == "full":
            models["full"] = net
        else:
            with torch.no_grad():
                for i in np.where(fo == f)[0]:
                    oof[i] = (score_chain(net, i).numpy() if len(d["NF"][i])
                              else np.zeros(0))
        print("    arm %s seed %d fold %s done [%.1f min]"
              % (arm, seed, f, (time.time() - t0) / 60), flush=True)
    return oof, models.get("full"), (mu, sd, NFmu, NFsd, GLmu, GLsd), score_chain


RES = {}
for gname in GEOMS:
    print("=== %s ===" % gname, flush=True)
    A, fo = run_arm_scalar_cls(gname)
    # G2: fold integrity by chain key
    keys = DATA[gname]["cv"]["keys"]
    bad = sum(1 for f in range(FOLDS)
              if set(np.array(keys)[fo == f]) & set(np.array(keys)[fo != f]))
    print("G2 %s -- no chain key on both sides of any fold (%s)"
          % ("PASSED" if not bad else "FAILED", gname), flush=True)
    if bad:
        fails.append("G2 " + gname)
    cell = {"sum": success(DATA[gname]["cv"]["sums"], DATA[gname]["cv"]["hits"], 3),
            "sum1": success(DATA[gname]["cv"]["sums"], DATA[gname]["cv"]["hits"], 1),
            "reach": float(np.mean([any(h) for h in DATA[gname]["cv"]["hits"]])),
            "A_logreg": {k: success(A["logreg"], DATA[gname]["cv"]["hits"], k) for k in DEPTHS},
            "A_hgb": {k: success(A["hgb"], DATA[gname]["cv"]["hits"], k) for k in DEPTHS}}
    for arm in ("B", "C"):
        per_seed = []
        for s in (SEEDS_PRIMARY if gname == PRIMARY else SEEDS_OTHER):
            oof, full, norms, sc = train_listwise(gname, arm, s, fo)
            e = {k: success(oof, DATA[gname]["cv"]["hits"], k) for k in DEPTHS}
            # the held-out populations, from the model refit on all 760
            for pname in ("strict114", "strict_clean", "testother166"):
                dd = DATA[gname][pname]
                with torch.no_grad():
                    if arm == "B":
                        mu, sd = norms[0], norms[1]
                        ss = [full(torch.as_tensor((x.astype(np.float32) - mu) / sd,
                                                   dtype=torch.float32)).numpy() for x in dd["X"]]
                    else:
                        _, _, NFmu, NFsd, GLmu, GLsd = norms
                        ss = [full(*pad_chain(ch, NFmu, NFsd, GLmu, GLsd)).numpy() if len(ch)
                              else np.zeros(0) for ch in dd["NF"]]
                for k in DEPTHS:
                    e["%s_k%d" % (pname, k)] = success(ss, dd["hits"], k)
            per_seed.append(e)
        cell["arm_" + arm] = {"seeds": per_seed,
                              "mean": {k: float(np.mean([p[k] for p in per_seed])) for k in per_seed[0]},
                              "sd": {k: float(np.std([p[k] for p in per_seed])) for k in per_seed[0]}}
    # G3: the shuffled control, primary geometry and seed 0 only
    if gname == PRIMARY:
        oofs, _, _, _ = train_listwise(gname, "C", 0, fo, shuffle=True)
        cell["C_shuffled"] = {k: success(oofs, DATA[gname]["cv"]["hits"], k) for k in DEPTHS}
        gap = cell["C_shuffled"][3] - cell["sum"]
        print("G3 %s -- shuffled-label arm C depth-3 %.4f vs sum %.4f (gain %+.4f)"
              % ("PASSED" if abs(gap) <= 0.02 else "FAILED", cell["C_shuffled"][3], cell["sum"], gap),
              flush=True)
        if abs(gap) > 0.02:
            fails.append("G3")
    RES[gname] = cell
    print("  %s: sum@3 %.4f | A_logreg@3 %.4f | B@3 %.4f | C@3 %.4f | reach %.4f"
          % (gname, cell["sum"], cell["A_logreg"][3], cell["arm_B"]["mean"][3],
             cell["arm_C"]["mean"][3], cell["reach"]), flush=True)

OUT["results"] = RES
OUT["gates"] = {"failures": fails, "passed": not fails}
json.dump(OUT, open(sys.argv[2], "w"), indent=1, default=float)
print("\nwrote %s [%.1f min]" % (sys.argv[2], (time.time() - t0) / 60), flush=True)
