#!/usr/bin/env python3
"""Phase 422 data prep: the cap-64 cavity sphere tensors, features and judgements, for the GPU kernels.

The GPU kernel is pure training. Everything depending on the records -- per-residue heavy atoms, the cavity
generator, the geometric features, the per-cavity judgements, the fold assignment -- is computed here and
shipped, so the kernel cannot diverge from Phase 419's data and needs no structure files on Kaggle.

GATE S lives here: the first 24 columns of the cap-64 tensors must reproduce sphere_tensors(pk, 24)
bit-identically, because sphere_tensors orders spheres by buriedness (argsort(-sph_b)[:cap]) before padding,
so the cap-24 set is a prefix of the cap-64 set. If that fails, the shipped data is not what Phase 419
trained on and nothing here is comparable to it.

The sphere tensors do not depend on the cell: m changes only the RESIDUE set, not the spheres, and the cavity
order is by sphere count. They are therefore shipped once and shared by both cells.

usage: prep422.py <records.pkl> <phase419_spheres.pkl> <outdir>
"""
import json, pickle, re, sys, time
from pathlib import Path
import numpy as np

CP = Path(__file__).resolve().parents[1]
for d in ("phase327", "phase377", "phase416"):
    sys.path.insert(0, str(CP / d))
from pockets327 import pockets, judge, G                                   # noqa: E402
from homflags import load_flags, make_lookup, describe                     # noqa: E402
from cavity416 import cluster, atoms                                       # noqa: E402

CAP_FULL, CAP_419 = 64, 24
CELLS = {"b55_l3_m9_s4": (55, 3.0, 9, 4), "b55_l3_m10_s4": (55, 3.0, 10, 4)}
CUT, FOLDS = 8.0, 5
ADOPTED = ("grow", 30, 12.0, 3)


# ---------------------------------------------------------------- lifted verbatim, so it cannot drift
def _lift(path, head, tail):
    s = (CP / path).read_text(encoding="utf-8")
    i = s.index(head)
    return s[i:s.index(tail, i)]


_ns = {"np": np, "cluster": cluster}
exec(compile("import numpy as np\nfrom scipy.spatial import cKDTree\n"
             + _lift("phase419/scorer419.py", "GEO = (", "\n\nclass SphereNet"),
             "scorer419.py::build+geo_feats", "exec"), _ns)                # noqa: S102
exec(compile("import numpy as np\nSPH_CAP = %d\n" % CAP_FULL
             + _lift("phase419/scorer419.py", "def sphere_tensors(", "\n\n\n# ====="),
             "scorer419.py::sphere_tensors", "exec"), _ns)                 # noqa: S102
GEO, build, geo_feats, sphere_tensors = _ns["GEO"], _ns["build"], _ns["geo_feats"], _ns["sphere_tensors"]
_src = (CP / "phase382" / "scorer382.py").read_text(encoding="utf-8")
_m = re.search(r"\nFEATS = \(.*?\n\ndef features\(p, cen, pk\):.*?\n    return X\n", _src, re.S)
assert _m, "could not locate Phase 382's FEATS + features() block"
_ns2 = {"np": np}
exec(compile(_m.group(0), "scorer382.py::features", "exec"), _ns2)         # noqa: S102
FEATS, pfeatures = _ns2["FEATS"], _ns2["features"]
assert len(FEATS) == 27 and len(GEO) == 15, "lifted %d FEATS, %d GEO" % (len(FEATS), len(GEO))
print("lifted build + geo_feats + sphere_tensors (scorer419), %d probability scalars (scorer382)"
      % len(FEATS), flush=True)

HOM = load_flags(); describe(HOM)
LK = {"benchmark set": make_lookup(HOM["csb_leak"], label="csb_leak", verbose=False),
      "CryptoBench test": make_lookup(HOM["cbtest_leak"], label="cbtest_leak", verbose=False)}
_clean = lambda r: not LK[r["source"]](r["key"])                           # noqa: E731
POP = {"cv": G["cv"], "strict114": G["strict"],
       "clean37": [r for r in G["strict"] if _clean(r)], "testother166": G["test other"]}
print("populations " + " | ".join("%s %d" % (k, len(v)) for k, v in POP.items()), flush=True)

# ================================================================ build
t00 = time.time()
RECS = pickle.load(open(sys.argv[1], "rb"))
RECS = RECS if isinstance(RECS, list) else list(RECS.values())
SPH = pickle.load(open(sys.argv[2], "rb"))
OUTDIR = Path(sys.argv[3]); OUTDIR.mkdir(parents=True, exist_ok=True)
print("sphere cache: %d chains" % len(SPH), flush=True)

fails, GS_n = [], 0
SHARED, PERCELL = {}, {c: {} for c in CELLS}
for cell, cfg in CELLS.items():
    t0 = time.time()
    for nm, rows in POP.items():
        shared, percell = [], []
        for r in rows:
            pk = build(r, cfg, SPH[r["key"]])
            A, _own = atoms(r)
            X = geo_feats(r, pk, A) if len(pk) else np.zeros((0, len(GEO)), np.float32)
            P27 = pfeatures(r["p"], r["cen"], pk) if len(pk) else np.zeros((0, len(FEATS)))
            J = judge(r, pk)
            jd = dict(dcc=np.array([j["dcc"] for j in J], np.float64),
                      n=np.array([j["n"] for j in J], np.int64),
                      n_site=np.array([j["n_site"] for j in J], np.int64))
            psum = np.array([float(r["p"][q["idx"]].sum()) for q in pk], np.float64)
            nsph = np.array([float(q["nsph"]) for q in pk], np.float64)
            percell.append(dict(key=r["key"], X=X, P27=np.asarray(P27, np.float32),
                                psum=psum, nsph=nsph, **jd))
            if cell == next(iter(CELLS)):          # the tensors are cell-independent: ship once
                if len(pk):
                    F, C, M = sphere_tensors(pk, CAP_FULL)
                    # ---- GATE S ----
                    f24, c24, m24 = sphere_tensors(pk, CAP_419)
                    s24 = f24.shape[1]
                    if not (np.array_equal(F[:, :s24], f24) and np.array_equal(C[:, :s24], c24)
                            and np.array_equal(M[:, :s24], m24)):
                        fails.append("GATE S: %s %s cap-24 is not a prefix of cap-64" % (cell, r["key"]))
                    GS_n += 1
                else:
                    F = np.zeros((0, 1, 3), np.float32); C = np.zeros((0, 1, 3), np.float32)
                    M = np.zeros((0, 1), np.float32)
                shared.append(dict(key=r["key"], F=F, C=C, M=M))
        PERCELL[cell][nm] = percell
        if cell == next(iter(CELLS)):
            SHARED[nm] = shared
    print("  %s built in %.0fs" % (cell, time.time() - t0), flush=True)

print("GATE S %s -- cap-24 tensors are a prefix of the cap-64 tensors, %d chains"
      % ("PASSED" if not fails else "FAILED", GS_n), flush=True)
for f in fails[:4]:
    print("  " + f, flush=True)

# ---- the adopted reference and the fold assignment, so the kernel needs neither
REF = {}
for nm, rows in POP.items():
    JS = [judge(r, pockets(r["p"], r["cen"], *ADOPTED)) for r in rows]
    REF[nm] = dict(hit3=[bool(any(j["dcc"] <= CUT for j in J[:3])) for J in JS],
                   keys=[r["key"] for r in rows])
from sklearn.model_selection import GroupKFold                             # noqa: E402
gk = GroupKFold(n_splits=FOLDS)
FOLDIDX = [(tr.tolist(), va.tolist()) for tr, va in
           gk.split(np.zeros(len(POP["cv"])), groups=np.arange(len(POP["cv"])))]

MANIFEST = dict(cap_full=CAP_FULL, cap_419=CAP_419, cells=list(CELLS), folds=FOLDS,
                geo=list(GEO), feats=list(FEATS), cut=CUT, adopted=list(ADOPTED),
                n={k: len(v) for k, v in POP.items()},
                gate_s=dict(passed=not fails, n_chains=GS_n, failures=fails[:20]),
                mean_S=float(np.mean([v["F"].shape[1] for v in SHARED["cv"] if v["F"].shape[0]])),
                mean_P=float(np.mean([v["F"].shape[0] for v in SHARED["cv"]])))
pickle.dump(SHARED, open(OUTDIR / "phase422_tensors.pkl", "wb"), protocol=4)
pickle.dump(PERCELL, open(OUTDIR / "phase422_percell.pkl", "wb"), protocol=4)
pickle.dump(dict(ref=REF, folds=FOLDIDX), open(OUTDIR / "phase422_ref.pkl", "wb"), protocol=4)
(OUTDIR / "phase422_manifest.json").write_text(json.dumps(MANIFEST, indent=1, default=float))
for f in sorted(OUTDIR.iterdir()):
    print("  %-28s %8.1f MB" % (f.name, f.stat().st_size / 1e6), flush=True)
print("mean cavities/chain %.1f, padded S %.1f  [%.1f min]"
      % (MANIFEST["mean_P"], MANIFEST["mean_S"], (time.time() - t00) / 60), flush=True)
