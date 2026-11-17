#!/usr/bin/env python3
"""Phase 345 stage 4: the probe kernels and the evaluation kernel.

The probe kernels are Phase 344's, substituted rather than copied, so the Boltz-2 install, the YAML, the MSA reuse, the pose
parsing and the 4.5 A predicted-site rule are literally the same code that produced the tuning-set predictions. Only the input
file, the output names, the slugs and the number of parts change. The evaluation cell is new, because Phase 344 compared two
methods and this phase scores one frozen rule.

usage: build_nb345c.py <output_root> [n_parts]
"""
import json
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT_OUT = Path(sys.argv[1]).resolve()
NPART = int(sys.argv[2]) if len(sys.argv) > 2 else 2
SRC = HERE.parent / "phase344/build_nb344.py"
src = SRC.read_text()

SUBS = [('chains344.json', 'chains345.json'),
        ('phase344_part', 'phase345_part'),
        ('DS = "blackpearls1/phase344-probe-input"', 'DS = "blackpearls1/phase345-probe-input"')]
for a, b in SUBS:
    assert src.count(a) >= 1, a[:60]
    src = src.replace(a, b)

ns = {"__file__": str(SRC), "__name__": "not_main"}
exec(compile(src.split("\ndef nb(")[0], str(SRC) + " (cells only, via build_nb345c.py)", "exec"), ns)
HEAD, INSTALL, PREDICT, LOOP, DS = ns["HEAD"], ns["INSTALL"], ns["PREDICT"], ns["LOOP"], ns["DS"]
PROBES = ns["PROBES"]

EVAL = r'''
"""Phase 345 evaluation: the frozen rule, scored once. Nothing here is tuned; T, the probes and the hit rule are all fixed in
prereg345.md and the thresholds 0.40 and 0.50 are pre-registered secondaries."""
import json
from pathlib import Path
import numpy as np
T = 0.45
IN = next(p.parent for p in Path("/kaggle/input").rglob("heldout345.json"))
H = json.load(open(IN / "heldout345.json")); OUT = Path("/kaggle/working")
parts = sorted(Path("/kaggle/input").rglob("phase345_part*.json"))
print("parts:", [p.name for p in parts])
R = {}
for p in parts:
    R.update(json.load(open(p)))
PROBES = [p[0] for p in %s]
print(f"held-out chains {len(H)} | probe predictions {len(R)}")

def probe_hits(k):
    """Phase 344's scoring, unchanged: predicted site centroid within 8 A of the true site centroid."""
    v = H[k]; cen = np.array(v["centroids"]); site = np.array(v["site"], int); sc = cen[site].mean(0)
    per = {}
    for name in PROBES:
        q = (R.get(k) or {}).get(name, {})
        if not q.get("ok") or not q.get("pred"):
            continue
        idx = np.array(q["pred"], int); idx = idx[idx < len(cen)]
        if not len(idx):
            continue
        d = float(np.linalg.norm(cen[idx].mean(0) - sc))
        per[name] = dict(distance=round(d, 2), hit=bool(d < 8.0), conf=q.get("confidence"))
    return per

rows, fell_back = [], []
for k in sorted(H):
    v = H[k]
    e1 = bool(v["eclipse"][0]["hit"]); e3 = bool(any(q["hit"] for q in v["eclipse"]))
    per = probe_hits(k)
    r = dict(key=k, n=v["n"], ligand=v["ligand"], conf=v["confidence"], apo_mean_p=v["apo_mean_p"],
             eclipse1=e1, eclipse3=e3, probes=per)
    if per:
        best = max(per, key=lambda nm: (per[nm]["conf"] if per[nm]["conf"] is not None else -1))
        r.update(probe_best=best, probe1=per[best]["hit"], probe3=any(per[nm]["hit"] for nm in per),
                 probe_conf=per[best]["conf"])
    else:
        r.update(probe_best=None, probe1=None, probe3=None, probe_conf=None)
        if v["confidence"] < 0.50:
            fell_back.append(k)
    rows.append(r)
print(f"chains where the probes returned nothing although the rule wanted them: {len(fell_back)} {fell_back}")

def rule(r, t, k):
    """The frozen rule at threshold t. A switched chain with no probe answer falls back to ECLIPSE, which is what a user
    would get and is the conservative direction for the claim."""
    if r["conf"] < t and r[f"probe{k}"] is not None:
        return bool(r[f"probe{k}"])
    return bool(r[f"eclipse{k}"])

rng = np.random.default_rng(0)
def ci(v, n=20000):
    v = np.asarray(v, float)
    return [float(np.percentile([v[rng.integers(0, len(v), len(v))].mean() for _ in range(n)], q)) for q in (2.5, 97.5)]
def diff(a, b, n=20000):
    d = np.asarray(a, float) - np.asarray(b, float)
    s = [d[rng.integers(0, len(d), len(d))].mean() for _ in range(n)]
    return float(d.mean()), float(np.percentile(s, 2.5)), float(np.percentile(s, 97.5))

def report(name, sub, t=T, k=3):
    a = np.array([rule(r, t, k) for r in sub], float); b = np.array([r[f"eclipse{k}"] for r in sub], float)
    m, lo, hi = diff(a, b)
    ns = sum(r["conf"] < t and r[f"probe{k}"] is not None for r in sub)
    print(f"{name:34s} n={len(sub):3d} switched={ns:3d}  rule {a.mean():.3f} vs ECLIPSE {b.mean():.3f}  "
          f"difference {m:+.3f} [{lo:+.3f}, {hi:+.3f}]  {'CLEARS ZERO' if lo > 0 else 'includes zero'}")
    return dict(n=len(sub), switched=int(ns), rule=float(a.mean()), eclipse=float(b.mean()),
                difference=m, ci=[lo, hi], clears=bool(lo > 0), width=float(max(hi - m, m - lo)))

out = {}
print("\nPRIMARY")
out["primary"] = report(f"success@3, T={T}", rows)
print("\nSECONDARY")
out["at1"] = report(f"success@1, T={T}", rows, k=1)
for t in (0.40, 0.50):
    out[f"t{t}"] = report(f"success@3, T={t}", rows, t=t)
third = sorted(rows, key=lambda r: r["apo_mean_p"])[:50]
out["most_cryptic_third"] = report("success@3, most cryptic third", third)
for nm in PROBES:
    h = [r["probes"][nm]["hit"] for r in rows if nm in r["probes"]]
    if h:
        print(f"probe {nm:12s} hit {np.mean(h):.3f} on {len(h)} chains")
ok = [r for r in rows if r["probe_conf"] is not None and r["probe1"] is not None]
if ok and 0 < sum(r["probe1"] for r in ok) < len(ok):
    print(f"Boltz-2 confidence when right {np.mean([r['probe_conf'] for r in ok if r['probe1']]):.3f}, "
          f"when wrong {np.mean([r['probe_conf'] for r in ok if not r['probe1']]):.3f}")
pa = np.array([bool(r["probe3"]) for r in rows if r["probe3"] is not None], float)
e3s = np.array([r["eclipse3"] for r in rows if r["probe3"] is not None], float)
if len(pa):
    u = np.maximum(pa, e3s); m, lo, hi = diff(u, e3s)
    print(f"\non the {len(pa)} probed chains: probes {pa.mean():.3f}, ECLIPSE {e3s.mean():.3f}, "
          f"oracle union {u.mean():.3f}, union advantage {m:+.3f} [{lo:+.3f}, {hi:+.3f}]")
    out["probed_subset"] = dict(n=int(len(pa)), probes=float(pa.mean()), eclipse=float(e3s.mean()),
                                union=float(u.mean()), union_diff=[m, lo, hi])
p = out["primary"]
print("\nDECISION: " + ("CONFIRMED, the interval excludes zero" if p["clears"] else
      ("INCONCLUSIVE, the interval is wider than 0.15 either side" if p["width"] > 0.15 else
       "NULL, the interval includes zero and is tight enough to say so")))
json.dump(dict(rows=rows, summary=out, fell_back=fell_back), open(OUT / "phase345_result.json", "w"), indent=1)
print("wrote phase345_result.json")
''' % json.dumps(PROBES)


def nb(cells):
    return dict(cells=[{"cell_type": "code", "execution_count": None, "metadata": {}, "outputs": [], "source": c.strip("\n")}
                       for c in cells],
                metadata=dict(kernelspec=dict(display_name="Python 3", language="python", name="python3"),
                              language_info=dict(name="python", version="3.11.0")), nbformat=4, nbformat_minor=5)


def write(slug, kid, title, cells, gpu, sources=()):
    d = ROOT_OUT / slug; d.mkdir(parents=True, exist_ok=True)
    f = f"{slug}.ipynb"
    for i, c in enumerate(cells):                      # Phase 343's lesson: a generated cell that does not compile
        if not c.strip().startswith("!"):              # must fail here, not forty minutes into a kernel
            compile("\n".join(l for l in c.split("\n") if not l.strip().startswith("!")), f"{slug}#{i}", "exec")
    (d / f).write_text(json.dumps(nb(cells), indent=1) + "\n")
    meta = dict(id=kid, title=title, code_file=f, language="python", kernel_type="notebook", is_private=True,
                enable_gpu=gpu, enable_tpu=False, enable_internet=True, dataset_sources=[DS], competition_sources=[],
                kernel_sources=list(sources))
    if gpu:
        meta["machine_shape"] = "NvidiaTeslaT4"
    (d / "kernel-metadata.json").write_text(json.dumps(meta, indent=2) + "\n")
    print("wrote", d)


for part in range(NPART):
    write(f"345p{part}", f"blackpearls1/phase345p{part}-probes", f"Phase345P{part} Probes",
          [HEAD % (json.dumps(PROBES), part, NPART), INSTALL, PREDICT, LOOP], gpu=True)
write("345eval", "blackpearls1/phase345-eval", "Phase345 Eval", [EVAL], gpu=False,
      sources=[f"blackpearls1/phase345p{p}-probes" for p in range(NPART)])
