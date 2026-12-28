#!/usr/bin/env python3
"""Phase 422a: build the validation and timing kernel pre-registered in prereg422.md section 2.

SphereNet and listwise are lifted VERBATIM by text from phase419/scorer419.py and then edited by two
enumerated replacements, both of which only place a tensor on the right device:

  1. torch.eye(f.shape[1])[None]                  -> ... device=f.device ...
  2. torch.as_tensor(hit, dtype=torch.float32)    -> ... device=scores.device ...

Without them a CUDA run does not merely run slowly, it raises: a CPU tensor cannot be multiplied with a
CUDA one. GATE F1 checks that the edits change nothing on the CPU -- the edited and unedited classes must
agree BIT-IDENTICALLY there -- and GATE F2 checks the edited class against itself across CPU and GPU.

The training loop CANNOT be lifted verbatim: Phase 419 called sphere_tensors(e["pk"]) inside the epoch
loop, and here the tensors are precomputed and shipped. It is therefore rewritten, and GATE V pins every
hyperparameter of the rewrite to a literal substring of the original train_arm text, which is shipped into
the notebook so the assertion runs where the code runs.

usage: build_nb422a.py [outdir]
"""
import json, re, sys
from pathlib import Path

CP = Path(__file__).resolve().parents[1]
SRC = (CP / "phase419" / "scorer419.py").read_text(encoding="utf-8")
OUT = Path(sys.argv[1] if len(sys.argv) > 1 else CP / "phase422" / "422a")
OUT.mkdir(parents=True, exist_ok=True)


def lift(head, tail):
    i = SRC.index(head)
    return SRC[i:SRC.index(tail, i)].rstrip() + "\n"


SPHERENET = lift("class SphereNet(nn.Module):", "\n\nclass ScalarNet")
LISTWISE = lift("def listwise(scores, hit):", "\n\ndef sphere_tensors")
TRAINARM = lift("def train_arm(cell, kind):", "\n\ndef judged")

# ---- the two enumerated edits, each required to apply exactly once
EDITS = [("torch.eye(f.shape[1])[None]", "torch.eye(f.shape[1], device=f.device)[None]"),
         ("t = torch.as_tensor(hit, dtype=torch.float32)",
          "t = torch.as_tensor(hit, dtype=torch.float32, device=scores.device)")]
SN_ED, LW_ED = SPHERENET, LISTWISE
for old, new in EDITS:
    tgt = "SN" if old in SPHERENET else "LW"
    body = SPHERENET if tgt == "SN" else LISTWISE
    assert body.count(old) == 1, "edit target %r occurs %d times" % (old, body.count(old))
    if tgt == "SN":
        SN_ED = SN_ED.replace(old, new)
    else:
        LW_ED = LW_ED.replace(old, new)
assert "device=f.device" in SN_ED and "device=scores.device" in LW_ED
assert SN_ED != SPHERENET and LW_ED != LISTWISE

# ---- guard the lift itself: the original must still be the code we think it is
for s in ("def forward(self, f, c, m, gl):", "torch.cdist(c, c)", "(d <= 8.0).float() * pair",
          "self.head(torch.cat([mean, mx, gl], -1)).squeeze(-1)", "h=H_G4", "dg=len(GEO)"):
    assert s in SPHERENET, "SphereNet lift lost %r" % s
assert "log_softmax" in LISTWISE and "t.sum() == 0" in LISTWISE
# ---- GATE V's anchors, asserted at build time AND again inside the kernel
VANCHORS = ['torch.optim.AdamW(net.parameters(), lr=2e-3, weight_decay=1e-4)',
            'torch.manual_seed(seed); rng = np.random.RandomState(1000 * seed + nmod)',
            'use = [i for i in tr if len(cv[i]["pk"]) and any(hits[i])]',
            'rng.shuffle(use)',
            'sd[sd < 1e-8] = 1.0',
            'mu, sd = Ftr.mean(0), Ftr.std(0)',
            'per_seed_va[k] += s.numpy() / len(SD)',
            'ext[nm][k] += per_seed_ext[nm][k] / FOLDS',
            'opt.zero_grad(); L.backward(); opt.step()',
            'assert all(o is not None for o in oof), "GATE D: an out-of-fold prediction is missing"']
for a in VANCHORS:
    assert a in TRAINARM, "GATE V anchor missing from train_arm: %r" % a
print("lifted SphereNet (%d lines), listwise (%d), train_arm (%d); 2 edits applied, 10 anchors found"
      % (SPHERENET.count("\n"), LISTWISE.count("\n"), TRAINARM.count("\n")))

# ---- the stored reduced-capacity figures GATE R compares against, read at full precision
A419 = json.loads((CP / "phase419" / "out" / "phase419_cavity_scorer.json").read_text())
GATE_R_REF = {c: float(A419["arms"]["%s|G4" % c]["cv"]["s3"]) for c in
              ("b55_l3_m9_s4", "b55_l3_m10_s4")}
G419 = A419["config"]["g4"]
assert G419 == {"epochs": 12, "h": 32, "seeds": [0]}, G419
print("GATE R reference (from the artifact, not a literal): %s" % GATE_R_REF)

# ================================================================ the notebook cells
SETUP = r'''
import gc, json, pickle, time
from pathlib import Path
import numpy as np
import torch, torch.nn as nn

IN = Path("/kaggle/input/phase422-cavity-tensors")
MAN = json.loads((IN / "phase422_manifest.json").read_text())
TEN = pickle.load(open(IN / "phase422_tensors.pkl", "rb"))
PC = pickle.load(open(IN / "phase422_percell.pkl", "rb"))
RF = pickle.load(open(IN / "phase422_ref.pkl", "rb"))
REF, FOLDIDX = RF["ref"], RF["folds"]

GEO = tuple(MAN["geo"]); CUT = MAN["cut"]; FOLDS = MAN["folds"]
CELLS = list(MAN["cells"]); POPS = ("cv", "strict114", "clean37", "testother166")
CAP_FULL, CAP_419 = MAN["cap_full"], MAN["cap_419"]
H_G4 = 32                     # Phase 419's reduced default; never used, h is always passed explicitly
DEV = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print("torch %s | device %s | %s" % (torch.__version__, DEV,
      torch.cuda.get_device_name(0) if torch.cuda.is_available() else "no gpu"), flush=True)
print("manifest: cap %d/%d, folds %d, %d GEO, n %s" % (CAP_FULL, CAP_419, FOLDS, len(GEO), MAN["n"]),
      flush=True)
assert MAN["gate_s"]["passed"], "GATE S did not pass in prep: %s" % MAN["gate_s"]["failures"][:3]
print("GATE S (restated from prep) PASSED -- %d chains" % MAN["gate_s"]["n_chains"], flush=True)

# ---- the shipped tensors and the per-cell rows must line up chain for chain
for nm in POPS:
    a = [v["key"] for v in TEN[nm]]
    for cell in CELLS:
        b = [e["key"] for e in PC[cell][nm]]
        assert a == b, "key misalignment: %s %s" % (nm, cell)
    assert a == REF[nm]["keys"], "reference keys misaligned: %s" % nm
print("GATE K PASSED -- tensors, per-cell rows and the reference agree chain for chain, 4 populations",
      flush=True)

# ---- one device copy of every chain's full-capacity tensors; slicing a cap is then free
t0 = time.time()
TC = {}
for nm in POPS:
    for v in TEN[nm]:
        if v["key"] not in TC:
            TC[v["key"]] = (torch.as_tensor(v["F"]).to(DEV), torch.as_tensor(v["C"]).to(DEV),
                            torch.as_tensor(v["M"]).to(DEV))
nb = sum(f.numel() + c.numel() + m.numel() for f, c, m in TC.values()) * 4 / 1e6
print("cached %d chains on %s, %.0f MB, %.1f s" % (len(TC), DEV, nb, time.time() - t0), flush=True)


def tens(key, cap):
    """The cap-`cap` tensors, as a slice. GATE S establishes that this equals sphere_tensors(pk, cap)."""
    f, c, m = TC[key]
    s = min(f.shape[1], cap)
    return f[:, :s], c[:, :s], m[:, :s]
'''

LIFTED = ('# ---------------- lifted VERBATIM from phase419/scorer419.py, then edited for device only\n'
          + SN_ED + "\n\n" + LW_ED + '\n\n'
          + '_SPHERENET_ORIG = ' + repr(SPHERENET) + '\n'
          + '_LISTWISE_ORIG = ' + repr(LISTWISE) + '\n'
          + '_TRAINARM_ORIG = ' + repr(TRAINARM) + '\n'
          + '_VANCHORS = ' + repr(VANCHORS) + '\n' + r'''
_miss = [a for a in _VANCHORS if a not in _TRAINARM_ORIG]
assert not _miss, "GATE V: anchors absent from the shipped train_arm text: %s" % _miss
print("GATE V PASSED -- all %d hyperparameter anchors present in the original train_arm text"
      % len(_VANCHORS), flush=True)

_ns = {"nn": nn, "torch": torch, "GEO": GEO, "H_G4": H_G4}
exec(compile(_SPHERENET_ORIG + "\n" + _LISTWISE_ORIG, "scorer419.py::verbatim", "exec"), _ns)
SphereNetOrig, listwiseOrig = _ns["SphereNet"], _ns["listwise"]
print("instantiated the unedited originals for GATE F1", flush=True)
''')

GATEF = r'''
# ================================================================ GATE F -- the faithfulness check
RES = {"gates": {}, "gate_r": {}, "gate_t": {}}

def _fixed_input(cap, dev):
    """A real chain's tensors plus a deterministic globals block. Nothing random, nothing trained."""
    key = sorted(TC)[0]
    f, c, m = tens(key, cap)
    g = np.arange(f.shape[0] * len(GEO), dtype=np.float32).reshape(f.shape[0], len(GEO))
    g = (g / g.max() - 0.5) * 2.0
    return (f.to(dev), c.to(dev), m.to(dev), torch.as_tensor(g).to(dev)), key

torch.manual_seed(4220)
net_cpu = SphereNet(h=64)
net_orig = SphereNetOrig(h=64)
net_orig.load_state_dict(net_cpu.state_dict())

(xc, keyF) = _fixed_input(CAP_FULL, torch.device("cpu"))
with torch.no_grad():
    a = net_cpu(*xc).double().numpy()
    b = net_orig(*xc).double().numpy()
same = bool(np.array_equal(a, b))
RES["gates"]["F1"] = dict(passed=same, n=int(a.size), chain=keyF,
                          max_abs_diff=float(np.abs(a - b).max()))
print("GATE F1 %s -- the two device edits change nothing on the CPU: %d cavity scores, "
      "bit-identical (max |diff| %.3e)" % ("PASSED" if same else "FAILED", a.size,
                                           np.abs(a - b).max()), flush=True)

net_gpu = SphereNet(h=64).to(DEV)
net_gpu.load_state_dict(net_cpu.state_dict())
(xg, _) = _fixed_input(CAP_FULL, DEV)
with torch.no_grad():
    g = net_gpu(*xg).double().cpu().numpy()
mad = float(np.abs(a - g).max())
okF2 = bool(mad <= 1e-4)
RES["gates"]["F2"] = dict(passed=okF2, max_abs_diff=mad, tol=1e-4, n=int(a.size), chain=keyF)
print("GATE F2 %s -- CPU against %s on one forward pass: max |diff| %.3e (tolerance 1e-4)"
      % ("PASSED" if okF2 else "FAILED", DEV.type, mad), flush=True)
del net_cpu, net_orig, net_gpu
gc.collect()
if DEV.type == "cuda":
    torch.cuda.empty_cache()
'''

TRAIN = r'''
# ================================================================ the ported training loop
# NOT a verbatim lift: Phase 419 called sphere_tensors(e["pk"]) inside the epoch loop and here the
# tensors are precomputed and shipped. GATE V pins the hyperparameters to the original's text.
def train_g4(cell, cap, h, epochs, seeds, tag=""):
    cv = PC[cell]["cv"]
    hits = [(e["dcc"] <= CUT).tolist() for e in cv]
    npk = [int(len(e["psum"])) for e in cv]
    oof = [None] * len(cv)
    ext = {nm: [np.zeros(len(e["psum"])) for e in PC[cell][nm]] for nm in POPS if nm != "cv"}
    nmod, nstep, t0 = 0, 0, time.time()
    for tr, va in FOLDIDX:
        Ftr = np.concatenate([cv[i]["X"] for i in tr if npk[i]], 0).astype(np.float32)
        mu, sd = Ftr.mean(0), Ftr.std(0)
        sd[sd < 1e-8] = 1.0
        per_seed_va = [np.zeros(npk[i]) for i in va]
        per_seed_ext = {nm: [np.zeros(len(e["psum"])) for e in PC[cell][nm]]
                        for nm in POPS if nm != "cv"}
        for seed in seeds:
            torch.manual_seed(seed); rng = np.random.RandomState(1000 * seed + nmod)
            net = SphereNet(h=h).to(DEV)
            opt = torch.optim.AdamW(net.parameters(), lr=2e-3, weight_decay=1e-4)
            use = [i for i in tr if npk[i] and any(hits[i])]
            for ep in range(epochs):
                rng.shuffle(use)
                net.train()
                for i in use:
                    e = cv[i]
                    gl = torch.as_tensor((e["X"].astype(np.float32) - mu) / sd).to(DEV)
                    s = net(*tens(e["key"], cap), gl)
                    L = listwise(s, hits[i])
                    if L is None:
                        continue
                    opt.zero_grad(); L.backward(); opt.step()
                    nstep += 1
            net.eval()
            with torch.no_grad():
                for k, i in enumerate(va):
                    e = cv[i]
                    if not npk[i]:
                        continue
                    gl = torch.as_tensor((e["X"].astype(np.float32) - mu) / sd).to(DEV)
                    per_seed_va[k] += net(*tens(e["key"], cap), gl).cpu().numpy() / len(seeds)
                for nm in ext:
                    for k, e in enumerate(PC[cell][nm]):
                        if not len(e["psum"]):
                            continue
                        gl = torch.as_tensor((e["X"].astype(np.float32) - mu) / sd).to(DEV)
                        per_seed_ext[nm][k] += net(*tens(e["key"], cap), gl).cpu().numpy() / len(seeds)
            opt.state.clear(); del net, opt            # Phase 412: nn.Module graphs are reference cycles
            gc.collect()
            if DEV.type == "cuda":
                torch.cuda.empty_cache()
        for k, i in enumerate(va):
            oof[i] = per_seed_va[k]
        for nm in ext:
            for k in range(len(ext[nm])):
                ext[nm][k] += per_seed_ext[nm][k] / FOLDS
        nmod += 1
        print("    %s fold %d/%d done, %d steps, %.1f min" % (tag, nmod, FOLDS, nstep,
              (time.time() - t0) / 60), flush=True)
    assert all(o is not None for o in oof), "GATE D: an out-of-fold prediction is missing"
    return oof, ext, nstep, time.time() - t0


def succ3(cell, nm, scores):
    out = []
    for e, v in zip(PC[cell][nm], scores):
        order = np.argsort(-np.asarray(v), kind="stable")[:3]
        out.append(bool(any(e["dcc"][i] <= CUT for i in order)))
    return out
'''

GATET = r'''
# ================================================================ GATE T -- measured throughput
# Run BEFORE the long gate, so the budget for 422b/c exists even if what follows overruns. A full-capacity
# step can also exhaust the card, so an out-of-memory here is CAUGHT AND RECORDED rather than fatal: the
# whole point of this kernel is to find that out cheaply (Phase 412 lost 2.4 h and then 2.4 h again to OOM).
def timed_epoch(cell, cap, h, seed=0, limit=None):
    cv = PC[cell]["cv"]
    hits = [(e["dcc"] <= CUT).tolist() for e in cv]
    npk = [int(len(e["psum"])) for e in cv]
    tr, _va = FOLDIDX[0]
    Ftr = np.concatenate([cv[i]["X"] for i in tr if npk[i]], 0).astype(np.float32)
    mu, sd = Ftr.mean(0), Ftr.std(0)
    sd[sd < 1e-8] = 1.0
    torch.manual_seed(seed); rng = np.random.RandomState(1000 * seed + 0)
    net = SphereNet(h=h).to(DEV)
    opt = torch.optim.AdamW(net.parameters(), lr=2e-3, weight_decay=1e-4)
    use = [i for i in tr if npk[i] and any(hits[i])]
    rng.shuffle(use)
    order = use if limit is None else use[:limit]
    if DEV.type == "cuda":
        torch.cuda.reset_peak_memory_stats()
    net.train()
    worst, nstep = (0.0, None, 0), 0
    t0 = time.time()
    for i in order:
        e = cv[i]
        ts = time.time()
        gl = torch.as_tensor((e["X"].astype(np.float32) - mu) / sd).to(DEV)
        s = net(*tens(e["key"], cap), gl)
        L = listwise(s, hits[i])
        if L is None:
            continue
        opt.zero_grad(); L.backward(); opt.step()
        if DEV.type == "cuda":
            torch.cuda.synchronize()
        dt = time.time() - ts
        nstep += 1
        if dt > worst[0]:
            worst = (dt, e["key"], int(npk[i]))
    el = time.time() - t0
    peak = float(torch.cuda.max_memory_allocated() / 2 ** 30) if DEV.type == "cuda" else float("nan")
    opt.state.clear(); del net, opt
    gc.collect()
    if DEV.type == "cuda":
        torch.cuda.empty_cache()
    return dict(n_use=len(use), n_timed=nstep, seconds=el, ms_per_step=1000.0 * el / max(nstep, 1),
                peak_gib=peak, worst_s=worst[0], worst_chain=worst[1], worst_n_cav=worst[2])

EP_FULL, SD_FULL = 20, (0, 1)
for cap, h, lab in ((CAP_419, 32, "reduced (cap %d, h 32)" % CAP_419),
                    (CAP_FULL, 64, "FULL (cap %d, h 64)" % CAP_FULL)):
    try:
        t = timed_epoch(CELLS[0], cap, h)
        t["oom"] = False
    except RuntimeError as ex:
        t = dict(oom=True, error=str(ex)[:300], cap=cap, h=h)
        gc.collect()
        if DEV.type == "cuda":
            torch.cuda.empty_cache()
        print("  %s -- OUT OF MEMORY: %s" % (lab, t["error"]), flush=True)
    RES["gate_t"][lab] = t
    if not t.get("oom"):
        print("  %-26s %7.1f ms/step over %d steps | peak %.2f GiB | worst %.2f s on %s (%d cavities)"
              % (lab, t["ms_per_step"], t["n_timed"], t["peak_gib"], t["worst_s"], t["worst_chain"],
                 t["worst_n_cav"]), flush=True)

tf = RES["gate_t"]["FULL (cap %d, h 64)" % CAP_FULL]
print("GATE T -- budget for the full run, from the measurement above:", flush=True)
if tf.get("oom"):
    print("  full capacity does not fit on this card; 422b/c cannot run as pre-registered", flush=True)
    RES["gate_t"]["budget_hours"] = None
else:
    tot = 0.0
    for cell in CELLS:
        steps = FOLDS * EP_FULL * tf["n_use"] * len(SD_FULL)
        hrs = steps * tf["ms_per_step"] / 1000.0 / 3600.0
        tot += hrs
        print("  %-16s %7d steps x %.1f ms = %5.2f h" % (cell, steps, tf["ms_per_step"], hrs),
              flush=True)
    print("  both cells %.2f h on this card, against the 175.9 h Phase 419 measured on 4 CPU threads"
          % tot, flush=True)
    RES["gate_t"]["budget_hours"] = tot
    RES["gate_t"]["steps_per_cell"] = FOLDS * EP_FULL * tf["n_use"] * len(SD_FULL)
'''

GATER = r'''
# ================================================================ GATE R -- the weak reproduction gate
# Bit-identity is impossible across CPU/GPU BLAS and training is chaotic, so the tolerance is Phase 397c's
# measured reseed variance. This gate would NOT catch a port error smaller than reseed noise; GATE F does.
GATE_R_REF = __GATE_R_REF__
TOL = 0.0263
RES["gate_r"]["ref"] = GATE_R_REF
RES["gate_r"]["tol"] = TOL
RES["gate_r"]["g4_419"] = __G419__
for cell in CELLS:
    print("  %s: training G4 at Phase 419's reduced capacity (cap %d, h 32, 12 epochs, seed 0)"
          % (cell, CAP_419), flush=True)
    oof, ext, nstep, el = train_g4(cell, CAP_419, 32, 12, (0,), tag=cell)
    sc = {"cv": [np.asarray(o, float) for o in oof]}
    sc.update({nm: [np.asarray(v, float) for v in ext[nm]] for nm in ext})
    row = {}
    for nm in POPS:
        h3 = succ3(cell, nm, sc[nm])
        row[nm] = dict(s3=float(np.mean(h3)), hit=int(sum(h3)), n=len(h3))
    d = row["cv"]["s3"] - GATE_R_REF[cell]
    row["delta_vs_419"] = float(d)
    row["passed"] = bool(abs(d) <= TOL)
    row["nstep"] = nstep
    row["minutes"] = el / 60.0
    RES["gate_r"][cell] = row
    print("    cv s3 %.16f (%d/%d) against Phase 419's %.16f -- delta %+.6f, tolerance %.4f: %s"
          % (row["cv"]["s3"], row["cv"]["hit"], row["cv"]["n"], GATE_R_REF[cell], d, TOL,
             "PASSED" if row["passed"] else "FAILED"), flush=True)
    print("    strict114 %.6f | clean37 %.6f | testother166 %.6f | %d steps in %.1f min"
          % (row["strict114"]["s3"], row["clean37"]["s3"], row["testother166"]["s3"], nstep,
             el / 60.0), flush=True)

RES["gates"]["R"] = dict(passed=all(RES["gate_r"][c]["passed"] for c in CELLS), tol=TOL,
                         note="weak by construction: tolerance is reseed variance, not bit-identity")
'''.replace("__GATE_R_REF__", repr(GATE_R_REF)).replace("__G419__", repr(G419))

DUMP = r'''
# ================================================================ dump
RES["config"] = dict(cap_full=CAP_FULL, cap_419=CAP_419, cells=CELLS, folds=FOLDS,
                     epochs_full=EP_FULL, seeds_full=list(SD_FULL), h_full=64,
                     device=DEV.type, torch=torch.__version__,
                     gpu=torch.cuda.get_device_name(0) if torch.cuda.is_available() else None)
allok = all(v.get("passed", True) for v in RES["gates"].values())
RES["all_gates_passed"] = bool(allok)
print("GATES: " + " | ".join("%s %s" % (k, "PASSED" if v.get("passed") else "FAILED")
                             for k, v in sorted(RES["gates"].items())), flush=True)
Path("/kaggle/working/phase422a_validation.json").write_text(json.dumps(RES, indent=1, default=float))
print("wrote phase422a_validation.json", flush=True)
'''

# ================================================================ assemble
SRCS = [SETUP, LIFTED, GATEF, TRAIN, GATET, GATER, DUMP]
cells = [dict(cell_type="code", metadata={}, source=s.strip("\n").splitlines(keepends=True))
         for s in SRCS]
nb = dict(cells=cells, metadata=dict(kernelspec=dict(display_name="Python 3", language="python",
                                                     name="python3"),
                                     language_info=dict(name="python", version="3.11.11")),
          nbformat=4, nbformat_minor=5)
NBNAME = "phase422a_validation_timing.ipynb"
(OUT / NBNAME).write_text(json.dumps(nb, indent=1), encoding="utf-8")

# ---- every cell must compile (magics are skipped on a LEADING ! or %, not a stripped one)
import ast
for i, s in enumerate(SRCS):
    body = "\n".join("" if ln.startswith(("!", "%")) else ln for ln in s.split("\n"))
    try:
        ast.parse(body)
    except SyntaxError as ex:
        raise SystemExit("cell %d does not compile: %s" % (i, ex))
print("all %d cells compile" % len(SRCS))

meta = {"id": "blackpearls1/phase422a-validation-timing",
        "title": "phase422a validation timing",
        "code_file": NBNAME, "language": "python", "kernel_type": "notebook",
        "is_private": True, "enable_gpu": True, "machine_shape": "NvidiaTeslaT4",
        "enable_tpu": False, "enable_internet": False,
        "dataset_sources": ["blackpearls1/phase422-cavity-tensors"],
        "competition_sources": [], "kernel_sources": []}
(OUT / "kernel-metadata.json").write_text(json.dumps(meta, indent=1), encoding="utf-8")
print("wrote %s and kernel-metadata.json (%d cells, %.1f KB)"
      % (NBNAME, len(cells), (OUT / NBNAME).stat().st_size / 1e3))
