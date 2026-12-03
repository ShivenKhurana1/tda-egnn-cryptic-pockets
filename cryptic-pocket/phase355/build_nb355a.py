#!/usr/bin/env python3
"""Phase 355a: FEASIBILITY ONLY. Resolves the engineering unknowns standing between this project and Boltz-2's trunk
representation: can the single representation be extracted, by what mechanism, how long does a chain take with and without an
MSA, and what does Boltz write to disk. States no hypothesis and has no gate; prereg355.md fixes the science for 355b and 355a
is not permitted to change it. The only thing it decides is the subsample size.
Installs Boltz in its own Python 3.11 environment using Phase 343's proven recipe. usage: build_nb355a.py <output_root>
"""
import json, subprocess, sys, tempfile
from pathlib import Path

ARGS = [a for a in sys.argv[1:] if not a.startswith("--")]
ROOT_OUT = Path(ARGS[0]).resolve()
HERE = Path(__file__).resolve().parent

tmp = Path(tempfile.mkdtemp())
subprocess.run([sys.executable, str(HERE.parent / "phase349" / "build_nb349.py"), str(tmp)],
               check=True, capture_output=True)
nb = json.load(open(tmp / "349" / "phase349_heads_cv.ipynb")); cells = nb["cells"]
src = lambda i: cells[i]["source"] if isinstance(cells[i]["source"], str) else "".join(cells[i]["source"])

CUT = "from transformers import AutoTokenizer, EsmModel"
c11 = src(11)
assert c11.count(CUT) == 1, "cell 11 no longer starts its embedding work where expected"
assert "def seq_of(" in c11.split(CUT)[0], "seq_of is no longer above the embedding work"
cells[11]["source"] = c11[:c11.index(CUT)]

cells[0]["source"] = (
    "# Phase 355a - can Boltz-2's trunk representation be extracted, and what does a chain cost?\n"
    "\n"
    "FEASIBILITY ONLY. Phases 353 and 354 closed the representation question for SEQUENCE models: the best frozen layer\n"
    "is the one already in use, and LoRA excludes a 5 percent gain. All four language models in the pipeline are sequence\n"
    "models. The internal state of a STRUCTURE-prediction model has never entered this project: Phases 343 to 345 used\n"
    "Boltz-2's outputs, never its representations.\n"
    "\n"
    "This kernel states no hypothesis and has no gate. prereg355.md fixes 355b's design and gate in advance and this\n"
    "kernel cannot change them; the only thing it decides is the subsample size. It answers four engineering questions:\n"
    "whether the trunk single representation can be extracted and how, the per-chain cost with and without an MSA, what\n"
    "Boltz writes to disk, and the shape of what comes out. Boltz is given the apo SEQUENCE ONLY, no ligand.\n")

CELLS = [
    ("mark", "## Cell 6 - Pick the probe chains (prereg355.md: the Phase 353a subsample, RandomState(353))"),
    ("code", r'''
import subprocess, os
NSUB = 200
rs_ = np.random.RandomState(353)
SUB = [CV[i] for i in sorted(rs_.choice(len(CV), NSUB, replace=False))]
SEQ = {}
for d in SUB:
    s = seq_of(str(d.pdb_id), str(d.chain_id))
    assert len(s) == d.num_nodes
    SEQ[f"{d.pdb_id}_{d.chain_id}"] = s
LEN = np.array([len(v) for v in SEQ.values()])
print(f"{len(SEQ)} chains; length min {LEN.min()} median {int(np.median(LEN))} mean {LEN.mean():.0f} max {LEN.max()}")
print(f"  deciles {np.percentile(LEN, [10,25,50,75,90]).astype(int).tolist()}")
# two chains for timing: one near the median, one near the 90th percentile, so the estimate is not the shortest-chain estimate
order = sorted(SEQ, key=lambda k: len(SEQ[k]))
PICK = [order[len(order) // 2], order[int(0.9 * len(order))]]
print("timing chains:", [(k, len(SEQ[k])) for k in PICK])
json.dump({k: SEQ[k] for k in SEQ}, open(Path("/kaggle/working") / "phase355_seqs.json", "w"))
print(subprocess.run("nvidia-smi --query-gpu=name,memory.total --format=csv,noheader", shell=True, text=True,
                     capture_output=True).stdout.strip())
'''),
    ("mark", "## Cell 7 - Install Boltz 2.2.1 in its own Python 3.11 environment (Phase 343's recipe)"),
    ("code", r'''
t0 = time.time()
def run(c, check=True, tail=600):
    r = subprocess.run(c, shell=True, text=True, capture_output=True)
    print("$", c)
    print(((r.stdout or "") + (r.stderr or ""))[-tail:].rstrip(), flush=True)
    assert not check or r.returncode == 0, f"exit {r.returncode}"
    return r

run("pip -q install -U uv")
run("uv python install 3.11")
run("uv venv --python 3.11 /kaggle/temp/bz")
run("uv pip install --python /kaggle/temp/bz/bin/python torch --index-url https://download.pytorch.org/whl/cu124", tail=300)
run("uv pip install --python /kaggle/temp/bz/bin/python boltz==2.2.1", tail=300)
PY = "/kaggle/temp/bz/bin/python"
BOLTZ = "/kaggle/temp/bz/bin/boltz"
print(run(f"{PY} -c 'import torch,boltz; print(torch.__version__, torch.cuda.is_available())'").stdout)
print(f"install {(time.time()-t0)/60:.1f}m", flush=True)
'''),
    ("mark", "## Cell 8 - Question 1: is there an embeddings flag, and where does the trunk live?"),
    ("code", r'''
W = Path("/kaggle/temp"); OUT = Path("/kaggle/working")
INSPECT = {}

print("---- console script ----"); print(Path(BOLTZ).read_text()[:700])
h = run(f"{BOLTZ} predict --help", tail=6000)
INSPECT["help"] = (h.stdout or "") + (h.stderr or "")
print("---- flags mentioning embedding / representation / write ----")
for ln in INSPECT["help"].split("\n"):
    if any(w in ln.lower() for w in ("embed", "represent", "--write", "trunk", "pairformer")):
        print("  ", ln.strip()[:160])

# package layout and the modules that could produce a single representation
PROBE = r"""
import boltz, inspect, pkgutil, pathlib, json, re
root = pathlib.Path(boltz.__file__).parent
print("boltz at", root, "version", getattr(boltz, "__version__", "?"))
mods = [m.name for m in pkgutil.walk_packages([str(root)], prefix="boltz.")]
print("modules with model/trunk/pairformer in the name:")
for m in mods:
    if any(w in m for w in ("model", "trunk", "pairformer", "msa")): print("   ", m)
hits = {}
for f in root.rglob("*.py"):
    try: t = f.read_text()
    except Exception: continue
    for w in ("write_embeddings", "embeddings_", "s_inputs", "single_representation", "pairformer_module",
              "class Boltz2", "def forward", "trunk"):
        if w in t: hits.setdefault(w, []).append(str(f.relative_to(root)))
for w, v in sorted(hits.items()): print(f"  {w:24s} -> {v[:4]}")
"""
(W / "probe.py").write_text(PROBE)
r = run(f"{PY} {W}/probe.py", tail=4000)
INSPECT["probe"] = (r.stdout or "") + (r.stderr or "")
'''),
    ("mark", "## Cell 9 - Question 2: the model's own module tree, and the pairformer's output signature"),
    ("code", r'''
TREE = r"""
import importlib, inspect, torch, json
ok = {}
for path in ("boltz.model.models.boltz2", "boltz.model.model", "boltz.model.models.boltz1"):
    try:
        m = importlib.import_module(path); ok[path] = [n for n in dir(m) if n.startswith("Boltz")]
    except Exception as e:
        ok[path] = f"{type(e).__name__}: {e}"
print(json.dumps(ok, indent=1))
for path, names in ok.items():
    if not isinstance(names, list): continue
    m = importlib.import_module(path)
    for n in names:
        c = getattr(m, n)
        if not inspect.isclass(c): continue
        print(f"\n=== {path}.{n} ===")
        try: print("  __init__:", str(inspect.signature(c.__init__))[:400])
        except Exception as e: print("  sig err", e)
        try:
            srcf = inspect.getsource(c.forward)
            import re
            for ln in srcf.split("\n"):
                if re.search(r"(pairformer|trunk|s_inputs|\bs,\s*z\b|msa_module)", ln): print("   fwd|", ln.strip()[:150])
        except Exception as e: print("  fwd err", e)
# the pairformer module class itself
for path in ("boltz.model.modules.trunkv2", "boltz.model.modules.trunk", "boltz.model.modules.encodersv2"):
    try:
        m = importlib.import_module(path)
        print(f"\n--- {path}: {[n for n in dir(m) if 'Pairformer' in n or 'Trunk' in n or 'Module' in n][:12]}")
    except Exception as e:
        print(f"\n--- {path}: {type(e).__name__}")
"""
(W / "tree.py").write_text(TREE)
r = run(f"{PY} {W}/tree.py", tail=6000, check=False)
INSPECT["tree"] = (r.stdout or "") + (r.stderr or "")
json.dump(INSPECT, open(OUT / "phase355a_inspect.json", "w"), indent=1)
'''),
    ("mark", "## Cell 10 - Question 3: run one chain, sequence only, single-sequence mode and MSA server, and time both"),
    ("code", r'''
IND = W / "in"; IND.mkdir(exist_ok=True)
TIMING = {}

def yml(key, with_msa):
    p = IND / f"{key}{'_msa' if with_msa else '_nomsa'}.yaml"
    body = f"version: 1\nsequences:\n  - protein:\n      id: A\n      sequence: {SEQ[key]}\n"
    if not with_msa:
        body += "      msa: empty\n"
    p.write_text(body)
    return p

for key in PICK:
    for with_msa in (False, True):
        tag = f"{key}{'_msa' if with_msa else '_nomsa'}"
        od = W / f"out_{tag}"
        y = yml(key, with_msa)
        flags = "--use_msa_server " if with_msa else ""
        t0 = time.time()
        r = subprocess.run(f"{BOLTZ} predict {y} {flags}--out_dir {od} --diffusion_samples 1 "
                           f"--output_format mmcif --override", shell=True, text=True, capture_output=True)
        dt = time.time() - t0
        files = sorted(str(p.relative_to(od)) + f" [{p.stat().st_size/1e6:.2f}MB]" for p in od.rglob("*") if p.is_file())
        TIMING[tag] = dict(n=len(SEQ[key]), seconds=round(dt, 1), rc=r.returncode,
                           files=files[:40], err=((r.stderr or "")[-700:] if r.returncode else None))
        print(f"\n### {tag}  n={len(SEQ[key])}  {dt:.0f}s  rc={r.returncode}", flush=True)
        if r.returncode: print((r.stderr or "")[-1200:])
        else:
            for f in files[:25]: print("   ", f)
json.dump(TIMING, open(OUT / "phase355a_timing.json", "w"), indent=1)
'''),
    ("mark", "## Cell 11 - Question 4: extract the trunk single representation with a hook, and report its shape"),
    ("code", r'''
# Boltz exposes no embeddings flag as far as cell 8 can tell, so the representation is taken by hooking the model
# inside Boltz's own process: patch the module class, then hand control to Boltz's CLI so its data pipeline,
# featurisation and checkpoint loading are all its own. Nothing about the model is reimplemented here.
HOOK = r"""
import sys, json, pathlib, importlib, re, torch
import torch.nn.modules.module as _mm

OUTP = pathlib.Path(sys.argv[1]); SCRIPT = sys.argv[2]; ARGS = sys.argv[3:]
WANT = ("Pairformer", "MSAModule", "InputEmbedder", "Trunk", "TemplateModule")
CAP = {}; SAVED = {}

def gfn(mod, inp, out):
    nm = type(mod).__name__
    if not any(w in nm for w in WANT):
        return
    def shp(x):
        if torch.is_tensor(x): return list(x.shape)
        if isinstance(x, (tuple, list)): return [shp(y) for y in x[:6]]
        if isinstance(x, dict): return {k: shp(v) for k, v in list(x.items())[:12]}
        return type(x).__name__
    CAP.setdefault(nm, []).append(shp(out))
    # collect every 3-D tensor this module returns; the single representation is the one whose
    # middle dimension equals the token count, which is checked back in the notebook
    cand = []
    if torch.is_tensor(out): cand = [out]
    elif isinstance(out, (tuple, list)): cand = [x for x in out if torch.is_tensor(x)]
    elif isinstance(out, dict): cand = [v for v in out.values() if torch.is_tensor(v)]
    for j, x in enumerate(cand):
        if x.dim() == 3 and x.shape[-1] <= 1024:
            SAVED.setdefault(f"{nm}#{j}", x.detach().float().cpu())

_H = _mm.register_module_forward_hook(gfn)
print("global module hook registered; watching", WANT, flush=True)

# the console script names its own entry point, so read it rather than guessing the module path
txt = pathlib.Path(SCRIPT).read_text()
m = re.search(r"from\s+([\w\.]+)\s+import\s+([\w]+)", txt)
print("console script entry point:", m.groups() if m else None, flush=True)
assert m, txt[:600]
cli = getattr(importlib.import_module(m.group(1)), m.group(2))

sys.argv = ["boltz"] + ARGS
try:
    cli()
except SystemExit as e:
    print("cli exited", e.code, flush=True)
except Exception as e:
    import traceback; traceback.print_exc()
    print("BOLTZ RAISED", type(e).__name__, str(e)[:400], flush=True)

print("CAPTURED_SHAPES", json.dumps({k: v[:3] for k, v in CAP.items()})[:4000], flush=True)
print("SAVED", json.dumps({k: list(v.shape) for k, v in SAVED.items()}), flush=True)
if SAVED:
    torch.save(SAVED, OUTP)
    print("wrote", OUTP, flush=True)
"""
(W / "hook.py").write_text(HOOK)
key = PICK[0]
y = yml(key, False)
od = W / "out_hook"
t0 = time.time()
r = subprocess.run(f"{PY} {W}/hook.py {W}/hook_caps.pt {BOLTZ} predict {y} --out_dir {od} "
                   f"--diffusion_samples 1 --output_format mmcif --override",
                   shell=True, text=True, capture_output=True)
print(f"hook run {time.time()-t0:.0f}s rc={r.returncode}")
print(((r.stdout or "") + (r.stderr or ""))[-5000:])
HOOKRES = dict(rc=r.returncode, seconds=round(time.time() - t0, 1), n=len(SEQ[key]),
               stdout=(r.stdout or "")[-6000:], stderr=(r.stderr or "")[-3000:])
if (W / "hook_caps.pt").exists():
    caps = torch.load(W / "hook_caps.pt", map_location="cpu", weights_only=False)
    HOOKRES["saved"] = {k: list(v.shape) for k, v in caps.items()}
    print("\nsaved representations:")
    for k, v in caps.items():
        print(f"   {k}: {tuple(v.shape)}  (chain length {len(SEQ[key])})")
json.dump(HOOKRES, open(OUT / "phase355a_hook.json", "w"), indent=1)
print("\nfeasibility kernel done; prereg355.md decides what 355b does with this")
'''),
]

keep = cells[:12]
for kind, body in CELLS:
    if kind == "mark":
        keep.append({"cell_type": "markdown", "metadata": {}, "source": body})
    else:
        keep.append({"cell_type": "code", "metadata": {}, "execution_count": None, "outputs": [], "source": body.strip("\n")})
nb["cells"] = keep
cells = keep

for j, c in enumerate(cells):
    if c["cell_type"] != "code":
        continue
    s_ = c["source"] if isinstance(c["source"], str) else "".join(c["source"])
    try:
        compile("\n".join(l for l in s_.split("\n") if not l.strip().startswith("!")), f"cell{j}", "exec")
    except SyntaxError as e:
        raise SystemExit(f"cell {j} does not compile: {e}")

d = ROOT_OUT / "355a"; d.mkdir(parents=True, exist_ok=True)
o = d / "phase355a_feasibility.ipynb"; o.write_text(json.dumps(nb, indent=1) + "\n")
meta = json.load(open(tmp / "349" / "kernel-metadata.json"))
meta.update(id="blackpearls1/phase355a-boltz-feasibility", title="Phase355a Boltz Feasibility", code_file=o.name)
meta["enable_internet"] = True            # boltz weights, uv, and the MSA server all need egress
(d / "kernel-metadata.json").write_text(json.dumps(meta, indent=2) + "\n")
print("wrote", o, f"({len(cells)} cells)")
print("meta", meta["id"], meta.get("enable_gpu"), meta.get("machine_shape"), "internet", meta.get("enable_internet"))
