"""Phase 357 stage 1: score every partner chain of the 65 prospective apo entries with the released tool, so the local analysis
can pool residues across chains. No training, no metric, no grouping decision here: predictions only, exactly as Phase 333d kept
the labelled chains' predictions separate from the scoring that read them.

The partner list is stage 0's, already filtered by the two label-free rules in prereg357.md (30 to 1500 residues, a heavy atom
within 12 A of the labelled chain). Siblings and AlphaFold are off, so each partner's probability is the mean over 8 seeds of its
own chain, which is what the labelled chain's apo arm is.

usage: python3 build_nb357.py <output_root>"""
import json
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT_OUT = Path(sys.argv[1] if len(sys.argv) > 1 else "/tmp/nb357")
SLUG = "357"

C = json.load(open(HERE / "phase357_census.json"))
REL = [(r["pdb_id"], q["chain"], q["n"]) for r in C["rows"] for q in r["partners"] if not q["skip"]]
PART = sorted({(a, b) for a, b, _ in REL})
# 75 (labelled chain, partner) relationships but 73 distinct chains to score: two labelled chains share an entry, so each is
# the other's partner and the same prediction serves both.
assert len(REL) == 75 and len(PART) == 73, (len(REL), len(PART))
NRES = sum(n for a, b, n in {(a, b, n) for a, b, n in REL})
print(f"{len(REL)} relationships over {len(PART)} distinct partner chains in {len({p for p, _ in PART})} entries, "
      f"{NRES:,} residues")

cells = []
def md(t): cells.append(dict(cell_type="markdown", metadata={}, source=t))
def code(t): cells.append(dict(cell_type="code", execution_count=None, metadata={}, outputs=[], source=t.strip("\n")))

md("# Phase 357 stage 1: the released model on every contacting partner chain\n\n"
   "Predictions only. The grouping arms, the baseline and every comparison are local CPU work on the output of this kernel, "
   "read by `analyze357.py`.")

code(r'''# sentencepiece 0.2.1 is the first release with a Python 3.13 wheel; 0.2.0 builds from source and fails, taking the
# whole install with it, so the ProtT5 tokeniser's dependency is installed on its own line, as in Phase 333d.
!pip install -q sentencepiece==0.2.1
!pip install -q torch-geometric==2.6.1 biopython==1.85 gudhi==3.11.0 transformers==4.46.3
import Bio, gudhi, sentencepiece, torch_geometric, transformers
print("biopython", Bio.__version__, "| gudhi", gudhi.__version__, "| sentencepiece", sentencepiece.__version__,
      "| transformers", transformers.__version__)
''')

md("## Cell 1 - The released tool, its weights, and the stage 0 partner list")
code(r'''
import gzip, json, os, sys, time, traceback, urllib.request, warnings
from pathlib import Path
import numpy as np, torch
warnings.filterwarnings("ignore")
torch.set_num_threads(os.cpu_count() or 4)
WORK = Path("/kaggle/working"); RAW = Path("/tmp/p357_raw"); RAW.mkdir(parents=True, exist_ok=True)
IN = Path("/kaggle/input")

GPU_OK = False
if torch.cuda.is_available():
    try:
        _p = torch.randn(256, 256, device="cuda"); (_p @ _p).sum().item(); torch.cuda.synchronize(); GPU_OK = True
        print(f"GPU: {torch.cuda.get_device_name(0)} (probe PASS)")
    except RuntimeError as e: print("GPU unusable:", e)
DEVICE = "cuda" if GPU_OK else "cpu"

def locate(f):
    c = sorted(IN.rglob(f))
    if not c: raise FileNotFoundError(f)
    return max(c, key=lambda p: p.stat().st_size)

WDIR = locate("tool_assets.json").parent
CODE = next(p.parent.parent for p in IN.rglob("crypticpocket/model.py"))
sys.path.insert(0, str(CODE))
from crypticpocket.pipeline import predict
print("weights", WDIR, "| code", CODE, "| device", DEVICE)

PART = [tuple(x) for x in json.loads(PARTNERS_JSON)]
print(f"partner chains to score: {len(PART)} in {len({p for p, _ in PART})} entries")
''')

md("## Cell 2 - Fetch the apo entries (the same files stage 0 measured)")
code(r'''
def fetch(pid):
    for ext in ("cif", "pdb"):
        p = RAW / f"{pid}.{ext}.gz"
        if p.exists() and p.stat().st_size > 500: return pid, p
    for ext in ("cif", "pdb"):
        try:
            with urllib.request.urlopen(f"https://files.rcsb.org/download/{pid}.{ext}.gz", timeout=60) as r: b = r.read()
            if len(b) > 500:
                p = RAW / f"{pid}.{ext}.gz"; p.write_bytes(b); return pid, p
        except Exception: continue
    return pid, None

from joblib import Parallel, delayed
need = sorted({p for p, _ in PART})
paths = {p: f for p, f in Parallel(n_jobs=16, backend="threading")(delayed(fetch)(p) for p in need) if f}
print(f"fetched {len(paths)}/{len(need)} entries")
assert len(paths) == len(need), sorted(set(need) - set(paths))
''')

md("## Cell 3 - The released `predict()` on each partner chain, siblings and AlphaFold off\n\n"
   "`siblings=\"none\"` and `alphafold=False` mean no UniProt lookup and no extra structures, so the probability returned is the "
   "mean over 8 seeds of that chain alone. Residue identifiers are kept so the local analysis can align each partner's "
   "probabilities to coordinates it reads from the same file.")
code(r'''
OUT, FAIL, t0 = {}, {}, time.time()
for i, (pid, cid) in enumerate(PART, 1):
    key = f"{pid}_{cid}"
    try:
        t1 = time.time()
        r = predict(paths[pid], cid, weights=WDIR, pdb_id=pid, siblings="none", alphafold=False,
                    device=DEVICE, cache="/tmp/p357_cache", n_seeds=8, n_pockets=3, log=lambda *a: None)
        rows = r["rows"]
        OUT[key] = dict(p=np.array([x["probability"] for x in rows], np.float32),
                        resnum=np.array([x["resnum"] for x in rows], np.int32),
                        icode=[x["icode"] for x in rows], resname=[x["resname"] for x in rows],
                        seq="".join(x["aa"] for x in rows), seconds=round(time.time() - t1, 1))
    except Exception as ex:
        FAIL[key] = f"{type(ex).__name__}: {ex}"
        print(f"  {key} FAILED: {FAIL[key]}")
    if i % 10 == 0 or i == len(PART):
        el = (time.time() - t0) / 3600
        med = np.median([v["seconds"] for v in OUT.values()]) if OUT else float("nan")
        print(f"  {i}/{len(PART)} attempted, {len(OUT)} ok, {len(FAIL)} failed, {el:.2f}h (median {med:.0f}s)")
print(f"\nscored {len(OUT)} of {len(PART)}; failed {len(FAIL)}: {FAIL}")
''')

md("## Cell 4 - Save")
code(r'''
torch.save(dict(partners=OUT, failed=FAIL, n_requested=len(PART),
                protocol="released predict(), siblings=none, alphafold=False, mean over 8 seeds; probability rounded to 4 dp "
                         "by the tool's own row writer",
                source="Phase 324 released weights (blackpearls1/cryptic-pocket-weights) and the released package code"),
           WORK / "phase357_partner_preds.pt")
ex = sorted(OUT)[0]
print(f"saved phase357_partner_preds.pt | chains {len(OUT)}, example {ex}: p {OUT[ex]['p'].shape}, "
      f"{OUT[ex]['seconds']}s")
print("no metric and no grouping in this kernel; analyze357.py is the first read of these predictions")
''')

# inject into the CODE cell that reads it, found by content: indexing by position put it in a markdown cell on version 1
tgt = [i for i, c in enumerate(cells) if c["cell_type"] == "code" and "PARTNERS_JSON" in c["source"]]
assert len(tgt) == 1, tgt
cells[tgt[0]]["source"] = f"PARTNERS_JSON = r'''{json.dumps([list(p) for p in PART])}'''\n" + cells[tgt[0]]["source"]

nb = dict(cells=cells, metadata=dict(kernelspec=dict(display_name="Python 3", language="python", name="python3"),
                                     language_info=dict(name="python")), nbformat=4, nbformat_minor=5)
d = ROOT_OUT / SLUG; d.mkdir(parents=True, exist_ok=True)
o = d / "phase357_partners.ipynb"; o.write_text(json.dumps(nb, indent=1) + "\n")
meta = dict(id="blackpearls1/phase357-partner-chains", title="Phase357 Partner Chains", code_file=o.name,
            language="python", kernel_type="notebook", is_private=True, enable_gpu=True, enable_internet=True,
            machine_shape="NvidiaTeslaT4",
            dataset_sources=["blackpearls1/cryptic-pocket-weights"], competition_sources=[], kernel_sources=[])
(d / "kernel-metadata.json").write_text(json.dumps(meta, indent=2) + "\n")
print(f"wrote {o} ({len(cells)} cells)")
