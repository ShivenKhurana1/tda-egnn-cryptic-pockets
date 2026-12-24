#!/usr/bin/env python3
"""Phase 321f: the final model with its deployed inference (sibling averaging, Phase 321b/c) on every evaluation set at once, so all reported
numbers use the same protocol: the 182 CryptoBench test chains (Phase 321a siblings), PocketMiner's test set and the cryptic-site benchmark
(Phase 311 attachment, Phase 321e siblings) and the Phase 313b prospective set (Phase 313c attachment, Phase 321e siblings). Training is
Phase 310's protocol (stack3, Phase 266b checkpoints, early stopping on the 60 val chains, official union labels), seeds 0-7, unchanged.
Each chain is predicted on its apo structure ("p") and on each sibling's structure ("ps", Phase 312 substitution of CA positions, graph, edge
features, dihedral and topology columns; sequence inputs unchanged); the sibling-averaged probability is the mean over apo and siblings
(phase321/sibavg_preds.py). NOT a hypothesis test: the method was confirmed in Phases 321b and 321c; this run re-scores the external sets with
it. Both arms are saved, so each external number is reported sibling-averaged with the apo-only value alongside (analyze311.py and
analyze313.py, unchanged, on the converted and the raw file). usage: build_nb321f.py <output_root>"""
import json, subprocess, sys, tempfile
from pathlib import Path
ROOT_OUT = Path(sys.argv[1]).resolve(); SLUG = "321f"
HERE = Path(__file__).resolve().parent
tmp = Path(tempfile.mkdtemp())
for b in ("phase310/build_nb310.py", "phase311/build_nb311.py", "phase313/build_nb313c.py"):
    subprocess.run([sys.executable, str(HERE.parent / b), str(tmp)], check=True, capture_output=True)
load = lambda p: json.load(open(p))["cells"]
nb = json.load(open(tmp / "310" / "phase310_stack3_16seed_test.ipynb")); cells = nb["cells"]
c311 = load(tmp / "311" / "phase311_stack3_external.ipynb"); c313 = load(tmp / "313c" / "phase313c_prospective_stack3.ipynb")
text = lambda c: c["source"] if isinstance(c["source"], str) else "".join(c["source"])
src = lambda i: text(cells[i])
def rep(s, old, new):
    assert s.count(old) == 1, old[:80]
    return s.replace(old, new)

# Phase 404: the spliced cell fetches CryptoBench's folds.json from an OSF file id, which is not
# content-addressed -- OSF serves the current revision of an id. Pin the revision and assert the
# contents, so a new revision fails the build instead of silently repartitioning the folds.
FOLDS_OLD = 'cb_folds = fetch_json("https://osf.io/download/5s93p/")'
FOLDS_NEW = ('cb_folds = fetch_json("https://osf.io/download/5s93p/?revision=1")' + "\n" + 'assert sorted(cb_folds) == ["test", "train-0", "train-1", "train-2", "train-3"], "folds.json keys changed"\nassert [len(cb_folds["train-%d" % _f]) for _f in range(4)] == [219, 222, 222, 222], "folds.json contents changed"')
def pin_folds(s):
    if "5s93p/?revision=1" in s:
        return s
    return rep(s, FOLDS_OLD, FOLDS_NEW)
find = lambda key: next(i for i in range(len(cells)) if key in src(i))
cells[0]["source"] = "# Phase 321f - final model, sibling-averaged inference on test, PocketMiner, cryptic-site benchmark and prospective sets\n"

# ---- external attachments: the blocks Phase 311 and 313c appended to the fold cell, verbatim ----
i = find("fold_of = {pid: int(k.split"); base = pin_folds(src(i))
b311 = text(c311[i]); b313 = text(c313[i]); assert b311.startswith(base) and b313.startswith(base)
cells[i]["source"] = base + b311[len(base):] + b313[len(base):]

# ---- arms: siblings for test (321a) and external sets (321e); apo + per-sibling predictions for every evaluation set ----
i = find("ARMS = [("); t = src(i)
t = rep(t, "ARMS = [(\"stack3\", {})]\n", '''SIB = torch.load(locate("phase321a_siblings.pt"), map_location="cpu", weights_only=False)["siblings"]
SIBE = torch.load(locate("phase321e_siblings.pt"), map_location="cpu", weights_only=False); SIB.update(SIBE["siblings"]); SETS_E = SIBE["sets"]
def sib_key(d):
    if hasattr(d, "ext_key"):
        k = d.ext_key
        return f"{k[0].lower()}_{k[1]}" if isinstance(k, tuple) else f"{k.split('_')[0].lower()}_{k.split('_', 1)[1]}"
    return f"{str(d.pdb_id).lower()}_{d.chain_id}"
EVAL = {"test": splits["test"], "pocketminer": splits["pocketminer"], "csb_cryptic": splits["csb_cryptic"], "prospective": splits["prospective"]}
for name, ds in EVAL.items():
    for d in ds:
        for s in SIB.get(sib_key(d), []): assert s["pos"].shape[0] == d.x.size(0) and s["topo"].shape[1] == TOPO_DIM and s["dih"].shape[1] == 6, (name, sib_key(d))
    print(f"{name}: {len(ds)} chains, with >= 1 sibling {sum(bool(SIB.get(sib_key(d))) for d in ds)}, siblings {sum(len(SIB.get(sib_key(d), [])) for d in ds)}")
assert sum(bool(SIB.get(sib_key(d))) for d in splits["test"]) == 126

def with_structure(d, pos, ei, ea, dih, topo):
    b = d.clone(); b.x = b.x.clone(); b.x[:, 21:27] = dih.float(); b.x[:, N_PRE:N_PRE + TOPO_DIM] = topo.float()
    b.pos, b.edge_index, b.edge_attr = pos.float(), ei, ea.float(); return b

@torch.no_grad()
def sib_probs(model, d):
    ps = []
    for s in SIB.get(sib_key(d), []):
        lg, _ = model(with_structure(d, s["pos"], s["edge_index"], s["edge_attr"], s["dih"], s["topo"]).to(DEVICE)); ps.append(torch.sigmoid(lg).cpu().numpy())
    return np.stack(ps).astype(np.float16) if ps else np.zeros((0, d.x.size(0)), np.float16)

@torch.no_grad()
def predict_test_sib(model):
    out = predict_split(model, "test")
    for d in splits["test"]: out[(str(d.pdb_id).lower(), str(d.chain_id))]["ps"] = sib_probs(model, d)
    return out

@torch.no_grad()
def predict_ext_sib(model, name):
    out = {}
    for d in splits[name]:
        b = d.clone().to(DEVICE); lg, _ = model(b)
        rec = dict(p=torch.sigmoid(lg).cpu().numpy().astype(np.float32), y=d.y.numpy().astype(np.int8), ps=sib_probs(model, d))
        if hasattr(d, "eval_mask"): rec["eval_mask"] = d.eval_mask.numpy().astype(bool)
        if name == "prospective": rec["resnums"] = resnums_of(str(d.pdb_id), str(d.chain_id))
        out[d.ext_key] = rec
    return out

ARMS = [("stack3", {})]
''')
t = rep(t, "for seed in range(16):", "for seed in range(8):")
t = rep(t, '"test": predict_split(model, "test"),', '"test": predict_test_sib(model), "pocketminer": predict_ext_sib(model, "pocketminer"), "csb_cryptic": predict_ext_sib(model, "csb_cryptic"), "prospective": predict_ext_sib(model, "prospective"),')
t = rep(t, 'WORK / "phase310_test_preds.pt"', 'WORK / "phase321f_all_preds.pt"')
cells[i]["source"] = t

d = ROOT_OUT / SLUG; d.mkdir(parents=True, exist_ok=True)
o = d / "phase321f_sibling_all.ipynb"; o.write_text(json.dumps(nb, indent=1) + "\n")
meta = json.load(open(tmp / "310" / "kernel-metadata.json"))
meta.update(id="blackpearls1/phase321f-sibling-all", title="Phase321f Sibling All", code_file=o.name)
meta["kernel_sources"] = meta["kernel_sources"] + ["blackpearls1/phase277a-pocketminer-featurize", "blackpearls1/phase277b-csb-cryptic-featurize",
                                                   "blackpearls1/phase313b-prospective-graphs", "blackpearls1/phase321a-siblings", "blackpearls1/phase321e-siblings-external"]
(d / "kernel-metadata.json").write_text(json.dumps(meta, indent=2) + "\n"); print("wrote", o)
