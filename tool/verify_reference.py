#!/usr/bin/env python3
"""Developer check of the tool against the training-time tensors saved by Phase 324 (tool_reference.pt: three CryptoBench test chains
with every input tensor, their PDB-sibling and AlphaFold structure records and each seed's predictions).
  1. model: the stored inputs through the tool's network reproduce every seed's stored probabilities (input chain, siblings, AlphaFold).
  2. features: the tool's featuriser on the chain downloaded fresh from RCSB reproduces the stored structure and sequence inputs, and
     the network on the tool's own features reproduces the stored probabilities of the input chain.
  3. AlphaFold: the tool's AlphaFold DB step finds the same model and reproduces the stored record.
usage: verify_reference.py <release_dir> <tool_reference.pt> [--no-plm] [--cache DIR]"""
import argparse
import sys
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
from crypticpocket import embed, fetch  # noqa: E402
from crypticpocket.model import load_seed  # noqa: E402
from crypticpocket.pipeline import find_alphafold  # noqa: E402
from crypticpocket.structure import TopoScaler, chain_parse, graph_of, topo_for_chain  # noqa: E402
from crypticpocket.weights import load_assets  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("release"); ap.add_argument("reference"); ap.add_argument("--no-plm", action="store_true")
ap.add_argument("--cache", default="~/.cache/cryptic-pocket")
a = ap.parse_args()
dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
A = load_assets(a.release); NP, TD = A["n_pre"], A["topo_dim"]
REF = torch.load(a.reference, map_location="cpu", weights_only=False)   # our own Kaggle output
models = [load_seed(Path(a.release) / f"stack3_seed{s}.pt", A, dev) for s in range(8)]
scale = TopoScaler(A); cache = Path(a.cache).expanduser(); ok = True


def run(m, x, pos, ei, ea, r):
    with torch.no_grad():
        lg, _ = m(x.float().to(dev), pos.float().to(dev), ei.to(dev), ea.float().to(dev), r["plm_emb"].to(dev), r["plm2_emb"].to(dev), r["plm4_emb"].to(dev))
    return torch.sigmoid(lg).cpu().numpy()


def report(name, diff, tol):
    global ok
    good = diff <= tol; ok &= good
    print(f"  {'PASS' if good else 'FAIL'} {name}: max |diff| {diff:.2e} (tolerance {tol:.0e})")


for key, r in REF.items():
    print(f"== {key}: {r['x'].shape[0]} residues, {len(r['siblings'])} sibling(s), {len(r['alphafold'])} AlphaFold model(s)")
    # 1. model
    dp = dps = dpa = 0.0
    for s, m in enumerate(models):
        dp = max(dp, float(np.abs(run(m, r["x"], r["pos"], r["edge_index"], r["edge_attr"], r) - r["preds"][s]["p"]).max()))
        for recs, field in ((r["siblings"], "ps"), (r["alphafold"], "pa")):
            for j, q in enumerate(recs):
                x = r["x"].clone(); x[:, 21:27] = q["dih"].float(); x[:, NP:NP + TD] = q["topo"].float()
                d = float(np.abs(run(m, x, q["pos"], q["edge_index"], q["edge_attr"], r) - np.asarray(r["preds"][s][field][j], np.float32)).max())
                if field == "ps": dps = max(dps, d)
                else: dpa = max(dpa, d)
    report("model, input chain, 8 seeds", dp, 1e-4)
    if r["siblings"]: report("model, PDB siblings (stored fp16)", dps, 2e-3)
    if r["alphafold"]: report("model, AlphaFold model (stored fp16)", dpa, 2e-3)
    # 2. features
    path = fetch.fetch_entry(r["pdb_id"], cache)
    c = chain_parse(path, r["chain_id"]); n = len(c["seq"])
    if n != r["x"].shape[0]:
        print(f"  FAIL chain length {n} vs stored {r['x'].shape[0]}"); ok = False; continue
    oh = r["x"][:, :21].argmax(1).tolist()
    report("sequence (one-hot)", float(sum(o != "ACDEFGHIKLMNPQRSTVWYX".index(ch) for o, ch in zip(oh, c["seq"]))), 0)
    pos, ei, ea = graph_of(c["ca"])
    report("CA positions", float((pos - r["pos"]).abs().max()), 1e-3)
    print(f"  {'PASS' if torch.equal(ei, r['edge_index']) else 'FAIL'} edge set identical"); ok &= torch.equal(ei, r["edge_index"])
    report("dihedrals", float((c["dih"] - r["x"][:, 21:27]).abs().max()), 2e-3)
    report("topology z-scores", float((scale(topo_for_chain(c["ca"], c["per"])) - r["x"][:, NP:NP + TD]).abs().max()), 2e-2)
    report("geometry columns are zero", float(r["x"][:, NP + TD:].abs().max()), 0)
    if not a.no_plm:
        P = A["plms"]
        e3b = embed.esm3b(c["seq"], P["esm3b"], dev).float()
        e650 = embed.esm650(c["seq"], P["esm650"], dev); et5 = embed.prott5(c["seq"], P["prott5"], dev)
        tdi = embed.three_di(path, r["chain_id"], c["seq"], embed.find_foldseek(None, cache))
        esap = embed.saprot("".join(x + y for x, y in zip(c["seq"], tdi)), P["saprot"], dev)
        # training computed ESM2-3B in fp16 on a GPU; fp32 on CPU differs by rounding through 36 layers (values reach about 14)
        report("ESM2-3B", float((e3b - r["x"][:, 27:NP]).abs().max()), 1e-1)
        report("ESM2-650M", float((e650.float() - r["plm_emb"].float()).abs().max()), 5e-2)
        report("ProtT5", float((et5.float() - r["plm2_emb"].float()).abs().max()), 5e-2)
        report("SaProt", float((esap.float() - r["plm4_emb"].float()).abs().max()), 5e-2)
        # end to end on the input chain: every feature from the tool, probabilities against the stored ones
        x2 = r["x"].clone(); x2[:, 27:NP] = e3b
        r2 = dict(plm_emb=e650, plm2_emb=et5, plm4_emb=esap)
        got = np.stack([run(m, x2, pos, ei, ea, r2) for m in models]); want = np.stack([r["preds"][s]["p"] for s in range(8)])
        report("model on tool features, per seed", float(np.abs(got - want).max()), 5e-2)
        report("model on tool features, 8-seed mean", float(np.abs(got.mean(0) - want.mean(0)).max()), 2e-2)
    # 3. AlphaFold
    if r["alphafold"]:
        acc = fetch.uniprot_of(r["pdb_id"], r["chain_id"])
        got = find_alphafold(c, acc, cache) if acc else []
        want = r["alphafold"][0]
        if not got:
            print(f"  FAIL AlphaFold: no model found for {acc}"); ok = False
        else:
            g = got[0]; print(f"  AlphaFold entry: tool {g['name']}, stored {want['sib']}")
            gp, _, _ = graph_of(g["ca"])
            report("AlphaFold positions", float((gp.half().float() - want["pos"].float()).abs().max()), 2e-2)
            report("AlphaFold topology", float((scale(topo_for_chain(g["ca"], g["per"])).half().float() - want["topo"].float()).abs().max()), 5e-2)
print("ALL PASS" if ok else "SOME CHECKS FAILED")
sys.exit(0 if ok else 1)
