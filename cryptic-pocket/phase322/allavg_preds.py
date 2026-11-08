"""Turns a prediction file whose records carry per-structure probabilities ("ps" = PDB siblings, "pa" = AlphaFold DB model; Phase 322c) into
a plain stack3 prediction file whose "p" is the mean over the apo chain, its ligand-free PDB siblings and its AlphaFold model (chains with
neither keep their apo probability), for every split that carries them. The benchmark and analysis scripts (benchmark/ours_final.py,
benchmark/cryptic_head2head.py, phase311/analyze311.py, phase313/analyze313.py) then score the combined ensemble unchanged.
usage: python3 allavg_preds.py <preds.pt> <out.pt>"""
import sys, numpy as np, torch
D = torch.load(sys.argv[1], map_location="cpu", weights_only=False)
n = {}
for s, r in D["stack3"]["seeds"].items():
    for split, recs in r.items():
        if not isinstance(recs, dict): continue
        for k, v in recs.items():
            if not isinstance(v, dict) or ("ps" not in v and "pa" not in v): continue
            extra = [np.asarray(v.pop(f), np.float32) for f in ("ps", "pa") if f in v]
            extra = [e for e in extra if len(e)]
            if extra:
                v["p"] = np.concatenate([v["p"][None]] + extra).mean(0).astype(np.float32); n[split] = n.get(split, 0) + 1
torch.save(D, sys.argv[2]); print("structure-averaged chains per seed:", {k: v // len(D["stack3"]["seeds"]) for k, v in n.items()})
