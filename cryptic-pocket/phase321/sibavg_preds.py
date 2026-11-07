"""Turns a prediction file whose records carry per-sibling probabilities ("ps", Phase 321c/321f) into a plain stack3 prediction file whose
"p" is the sibling-averaged probability (mean over the apo chain and its ligand-free siblings; chains without a sibling keep their apo
probability), for every split that carries "ps" (test, pocketminer, csb_cryptic, prospective). The benchmark and analysis scripts
(benchmark/ours_final.py, benchmark/cryptic_head2head.py, phase311/analyze311.py, phase313/analyze313.py) then score the sibling-averaged
ensemble unchanged. usage: python3 sibavg_preds.py <preds.pt> <out.pt>"""
import sys, numpy as np, torch
D = torch.load(sys.argv[1], map_location="cpu", weights_only=False)
n = {}
for s, r in D["stack3"]["seeds"].items():
    for split, recs in r.items():
        if not isinstance(recs, dict): continue
        for k, v in recs.items():
            if not isinstance(v, dict) or "ps" not in v: continue
            ps = v.pop("ps")
            if len(ps):
                v["p"] = np.concatenate([v["p"][None], np.asarray(ps, np.float32)]).mean(0).astype(np.float32); n[split] = n.get(split, 0) + 1
torch.save(D, sys.argv[2]); print("sibling-averaged chains per seed:", {k: v // len(D["stack3"]["seeds"]) for k, v in n.items()})
