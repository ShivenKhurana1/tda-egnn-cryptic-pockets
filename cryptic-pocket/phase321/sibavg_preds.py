"""Turns Phase 321c's test predictions into a plain stack3 prediction file whose test "p" is the sibling-averaged probability
(mean over the apo chain and its ligand-free siblings; chains without a sibling keep their apo probability), so the benchmark
scripts (benchmark/ours_final.py, benchmark/cryptic_head2head.py) can score the sibling-averaged ensemble unchanged.
usage: python3 sibavg_preds.py <phase321c_test_preds.pt> <out.pt>"""
import sys, numpy as np, torch
D = torch.load(sys.argv[1], map_location="cpu", weights_only=False)
n = 0
for s, r in D["stack3"]["seeds"].items():
    for k, v in r["test"].items():
        ps = v.get("ps")
        if ps is not None and len(ps):
            v["p"] = np.concatenate([v["p"][None], np.asarray(ps, np.float32)]).mean(0).astype(np.float32); n += 1
        v.pop("ps", None)
torch.save(D, sys.argv[2]); print("sibling-averaged chains per seed:", n // len(D["stack3"]["seeds"]))
