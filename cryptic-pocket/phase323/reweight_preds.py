"""Phase 323: like phase322/allavg_preds.py but with per-structure weights (family B): p = (w_a apo + w_s sum(PDB siblings) + w_m AlphaFold
model) / (w_a + n_s w_s + w_m); chains with no structure of non-zero weight keep their apo probability. The equal mean is w = 1 1 1.
usage: python3 reweight_preds.py <preds.pt> <out.pt> <w_apo> <w_sib> <w_model>"""
import sys, numpy as np, torch
D = torch.load(sys.argv[1], map_location="cpu", weights_only=False); wa, ws, wm = map(float, sys.argv[3:6])
n = {}
for s, r in D["stack3"]["seeds"].items():
    for split, recs in r.items():
        if not isinstance(recs, dict): continue
        for k, v in recs.items():
            if not isinstance(v, dict) or ("ps" not in v and "pa" not in v): continue
            ps = np.asarray(v.pop("ps", np.zeros((0, len(v["p"])))), np.float32); pa = np.asarray(v.pop("pa", np.zeros((0, len(v["p"])))), np.float32)
            den = wa + ws * len(ps) + wm * len(pa)
            if den > 0 and (len(ps) or len(pa)):
                v["p"] = ((wa * v["p"] + ws * ps.sum(0) + wm * pa.sum(0)) / den).astype(np.float32); n[split] = n.get(split, 0) + 1
torch.save(D, sys.argv[2]); print(f"reweighted (w_apo {wa}, w_sib {ws}, w_model {wm}) chains per seed:", {k: v // len(D["stack3"]["seeds"]) for k, v in n.items()})
