"""Phase 319: pocket-diverse re-ranking of the top-20 residues (no retraining, CPU only).
On CryptoBench's 16 strictly cryptic test proteins the final model places a true pocket residue in its top 20 for 50% of proteins,
against 69% for the external benchmark's own model, although our precision@20 is higher. The top 20 tends to pile onto one groove,
so when that groove is wrong the whole list is wrong. Re-ranking: walk residues in descending ensemble probability and accept one
unless it would push a spatial cluster of already-accepted residues (single linkage, CA-CA <= r A) past m members; stop at 20.
m = 20 is the raw list. Grid r in {6, 8, 10, 12} A, m in {2, 3, 4, 5, 6, 8, 10, 20}. AUC/PR are untouched (only the top-20 set changes).
Nested over CryptoBench's 4 folds on the 760 Phase 306 CV chains (8-seed ensemble): (r, m) chosen on the other three folds by
success@20, ties by precision@20, applied to the fourth. Test: (r, m) chosen on all 760 CV chains, applied once to the 182 test chains.
PRE-REGISTERED PRIMARY: per-protein success@20 (a true pocket residue among the 20 picks) over the 760 CV chains with both classes,
re-ranked vs raw, paired 95% chain bootstrap (5000) excluding zero. Secondary: precision@20, success@10, the cryptic-enriched chains
(Phase 300, apo count <= 414) and the rest; on test, the same plus the strict-cryptic head-to-head protocol (main-site labels,
cryptic_head2head.py) against the external benchmark's models and P2Rank.
usage: python3 run319.py <phase159_cryptobench_anmmsf_graphs.pt> <phase306_cv_preds.pt> <phase299_test_preds.pt>"""
import json, sys
from pathlib import Path
import numpy as np, torch
HERE = Path(__file__).resolve().parent; CP = HERE.parent
blob = torch.load(sys.argv[1], map_location="cpu", weights_only=False)
POS = {(str(d.pdb_id), str(d.chain_id)): d.pos.double().numpy() for d in blob["dataset"]}; del blob
CV = torch.load(sys.argv[2], map_location="cpu", weights_only=False)["preds"]["stack3"]
TS = torch.load(sys.argv[3], map_location="cpu", weights_only=False)["stack3"]["seeds"]
SEEDS = sorted(CV); K = sorted(CV[SEEDS[0]]); KT = sorted(TS[0]["test"])
Y = {k: CV[SEEDS[0]][k]["y"].astype(int) for k in K}; FOLD = {k: int(CV[SEEDS[0]][k]["fold"]) for k in K}
P = {k: np.mean([CV[s][k]["p"] for s in SEEDS], 0) for k in K}
YT = {k: TS[0]["test"][k]["y"].astype(int) for k in KT}; YM = {k: TS[0]["test"][k]["y_main"].astype(int) for k in KT}
PT = {k: np.mean([TS[s]["test"][k]["p"] for s in TS], 0) for k in KT}
for k in K: assert len(P[k]) == len(POS[k])
for k in KT: assert len(PT[k]) == len(POS[k])
C = json.load(open(CP / "phase300" / "crypticity_counts.json"))
ENR = {k for k in K if f"{k[0]}_{k[1]}" in C and C[f"{k[0]}_{k[1]}"]["apo"] <= 414}
RS = [6.0, 8.0, 10.0, 12.0]; MS = [2, 3, 4, 5, 6, 8, 10, 20]; TOP = 20
rng = np.random.default_rng(0)
print(f"CV chains {len(K)} (cryptic-enriched {len(ENR)}), test chains {len(KT)}, seeds {SEEDS}; CV positive rate {np.concatenate([Y[k] for k in K]).mean():.4f}")

D = {k: np.sqrt(((POS[k][:, None] - POS[k][None]) ** 2).sum(-1)) for k in list(K) + KT}

def rerank(p, d, r, m):
    """indices of the TOP picks: descending p, skipping residues that would grow a cluster (single linkage at r) beyond m"""
    order = np.argsort(-p)
    if m >= TOP: return order[:TOP]
    acc, cid, nxt = [], [], 0
    for i in order:
        near = [j for j, a in enumerate(acc) if d[i, a] <= r]
        ids = sorted({cid[j] for j in near})
        size = 1 + sum(c == cc for c in cid for cc in ids)
        if size > m: continue
        acc.append(i)
        if not ids: cid.append(nxt); nxt += 1
        else:
            cid.append(ids[0]); cid = [ids[0] if c in ids else c for c in cid]
        if len(acc) == TOP: break
    return np.array(acc)

def mets(y, idx):
    h20 = int(y[idx[:20]].sum()); h10 = int(y[idx[:10]].sum())
    return dict(s20=float(h20 > 0), p20=h20 / 20, s10=float(h10 > 0))

PICK = {k: {(r, m): rerank(P[k], D[k], r, m) for r in RS for m in MS} for k in K}
def score(ks, r, m):
    return np.mean([mets(Y[k], PICK[k][(r, m)])["s20"] for k in ks]), np.mean([mets(Y[k], PICK[k][(r, m)])["p20"] for k in ks])
def choose(ks):
    best = max(((r, m) for r in RS for m in MS), key=lambda rm: score(ks, *rm)); return best
KV = [k for k in K if 0 < Y[k].sum() < len(Y[k])]
FOLDS = sorted(set(FOLD.values())); params = {}; RR, RAW = {}, {}
for f in FOLDS:
    inner = [k for k in KV if FOLD[k] != f]; params[f] = choose(inner)
    g = score(inner, *params[f]); g0 = score(inner, 12.0, 20)
    print(f"fold {f}: chosen (r, m) = {params[f]}; inner success@20 {g0[0]:.4f} -> {g[0]:.4f}, precision@20 {g0[1]:.4f} -> {g[1]:.4f}")
    for k in KV:
        if FOLD[k] == f: RR[k] = mets(Y[k], PICK[k][params[f]]); RAW[k] = mets(Y[k], PICK[k][(12.0, 20)])

def paired(ks, met, A, B, n=5000):
    a = np.array([A[k][met] for k in ks]); b = np.array([B[k][met] for k in ks]); d = a - b
    bs = [d[rng.integers(0, len(d), len(d))].mean() for _ in range(n)]
    return dict(n=len(ks), raw=float(b.mean()), reranked=float(a.mean()), diff=float(d.mean()),
                ci=[float(np.percentile(bs, 2.5)), float(np.percentile(bs, 97.5))], up=int((d > 0).sum()), down=int((d < 0).sum()))
S = dict(grid=dict(r=RS, m=MS), params_per_fold={str(f): list(params[f]) for f in FOLDS}, cv={})
pr = paired(KV, "s20", RR, RAW); lo, hi = pr["ci"]; verdict = "CONFIRMED" if lo > 0 else "not confirmed"
print(f"\nPRIMARY CV success@20 (n={pr['n']}): raw {pr['raw']:.4f}, re-ranked {pr['reranked']:.4f}, {pr['diff']:+.4f} (95% CI {lo:+.4f} to {hi:+.4f}) -> {verdict}")
S["primary"] = dict(**pr, verdict=verdict)
for tag, ks in (("all", KV), ("enr", [k for k in KV if k in ENR]), ("rest", [k for k in KV if k not in ENR])):
    for met in ("s20", "p20", "s10"):
        S["cv"][f"{tag}_{met}"] = x = paired(ks, met, RR, RAW)
        print(f"  CV {met} {tag:4s} n={x['n']:3d}: raw {x['raw']:.4f}, re-ranked {x['reranked']:.4f}, {x['diff']:+.4f} (CI {x['ci'][0]:+.4f} to {x['ci'][1]:+.4f}), up {x['up']} / down {x['down']}")

# test: parameters chosen on all 760 CV chains, applied once
pt = choose(KV); S["test_params"] = list(pt); print(f"\ntest (r, m) chosen on all CV chains: {pt}")
KTV = [k for k in KT if 0 < YT[k].sum() < len(YT[k])]
TR = {k: mets(YT[k], rerank(PT[k], D[k], *pt)) for k in KTV}; TB = {k: mets(YT[k], np.argsort(-PT[k])[:TOP]) for k in KTV}
S["test"] = {}
for met in ("s20", "p20", "s10"):
    S["test"][met] = x = paired(KTV, met, TR, TB)
    print(f"  TEST {met} official labels n={x['n']}: raw {x['raw']:.4f}, re-ranked {x['reranked']:.4f}, {x['diff']:+.4f} (CI {x['ci'][0]:+.4f} to {x['ci'][1]:+.4f}), up {x['up']} / down {x['down']}")

# strict-cryptic head-to-head protocol (main-site labels), as in benchmark/cryptic_head2head.py
L = json.load(open(CP / "phase276" / "phase276a_crypticity_labels.json"))
uni = {tuple(k.rsplit("_", 1)): v["uniprot"] for k, v in L.items()}; lab = {tuple(k.rsplit("_", 1)): v["label"] for k, v in L.items()}
theirs = json.load(open(CP / "benchmark" / "topk_cryptic.json")); p2 = {r["gid"]: r for r in json.load(open(CP / "benchmark" / "topk_p2rank.json"))}
ours = {uni[k]: k for k in KT if lab.get(k) == "cryptic" and 0 < YM[k].sum() < len(YM[k])}
common = sorted(set(ours) & set.intersection(*[set(r["gid"] for r in rows) for rows in theirs.values()]) & set(p2))
def tk(y, idx): h = int(y[idx[:20]].sum()); return {"precision@20": h / 20, "success@20": float(h > 0), "success@10": float(y[idx[:10]].sum() > 0)}
S["strict"] = dict(n=len(common), rows={})
for name, fn in (("this work, raw", lambda k: np.argsort(-PT[k])[:TOP]), ("this work, re-ranked", lambda k: rerank(PT[k], D[k], *pt))):
    v = [tk(YM[ours[g]], fn(ours[g])) for g in common]
    S["strict"]["rows"][name] = {m: float(np.mean([x[m] for x in v])) for m in v[0]}
for name, rows in list(theirs.items()) + [("P2Rank 2.5", list(p2.values()))]:
    d = {r["gid"]: r for r in rows}; S["strict"]["rows"][name] = {m: float(np.mean([d[g][m] for g in common])) for m in ("precision@20", "success@20", "success@10")}
print(f"\nstrict-cryptic head-to-head, main-site labels, {len(common)} proteins")
for name, r in S["strict"]["rows"].items(): print(f"  {name:26s} P@20 {r['precision@20']:.3f}  hit@10 {r['success@10']:.2f}  hit@20 {r['success@20']:.2f}")
json.dump(S, open(HERE / "phase319_summary.json", "w"), indent=1, default=float)
