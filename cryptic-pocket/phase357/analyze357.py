"""Phase 357 stage 2: the five grouping arms, local CPU, on the Phase 333d labelled-chain predictions and the Phase 357 kernel's
partner-chain predictions. Everything is paired on the same 65 chains.

The arms are a 2x2 on two choices, plus one ensembling control. The shipped grouper takes the 30 most probable residues of the
chain, grows each greedily to everything within 12 A, drops groups under 3 residues and ranks by summed probability.

                        candidate set                         may a partner residue start a group?
  single      the labelled chain's top 30                     (no partners at all)
  extend      top 30 of the labelled chain, plus top 30        no: seeds stay on the labelled chain
              of each partner chain
  pool        top 30 of the pooled assembly                   yes
  pool_scaled top 30 of each chain                            yes
  consistent  as extend, with apo-only labelled probabilities  no

`extend` is the pre-registered primary: it leaves the shipped candidate list of the labelled chain untouched, so no partner can
cost the labelled chain a candidate slot, and the only thing that changes is that a group may now reach across an interface.
`pool` is Phase 340's literal stage 2 wording and loses that property. Taking each partner's own top 30 rather than a share
proportional to residue count is a deviation from prereg357.md's wording for `pool_scaled`, recorded here: 30 per chain is the
rule the released tool already applies to one chain, applied to each chain, and it makes `pool_scaled` differ from `extend` in
exactly one respect, which is what makes the pair interpretable.

usage: python3 analyze357.py <apodir> <preds333d.pt> <partner_preds.pt> <out.json>
"""
import json
import sys
import warnings
from pathlib import Path

import numpy as np
import torch
from scipy.stats import binomtest

warnings.filterwarnings("ignore")
HERE = Path(__file__).resolve().parent
P333, P340 = HERE.parent / "phase333", HERE.parent / "phase340"
sys.path.insert(0, str(HERE.parents[1] / "tool"))
from crypticpocket.pockets import K_CANDIDATES, RADIUS, MIN_SIZE        # noqa: E402
from crypticpocket.structure import chain_parse, load_structure, AA1        # noqa: E402

APODIR, PREDS, PART, OUT = Path(sys.argv[1]), sys.argv[2], sys.argv[3], sys.argv[4]
HITR, SPLIT, NBOOT = 8.0, 0.25, 4000
ARMS = ["single", "extend", "pool", "pool_scaled", "consistent"]


def group(p, cen, cand, seed_ok):
    """The shipped grouper with the candidate list and the set of legal seeds passed in explicitly. With cand = the labelled
    chain's top 30 and seed_ok all true, this is group_pockets() exactly; the assertion in main() checks that."""
    left = list(cand)
    out = []
    while left:
        s = left[0]
        if not seed_ok[s]:
            left.pop(0); continue
        d = np.linalg.norm(cen[left] - cen[s], axis=1)
        take = [left[i] for i in np.where(d <= RADIUS)[0]]
        taken = set(take); left = [x for x in left if x not in taken]
        if len(take) < MIN_SIZE:
            continue
        g = np.array(take); w = p[g]
        out.append(dict(idx=g, score=float(w.sum()), centre=(cen[g] * w[:, None]).sum(0) / w.sum()))
    return sorted(out, key=lambda q: -q["score"])


def topk(p, idx, k):
    """The k most probable of idx, ties broken by index as the shipped stable sort does."""
    idx = np.asarray(idx)
    return list(idx[np.argsort(-p[idx], kind="stable")[:k]])


def main():
    A = torch.load(PREDS, map_location="cpu", weights_only=False)["stack3"]["seeds"]
    PP = torch.load(PART, map_location="cpu", weights_only=False)
    partners, failed = PP["partners"], PP["failed"]
    print(f"partner chains scored: {len(partners)}; failed: {len(failed)} {failed}")
    M = {m["key"]: m for m in json.load(open(P333 / "phase333a_manifest.json"))}
    REF = {r["key"]: r for r in json.load(open(P340 / "phase340_apo.json"))["rows"]}
    CEN = {r["key"]: r for r in json.load(open(HERE / "phase357_census.json"))["rows"]}

    def probs(k, mode):
        out = []
        for s in sorted(A):
            v = A[s]["prospective"][k]
            p = np.asarray(v["p"], np.float32)
            if mode == "apo":
                out.append(p); continue
            extra = [np.asarray(v[f], np.float32) for f in ("ps", "pa") if f in v]
            extra = [e for e in extra if len(e)]
            out.append(np.concatenate([p[None]] + extra).mean(0) if extra else p)
        return np.mean(out, 0)

    rows, miss_partner = [], []
    for k in sorted(A[0]["prospective"]):
        m = M[k]; pid, cid = m["pdb_id"].lower(), m["chain"]
        f = next(x for x in (APODIR / f"{pid}.cif.gz", APODIR / f"{pid}.pdb.gz") if x.exists())
        a = chain_parse(f, cid)
        y = A[0]["prospective"][k]["y"].astype(bool)
        cen_l = np.stack([z.mean(0) for z in a["per"]])
        site = cen_l[y].mean(0)
        n_l = len(cen_l)

        # partner residues of this entry, in the same deposited frame, aligned to the kernel's rows by residue identifier
        blocks, model = [], None
        for q in CEN[k]["partners"]:
            if q["skip"]:
                continue
            key = f"{pid}_{q['chain']}"
            if key not in partners:
                miss_partner.append((k, key)); continue
            if model is None:
                model = next(load_structure(f).get_models())
            res = [r for r in model[q["chain"]] if r.get_resname().strip().upper() in AA1 and "CA" in r]
            ids = [(int(r.id[1]), r.id[2].strip()) for r in res]
            want = list(zip(partners[key]["resnum"].tolist(), [c.strip() for c in partners[key]["icode"]]))
            assert ids == want, f"{key}: {len(ids)} parsed residues do not match the kernel's {len(want)}"
            c = np.stack([np.asarray([at.coord for at in r.get_unpacked_list() if at.element not in ("H", "D")],
                                     np.float32).reshape(-1, 3).mean(0) for r in res])
            blocks.append((np.asarray(partners[key]["p"], np.float32), c))

        res_k = dict(key=k, n=n_l, n_partner_chains=len(blocks),
                     n_partner_res=int(sum(len(b[0]) for b in blocks)),
                     external_fraction=REF[k]["external_fraction"], hit3_p340=REF[k]["hit3"])
        for arm in ARMS:
            p_l = probs(k, "apo" if arm == "consistent" else "allavg")
            if arm == "single" or not blocks:
                p, cen = p_l, cen_l
                cand = topk(p, np.arange(n_l), K_CANDIDATES)
                seed_ok = np.ones(n_l, bool)
            else:
                p = np.concatenate([p_l] + [b[0] for b in blocks])
                cen = np.concatenate([cen_l] + [b[1] for b in blocks])
                seed_ok = np.zeros(len(p), bool); seed_ok[:n_l] = True
                if arm == "pool":
                    cand = topk(p, np.arange(len(p)), K_CANDIDATES)
                    seed_ok[:] = True
                else:
                    off, cand = n_l, topk(p, np.arange(n_l), K_CANDIDATES)
                    for b in blocks:
                        cand += topk(p, np.arange(off, off + len(b[0])), K_CANDIDATES); off += len(b[0])
                    cand = topk(p, cand, len(cand))
                    if arm == "pool_scaled":
                        seed_ok[:] = True
            pk = group(p, cen, cand, seed_ok)[:3]
            d = [float(np.linalg.norm(q["centre"] - site)) for q in pk]
            res_k[arm] = dict(hit3=bool(any(z < HITR for z in d)), dmin=min(d) if d else float("inf"),
                              n_pockets=len(pk), on_partner=[int((q["idx"] >= n_l).sum()) for q in pk])
        rows.append(res_k)

    assert not miss_partner, f"partner predictions missing: {miss_partner}"
    assert all(r["single"]["hit3"] == r["hit3_p340"] for r in rows), \
        [r["key"] for r in rows if r["single"]["hit3"] != r["hit3_p340"]]
    print(f"BASELINE CHECK: arm 'single' reproduces Phase 340 on all {len(rows)} chains")

    rng = np.random.default_rng(357)
    def paired(sel, arm, field="hit3"):
        d = np.array([float(r[arm][field]) - float(r["single"][field]) for r in sel])
        bs = np.array([d[rng.integers(0, len(d), len(d))].mean() for _ in range(NBOOT)])
        up = int((d > 0).sum()); dn = int((d < 0).sum())
        sg = binomtest(up, up + dn, 0.5).pvalue if up + dn else 1.0
        return dict(n=len(d), delta=float(d.mean()), ci=[float(np.percentile(bs, 2.5)), float(np.percentile(bs, 97.5))],
                    up=up, down=dn, sign_p=float(sg))

    inter = [r for r in rows if r["external_fraction"] >= SPLIT]
    other = [r for r in rows if r["external_fraction"] < SPLIT]
    res = dict(n=len(rows), n_interfacial=len(inter), hit_radius=HITR, nboot=NBOOT, rows=rows,
               base=dict(all=sum(r["single"]["hit3"] for r in rows), interfacial=sum(r["single"]["hit3"] for r in inter),
                         other=sum(r["single"]["hit3"] for r in other)), arms={})
    print(f"\nbaseline top-3: all {res['base']['all']}/{len(rows)}, interfacial {res['base']['interfacial']}/{len(inter)}, "
          f"other {res['base']['other']}/{len(other)}")
    for arm in ARMS[1:]:
        e = dict(interfacial=paired(inter, arm), other=paired(other, arm), all=paired(rows, arm),
                 dmin_interfacial=paired(inter, arm, "dmin"), dmin_all=paired(rows, arm, "dmin"))
        res["arms"][arm] = e
        tag = "PRIMARY " if arm == "extend" else "        "
        print(f"\n{tag}{arm}")
        for lab in ("interfacial", "other", "all"):
            q = e[lab]
            print(f"  top-3 {lab:11s} n {q['n']:2d}  {q['delta']:+.4f} [{q['ci'][0]:+.4f}, {q['ci'][1]:+.4f}]  "
                  f"gained {q['up']} lost {q['down']}  sign p {q['sign_p']:.3f}")
        for lab in ("dmin_interfacial", "dmin_all"):
            q = e[lab]
            print(f"  distance to site, {lab[5:]:11s} {q['delta']:+.2f} A [{q['ci'][0]:+.2f}, {q['ci'][1]:+.2f}] "
                  f"(negative is closer)  closer {q['down']} further {q['up']}")

    pe = res["arms"]["extend"]
    gate = pe["interfacial"]["ci"][0] > 0 and pe["other"]["ci"][0] > -0.05
    res["gate"] = bool(gate)
    print(f"\nGATE (extend): interfacial interval excludes zero {pe['interfacial']['ci'][0] > 0}, "
          f"non-interfacial lower bound above -0.05 {pe['other']['ci'][0] > -0.05} -> {'PASS' if gate else 'FAIL'}")
    print("\nthe 12 interfacial chains, extend against single:")
    for r in sorted(inter, key=lambda r: -r["external_fraction"]):
        print(f"  {r['key']:9s} ext {r['external_fraction']:4.2f}  partners {r['n_partner_chains']} "
              f"({r['n_partner_res']:4d} res)  single {str(r['single']['hit3']):5s} {r['single']['dmin']:6.2f} A  "
              f"-> extend {str(r['extend']['hit3']):5s} {r['extend']['dmin']:6.2f} A  "
              f"partner residues in top-3 {r['extend']['on_partner']}")
    json.dump(res, open(OUT, "w"), indent=1)
    print("wrote", OUT)


main()
