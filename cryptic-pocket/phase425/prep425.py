#!/usr/bin/env python3
"""Phase 425 prep: the apo sequence in record order, and the cryptic-site ligand, for each probe chain.

Everything that depends on the records or on local structure tooling happens here, so the GPU kernel is
pure prediction. GATE A, GATE B and GATE L live here; GATE S and GATE I live in the kernel.

The sequence handed to Boltz is built from the RECORD's own residues, so the prediction-to-record mapping
is the identity by construction rather than by alignment.

usage: prep425.py <p327_records.pkl> <struct_cache_dir> <outdir>
"""
import json, pickle, sys
from pathlib import Path
import numpy as np
from Bio import Align
from scipy.spatial import cKDTree

CP = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(CP.parent / "tool"))
from crypticpocket.fetch import fetch_entry            # noqa: E402
from crypticpocket.structure import chain_parse        # noqa: E402

REC_P, CACHE, OUTDIR = Path(sys.argv[1]), Path(sys.argv[2]), Path(sys.argv[3])
OUTDIR.mkdir(parents=True, exist_ok=True)
CACHE.mkdir(parents=True, exist_ok=True)

import os
PROBE = os.environ.get("P425_PROBE", "5tvi_V,5b0e_B,3pbf_A,3nx1_B").split(",")
# prereg425.md section 1: the four smallest, by size only. P425_PROBE overrides it for the
# exploratory 7o1i_A row that section 8 adds, so the pre-registered artifact is never rewritten.
LIG_CUT = 5.0                                          # GATE L
# crystallisation aids and buffer components, excluded as ligands (AlphaFold3's exclusion list, abridged)
AIDS = set("HOH DOD SO4 PO4 GOL EDO PEG PG4 PGE 1PE 2PE MPD TRS EPE MES BME DTT ACT ACY FMT CIT TLA "
           "IMD BCT NO3 AZI CYN SCN NH4 K NA CL CA MG ZN MN FE CU NI CD HG BR IOD CO CS RB SR BA "
           "ETA IPA DMS ACN ACE MYR OLC LDA C8E PE4 P6G 12P 15P XPE N8E SPM SPD PUT EOH MOH".split())

al = Align.PairwiseAligner()                           # Phase 312's aligner, verbatim
al.mode = "global"; al.match_score = 2; al.mismatch_score = -1
al.open_gap_score = -6; al.extend_gap_score = -1


def kabsch(P, Q):
    Pc, Qc = P - P.mean(0), Q - Q.mean(0)
    V, _S, Wt = np.linalg.svd(Pc.T @ Qc)
    d = np.sign(np.linalg.det(V @ Wt))
    D = np.diag([1.0, 1.0, d])
    return (V @ D @ Wt).T, P.mean(0), Q.mean(0)


def het_groups(path, hc):
    """Every non-aid hetero group in the holo entry, as (resname, coords)."""
    from crypticpocket.structure import load_structure
    model = next(load_structure(path).get_models())
    out = []
    for ch in model:
        for res in ch:
            if res.id[0] == " ":
                continue
            name = res.get_resname().strip().upper()
            if name in AIDS:
                continue
            xyz = np.asarray([a.coord for a in res.get_unpacked_list()
                              if (a.element or "C").upper() not in ("H", "D")], float)
            if len(xyz) >= 4:                           # a real ligand, not a lone ion
                out.append((name, str(ch.id), xyz))
    return out


R = pickle.load(open(REC_P, "rb"))
R = R if isinstance(R, list) else list(R.values())
BY = {r["key"]: r for r in R}
STORED = {x["chain"]: x for x in
          json.loads((CP / "phase384" / "out" / "p384_arm_a.json").read_text())["cryptic16_rows"]}

rows, failA, failB, failL = [], [], [], []
for key in PROBE:
    st = STORED[key]
    pid, cid = key.split("_")
    hp, hc = st["holo"].split("_")
    rec = BY[key]
    apath, hpath = fetch_entry(pid.lower(), CACHE), fetch_entry(hp.lower(), CACHE)
    assert apath is not None and hpath is not None, "fetch failed for %s" % key
    ac, hcp = chain_parse(apath, cid), chain_parse(hpath, hc)
    aseq, aca = ac["seq"], np.asarray(ac["ca"], float)
    hseq, hca = hcp["seq"], np.asarray(hcp["ca"], float)

    # ---- GATE A
    aper = [np.asarray(z, float) for z in ac["per"]]
    cen = np.stack([z.mean(0) for z in aper])
    rca, rcen = np.asarray(rec["ca"], float), np.asarray(rec["cen"], float)
    dca = float(np.abs(aca - rca).max()) if aca.shape == rca.shape else float("inf")
    dcen = float(np.abs(cen - rcen).max()) if cen.shape == rcen.shape else float("inf")
    if not (dca <= 1e-3 and dcen <= 1e-3):
        failA.append("%s max|ca| %.3e max|cen| %.3e" % (key, dca, dcen)); continue

    # ---- the apo->holo map, Phase 312's rule
    a = al.align(aseq, hseq)[0]
    mp = {}
    for (s0, s1), (q0, q1) in zip(*a.aligned):
        for i_, j_ in zip(range(s0, s1), range(q0, q1)):
            if aseq[i_] == hseq[j_]:
                mp[i_] = j_
    ii = np.array(sorted(mp)); jj = np.array([mp[x] for x in ii])
    y = np.asarray(rec["y"]).astype(bool)
    site = y[ii]
    Rm, pm, qm = kabsch(aca[ii], hca[jj])
    fit = (aca[ii] - pm) @ Rm.T + qm
    rmsd_all = float(np.sqrt(((fit - hca[jj]) ** 2).sum(1).mean()))
    rmsd_site = float(np.sqrt(((fit[site] - hca[jj][site]) ** 2).sum(1).mean()))

    # ---- GATE B
    mism = [m for m in (("n %d vs %d" % (len(aseq), st["n"])) if len(aseq) != st["n"] else None,
                        ("n_map %d vs %d" % (len(ii), st["n_map"])) if len(ii) != st["n_map"] else None,
                        ("rmsd_all %.6f vs %.6f" % (rmsd_all, st["rmsd_all"]))
                        if abs(rmsd_all - st["rmsd_all"]) > 1e-6 else None,
                        ("rmsd_site %.6f vs %.6f" % (rmsd_site, st["rmsd_site"]))
                        if abs(rmsd_site - st["rmsd_site"]) > 1e-6 else None) if m]
    if mism:
        failB.append("%s: %s" % (key, "; ".join(mism)))

    # ---- GATE L: the ligand must touch a mapped SITE residue in holo.
    # Measured to the site residues' HEAVY ATOMS, not to their CA. A ligand packs against side chains,
    # which reach ~5 A from CA, so a 5 A CA-based rule would demand a ligand buried against the backbone
    # and would reject ordinary binding. Contacts everywhere else in this project are heavy-atom based.
    hper = [np.asarray(z, float) for z in hcp["per"]]
    site_xyz = np.vstack([hper[j] for j, s_ in zip(jj, site) if s_])
    best = None
    for name, lch, xyz in het_groups(hpath, hc):
        d = float(cKDTree(site_xyz).query(xyz)[0].min())
        if d <= LIG_CUT and (best is None or len(xyz) > len(best[2])):
            best = (name, lch, xyz, d)
    if best is None:
        failL.append("%s: no non-aid ligand within %.1f A of a site residue" % (key, LIG_CUT))
    rows.append(dict(key=key, holo=st["holo"], n=len(aseq), n_map=int(len(ii)),
                     n_site=int(site.sum()), rmsd_all=rmsd_all, rmsd_site=rmsd_site,
                     seq=aseq, ligand=(best[0] if best else None),
                     ligand_chain=(best[1] if best else None),
                     ligand_natom=(int(len(best[2])) if best else 0),
                     ligand_dist=(round(best[3], 3) if best else None),
                     ii=ii.tolist(), jj=jj.tolist(), site=site.astype(int).tolist()))
    print("%-9s n %3d n_map %3d n_site %2d  rmsd_site %.3f  ligand %s (%s, %d atoms, %.2f A)"
          % (key, len(aseq), len(ii), int(site.sum()), rmsd_site,
             best[0] if best else "NONE", best[1] if best else "-",
             len(best[2]) if best else 0, best[3] if best else -1), flush=True)

print()
print("GATE A %s -- the apo parse reproduces the Phase 327 records%s"
      % ("PASSED" if not failA else "FAILED", "" if not failA else " :: " + "; ".join(failA)))
print("GATE B %s -- n, n_map, rmsd_all, rmsd_site against Phase 384's stored rows%s"
      % ("PASSED" if not failB else "FAILED", "" if not failB else " :: " + "; ".join(failB)))
print("GATE L %s -- a non-aid ligand within %.1f A of a site residue, all %d chains%s"
      % ("PASSED" if not failL else "FAILED", LIG_CUT, len(PROBE),
         "" if not failL else " :: " + "; ".join(failL)))

json.dump(dict(probe=PROBE, lig_cut=LIG_CUT, rows=rows,
               gates=dict(A=not failA, B=not failB, L=not failL,
                          failA=failA, failB=failB, failL=failL)),
          open(OUTDIR / "phase425_inputs.json", "w"), indent=1)
print("wrote %s" % (OUTDIR / "phase425_inputs.json"))
