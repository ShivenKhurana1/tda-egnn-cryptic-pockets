#!/usr/bin/env python3
"""Phase 313a: prospective cryptic sites from CryptoBank (Zenodo 19099155, snapshot 11_08_2025), Kaggle CPU kernel, same restricted
unpickler as Phase 308a (pandas/numpy globals only; RDKit objects become inert stubs; anything else refused).
CryptoBench's newest entry was released 2024-05-08 (RCSB dates of all 5,003 CryptoBench apo/holo entries), so a site is prospective here if:
  * the apo chain was released before 2024-05-08 (it existed when CryptoBench was built), experimental (not AlphaFold);
  * the cryptic rows that label it (crypticity True, ligand not on CryptoBank's exclusion list) all come from holo structures released on
    or after 2024-07-01 (a two-month margin);
Per apo chain: L = union of apo_lig_seq over those post-cutoff cryptic rows; K = union of apo_lig_seq over every non-excluded row whose
holo was released before 2024-07-01, cryptic or not (residues already known to touch a ligand). Novelty filtering (|L & K| / |L|) happens
downstream in Phase 313b. Output keeps the Phase 308b record format (labels = L) so the Phase 308d featurizer can read it.
usage: build_nb313a.py <output_root>"""
import json, subprocess, sys, tempfile
from pathlib import Path
ROOT_OUT = Path(sys.argv[1]).resolve(); SLUG = "313a"
HERE = Path(__file__).resolve().parent
tmp = Path(tempfile.mkdtemp())
subprocess.run([sys.executable, str(HERE.parent / "phase308" / "build_nb308a.py"), str(tmp)], check=True, capture_output=True)
nb = json.load(open(tmp / "308a" / "phase308a_cryptobank_inspect.ipynb")); cells = nb["cells"]
src = lambda c: c["source"] if isinstance(c["source"], str) else "".join(c["source"])
code = [c for c in cells if c["cell_type"] == "code"]
assert "class Safe" in src(code[0]) and "Safe(io.BufferedReader" in src(code[1])
load = src(code[1]).replace("DB.info(verbose=True, memory_usage=\"deep\")", "")
NEW = [load + r'''
APO_CUT = pd.Timestamp("2024-05-08", tz="UTC"); HOLO_CUT = pd.Timestamp("2024-07-01", tz="UTC")
COLS = ["structureId_apo", "auth_asym_id_apo", "uniprot_accession_apo", "clusterNumber95_apo", "resolution_apo", "sequence_apo", "initial_release_date_apo",
        "structureId", "initial_release_date", "ligandId", "apo_lig_seq", "crypticity", "exclusion_list", "alphafold", "rmsd_local", "selected_score"]
R = DB.loc[~DB["alphafold"].astype(bool), COLS].copy(); del DB; import gc; gc.collect()
n0 = len(R); R = R[~R["exclusion_list"].fillna(False).astype(bool)]
print(f"experimental-apo rows {n0:,}; after dropping exclusion-list ligands {len(R):,}")
print(f"holo release dates {R['initial_release_date'].min()} .. {R['initial_release_date'].max()}; apo {R['initial_release_date_apo'].min()} .. {R['initial_release_date_apo'].max()}")
cr = R["crypticity"].fillna(False).astype(bool)
post = R[cr & (R["initial_release_date"] >= HOLO_CUT) & (R["initial_release_date_apo"] < APO_CUT)]
keys = set(post["structureId_apo"].astype(str))
print(f"post-cutoff cryptic rows on pre-snapshot apo chains: {len(post):,}; apo chains {len(keys):,}; "
      f"holo entries {post['structureId'].astype(str).str[:4].nunique():,}; uniprots {post['uniprot_accession_apo'].nunique():,}")
S = R[R["structureId_apo"].astype(str).isin(keys)].copy()
for c in S.columns:
    if str(S[c].dtype) == "category": S[c] = S[c].cat.remove_unused_categories()
print(f"all rows of those apo chains: {len(S):,}")
''', r'''t = time.time(); LAB = {}
for cat in S["apo_lig_seq"].cat.categories:
    try: LAB[cat] = set(json.loads(cat))
    except Exception: LAB[cat] = set()
OUT = {}
for key, g in S.groupby("structureId_apo", observed=True, sort=False):
    gcr = g["crypticity"].fillna(False).astype(bool).to_numpy(); gd = g["initial_release_date"]
    is_post = (gd >= HOLO_CUT).to_numpy(); is_pre = (gd < HOLO_CUT).to_numpy()
    labs = g["apo_lig_seq"].astype(str).to_numpy()
    L, K, Kc = set(), set(), set()
    for lab, c_, po, pr in zip(labs, gcr, is_post, is_pre):
        s = LAB.get(lab, set())
        if c_ and po: L |= s
        if pr: K |= s
        if pr and c_: Kc |= s
    if not L: continue
    r0 = g.iloc[0]; pg = g[gcr & is_post]
    OUT[str(key)] = dict(chain=str(r0["auth_asym_id_apo"]), cluster95=None if pd.isna(r0["clusterNumber95_apo"]) else int(r0["clusterNumber95_apo"]),
        uniprot=str(r0["uniprot_accession_apo"]), resolution=float(r0["resolution_apo"]) if pd.notna(r0["resolution_apo"]) else float("nan"),
        seq=str(r0["sequence_apo"]), apo_release=str(r0["initial_release_date_apo"])[:10],
        labels=sorted(L, key=lambda x: (len(x), x)), known=sorted(K, key=lambda x: (len(x), x)), known_cryptic=sorted(Kc, key=lambda x: (len(x), x)),
        n_rows=int(len(g)), n_pre_rows=int(is_pre.sum()), n_holo=int(pg["structureId"].nunique()),
        holos=sorted(set(pg["structureId"].astype(str)))[:50], ligands=sorted(set(pg["ligandId"].astype(str)))[:30],
        first_post_release=str(pg["initial_release_date"].min())[:10], max_selected=float(np.nanmax(pg["selected_score"].to_numpy(dtype=float))),
        max_rmsd_local=float(np.nanmax(pg["rmsd_local"].to_numpy(dtype=float))))
nov = [len(set(v["labels"]) & set(v["known"])) / len(v["labels"]) for v in OUT.values()]
print(f"apo chains with a post-cutoff cryptic label {len(OUT):,} [{time.time()-t:.0f}s]; overlap with pre-cutoff liganded residues: "
      f"median {np.median(nov):.2f}, share <= 0.2 {np.mean(np.array(nov) <= 0.2):.2f}, share with no pre-cutoff rows {np.mean([v['n_pre_rows'] == 0 for v in OUT.values()]):.2f}")
import gzip
json.dump(dict(chains=OUT, apo_cut=str(APO_CUT)[:10], holo_cut=str(HOLO_CUT)[:10]), gzip.open(WORK / "prospective_apo_labels.json.gz", "wt"))
print(f"wrote {(WORK / 'prospective_apo_labels.json.gz').stat().st_size/1e6:.1f} MB"); print("done")
''']
cells[:] = [dict(cell_type="markdown", metadata={}, source="# Phase 313a - prospective cryptic sites (post-CryptoBench holo structures) from CryptoBank\n"),
            code[0]] + [dict(cell_type="code", metadata={}, execution_count=None, outputs=[], source=s) for s in NEW]
d = ROOT_OUT / SLUG; d.mkdir(parents=True, exist_ok=True)
o = d / "phase313a_prospective_extract.ipynb"; o.write_text(json.dumps(nb, indent=1) + "\n")
meta = json.load(open(tmp / "308a" / "kernel-metadata.json")); meta.update(id="blackpearls1/phase313a-prospective-extract", title="Phase313a Prospective Extract", code_file=o.name)
(d / "kernel-metadata.json").write_text(json.dumps(meta, indent=2) + "\n"); print("wrote", o)
