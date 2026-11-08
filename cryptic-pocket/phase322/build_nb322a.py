#!/usr/bin/env python3
"""Phase 322a: AlphaFold DB models as stand-in siblings for the chains that have no ligand-free PDB sibling (data step, CPU, no GPU).
Phase 321 confirmed that averaging the model's output over a protein's ligand-free X-ray siblings helps (+0.0094 pooled PR on CV, +0.0063
on test), but 270 of the 760 CV chains and 56 of the 182 test chains have no such sibling in the PDB. This step fetches the AlphaFold DB
model of every CryptoBench chain's UniProt accession (all entries listed by the API: isoforms and fragments are tried and the one mapping
the most residues is kept), maps it onto the CryptoBench chain exactly as Phase 321a maps a PDB sibling (global alignment, identical
residues only, >= 80% of residues and >= 80% of the labelled pocket residues mapped; apo atoms superposed by Kabsch for unmapped residues),
and recomputes the structure inputs with Phase 48's code (graph, edge features, dihedrals, z-scored topology). No leak guard is needed
(predicted models carry no ligand). Per-residue pLDDT (the model's B-factor column) is stored, as are the mean pLDDT over mapped residues
and over the mapped site residues; the "res" field of each record holds the model's global pLDDT so Phase 321b-style consumers can read
the records unchanged. Output phase322a_afdb.pt in the Phase 321a format ({siblings: {"<pdb>_<chain>": [record]}}), phase322a_summary.json.
Phase 322b (GPU) then predicts every CV chain on apo, PDB siblings and the AlphaFold model under the Phase 306 instrument; analyze322.py
holds the pre-registered test. usage: build_nb322a.py <output_root>"""
import json, subprocess, sys, tempfile
from pathlib import Path
ROOT_OUT = Path(sys.argv[1]).resolve(); SLUG = "322a"
HERE = Path(__file__).resolve().parent
tmp = Path(tempfile.mkdtemp())
subprocess.run([sys.executable, str(HERE.parent / "phase321" / "build_nb321a.py"), str(tmp)], check=True, capture_output=True)
nb = json.load(open(tmp / "321a" / "phase321a_siblings.ipynb")); cells = nb["cells"]
src = lambda i: cells[i]["source"] if isinstance(cells[i]["source"], str) else "".join(cells[i]["source"])
def rep(s, old, new):
    assert s.count(old) == 1, old
    return s.replace(old, new)
assert "candidate entries per UniProt" in src(5) and "per chain: parse, map" in src(6) and "apo recompute check" in src(7)
cells[0]["source"] = "# Phase 322a - AlphaFold DB models of every CryptoBench chain as stand-in siblings, Phase 48 structure path (CPU)\n"

cells[5]["source"] = r'''# ---- AlphaFold DB entries per UniProt accession (every listed model: isoforms and fragments are all tried later) ----
UNIS = sorted({UNI[str(d.pdb_id).lower()] for d in CB}); t0 = time.time(); AFD = Path("/kaggle/tmp/afdb"); AFD.mkdir(parents=True, exist_ok=True)
DLWHY = {}
def _why(k): DLWHY[k] = DLWHY.get(k, 0) + 1
def get(url, tries=8, base=3.0):
    """GET with exponential backoff; honours Retry-After; a gzip-compressed body (some AlphaFold DB files arrive that way) is decompressed.
    Returns the bytes or None; the reason of the final failure is counted in DLWHY."""
    last = "unknown"
    for i in range(tries):
        try:
            req = urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0 (phase322a; python-urllib)"})
            with urllib.request.urlopen(req, timeout=90) as r: b = r.read()
            if b[:2] == b"\x1f\x8b": b = gzip.decompress(b)
            return b
        except urllib.error.HTTPError as e:
            if e.code == 404: _why("404"); return None
            last = f"http{e.code}"; ra = e.headers.get("Retry-After") if e.headers else None
            try: wait = max(float(ra), base * (i + 1)) if ra else base * (i + 1)
            except ValueError: wait = base * (i + 1)
            time.sleep(min(wait, 120))
        except Exception as ex: last = type(ex).__name__; time.sleep(base * (i + 1))
    _why(last); return None
def api(acc):
    b = get(f"https://alphafold.ebi.ac.uk/api/prediction/{acc}")
    if b is None: return acc, []
    try: L = json.loads(b)
    except Exception: return acc, []
    return acc, [dict(entry=x["entryId"], url=x["pdbUrl"], plddt=float(x.get("globalMetricValue") or 0), start=int(x.get("uniprotStart") or 0),
                      end=int(x.get("uniprotEnd") or 0)) for x in L if x.get("pdbUrl") and x.get("entryId")]
with ThreadPoolExecutor(8) as ex: AFE = dict(ex.map(api, UNIS))
print(f"{len(UNIS)} accessions queried [{time.time()-t0:.0f}s]: {sum(bool(v) for v in AFE.values())} with >= 1 AlphaFold DB model, "
      f"{sum(len(v) > 1 for v in AFE.values())} with several (isoforms or fragments), models {sum(len(v) for v in AFE.values()):,}")
def dl(e):
    p = AFD / (e["entry"] + ".pdb.gz")
    if p.exists() and p.stat().st_size > 500: return e["entry"], p
    b = get(e["url"])
    if b is None: return e["entry"], None
    if len(b) < 500 or not (b.startswith(b"HEADER") or b"\nATOM" in b[:4000]): _why("badbody"); return e["entry"], None
    p.write_bytes(gzip.compress(b)); return e["entry"], p
ents = {e["entry"]: e for v in AFE.values() for e in v}
with ThreadPoolExecutor(6) as ex: AFP = dict(ex.map(dl, ents.values()))
print(f"models downloaded (pass 1, 6 threads) {sum(p is not None for p in AFP.values())}/{len(ents)}; failure reasons {DLWHY} [{(time.time()-t0)/60:.1f}m]", flush=True)
for rnd in range(3):  # sequential second passes over what is still missing (the first run lost 617/1417 to throttling of Kaggle egress)
    miss = [e for e in ents.values() if AFP.get(e["entry"]) is None]
    if not miss: break
    DLWHY.clear(); time.sleep(30)
    for e in miss: AFP[e["entry"]] = dl(e)[1]; time.sleep(0.3)
    print(f"models downloaded (pass {rnd + 2}, sequential) {sum(p is not None for p in AFP.values())}/{len(ents)}; failure reasons {DLWHY} [{(time.time()-t0)/60:.1f}m]", flush=True)
assert sum(p is not None for p in AFP.values()) >= 0.95 * len(ents), "AlphaFold DB downloads still incomplete"
S321 = json.load(open(locate("phase321a_summary.json")))["stats"]
'''

cells[6]["source"] = r'''# ---- per chain: parse the apo chain (RCSB), map every AlphaFold model of its accession, keep the one mapping the most residues ----
t0 = time.time()
with ThreadPoolExecutor(16) as ex: PATHS = dict(ex.map(fetch, sorted({str(d.pdb_id).lower() for d in CB})))
print(f"apo structures fetched {sum(p is not None for p in PATHS.values())}/{len(PATHS)} [{(time.time()-t0)/60:.1f}m]")
def af_plddt(path):
    with gzip.open(path, "rt") as fh: model = next(PDBParser(QUIET=True, PERMISSIVE=True).get_structure("s", fh).get_models())
    return np.asarray([r["CA"].bfactor for r in model["A"] if r.get_resname().strip().upper() in AA1 and "CA" in r], dtype=np.float32)
def process(pid, cid, y):
    try:
        aseq, aca, aper, adih = chain_parse(PATHS[pid], cid)
    except Exception as e: return None, f"apo parse {type(e).__name__}"
    if len(aseq) != len(y): return None, f"apo length {len(aseq)} vs {len(y)}"
    pk = np.flatnonzero(y > 0); best, why = None, {}
    for e in AFE[UNI[pid]]:
        p = AFP.get(e["entry"])
        if p is None: why["download"] = why.get("download", 0) + 1; continue
        try:
            hseq, hca, hper, hdih = chain_parse(p, "A"); pl = af_plddt(p); assert len(pl) == len(hseq)
            mp = align_map(aseq, hseq)
            if len(mp) < MIN_MAP * len(aseq) or sum(i_ in mp for i_ in pk) < MIN_MAP * max(len(pk), 1): why["mapping"] = why.get("mapping", 0) + 1; continue
            if best is not None and len(mp) <= best["n_map"]: continue
            ii = np.array(sorted(mp)); jj = np.array([mp[k] for k in ii])
            R, t = kabsch(aca[ii].astype(np.float64), hca[jj].astype(np.float64))
            ca_h = (aca @ R.T + t).astype(np.float32); ca_h[ii] = hca[jj]
            per_h = [(q @ R.T + t).astype(np.float32) for q in aper]
            for i_, j_ in mp.items(): per_h[i_] = hper[j_]
            dih_h = adih.clone(); dih_h[torch.from_numpy(ii)] = hdih[torch.from_numpy(jj)]
            dev = np.linalg.norm((aca[ii] @ R.T + t) - hca[jj], axis=1); ps = np.isin(ii, pk)
            plr = np.zeros(len(aseq), np.float32); plr[ii] = pl[jj]
            best = dict(sib=e["entry"], res=float(e["plddt"]), n_map=len(ii), n_site_map=int(ps.sum()), rmsd_all=float(np.sqrt((dev ** 2).mean())),
                        rmsd_site=float(np.sqrt((dev[ps] ** 2).mean())) if ps.any() else float("nan"), plddt_mean=float(pl[jj].mean()),
                        plddt_site=float(pl[jj][ps].mean()) if ps.any() else float("nan"), plddt=plr, ca=ca_h, per=per_h, dih=dih_h, ii=ii)
        except Exception as ex: why[type(ex).__name__] = why.get(type(ex).__name__, 0) + 1
    return dict(apo=dict(seq=aseq, ca=aca, per=aper, dih=adih), sibs=[best] if best else [], why=why, n_cand=len(AFE[UNI[pid]])), None
t0 = time.time()
RES = Parallel(n_jobs=os.cpu_count(), batch_size=2)(delayed(process)(str(d.pdb_id).lower(), str(d.chain_id), d.y.numpy()) for d in CB)
OK = {(str(d.pdb_id).lower(), str(d.chain_id)): r for d, (r, e) in zip(CB, RES) if r is not None}
FAIL = [(str(d.pdb_id).lower(), str(d.chain_id), e) for d, (r, e) in zip(CB, RES) if r is None]
ns = np.array([len(r["sibs"]) for r in OK.values()]); WHY = {}
for r in OK.values():
    for k, v in r["why"].items(): WHY[k] = WHY.get(k, 0) + v
print(f"chains processed {len(OK)}/{len(CB)} (failures {FAIL[:5]}) [{(time.time()-t0)/60:.1f}m]")
print(f"chains with a mapped AlphaFold model {int((ns > 0).sum())}/{len(OK)}; no API entry for {sum(r['n_cand'] == 0 for r in OK.values())}; rejected models {WHY}")
for sp in ("train", "val", "test"):
    ks = [(str(d.pdb_id).lower(), str(d.chain_id)) for d in CB if d.split == sp]
    nos = [k for k in ks if k in OK and S321.get(f"{k[0]}_{k[1]}", {}).get("n_sib", 0) == 0]
    print(f"  {sp}: {len(ks)} chains, with a model {sum(len(OK[k]['sibs']) > 0 for k in ks if k in OK)}; without a PDB sibling {len(nos)}, of which with a model {sum(len(OK[k]['sibs']) > 0 for k in nos)}")
sb = [r["sibs"][0] for r in OK.values() if r["sibs"]]
print(f"CA RMSD apo -> model: median {np.median([s['rmsd_all'] for s in sb]):.2f} A (90th pct {np.percentile([s['rmsd_all'] for s in sb], 90):.2f}); "
      f"at the labelled site median {np.nanmedian([s['rmsd_site'] for s in sb]):.2f} A, > 2 A for {np.nanmean([s['rmsd_site'] > 2 for s in sb]):.1%}")
print(f"pLDDT over mapped residues: median {np.median([s['plddt_mean'] for s in sb]):.1f}, < 70 for {np.mean([s['plddt_mean'] < 70 for s in sb]):.1%}; "
      f"at the site median {np.nanmedian([s['plddt_site'] for s in sb]):.1f}, < 70 for {np.nanmean([np.array(s['plddt_site']) < 70 for s in sb]):.1%}")
'''

t = src(7)
t = rep(t, 'OUT.setdefault(k, []).append(dict(sib=s["sib"], res=s["res"], n_map=s["n_map"], n_site_map=s["n_site_map"], rmsd_all=s["rmsd_all"], rmsd_site=s["rmsd_site"],',
        'OUT.setdefault(k, []).append(dict(sib=s["sib"], res=s["res"], n_map=s["n_map"], n_site_map=s["n_site_map"], rmsd_all=s["rmsd_all"], rmsd_site=s["rmsd_site"],\n'
        '                                      plddt_mean=s["plddt_mean"], plddt_site=s["plddt_site"], plddt=torch.from_numpy(s["plddt"]).half(),')
t = rep(t, '("sib", "res", "n_map", "n_site_map", "rmsd_all", "rmsd_site")', '("sib", "res", "n_map", "n_site_map", "rmsd_all", "rmsd_site", "plddt_mean", "plddt_site")')
t = rep(t, 'WORK / "phase321a_siblings.pt"', 'WORK / "phase322a_afdb.pt"')
t = rep(t, 'WORK / "phase321a_summary.json"', 'WORK / "phase322a_summary.json"')
t = rep(t, 'print("saved phase321a_siblings.pt, phase321a_summary.json")', 'print("saved phase322a_afdb.pt, phase322a_summary.json")')
t = rep(t, "rules=dict(max_sib=MAX_SIB, max_cand=MAX_CAND, min_map=MIN_MAP, lig_atoms=LIG_ATOMS, lig_dist=LIG_DIST)", "rules=dict(min_map=MIN_MAP, source=\"AlphaFold DB, best-mapping entry per accession\")")
cells[7]["source"] = t

d = ROOT_OUT / SLUG; d.mkdir(parents=True, exist_ok=True)
o = d / "phase322a_afdb.ipynb"; o.write_text(json.dumps(nb, indent=1) + "\n")
meta = json.load(open(tmp / "321a" / "kernel-metadata.json"))
meta.update(id="blackpearls1/phase322a-afdb", title="Phase322a Afdb", code_file=o.name)
meta["kernel_sources"] = meta["kernel_sources"] + ["blackpearls1/phase321a-siblings"]
(d / "kernel-metadata.json").write_text(json.dumps(meta, indent=2) + "\n"); print("wrote", o)
