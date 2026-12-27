#!/usr/bin/env python3
"""Phase 312: holo-structure oracle. How much would the final model gain on cryptic sites if it saw the open (ligand-bound) state?
This is the ceiling for any conformation-sampling approach (MD, BioEmu, AF2 subsampling): if the trained model cannot find a cryptic
pocket even in the structure where it is open, generating open states cannot help.
Training is identical to Phase 310 seeds 0-7 (stack3, early stopping on val). At test time each of the 182 test chains is also scored on
its main holo chain (CryptoBench is_main_holo_structure), mapped onto the apo residues by sequence alignment (identical residues only).
Unmapped apo residues keep their apo atoms, superposed onto the holo frame (Kabsch on mapped CA). Ligand atoms are never used. Sequence
features (one-hot, ESM2-3B, ESM2-650M, ProtT5) are unchanged; every structure-derived input is recomputed with Phase 48's code:
  apo_re       apo structure through the same recompute path (checks the path reproduces the stored features)
  holo_struct  holo CA graph, edges, dihedrals and topology; apo 3Di for SaProt
  holo_3di     apo structure; holo 3Di for SaProt (Phase 301's oracle, but at test time on a trained model)
  holo_all     both
PRE-REGISTERED: PRIMARY = per-protein ROC-AUC on the 16 strictly cryptic test proteins (Phase 276 rule, main-site labels, the site the
main holo opens), 8-model ensemble, holo_all minus apo_re; per-seed paired t and Wilcoxon reported. Decision rule for the next step:
gain >= +0.10 -> conformational sampling has real headroom (build BioEmu ensembles); gain <= +0.03 -> the conformational route is
closed; in between -> look at per-protein detail before deciding. Secondary: the same on the other 166 test proteins (official labels),
pooled PR/ROC on all 182, and each single-input variant.
usage: build_nb312.py <output_root>"""
import json, subprocess, sys, tempfile
from pathlib import Path
ROOT_OUT = Path(sys.argv[1]).resolve(); SLUG = "312"
HERE = Path(__file__).resolve().parent
tmp = Path(tempfile.mkdtemp())
subprocess.run([sys.executable, str(HERE.parent / "phase310" / "build_nb310.py"), str(tmp)], check=True, capture_output=True)
nb = json.load(open(tmp / "310" / "phase310_stack3_16seed_test.ipynb")); cells = nb["cells"]
nb48 = json.load(open(HERE.parents[1] / "archived scripts" / "phase48_cryptobench_ingestion_esm3b.ipynb"))
topo48 = "".join(nb48["cells"][10]["source"]); assert "def topo_for_chain" in topo48
topo48 = topo48.replace("TOPO_DIM", "TOPO_DIM48")         # keep the notebook's TOPO_DIM (34 kept columns) untouched
src = lambda i: cells[i]["source"] if isinstance(cells[i]["source"], str) else "".join(cells[i]["source"])
def rep(s, old, new):
    assert s.count(old) == 1, old
    return s.replace(old, new)
find = lambda key: next(i for i in range(len(cells)) if key in src(i))
cells[0]["source"] = "# Phase 312 - holo-structure oracle: the final model scored on the ligand-bound state of each test protein\n"

i = find("!pip install"); cells[i]["source"] = src(i).rstrip("\n") + "\n!pip install -q gudhi   # 3.10.1 has no Python 3.13 wheel; the apo recompute check compares against the stored features\n"

i = find("for d in dataset: del d.a3di"); cells[i]["source"] = rep(src(i), "for d in dataset: del d.a3di\n", r'''
# ---- Phase 312: holo-state inputs for the test chains ----
import os, gudhi
from Bio.PDB import PPBuilder
from scipy.spatial import cKDTree
from joblib import Parallel, delayed
''' + topo48 + r'''

def chain_parse(path, cid):                         # Phase 48 parse_unit residue/atom rule + dihedrals_for encoding
    parser = MMCIFParser(QUIET=True) if ".cif" in path.name else PDBParser(QUIET=True, PERMISSIVE=True)
    with gzip.open(path, "rt") as fh: model = next(parser.get_structure("s", fh).get_models())
    ch = model[cid]; res = [r for r in ch if r.get_resname().strip().upper() in AA1 and "CA" in r]
    seq = "".join(AA1[r.get_resname().strip().upper()] for r in res)
    ca = np.asarray([r["CA"].coord for r in res], dtype=np.float32)
    per = [np.asarray([a.coord for a in r.get_unpacked_list() if a.element not in ("H", "D")], dtype=np.float32).reshape(-1, 3) for r in res]
    ppmap = {}
    for pp in PPBuilder().build_peptides(ch, aa_only=False):
        for r_, (phi, psi) in zip(pp, pp.get_phi_psi_list()): ppmap[r_.id] = (phi, psi)
    ang = [ppmap.get(r.id, (None, None)) for r in res]
    def enc(a):
        v = torch.tensor([x if x is not None else 0.0 for x in a], dtype=torch.float32)
        m = torch.tensor([x is not None for x in a], dtype=torch.float32)
        return torch.stack([torch.sin(v) * m, torch.cos(v) * m], dim=1), m.unsqueeze(1)
    pf, pm = enc([a[0] for a in ang]); sf, sm = enc([a[1] for a in ang])
    return seq, ca, per, torch.cat([pf, sf, pm, sm], dim=1)

def radius_graph_capped(pos, r, max_neighbors=32):  # Phase 48 cell 18, verbatim
    n = pos.size(0); pos = pos - pos.mean(dim=0, keepdim=True)
    dist = torch.cdist(pos, pos).clone(); dist.fill_diagonal_(float("inf"))
    mask = dist <= r
    if max_neighbors is not None and max_neighbors < n:
        _, knn = torch.topk(dist, max_neighbors, dim=1, largest=False)
        keep_ = torch.zeros_like(mask); keep_.scatter_(1, knn, True); mask &= keep_
    mask = mask | mask.t(); tgt, src = mask.nonzero(as_tuple=True)
    return torch.stack([src, tgt], dim=0).long()
def graph_of(ca):
    pos = torch.from_numpy(ca).float(); pos = pos - pos.mean(0, keepdim=True); ei = radius_graph_capped(pos, 8.0, 32)
    d_ = (pos[ei[0]] - pos[ei[1]]).norm(dim=1, keepdim=True); sep = (ei[0] - ei[1]).abs().float().unsqueeze(1)
    return pos, ei, torch.cat([d_, torch.log1p(sep)], 1)
def kabsch(P, Q):                                   # R, t minimising |P R^T + t - Q|
    pc, qc = P.mean(0), Q.mean(0); U, S, Vt = np.linalg.svd((P - pc).T @ (Q - qc))
    D = np.diag([1.0, 1.0, np.sign(np.linalg.det(Vt.T @ U.T))]); R = Vt.T @ D @ U.T
    return R, qc - R @ pc

TEST = splits["test"]
main_of = {pid: next(e for e in ents if e.get("is_main_holo_structure")) for pid, ents in cb_dataset.items()}
hneed = sorted({main_of[str(d.pdb_id)]["holo_pdb_id"].lower() for d in TEST})
with ThreadPoolExecutor(max_workers=16) as ex: paths.update({p: f for p, f in ex.map(fetch, hneed) if f})
REC, HSTAT, hfail = {}, {}, []
for d in TEST:
    pid, cid = str(d.pdb_id), str(d.chain_id); key = (pid.lower(), cid); m = main_of[pid]; hp, hc = m["holo_pdb_id"].lower(), m["holo_chain"]
    try:
        aseq, aca, aper, adih = chain_parse(paths[pid], cid); assert len(aseq) == d.num_nodes
        hseq, hca, hper, hdih = chain_parse(paths[hp], hc)
        a = al.align(aseq, hseq)[0]; mp = {}
        for (s0, s1), (q0, q1) in zip(*a.aligned):
            for i_, j_ in zip(range(s0, s1), range(q0, q1)):
                if aseq[i_] == hseq[j_]: mp[i_] = j_
        ii = np.array(sorted(mp)); jj = np.array([mp[k] for k in ii]); assert len(ii) >= 0.5 * len(aseq), f"only {len(ii)}/{len(aseq)} mapped"
        R, t = kabsch(aca[ii].astype(np.float64), hca[jj].astype(np.float64))
        ca_h = (aca @ R.T + t).astype(np.float32); ca_h[ii] = hca[jj]
        per_h = [(p @ R.T + t).astype(np.float32) for p in aper]
        for i_, j_ in mp.items(): per_h[i_] = hper[j_]
        dih_h = adih.clone(); dih_h[torch.from_numpy(ii)] = hdih[torch.from_numpy(jj)]
        dev = np.linalg.norm((aca[ii] @ R.T + t) - hca[jj], axis=1); pk = d.y_main.numpy()[ii] > 0
        HSTAT[key] = dict(holo=f"{hp}_{hc}", n=len(aseq), n_map=len(ii), rmsd_all=float(np.sqrt((dev ** 2).mean())),
                          rmsd_site=float(np.sqrt((dev[pk] ** 2).mean())) if pk.any() else float("nan"), n_site_mapped=int(pk.sum()),
                          n_site=int(d.y_main.sum()))
        REC[key] = dict(aca=aca, aper=aper, adih=adih, ca_h=ca_h, per_h=per_h, dih_h=dih_h, map=mp, hp=hp, hc=hc)
    except Exception as e: hfail.append((pid, hp, hc, f"{type(e).__name__}: {e}"))
print(f"holo structures mapped for {len(REC)}/{len(TEST)} test chains; failures {hfail}")
print(f"mapped residues {sum(s['n_map'] for s in HSTAT.values())}/{sum(s['n'] for s in HSTAT.values())}; "
      f"median CA RMSD apo->holo all {np.median([s['rmsd_all'] for s in HSTAT.values()]):.2f} A, "
      f"site {np.nanmedian([s['rmsd_site'] for s in HSTAT.values()]):.2f} A")

KEYS = list(REC); t_ = time.time()
T_a = Parallel(n_jobs=os.cpu_count() or 2)(delayed(topo_for_chain)(REC[k]["aca"], REC[k]["aper"]) for k in KEYS)
T_h = Parallel(n_jobs=os.cpu_count() or 2)(delayed(topo_for_chain)(REC[k]["ca_h"], REC[k]["per_h"]) for k in KEYS)
print(f"topology for {len(KEYS)} chains x 2 states [{(time.time()-t_)/60:.1f}m]")
name_to_col = {n: i for i, n in enumerate(TOPO_NAMES)}; keep_idx = [name_to_col[n] for n in blob["topo_names"]]
assert len(keep_idx) == TOPO_DIM
tz = lambda T: torch.from_numpy(((T[:, keep_idx] - blob["topo_mean"]) / blob["topo_std"]).astype(np.float32))
byk = {(str(d.pdb_id).lower(), str(d.chain_id)): d for d in TEST}
HOLO = {}; chk = dict(topo=0.0, dih=0.0, pos=0.0, edges_equal=0)
for k, Ta, Th in zip(KEYS, T_a, T_h):
    r, d = REC[k], byk[k]
    pa, ea_i, ea_a = graph_of(r["aca"]); ph, eh_i, eh_a = graph_of(r["ca_h"])
    HOLO[k] = dict(dih_a=r["adih"], topo_a=tz(Ta), pos_a=pa, ei_a=ea_i, ea_a=ea_a, dih_h=r["dih_h"], topo_h=tz(Th), pos_h=ph, ei_h=eh_i, ea_h=eh_a)
    chk["topo"] = max(chk["topo"], float((HOLO[k]["topo_a"] - d.x[:, N_PRE:N_PRE + TOPO_DIM]).abs().max()))
    chk["dih"] = max(chk["dih"], float((r["adih"] - d.x[:, 21:27]).abs().max()))
    chk["pos"] = max(chk["pos"], float((pa - d.pos).abs().max())); chk["edges_equal"] += int(torch.equal(ea_i, d.edge_index))
print(f"apo recompute vs stored features: max |topology z| diff {chk['topo']:.2e}, max |dihedral| diff {chk['dih']:.2e}, "
      f"max |pos| diff {chk['pos']:.2e}, identical edge sets {chk['edges_equal']}/{len(KEYS)}")

HIN = FSD / "holo_in"; HIN.mkdir(exist_ok=True); hname = {}
for k in KEYS:
    r = REC[k]; path = paths[r["hp"]]; parser = MMCIFParser(QUIET=True) if ".cif" in path.name else PDBParser(QUIET=True, PERMISSIVE=True)
    try:
        with gzip.open(path, "rt") as fh: st = parser.get_structure(r["hp"], fh)
        m0 = next(st.get_models()); chain = m0[r["hc"]]; keep = {id(x) for x in chain if x.get_resname().strip().upper() in AA1 and "CA" in x}
        class SelH(Select):                         # Phase 301 holo writer
            def accept_model(self, mo): return mo is m0
            def accept_chain(self, ch): return ch is chain
            def accept_residue(self, x): return id(x) in keep
        if len(r["hc"]) > 1: chain.id = next(x for x in "zyxwvutsrqponmlkjihgfedcba" if x not in {c.id for c in m0})
        nm = f"{k[0]}_{k[1]}__holo"; io = PDBIO(); io.set_structure(st); io.save(str(HIN / f"{nm}.pdb"), SelH()); hname[k] = nm
    except Exception as e: print("holo write failed:", k, type(e).__name__)
subprocess.run([FS, "structureto3didescriptor", "-v", "0", "--threads", "4", "--chain-name-mode", "1", str(HIN), str(FSD / "holo.tsv")], check=True)
H3 = {}
for line in open(FSD / "holo.tsv"):
    f = line.rstrip("\n").split("\t"); H3[f[0].split(".pdb")[0]] = (f[1], f[2])
HF_REV = dict([("facebook/esm2_t33_650M_UR50D", "08e4846e537177426273712802403f7ba8261b6c"), ("facebook/esm2_t36_3B_UR50D", "476b639933c8baad5ad09a60ac1a87f987b656fc"), ("westlake-repl/SaProt_650M_PDB", "6f7468fdd0cdffe7e780bd4f57fa291df6b01867"), ("Rostlab/prot_t5_xl_half_uniref50-enc", "94a6abc029ae13029317b140b7424e012bf8dfbf"), ("Rostlab/ProstT5", "d7d097d5bf9a993ab8f68488b4681d6ca70db9e5"), ("ElnaggarLab/ankh-large", "74b371dbfa3ee0a05d32ae74df0c2e0b82d6b9a6")])   # Phase 407: HuggingFace repositories are mutable; pin the commit, not the branch
sap = EsmModel.from_pretrained("westlake-repl/SaProt_650M_PDB", revision=HF_REV["westlake-repl/SaProt_650M_PDB"], add_pooling_layer=False).to(DEVICE).eval()
n3 = n3m = n3c = 0
for k in KEYS:
    d = byk[k]; seq = seq_of(str(d.pdb_id), str(d.chain_id)); tdi = list(d.a3di); hs, mp = H3.get(hname.get(k)), REC[k]["map"]
    if hs is not None:
        hseq_fs, t3 = hs; a = al.align(seq, hseq_fs)[0]
        for (s0, s1), (q0, q1) in zip(*a.aligned):
            for i_, j_ in zip(range(s0, s1), range(q0, q1)):
                if seq[i_] == hseq_fs[j_]: n3c += int(tdi[i_] != t3[j_].lower()); tdi[i_] = t3[j_].lower(); n3m += 1
    n3 += len(seq); HOLO[k]["plm4_h"] = saprot_embed("".join(x + y for x, y in zip(seq, tdi))).half().cpu()
del sap; torch.cuda.empty_cache()
print(f"holo 3Di mapped for {n3m}/{n3} residues, letter changed at {n3c/max(n3m,1):.1%}")
for d in dataset: del d.a3di
''')

i = find("ARMS = [("); t = src(i)
t = rep(t, 'ARMS = [("stack3", {})]', '''ARMS = [("stack3", {})]
VARIANTS = {"apo_re": ("a", False), "holo_struct": ("h", False), "holo_3di": (None, True), "holo_all": ("h", True)}

@torch.no_grad()
def predict_holo(model):
    out = {v: {} for v in VARIANTS}
    for d in splits["test"]:
        k = (str(d.pdb_id).lower(), str(d.chain_id)); H = HOLO.get(k)
        if H is None: continue
        for v, (s, h3) in VARIANTS.items():
            b = d.clone()
            if s:
                b.x = b.x.clone(); b.x[:, 21:27] = H[f"dih_{s}"]; b.x[:, N_PRE:N_PRE + TOPO_DIM] = H[f"topo_{s}"]
                b.pos, b.edge_index, b.edge_attr = H[f"pos_{s}"], H[f"ei_{s}"], H[f"ea_{s}"]
            if h3: b.plm4_emb = H["plm4_h"]
            lg, _ = model(b.to(DEVICE)); out[v][k] = torch.sigmoid(lg).cpu().numpy().astype(np.float32)
    return out''')
t = rep(t, "for seed in range(16):", "for seed in range(8):")
t = rep(t, '"test": predict_split(model, "test"),', '"test": predict_split(model, "test"), "holo": predict_holo(model),')
t = rep(t, 'locate(f"pretrain266_full_seed{seed % 8}.pt")', 'locate(f"pretrain266_full_seed{seed}.pt")')
t = rep(t, '        torch.save(ALL, WORK / "phase310_test_preds.pt")', '        ALL["holo_stats"] = HSTAT; torch.save(ALL, WORK / "phase312_holo_preds.pt")')
cells[i]["source"] = t

d = ROOT_OUT / SLUG; d.mkdir(parents=True, exist_ok=True)
o = d / "phase312_holo_oracle.ipynb"; o.write_text(json.dumps(nb, indent=1) + "\n")
meta = json.load(open(tmp / "310" / "kernel-metadata.json"))
meta.update(id="blackpearls1/phase312-holo-oracle", title="Phase312 Holo Oracle", code_file=o.name)
(d / "kernel-metadata.json").write_text(json.dumps(meta, indent=2) + "\n"); print("wrote", o)
