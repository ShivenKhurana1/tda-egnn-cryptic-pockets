#!/usr/bin/env python3
"""Phase 313b: featurize the prospective cryptic sites (Phase 313a) in the exact Phase 48 node format, with homology flags.
Selection (fixed before any model result): Phase 313a apo chains with >= 3 post-cutoff cryptic residues, 30-1500 residues, and a NEW site:
at most 20% of its residues were already within ligand contact in any holo structure released before 2024-07-01. One representative per
CryptoBank 95% cluster (most post-cutoff holo partners, then best resolution), as in Phase 308d.
Homology (MMseqs2 easy-search, sens 7.5, e < 1e-3, no identity floor; flags are set per 95% cluster, any member hit counts):
  pool_late  a hit to a Phase 266b pretraining-pool chain released on or after 2024-05-08 (the only training data newer than CryptoBench;
             RCSB release dates). Chains with pool_late are NOT prospective and are excluded from the primary set downstream.
  pool_any   a hit to any pretraining-pool chain (older pool chains only carry pre-cutoff knowledge, which a prospective test may use).
  cb_any     a hit to any CryptoBench chain (train, val or test); cb-clean chains are a new-family subset.
usage: build_nb313b.py <output_root>"""
import json, subprocess, sys, tempfile
from pathlib import Path
ROOT_OUT = Path(sys.argv[1]).resolve(); SLUG = "313b"
HERE = Path(__file__).resolve().parent
tmp = Path(tempfile.mkdtemp())
subprocess.run([sys.executable, str(HERE.parent / "phase308" / "build_nb308d.py"), str(tmp)], check=True, capture_output=True)
nb = json.load(open(tmp / "308d" / "phase308d_cryptobank_graphs.ipynb")); cells = nb["cells"]
src = lambda i: cells[i]["source"] if isinstance(cells[i]["source"], str) else "".join(cells[i]["source"])
def rep(s, old, new):
    assert s.count(old) == 1, old
    return s.replace(old, new)
find = lambda key: next(i for i in range(len(cells)) if key in src(i))
cells[0]["source"] = "# Phase 313b - prospective cryptic sites (post-CryptoBench holo structures) in the Phase 48 node format, with homology flags"

i = find("CryptoBank candidates"); s = src(i)
s = s[:s.index("Z = json.load(gzip.open(locate(\"cryptobank_apo_labels.json.gz\")")] + r'''
Z0 = json.load(gzip.open(locate("cryptobank_apo_labels.json.gz"), "rt"))
for k, s_ in Z0["cryptobench_seqs"].items(): CBSEQ.setdefault(k.upper(), s_)
del Z0
print(f"CryptoBench sequences for homology: {len(CBSEQ)} (blob {len(BLOB['dataset'])})")
Z = json.load(gzip.open(locate("prospective_apo_labels.json.gz"), "rt"))
nov = lambda v: len(set(v["labels"]) & set(v["known"])) / len(v["labels"])
CH = {k: v for k, v in Z["chains"].items() if len(v["labels"]) >= 3 and v["seq"] and 30 <= len(v["seq"]) <= 1500 and v["chain"] and nov(v) <= 0.2}
for k, v in CH.items():
    if v["cluster95"] is None: v["cluster95"] = f"k:{k}"
print(f"prospective candidates (>= 3 labels, 30-1500 aa, novelty <= 0.2): {len(CH):,} chains, {len({v['cluster95'] for v in CH.values()})} clusters, "
      f"{len({v['uniprot'] for v in CH.values()})} uniprots")

clean = torch.load(locate("phase251_clean_centers.pt"), map_location="cpu", weights_only=False)
drop = {(a, b) for a, b in json.load(open(locate("phase266a_pool_exclusions.json")))["drop"]}
pkeys = {(str(k[0]), str(k[1])) for k in clean["order_keys"]} - drop; del clean
b96 = torch.load(locate("phase96_graphs_esm3b.pt"), map_location="cpu", weights_only=False)
POOL = {f"{d.pdb_id}_{d.chain_id}": str(d.seq) for d in b96["dataset"] if (str(d.pdb_id), str(d.chain_id)) in pkeys}; del b96
import gc; gc.collect(); print(f"pretraining pool chains with sequence: {len(POOL)} of {len(pkeys)}")

import subprocess
MMD = Path("/tmp/mm"); MMD.mkdir(exist_ok=True)
subprocess.run(f"wget -q https://github.com/soedinglab/MMseqs2/releases/download/20-ae60e/mmseqs-linux-avx2.tar.gz -O {MMD}/m.tgz && tar xzf {MMD}/m.tgz -C {MMD}", shell=True, check=True)
with open(MMD / "q.fa", "w") as f:
    for k, v in CH.items(): f.write(f">{k}\n{v['seq']}\n")
def search(name, targets):
    with open(MMD / f"{name}.fa", "w") as f:
        for k, s_ in targets.items(): f.write(f">{k}\n{s_}\n")
    subprocess.run([str(MMD / "mmseqs/bin/mmseqs"), "easy-search", str(MMD / "q.fa"), str(MMD / f"{name}.fa"), str(MMD / f"{name}.m8"), str(MMD / f"tmp_{name}"),
                    "-s", "7.5", "-e", "1e-3", "--max-seqs", "300", "--threads", str(os.cpu_count()), "-v", "1"], check=True)
    H = {}
    for l in open(MMD / f"{name}.m8"):
        f_ = l.split("\t"); H.setdefault(f_[0], []).append((f_[1], float(f_[2])))
    return H
H_cb, H_pool = search("cb", CBSEQ), search("pool", POOL)
hit_ids = sorted({t.split("_")[0].upper() for hs in H_pool.values() for t, _ in hs})
REL = {}
for j in range(0, len(hit_ids), 300):
    q = '{entries(entry_ids:%s){rcsb_id rcsb_accession_info{initial_release_date}}}' % json.dumps(hit_ids[j:j + 300])
    r = json.loads(urllib.request.urlopen(urllib.request.Request("https://data.rcsb.org/graphql", data=json.dumps({"query": q}).encode(),
                                                                 headers={"Content-Type": "application/json"}), timeout=120).read())
    for e in r["data"]["entries"]: REL[e["rcsb_id"]] = e["rcsb_accession_info"]["initial_release_date"][:10]
assert len(REL) == len(hit_ids), (len(REL), len(hit_ids))
late = lambda t: REL[t.split("_")[0].upper()] >= "2024-05-08"
clu = lambda pred: {CH[k]["cluster95"] for k in CH if pred(k)}
c_late = clu(lambda k: any(late(t) for t, _ in H_pool.get(k, []))); c_pool = clu(lambda k: k in H_pool); c_cb = clu(lambda k: k in H_cb)
TIER = {k: dict(pool_late=v["cluster95"] in c_late, pool_any=v["cluster95"] in c_pool, cb_any=v["cluster95"] in c_cb,
                pool_late_hits=sorted({t for t, _ in H_pool.get(k, []) if late(t)})[:10],
                cb_best_ident=max([fi for _, fi in H_cb.get(k, [])], default=0.0)) for k, v in CH.items()}
rep_of = {}
for k, v in sorted(CH.items(), key=lambda kv: (-kv[1]["n_holo"], kv[1]["resolution"] if kv[1]["resolution"] == kv[1]["resolution"] else 9.9, kv[0])):
    rep_of.setdefault(v["cluster95"], k)
R_ = list(rep_of.values())
print(f"representatives {len(R_)}: pool_late {sum(TIER[k]['pool_late'] for k in R_)}, pool_any {sum(TIER[k]['pool_any'] for k in R_)}, "
      f"cb_any {sum(TIER[k]['cb_any'] for k in R_)}; prospective (no pool_late) {sum(not TIER[k]['pool_late'] for k in R_)}, "
      f"of which CryptoBench-clean {sum(not TIER[k]['pool_late'] and not TIER[k]['cb_any'] for k in R_)}")
units = [dict(apo_id=k.split("_")[0].lower(), apo_chain=CH[k]["chain"], pocket_resnums=set(CH[k]["labels"]), pRMSD=None, split="extra",
              key=k, cluster95=CH[k]["cluster95"], uniprot=CH[k]["uniprot"], n_holo=CH[k]["n_holo"]) for k in R_]
'''
cells[i]["source"] = s

i = find('p = WORK / "phase308d_cryptobank_graphs.pt"'); s = src(i)
s = rep(s, 'p = WORK / "phase308d_cryptobank_graphs.pt"', 'p = WORK / "phase313b_prospective_graphs.pt"')
s = rep(s, '"source": "CryptoBank (Martinez et al., Zenodo 19099155, CC-BY-4.0), homology-clean vs CryptoBench"',
        '"source": "CryptoBank (Martinez et al., Zenodo 19099155, CC-BY-4.0), prospective cryptic sites (holo released >= 2024-07-01)"')
s = rep(s, '''json.dump([dict(key=d.cb_key, pdb_id=d.pdb_id, chain=d.chain_id, cluster95=d.cluster95, uniprot=d.uniprot, n=int(d.num_nodes), pos=int(d.y.sum()))
           for d in dataset], open(WORK / "phase308d_manifest.json", "w"), indent=0)''',
        '''json.dump([dict(key=d.cb_key, pdb_id=d.pdb_id, chain=d.chain_id, cluster95=d.cluster95, uniprot=d.uniprot, n=int(d.num_nodes), pos=int(d.y.sum()),
                labels=CH[d.cb_key]["labels"], known=CH[d.cb_key]["known"], apo_release=CH[d.cb_key]["apo_release"],
                first_post_release=CH[d.cb_key]["first_post_release"], holos=CH[d.cb_key]["holos"], ligands=CH[d.cb_key]["ligands"], **TIER[d.cb_key])
           for d in dataset], open(WORK / "phase313b_manifest.json", "w"), indent=0)''')
cells[i]["source"] = s

d = ROOT_OUT / SLUG; d.mkdir(parents=True, exist_ok=True)
o = d / "phase313b_prospective_graphs.ipynb"; o.write_text(json.dumps(nb, indent=1) + "\n")
meta = json.load(open(tmp / "308d" / "kernel-metadata.json"))
meta.update(id="blackpearls1/phase313b-prospective-graphs", title="Phase313b Prospective Graphs", code_file=o.name)
meta["kernel_sources"] = meta["kernel_sources"] + ["blackpearls1/phase313a-prospective-extract", "blackpearls1/tda-egnn-phase96-esm-dihedral-esm3b-v3",
                                                   "blackpearls1/phase251-clean-centers", "blackpearls1/phase266a-pool-exclusions"]
(d / "kernel-metadata.json").write_text(json.dumps(meta, indent=2) + "\n"); print("wrote", o)
