#!/usr/bin/env python3
"""Phase 321e: ligand-free sibling structures for the external evaluation sets (data step, CPU), so every reported number can use the
deployed sibling-averaged inference (Phase 321b/c). Same rules and code as Phase 321a, applied to: the 34 PocketMiner test chains (Phase
277a graphs, PocketMiner's own cleaned apo files), the 99 cryptic-site-benchmark chains (Phase 277b graphs, RCSB apo entries) and the 48
Phase 313b prospective chains (RCSB apo entries). UniProt accession: the benchmark entry's accession (CSB), the CryptoBank manifest (prospective),
or RCSB's mapping of the apo entry's chain (PocketMiner). Excluded entries: the chain's own apo entry and its known holo entries (CSB: the
benchmark's holo; prospective: the CryptoBank holos). Release cutoff: siblings released before 2024-05-08 (CryptoBench's newest entry) for the
two Phase 277 sets; for a prospective chain, before the release of its first post-cutoff holo structure, so no sibling can post-date the
discovery of the site. Leak guard, mapping rule, diversity pick and the Phase 48 structure recompute are Phase 321a's, unchanged.
The apo-recompute check is reported (and the CA-position check asserted) rather than asserted in full, because the external graphs were built
by Phase 277a/b and 313b rather than Phase 48 itself. Output phase321e_siblings.pt (keys "<pdb>_<chain>", lowercase pdb id, plus a key -> set map).
usage: build_nb321e.py <output_root>"""
import json, subprocess, sys, tempfile
from pathlib import Path
ROOT_OUT = Path(sys.argv[1]).resolve(); SLUG = "321e"
HERE = Path(__file__).resolve().parent
tmp = Path(tempfile.mkdtemp())
subprocess.run([sys.executable, str(HERE / "build_nb321a.py"), str(tmp)], check=True, capture_output=True)
nb = json.load(open(tmp / "321a" / "phase321a_siblings.ipynb")); cells = nb["cells"]
src = lambda i: cells[i]["source"] if isinstance(cells[i]["source"], str) else "".join(cells[i]["source"])
def rep(s, old, new):
    assert s.count(old) == 1, old[:80]
    return s.replace(old, new)
MAN = {m["key"]: m for m in json.load(open(HERE.parent / "phase313" / "phase313b_manifest.json"))}
PRO = {k: dict(holos=sorted({h.split("_")[0].lower() for h in m["holos"]}), cut=m["first_post_release"]) for k, m in MAN.items()}
ENTRIES = json.load(open(HERE.parent / "phase277" / "cryptic_entries.json"))
CSB = {}
for e in ENTRIES:
    r = CSB.setdefault(f"{e['apo'].lower()}_{e['apo_chain']}", dict(acc=e["accession"], holos=[])); r["holos"] = sorted(set(r["holos"]) | {e["holo"].lower()})

cells[0]["source"] = "# Phase 321e - ligand-free sibling structures for the external sets (PocketMiner, cryptic-site benchmark, prospective), Phase 321a rules\n"

# ---- cell 2: setup. External chains instead of CryptoBench; per-chain accession, excluded entries and release cutoff ----
s = src(2)
a = s.index("UNI = json.loads("); b = s.index("\n", a); s = s[:a] + "UNI, HOLO, CUT = {}, {}, {}" + s[b:]
s = s.replace("CUTOFF = \"2024-05-08\";", "CUTOFF = \"2024-05-08\"; CUT_DEFAULT = CUTOFF;")
old = s[s.index('blob = torch.load(locate("phase48_cryptobench_graphs_esm3b.pt")'):]
new = r'''blob = torch.load(locate("phase48_cryptobench_graphs_esm3b.pt"), map_location="cpu", weights_only=False)
TOPO_NAMES_KEPT = list(blob["topo_names"]); T_MU, T_SD = np.asarray(blob["topo_mean"]), np.asarray(blob["topo_std"])
N_PRE = int(blob["n_pre_topo"]); AAB = blob["aa_alphabet"]; del blob
onehot_seq = lambda d: "".join(AAB[j] for j in d.x[:, :21].argmax(1).tolist())
PRO = json.loads(%s); CSBM = json.loads(%s)
AA1 = {"ALA":"A","ARG":"R","ASN":"N","ASP":"D","CYS":"C","GLN":"Q","GLU":"E","GLY":"G","HIS":"H","ILE":"I","LEU":"L","LYS":"K",
       "MET":"M","PHE":"F","PRO":"P","SER":"S","THR":"T","TRP":"W","TYR":"Y","VAL":"V","MSE":"M"}
def chain_seq_of(path, cid):
    parser = MMCIFParser(QUIET=True) if ".cif" in path.name else PDBParser(QUIET=True, PERMISSIVE=True)
    with gzip.open(path, "rt") as fh: model = next(parser.get_structure("x", fh).get_models())
    return "".join(AA1[r.get_resname().strip().upper()] for r in model[cid] if r.get_resname().strip().upper() in AA1 and "CA" in r)
def fetch_json(url, tries=5):
    for i in range(tries):
        try:
            with urllib.request.urlopen(url, timeout=120) as r: return json.loads(r.read().decode())
        except Exception: time.sleep(5 * (i + 1))
    raise RuntimeError(url)
APO_PATHS = {}; CB = []; BAD = []
# PocketMiner (Phase 277a graphs; PocketMiner's own cleaned apo files, chain choice as in Phase 277a/311)
import io
PMBASE = "https://raw.githubusercontent.com/Mickdub/gvp/187062df3c94127e991669768009141a08fd5d8b/data/pm-dataset"
pm_ids = [str(x) for x in np.load(io.BytesIO(urllib.request.urlopen(f"{PMBASE}/test_apo_ids_with_chainids.npy", timeout=60).read()))]
pm_files = [f["name"] for f in fetch_json("https://api.github.com/repos/Mickdub/gvp/contents/data/pm-dataset/apo-structures?ref=187062df3c94127e991669768009141a08fd5d8b")]
def pm_match(idc):
    pid, ch = idc[:4], idc[4:]
    cands = [f for f in pm_files if f.lower().startswith(pid.lower())]
    exact = [f for f in cands if f[:len(pid) + len(ch)].lower() == (pid + ch).lower()]
    return exact[0] if exact else (cands[0] if len(cands) == 1 else None)
def pm_chain(model, ch_hint):
    chains = list(model); chain = next((c for c in chains if c.id == ch_hint), None) if ch_hint else None
    return chain or max(chains, key=lambda c: sum(1 for r in c if r.get_resname().strip().upper() in AA1 and "CA" in r))
G = torch.load(locate("phase277_pocketminer_graphs.pt"), map_location="cpu", weights_only=False)["dataset"]
for d in G:
    try:
        idc = next(x for x in pm_ids if x[:4] == str(d.pdb_id) and (x[4:] or "A") == str(d.chain_id))
        raw = urllib.request.urlopen(f"{PMBASE}/apo-structures/{pm_match(idc)}", timeout=60).read()
        uid = f"pm_{idc}"; p = RAW / f"{uid}.pdb.gz"; p.write_bytes(gzip.compress(raw))
        with gzip.open(p, "rt") as fh: m0 = next(PDBParser(QUIET=True, PERMISSIVE=True).get_structure(uid, fh).get_models())
        cid = pm_chain(m0, idc[4:]).id
        if chain_seq_of(p, cid) != onehot_seq(d): BAD.append(("pocketminer", str(d.pdb_id), "sequence mismatch")); continue
        d.ext_set, d.pdb_id, d.chain_id, d.apo_uid, d.apo_cid = "pocketminer", idc[:4].lower(), str(d.chain_id), uid, cid
        d.rcsb_chain = cid; APO_PATHS[uid] = p; CB.append(d)
    except Exception as e: BAD.append(("pocketminer", str(d.pdb_id), type(e).__name__))
# PocketMiner accessions: RCSB's UniProt mapping of the apo entry, entity containing the chain used
Q = "query($ids:[String!]!){entries(entry_ids:$ids){rcsb_id polymer_entities{rcsb_polymer_entity_container_identifiers{auth_asym_ids uniprot_ids}}}}"
pm = [d for d in CB if d.ext_set == "pocketminer"]; ids = sorted({str(d.pdb_id).upper() for d in pm})
r = post_json("https://data.rcsb.org/graphql", {"query": Q, "variables": {"ids": ids}}) or {}
ENTS = {e["rcsb_id"].lower(): e["polymer_entities"] or [] for e in (r.get("data", {}).get("entries") or []) if e}
for d in pm:
    acc = None
    for e in ENTS.get(str(d.pdb_id).lower(), []):
        c = e["rcsb_polymer_entity_container_identifiers"]
        if c.get("uniprot_ids") and d.rcsb_chain in (c.get("auth_asym_ids") or []): acc = c["uniprot_ids"][0]; break
    if acc is None:
        for e in ENTS.get(str(d.pdb_id).lower(), []):
            c = e["rcsb_polymer_entity_container_identifiers"]
            if c.get("uniprot_ids"): acc = c["uniprot_ids"][0]; break
    k = (str(d.pdb_id).lower(), str(d.chain_id)); UNI[k] = acc; HOLO[k] = []; CUT[k] = CUT_DEFAULT
print(f"PocketMiner: {len(pm)} chains attached, accession found for {sum(UNI[(str(d.pdb_id).lower(), str(d.chain_id))] is not None for d in pm)}")
# cryptic-site benchmark (Phase 277b graphs; RCSB apo entries; accession and holo from the benchmark's entry table)
G = torch.load(locate("phase277b_csb_cryptic_graphs.pt"), map_location="cpu", weights_only=False)["dataset"]
need0 = sorted({str(d.pdb_id).lower() for d in G})
G2 = torch.load(locate("phase313b_prospective_graphs.pt"), map_location="cpu", weights_only=False)["dataset"]
need0 = sorted(set(need0) | {str(d.pdb_id).lower() for d in G2})
with ThreadPoolExecutor(16) as ex: P0 = dict(ex.map(fetch, need0))
SEEN = {}
for d in G:
    pid, cid = str(d.pdb_id).lower(), str(d.chain_id); k = (pid, cid); m = CSBM.get(f"{pid}_{cid}")
    try:
        p = P0[pid]; assert p is not None and m is not None
        if chain_seq_of(p, cid) != onehot_seq(d): BAD.append(("csb_cryptic", pid, "sequence mismatch")); continue
        if k in SEEN:   # the benchmark lists one chain twice (two sites): one graph, labels united for the leak guard, holos united
            SEEN[k].y = torch.maximum(SEEN[k].y, d.y); HOLO[k] = sorted(set(HOLO[k]) | set(m["holos"])); print("merged duplicate benchmark chain", k); continue
        d.ext_set, d.pdb_id, d.apo_uid, d.apo_cid = "csb_cryptic", pid, pid, cid; APO_PATHS[pid] = p; CB.append(d); SEEN[k] = d
        UNI[k] = m["acc"]; HOLO[k] = list(m["holos"]); CUT[k] = CUT_DEFAULT
    except Exception as e: BAD.append(("csb_cryptic", pid, type(e).__name__))
# prospective (Phase 313b graphs; RCSB apo entries; accession, holos and the first post-cutoff holo release from the manifest)
for d in G2:
    pid, cid = str(d.pdb_id).lower(), str(d.chain_id); k = (pid, cid); m = PRO.get(str(d.cb_key))
    try:
        p = P0[pid]; assert p is not None and m is not None
        if chain_seq_of(p, cid) != onehot_seq(d): BAD.append(("prospective", pid, "sequence mismatch")); continue
        d.ext_set, d.pdb_id, d.apo_uid, d.apo_cid = "prospective", pid, pid, cid; APO_PATHS[pid] = p; CB.append(d)
        UNI[k] = str(d.uniprot); HOLO[k] = m["holos"]; CUT[k] = m["cut"]
    except Exception as e: BAD.append(("prospective", pid, type(e).__name__))
keys = [(str(d.pdb_id).lower(), str(d.chain_id)) for d in CB]; assert len(set(keys)) == len(keys), "duplicate chain key across sets"
print(f"external chains {len(CB)} ({ {s_: sum(d.ext_set == s_ for d in CB) for s_ in ('pocketminer', 'csb_cryptic', 'prospective')} }); failures {BAD}")
print(f"kept topology columns {len(TOPO_NAMES_KEPT)}; pre-topology columns {N_PRE}")
''' % (json.dumps(json.dumps(PRO)), json.dumps(json.dumps(CSB)))
s = s.replace(old, new)
cells[2]["source"] = s

# ---- cell 5: candidates. Accession per (pdb, chain); per-accession search cutoff = latest chain cutoff; per-entry release date; per-chain filter ----
s = src(5)
s = rep(s, "UNIS = sorted({UNI[str(d.pdb_id).lower()] for d in CB}); t0 = time.time()",
        "CUT_ACC = {}\nfor k_, a_ in UNI.items():\n    if a_: CUT_ACC[a_] = max(CUT_ACC.get(a_, \"\"), CUT[k_])\nUNIS = sorted(CUT_ACC); t0 = time.time()")
s = rep(s, '"operator": "less", "value": CUTOFF}}]', '"operator": "less", "value": CUT_ACC[acc]}}]')
s = rep(s, "entry{rcsb_entry_info{resolution_combined}}}}", "entry{rcsb_entry_info{resolution_combined} rcsb_accession_info{initial_release_date}}}}")
s = rep(s, "CHAINS[e[\"rcsb_id\"]] = (e[\"rcsb_polymer_entity_container_identifiers\"][\"auth_asym_ids\"][0], float(res[0]) if res else 9.9)",
        "CHAINS[e[\"rcsb_id\"]] = (e[\"rcsb_polymer_entity_container_identifiers\"][\"auth_asym_ids\"][0], float(res[0]) if res else 9.9, (e[\"entry\"][\"rcsb_accession_info\"] or {}).get(\"initial_release_date\", \"9999\")[:10])")
s = rep(s, "    pid, cid = str(d.pdb_id).lower(), str(d.chain_id); own = {pid} | set(HOLO[pid]); seen = set(); c = []\n    for e in ENT[UNI[pid]]:",
        "    pid, cid = str(d.pdb_id).lower(), str(d.chain_id); own = {pid} | set(HOLO[(pid, cid)]); seen = set(); c = []\n    for e in (ENT.get(UNI[(pid, cid)], []) if UNI[(pid, cid)] else []):")
s = rep(s, "        if ep in own or ep in seen or e not in CHAINS: continue", "        if ep in own or ep in seen or e not in CHAINS or CHAINS[e][2] >= CUT[(pid, cid)]: continue")
cells[5]["source"] = s

# ---- cell 6: per chain. Apo structures come from the attached paths; candidates from RCSB ----
s = src(6)
s = rep(s, "need = sorted({str(d.pdb_id).lower() for d in CB} | {e[0] for v in CAND.values() for e in v})", "need = sorted({e[0] for v in CAND.values() for e in v})")
s = rep(s, "with ThreadPoolExecutor(16) as ex: PATHS = dict(ex.map(fetch, need))", "with ThreadPoolExecutor(16) as ex: PATHS = dict(ex.map(fetch, need))\nPATHS.update(APO_PATHS)")
s = rep(s, "delayed(process)(str(d.pdb_id).lower(), str(d.chain_id), d.y.numpy(), CAND[(str(d.pdb_id).lower(), str(d.chain_id))]) for d in CB)",
        "delayed(process)(d.apo_uid, d.apo_cid, d.y.numpy(), CAND[(str(d.pdb_id).lower(), str(d.chain_id))]) for d in CB)")
s = rep(s, 'for sp in ("train", "val", "test"):\n    ks = [(str(d.pdb_id).lower(), str(d.chain_id)) for d in CB if d.split == sp]',
        'for sp in ("pocketminer", "csb_cryptic", "prospective"):\n    ks = [(str(d.pdb_id).lower(), str(d.chain_id)) for d in CB if d.ext_set == sp]')
cells[6]["source"] = s

# ---- cell 7: features and save. Recompute check reported; CA positions asserted ----
s = src(7)
s = rep(s, 'assert chk["pos"] < 1e-3 and chk["dih"] < 2e-3 and chk["topo"] < 2e-2, chk', 'assert chk["pos"] < 1e-3, chk\nif not (chk["dih"] < 2e-3 and chk["topo"] < 2e-2): print("NOTE: apo recompute differs from the stored external features beyond Phase 321a tolerance", chk)')
s = rep(s, 'torch.save(dict(siblings={f"{k[0]}_{k[1]}": v for k, v in OUT.items()}, stats=STATS, recompute_check=chk, cutoff=CUTOFF,',
        'SETS = {f"{str(d.pdb_id).lower()}_{d.chain_id}": d.ext_set for d in CB}\ntorch.save(dict(siblings={f"{k[0]}_{k[1]}": v for k, v in OUT.items()}, sets=SETS, stats=STATS, recompute_check=chk, cutoff=CUTOFF,')
s = rep(s, 'WORK / "phase321a_siblings.pt")', 'WORK / "phase321e_siblings.pt")')
s = rep(s, 'json.dump(dict(n_chains=len(CB), n_with_sibling=int((ns > 0).sum()), n_siblings=int(ns.sum()), rejected=WHY, recompute_check=chk, failures=FAIL, stats=STATS),',
        'json.dump(dict(n_chains=len(CB), n_with_sibling=int((ns > 0).sum()), n_siblings=int(ns.sum()), rejected=WHY, recompute_check=chk, failures=FAIL, attach_failures=BAD, sets=SETS, stats=STATS),')
s = rep(s, 'open(WORK / "phase321a_summary.json", "w")', 'open(WORK / "phase321e_summary.json", "w")')
s = rep(s, 'print("saved phase321a_siblings.pt, phase321a_summary.json")', 'print("saved phase321e_siblings.pt, phase321e_summary.json")')
cells[7]["source"] = s

d = ROOT_OUT / SLUG; d.mkdir(parents=True, exist_ok=True)
o = d / "phase321e_siblings_external.ipynb"; o.write_text(json.dumps(nb, indent=1) + "\n")
meta = json.load(open(tmp / "321a" / "kernel-metadata.json"))
meta.update(id="blackpearls1/phase321e-siblings-external", title="Phase321e Siblings External", code_file=o.name)
meta["kernel_sources"] = meta["kernel_sources"] + ["blackpearls1/phase277a-pocketminer-featurize", "blackpearls1/phase277b-csb-cryptic-featurize", "blackpearls1/phase313b-prospective-graphs"]
(d / "kernel-metadata.json").write_text(json.dumps(meta, indent=2) + "\n"); print("wrote", o)
