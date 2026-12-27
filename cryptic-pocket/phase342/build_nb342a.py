#!/usr/bin/env python3
"""Phase 342a: structural retrieval against the whole PDB with BioLiP binding-site transfer, as prereg342.md fixes it. CPU kernel,
internet on, no GPU quota spent. Foldseek searches the 1040 record chains (uploaded as a dataset, residue for residue identical to
p327_records.pkl) against Foldseek's prebuilt PDB database; BioLiP gives the binding-site residues of every hit chain; the
alignment carries them onto the query. Two arms are computed in the same pass, strict (drop the query's own entry, anything at 30%
identity or more, and anything sharing the query's UniProt) and deploy (drop the query's own entry and the holo entries that
defined its label).
Writes phase342a_retrieval.npz (per-residue votes and coverage for both arms) and phase342a_stats.json.
usage: build_nb342a.py <output_root>"""
import json
import sys
from pathlib import Path

ROOT_OUT = Path(sys.argv[1]).resolve()
DS = "blackpearls1/phase342-retrieval-input"
C = []
md = lambda s: C.append({"cell_type": "markdown", "metadata": {}, "source": s.strip("\n")})
code = lambda s: C.append({"cell_type": "code", "execution_count": None, "metadata": {}, "outputs": [], "source": s.strip("\n")})

md("""
# Phase 342a: the PDB as memory

Foldseek against the prebuilt PDB structure database, BioLiP binding sites transferred through the alignment, two exclusion arms
computed in one pass. No model runs here and no GPU is used. Pre-registered in prereg342.md.
""")

code("""
import json, os, re, subprocess, sys, time, gzip
from pathlib import Path
import numpy as np
W = Path("/kaggle/temp"); W.mkdir(exist_ok=True); OUT = Path("/kaggle/working")
IN = next((p.parent for p in Path("/kaggle/input").rglob("chains342.json")), None)
assert IN is not None, f"input dataset not mounted: {[str(p) for p in Path('/kaggle/input').rglob('*')][:20]}"
print("input at", IN)
print(sorted(os.listdir(IN))[:5], len(os.listdir(IN / "queries")), "query structures")
t0 = time.time()
sh = lambda c: subprocess.run(c, shell=True, check=True, text=True)
sh("cd /kaggle/temp && wget -q https://github.com/steineggerlab/foldseek/releases/download/11-b853a93/foldseek-linux-avx2.tar.gz && tar xzf foldseek-linux-avx2.tar.gz")
FS = "/kaggle/temp/foldseek/bin/foldseek"
sh(f"{FS} version")
print("foldseek ready", time.time() - t0)
""")

code("""
# build the query database FIRST and check it: a malformed query file would otherwise only show up as an empty result after the
# whole PDB database has been downloaded
sh(f"{FS} createdb {IN}/queries /kaggle/temp/qdb -v 1")
nq = sum(1 for _ in open("/kaggle/temp/qdb.lookup"))
print("query database entries", nq)
assert nq == len(json.load(open(IN / "chains342.json"))), f"foldseek read {nq} of the query structures"
""")

code("""
# BioLiP: every ligand-binding site in the PDB, with the receptor sequence and the site residues renumbered from 1
t0 = time.time()
# Phase 418: identify the file in this run's own log, since BioLiP offers no version string of any kind
sh("curl -sfLI --max-time 60 https://zhanggroup.org/BioLiP/download/BioLiP.txt.gz | grep -iE 'content-length|last-modified' || true")
sh("cd /kaggle/temp && wget -q https://zhanggroup.org/BioLiP/download/BioLiP.txt.gz")
SITES, SEQ = {}, {}
n = 0
with gzip.open("/kaggle/temp/BioLiP.txt.gz", "rt", errors="ignore") as f:
    for line in f:
        c = line.rstrip("\\n").split("\\t")
        if len(c) < 21: continue
        key = (c[0].lower(), c[1])
        lig = c[4]
        if lig in ("dna", "rna", "peptide", "III"): continue      # polymer ligands are not small-molecule sites
        pos = [int(x[1:]) for x in c[8].split() if len(x) > 1 and x[1:].isdigit()]
        if not pos: continue
        SITES.setdefault(key, set()).update(pos)
        SEQ.setdefault(key, c[20])
        n += 1
print(f"BioLiP rows kept {n}, chains with a small-molecule site {len(SITES)}, {time.time() - t0:.0f}s")
# Phase 418: BioLiP publishes no release number, no dated snapshot and no archive, so the counts its own parse
# produces are the only identity this source admits -- which means this gate can only fire after the download,
# not before it. These are what Phase 342a ran against, from phase342/p342a_retrieval.log and
# phase342/phase342a_stats.json. A drift fails here rather than passing as the same database.
BIOLIP_ROWS = 813433
BIOLIP_CHAINS = 389275
assert (n, len(SITES)) == (BIOLIP_ROWS, BIOLIP_CHAINS), f"BioLiP has moved: this file gives {n} rows over {len(SITES)} chains, Phase 342a used {BIOLIP_ROWS} over {BIOLIP_CHAINS}. The published retrieval votes cannot be reproduced from the live URL."
print(f"BioLiP identity gate: {n} rows, {len(SITES)} chains, both as recorded", flush=True)
UNI = {}
with gzip.open("/kaggle/temp/BioLiP.txt.gz", "rt", errors="ignore") as f:
    for line in f:
        c = line.rstrip("\\n").split("\\t")
        if len(c) > 17 and c[17]: UNI[(c[0].lower(), c[1])] = c[17]
print("chains with a UniProt accession", len(UNI))
""")

code("""
# Foldseek's prebuilt PDB structure database
t0 = time.time()
sh(f"{FS} databases PDB /kaggle/temp/pdb /kaggle/temp/fstmp --threads 4 -v 1")
sh("du -sh /kaggle/temp/pdb* | tail -3")
print("database ready", time.time() - t0)
""")

code("""
t0 = time.time()
FMT = "query,target,fident,alnlen,evalue,bits,qstart,qend,tstart,tend,qaln,taln,alntmscore"
sh(f"{FS} easy-search {IN}/queries /kaggle/temp/pdb /kaggle/temp/hits.m8 /kaggle/temp/fstmp2 "
   f"--format-output {FMT} -e 0.001 --max-seqs 1000 --threads 4 -v 1")
print("search done", time.time() - t0, os.path.getsize("/kaggle/temp/hits.m8") / 1e6, "MB")
sh("head -2 /kaggle/temp/hits.m8")
""")

code("""
# target names in the PDB database look like 1abc_A, sometimes with a file suffix; normalise and count what parses
def tkey(s):
    s = os.path.basename(s)
    for suf in (".cif.gz", ".pdb.gz", ".cif", ".pdb", ".ent"):
        if s.endswith(suf): s = s[: -len(suf)]
    s = re.sub(r"-assembly\\d+", "", s)            # the PDB database stores assemblies: 1a2f-assembly1_A
    m = re.match(r"^([0-9a-zA-Z]{4})[_\\-]([A-Za-z0-9]+)$", s)
    return (m.group(1).lower(), m.group(2)) if m else None

M = json.load(open(IN / "chains342.json"))
rows, bad_t = {}, 0
for line in open("/kaggle/temp/hits.m8"):
    p = line.rstrip("\\n").split("\\t")
    if len(p) < 13: continue
    q = os.path.basename(p[0])
    q = q[:-4] if q.endswith(".pdb") else q
    t = tkey(p[1])
    if t is None:
        bad_t += 1; continue
    rows.setdefault(q, []).append(dict(t=t, fident=float(p[2]), evalue=float(p[4]), qstart=int(p[6]), tstart=int(p[8]),
                                       qaln=p[10], taln=p[11], tm=float(p[12])))
print(f"queries with hits {len(rows)} of {len(M)}; unparsed target names {bad_t}")
fid = np.array([h["fident"] for v in rows.values() for h in v])
print(f"hits {len(fid)}; identity: below 0.30 {np.mean(fid < 0.30):.3f}, median {np.median(fid):.3f}")
print("median hits per query", int(np.median([len(v) for v in rows.values()])) if rows else 0)
tms = np.array([h["tm"] for v in rows.values() for h in v])
print(f"alntmscore: nonzero {np.mean(tms > 0):.3f}, median {np.median(tms):.3f}, max {tms.max() if len(tms) else 0:.3f}")
""")

code("""
# transfer: locate the aligned target segment inside BioLiP's receptor sequence, then carry its site residues to the query
def transfer(q, arm):
    m = M[q]; n = m["n"]
    vote = np.zeros(n); cov = np.zeros(n); used = 0; best = 0.0
    for h in rows.get(q, []):
        pdb, ch = h["t"]
        if pdb in set(m["exclude"]): continue
        if arm == "strict":
            if h["fident"] >= 0.30: continue
            if m["uniprot"] and UNI.get((pdb, ch)) == m["uniprot"]: continue
        site = SITES.get((pdb, ch)); seq = SEQ.get((pdb, ch))
        if not site or not seq: continue
        tseq = h["taln"].replace("-", "")
        at = seq.find(tseq, max(h["tstart"] - 1 - 2, 0))
        if at < 0: at = seq.find(tseq)
        if at < 0: continue                                  # the hit's structure sequence is not BioLiP's; skip rather than guess
        w = h["tm"] if h["tm"] > 0 else max(h["fident"], 0.05)   # TM is the weight; fall back if the format gives none
        used += 1; best = max(best, h["tm"])
        qi = h["qstart"] - 1; ti = at
        for a, b in zip(h["qaln"], h["taln"]):
            if a != "-" and b != "-":
                if qi < n:
                    cov[qi] += w
                    if (ti + 1) in site: vote[qi] += w
                qi += 1; ti += 1
            elif a != "-": qi += 1
            elif b != "-": ti += 1
    return vote, cov, used, best

res = {}
for arm in ("strict", "deploy"):
    V = {}; stats = []
    for q in M:
        v, c, u, b = transfer(q, arm)
        V[q] = (v, c); stats.append((u, b, float((v > 0).mean())))
    res[arm] = V
    u = np.array([s[0] for s in stats]); b = np.array([s[1] for s in stats]); f = np.array([s[2] for s in stats])
    print(f"{arm:7s}: chains with at least one usable hit {np.mean(u > 0):.3f}, median hits {np.median(u):.0f}, "
          f"median best TM {np.median(b):.3f}, median share of residues voted {np.median(f):.3f}")
""")

code("""
np.savez_compressed(OUT / "phase342a_retrieval.npz",
                    **{f"{arm}|{q}|{k}": res[arm][q][i] for arm in res for q in res[arm] for i, k in enumerate(("vote", "cov"))})
json.dump(dict(n_queries=len(M), n_with_hits=len(rows), biolip_chains=len(SITES)),
          open(OUT / "phase342a_stats.json", "w"), indent=1)
print("wrote", os.path.getsize(OUT / "phase342a_retrieval.npz") / 1e6, "MB")
""")

nb = dict(cells=C, metadata=dict(kernelspec=dict(display_name="Python 3", language="python", name="python3"),
                                 language_info=dict(name="python", version="3.11.0")), nbformat=4, nbformat_minor=5)
d = ROOT_OUT / "342a"; d.mkdir(parents=True, exist_ok=True)
(d / "phase342a_retrieval.ipynb").write_text(json.dumps(nb, indent=1) + "\n")
(d / "kernel-metadata.json").write_text(json.dumps(dict(
    id="blackpearls1/phase342a-retrieval", title="Phase342a Retrieval", code_file="phase342a_retrieval.ipynb",
    language="python", kernel_type="notebook", is_private=True, enable_gpu=False, enable_tpu=False, enable_internet=True,
    dataset_sources=[DS], competition_sources=[], kernel_sources=[]), indent=2) + "\n")
print("wrote", d)
