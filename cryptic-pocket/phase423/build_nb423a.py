#!/usr/bin/env python3
"""Phase 423a: run the real fpocket on every chain, as pre-registered in prereg423.md.

The kernel installs fpocket 4.2.4 from conda-forge by EXPLICIT URL and verifies the package sha256
before installing it, so the binary is pinned the way Phases 400-405 pinned every other instrument.

Two arms: fpocket on the isolated apo chain (FP-chain) and on the whole deposited entry (FP-entry).

The records carry no residue numbering, so the kernel cannot emit residue identifiers this repo can
join on. It instead emits, per chain, the CA coordinate of every residue it wrote into the PDB, and
per pocket the indices into that list. The local scorer joins those CA coordinates against the
records' own `ca` array -- same deposited file, so the match is exact -- which is GATE M.

usage: build_nb423a.py [outdir]
"""
import json, sys
from pathlib import Path

CP = Path(__file__).resolve().parents[1]
OUT = Path(sys.argv[1] if len(sys.argv) > 1 else CP / "phase423" / "423a")
OUT.mkdir(parents=True, exist_ok=True)
CHAINS = (CP / "phase423" / "chains423.json").read_text()
assert len(json.loads(CHAINS)) == 1040

MM_VER = "2.9.0"
FP_URL = "https://conda.anaconda.org/conda-forge/linux-64/fpocket-4.2.4-h6598606_0.conda"
FP_SHA = "9b1d57152aa7caa33e2140d32850dd67494759bd2ebe24fa02f1a95652be5340"

C = []
code = lambda s: C.append({"cell_type": "code", "execution_count": None, "metadata": {},
                           "outputs": [], "source": s.strip("\n")})

code("!curl -Ls https://micro.mamba.pm/api/micromamba/linux-64/%s | tar -xj -C /tmp bin/micromamba\n"
     "!chmod +x /tmp/bin/micromamba\n"
     "!/tmp/bin/micromamba --version" % MM_VER)

code(r'''
import hashlib, subprocess, urllib.request
URL, SHA = %r, %r
v = subprocess.run("/tmp/bin/micromamba --version", shell=True, capture_output=True, text=True).stdout.strip()
assert v == %r, "GATE I: micromamba is %%s, not the pinned %%s" %% (v, %r)
urllib.request.urlretrieve(URL, "/tmp/fpocket.conda")
got = hashlib.sha256(open("/tmp/fpocket.conda", "rb").read()).hexdigest()
assert got == SHA, "GATE I: fpocket package sha256 %%s != pinned %%s" %% (got, SHA)
print("GATE I (part 1) PASSED -- micromamba %%s, fpocket package sha256 matches the pin" %% v, flush=True)
''' % (FP_URL, FP_SHA, MM_VER, MM_VER))

code('!/tmp/bin/micromamba create -y -q -p /tmp/fp -c conda-forge python=3.11 biopython numpy 2>&1 | tail -5\n'
     '!/tmp/bin/micromamba install -y -q -p /tmp/fp -c conda-forge "%s" 2>&1 | tail -5\n'
     '!/tmp/fp/bin/fpocket -h 2>&1 | head -4' % FP_URL)

code("(open('/kaggle/working/chains423.json','w')).write(" + repr(CHAINS) + ")")

DRIVER = r'''
"""Runs inside the pinned env. Downloads each apo entry from RCSB, writes PDB for the two arms, runs
fpocket at its defaults, and records per pocket the residues it touches as indices into a per-chain
residue list whose CA coordinates are emitted alongside."""
import gzip, json, os, re, shutil, subprocess, sys, time, urllib.request
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import numpy as np
from Bio.PDB import MMCIFParser

FPOCKET = "/tmp/fp/bin/fpocket"
RAW = Path("/tmp/raw"); RAW.mkdir(exist_ok=True)
WORK = Path("/tmp/work")
ROWS = json.loads(open("/kaggle/working/chains423.json").read())
UA = "research-script/1.0"
ALPHA = "ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789"
AA3 = set("ALA ARG ASN ASP CYS GLN GLU GLY HIS ILE LEU LYS MET PHE PRO SER THR TRP TYR VAL "
          "MSE SEC PYL".split())


def fetch(pid):
    f = RAW / ("%s.cif.gz" % pid)
    if f.exists() and f.stat().st_size > 500:
        return
    req = urllib.request.Request("https://files.rcsb.org/download/%s.cif.gz" % pid,
                                 headers={"User-Agent": UA})
    for attempt in range(3):
        try:
            with urllib.request.urlopen(req, timeout=90) as r:
                f.write_bytes(r.read())
            return
        except Exception:
            time.sleep(2 + 3 * attempt)
    raise RuntimeError("download failed: %s" % pid)


print("fetching %d entries" % len({r["pdb"] for r in ROWS}), flush=True)
t0 = time.time()
ids = sorted({r["pdb"] for r in ROWS})
with ThreadPoolExecutor(max_workers=8) as ex:
    bad = [i for i, e in zip(ids, ex.map(lambda i: _try(i), ids)) if e]
print("fetched in %.1f min" % ((time.time() - t0) / 60), flush=True)
'''

# `_try` has to exist before the map above; define it by text so the driver stays one block
DRIVER = DRIVER.replace("with ThreadPoolExecutor(max_workers=8) as ex:",
                        "def _try(i):\n    try:\n        fetch(i); return None\n    except Exception as ex_:\n"
                        "        return str(ex_)[:120]\n\n\nwith ThreadPoolExecutor(max_workers=8) as ex:")

DRIVER += r'''
if bad:
    print("  %d entries failed to download: %s" % (len(bad), bad[:8]), flush=True)

PARSER = MMCIFParser(QUIET=True)


def residues_of(pid):
    """Model 0's amino-acid residues, per auth chain, in file order, with their CA and heavy atoms."""
    with gzip.open(RAW / ("%s.cif.gz" % pid), "rt") as fh:
        st = PARSER.get_structure(pid, fh)
    model = next(iter(st))
    out = {}
    for ch in model:
        rs = []
        for res in ch:
            # chain_parse (tool/crypticpocket/structure.py) keeps a residue if its name is in the
            # active residue map and it has a CA, and takes atoms from get_unpacked_list() -- i.e. ALL
            # altlocs -- excluding H and D. The map is not available here, so the rule below is a
            # deliberate SUPERSET: any residue carrying a backbone. A superset is safe for the join
            # (every record residue still matches one of ours); the difference is counted per chain.
            if not ("CA" in res and "N" in res and "C" in res):
                continue
            ats = [(a.get_name(), a.element or a.get_name()[0], a.get_coord())
                   for a in res.get_unpacked_list() if (a.element or "C").upper() not in ("H", "D")]
            ca = [c for n, e, c in ats if n == "CA"]
            if len(ats) < 4 or not ca:
                continue
            rs.append(dict(resname=res.get_resname(), ca=np.asarray(ca[0], float),
                           atoms=[(n, e, np.asarray(c, float)) for n, e, c in ats]))
        if rs:
            out[ch.id] = rs
    return out


def write_pdb(path, chain_res):
    """Our own writer: chains relabelled from ALPHA, residues renumbered 1..n, so nothing overflows a
    column and the (chain, resseq) key is ours. Returns the residue table in written order."""
    lines, table, serial = [], [], 1
    for ci, (cid, rs) in enumerate(chain_res):
        wc = ALPHA[ci % len(ALPHA)]
        for ri, r in enumerate(rs):
            for name, elem, xyz in r["atoms"]:
                lines.append("ATOM  %5d %-4s %3s %s%4d    %8.3f%8.3f%8.3f  1.00  0.00          %2s" %
                             (serial, (" " + name)[:4] if len(name) < 4 else name,
                              r["resname"][:3], wc, ri + 1, xyz[0], xyz[1], xyz[2], elem[:2].rjust(2)))
                serial += 1
                if serial > 99999:
                    return None, None
            table.append((wc, ri + 1, cid, r["ca"]))
    lines.append("END")
    Path(path).write_text("\n".join(lines) + "\n")
    return table, serial - 1


POCKET_RE = re.compile(r"^ATOM.{9}(.{4}).{1}(.{3}).(.)(.{4})", re.S)


def run_fpocket(pdb_path, stem):
    outdir = Path(pdb_path).parent / ("%s_out" % stem)
    if outdir.exists():
        shutil.rmtree(outdir)
    r = subprocess.run([FPOCKET, "-f", str(pdb_path)], capture_output=True, text=True, timeout=1800)
    if not outdir.exists():
        return None, (r.stderr or r.stdout)[-200:]
    info, cur = {}, None
    ip = outdir / ("%s_info.txt" % stem)
    if ip.exists():
        for ln in ip.read_text().splitlines():
            m = re.match(r"^Pocket\s+(\d+)\s*:", ln)
            if m:
                cur = int(m.group(1)); info[cur] = {}
            elif cur and ":" in ln:
                k, _, v = ln.partition(":")
                try:
                    info[cur][k.strip()] = float(v.strip())
                except ValueError:
                    pass
    pockets = []
    for pf in sorted((outdir / "pockets").glob("pocket*_atm.pdb"),
                     key=lambda p: int(re.search(r"pocket(\d+)_", p.name).group(1))):
        n = int(re.search(r"pocket(\d+)_", pf.name).group(1))
        keys = set()
        for ln in pf.read_text().splitlines():
            if ln.startswith(("ATOM", "HETATM")) and len(ln) > 26:
                keys.add((ln[21], int(ln[22:26])))
        pockets.append(dict(rank=n, keys=sorted(keys),
                            score=info.get(n, {}).get("Score"),
                            nsph=info.get(n, {}).get("Number of Alpha Spheres"),
                            volume=info.get(n, {}).get("Volume")))
    shutil.rmtree(outdir)
    return pockets, None
'''

DRIVER += r'''

RES = {}
FAIL = []
t0 = time.time()
for ni, row in enumerate(ROWS):
    key, pid, cid = row["key"], row["pdb"], row["chain"]
    rec = {"key": key, "pdb": pid, "chain": cid}
    try:
        chain_res = residues_of(pid)
    except Exception as ex:
        FAIL.append((key, "parse: %s" % str(ex)[:120])); RES[key] = dict(rec, error="parse"); continue
    if cid not in chain_res:
        FAIL.append((key, "chain %s absent; have %s" % (cid, sorted(chain_res)[:8])))
        RES[key] = dict(rec, error="chain_absent"); continue
    if WORK.exists():
        shutil.rmtree(WORK)
    WORK.mkdir(parents=True)

    # ---- FP-chain: the isolated apo chain, which is what cavity416.py sees
    tbl, natom = write_pdb(WORK / "ch.pdb", [(cid, chain_res[cid])])
    arms = {}
    if tbl is None:
        arms["chain"] = {"error": "serial_overflow"}
    else:
        pk, err = run_fpocket(WORK / "ch.pdb", "ch")
        idx = {(w, s): i for i, (w, s, _o, _ca) in enumerate(tbl)}
        arms["chain"] = ({"error": err} if pk is None else
                         {"pockets": [dict(rank=p["rank"], score=p["score"], nsph=p["nsph"],
                                           volume=p["volume"],
                                           res=[idx[k] for k in p["keys"] if k in idx])
                                      for p in pk]})
        rec["ca"] = [[round(float(x), 3) for x in ca] for _w, _s, _o, ca in tbl]
        rec["n_atom"] = natom

    # ---- FP-entry: the whole deposited entry, restricted afterwards to the target chain
    order = [(cid, chain_res[cid])] + [(k, v) for k, v in sorted(chain_res.items()) if k != cid]
    tbl2, natom2 = write_pdb(WORK / "en.pdb", order)
    if tbl2 is None:
        arms["entry"] = {"error": "serial_overflow"}
    else:
        pk2, err2 = run_fpocket(WORK / "en.pdb", "en")
        tgt = {(w, s): i for i, (w, s, o, _ca) in enumerate(tbl2) if o == cid}
        arms["entry"] = ({"error": err2} if pk2 is None else
                         {"pockets": [dict(rank=p["rank"], score=p["score"], nsph=p["nsph"],
                                           volume=p["volume"],
                                           res=[tgt[k] for k in p["keys"] if k in tgt],
                                           n_res_all=len(p["keys"]))
                                      for p in pk2],
                          "n_chain": len(chain_res), "n_atom": natom2})
        # the entry arm indexes the SAME per-chain residue list as the chain arm
        if tbl is not None:
            remap = {i: j for j, (w, s, o, _ca) in enumerate(tbl2) if o == cid
                     for i, (w2, s2, _o2, _c2) in enumerate(tbl) if s2 == s and w2 == w}
            if len(remap) != len(tbl):
                arms["entry"]["remap_warning"] = [len(remap), len(tbl)]
            for p in arms["entry"].get("pockets", []):
                p["res"] = sorted({remap[i] for i in p["res"] if i in remap}) if remap else p["res"]
    RES[key] = dict(rec, **{"arms": arms})
    if (ni + 1) % 50 == 0:
        print("  %4d/%d  %.1f min  (failures %d)" % (ni + 1, len(ROWS), (time.time() - t0) / 60,
                                                     len(FAIL)), flush=True)

print("done: %d chains, %d failures, %.1f min" % (len(RES), len(FAIL), (time.time() - t0) / 60),
      flush=True)
for k, e in FAIL[:10]:
    print("  FAIL %s -- %s" % (k, e), flush=True)
json.dump({"fpocket_version": "4.2.4", "package_sha256": __FPSHA__, "n": len(RES),
           "failures": FAIL, "chains": RES},
          open("/kaggle/working/phase423a_fpocket.json", "w"))
print("wrote phase423a_fpocket.json (%.1f MB)"
      % (os.path.getsize("/kaggle/working/phase423a_fpocket.json") / 1e6), flush=True)
'''.replace("__FPSHA__", repr(FP_SHA))

code("(open('/tmp/fp_driver.py','w')).write(" + repr(DRIVER) + ")\n"
     "import subprocess\n"
     "r = subprocess.run('/tmp/bin/micromamba run -p /tmp/fp python -u /tmp/fp_driver.py',\n"
     "                   shell=True, capture_output=True, text=True)\n"
     "print(r.stdout[-30000:])\n"
     "print('STDERR TAIL:', r.stderr[-4000:])")

nb = {"cells": C, "metadata": {"kernelspec": {"display_name": "Python 3", "language": "python",
                                              "name": "python3"},
                               "language_info": {"name": "python", "version": "3.11"}},
      "nbformat": 4, "nbformat_minor": 5}
NBNAME = "phase423a_fpocket_baseline.ipynb"
(OUT / NBNAME).write_text(json.dumps(nb, indent=1) + "\n")

import ast
ast.parse(DRIVER)
for i, c in enumerate(C):
    body = "\n".join("" if ln.startswith(("!", "%")) else ln for ln in c["source"].split("\n"))
    try:
        ast.parse(body)
    except SyntaxError as ex:
        raise SystemExit("cell %d does not compile: %s" % (i, ex))
print("driver and all %d cells compile" % len(C))

(OUT / "kernel-metadata.json").write_text(json.dumps(
    {"id": "blackpearls1/phase423a-fpocket-baseline", "title": "phase423a fpocket baseline",
     "code_file": NBNAME, "language": "python", "kernel_type": "notebook", "is_private": True,
     "enable_gpu": False, "machine_shape": None, "enable_tpu": False, "enable_internet": True,
     "dataset_sources": [], "competition_sources": [], "kernel_sources": []}, indent=1) + "\n")
print("wrote %s (%d cells, %.1f KB)" % (NBNAME, len(C), (OUT / NBNAME).stat().st_size / 1e3))
