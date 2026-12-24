#!/usr/bin/env python3
"""Phase 391: re-verify Phase 15's benchmark-side homology screen, and rescore Phase 236 on whatever
it left behind.

Cells 2-6 are spliced VERBATIM from Phase 237's notebook -- which itself reloads the 32 Phase 236
checkpoints with no retraining and rescores on the identical benchmark -- so the scoring path is not
reimplemented. Arm A (the screen) and Arm B (the split) are new.
"""
import json
from pathlib import Path

HERE = Path(__file__).resolve().parent
CP = HERE.parents[0]
nb237 = json.load(open(CP / "phase237/phase237_ensemble_vs_seed_analysis.ipynb"))
s237 = lambda i: "".join(nb237["cells"][i]["source"])
PUB = json.load(open(CP / "phase236/results/phase236_summary.json"))

C = []
md = lambda s: C.append({"cell_type": "markdown", "metadata": {}, "source": s.strip("\n")})
code = lambda s: C.append({"cell_type": "code", "execution_count": None, "metadata": {}, "outputs": [], "source": s.strip("\n")})

md(r'''
# Phase 391 - Is the Phase 236/246/247 benchmark actually homology-clean?

Phase 15 screened the **benchmark side** against the 2,055-chain pool at `--min-seq-id 0.30 -c 0.8
--cov-mode 1` and only the survivors were scored: 174 of 420 COACH420 and 968 of 4,009 HOLO4K
structures, 1,142 scored in all. So a "clean subset" rescore has content only if that single pass
left residuals.

**Arm A** re-runs the screen on all 2,082 surviving benchmark chains and iterates it to a fixpoint.
**Arm B** reloads the 32 Phase 236 checkpoints (Phase 237's cells, verbatim), gates against the
published figures, and splits by Arm A's flags.

Phases 246/247 saved no checkpoints, so they cannot be rescored exactly; the screen is shared with
them, since the benchmark set and the pool are identical. See `phase391/prereg391.md`.
''')

md("## Cell 1 - Install")
code("!pip install -q torch-geometric==2.6.1 biopython==1.84")
md("## Cell 2 - Setup: pool, geometry, device (Phase 237 cell, verbatim)")
code(s237(4))
md("## Cell 3 - Model class and arm definitions (Phase 22/236 via Phase 237, verbatim)")
code(s237(6))
md("## Cell 4 - Load the 32 Phase 236 checkpoints (Phase 237 cell, verbatim)")
code(s237(8))
md("## Cell 5 - Benchmark features + geometry (Phase 237 cell, verbatim)")
code(s237(10))
md("## Cell 6 - Scoring (Phase 236 scoring via Phase 237, verbatim)")
code(s237(11))

md("## Cell 7 - GATE 1/2/3: reproduce every published Phase 236 figure, and account for 1149 vs 1142")
code('PUB = json.loads(r"""%s""")' % json.dumps(PUB))
code(r'''
# Phase 237's notebook never defines WORK -- it writes bare filenames -- so define it here, in the
# first cell that is not spliced, rather than discovering the NameError after the GPU work is done.
WORK = Path("/kaggle/working"); WORK.mkdir(parents=True, exist_ok=True)

per_seed = {a: np.array([rate(hits_for(a, (s,))) for s in range(8)]) for a in ARMS}
ens_h = {a: hits_for(a, tuple(range(8))) for a in ARMS}
per_seed_bm = {(a, src): np.array([rate(hits_for(a, (s,), src)) for s in range(8)])
               for a in ARMS for src in ("coach420", "holo4k")}

bad = []
for a in ARMS:
    for s in range(8):
        if abs(per_seed[a][s] - PUB["per_seed"][a][s]) > 1e-9:
            bad.append(("per_seed", a, s, float(per_seed[a][s]), PUB["per_seed"][a][s]))
    if abs(rate(ens_h[a]) - PUB["ensemble_rate"][a]) > 1e-9:
        bad.append(("ensemble", a, None, float(rate(ens_h[a])), PUB["ensemble_rate"][a]))
    for src in ("coach420", "holo4k"):
        pb = PUB["per_seed_by_benchmark"]["%s|%s" % (a, src)]
        for s in range(8):
            if abs(per_seed_bm[(a, src)][s] - pb[s]) > 1e-9:
                bad.append(("by_bench", a + "|" + src, s, float(per_seed_bm[(a, src)][s]), pb[s]))
gate1 = (len(bad) == 0)
print("reproduction, %d checks (32 per-seed + 4 ensemble + 64 per-benchmark): %s"
      % (32 + 4 + 64, "all match" if gate1 else bad[:8]))
print("GATE 1", "PASSED" if gate1 else "FAILED")

# which structures carry a rate at all, and the 1149 vs 1142 gap
scored = set(ens_h[ARMS[0]])
for a in ARMS: assert set(ens_h[a]) == scored, "the arms score different structure sets"
no_rate = sorted(set(by_structure) - scored)
n_c = sum(1 for k in scored if k[0] == "coach420"); n_h = sum(1 for k in scored if k[0] == "holo4k")
print("structures grouped %d | scored %d (coach420 %d + holo4k %d) | carrying no rate %d"
      % (len(by_structure), len(scored), n_c, n_h, len(no_rate)))
print("  the %d with no rate:" % len(no_rate), no_rate)
print("  reason: dcc_dist returns None, i.e. no ligand atoms -- ligs empty for every chain:",
      [bool(ligs_of[k]) for k in no_rate])
gate2 = (n_c == 174 and n_h == 968 and len(scored) == 1142 and len(by_structure) == PUB["n_structures"])
print("GATE 2", "PASSED" if gate2 else "FAILED")
gate3 = (len(dataset) == PUB["n_train_chains"] == 2055) and (len(valid_keys) == PUB["n_bench_chains_valid"])
print("pool %d (expect %d) | benchmark chains %d (expect %d)"
      % (len(dataset), PUB["n_train_chains"], len(valid_keys), PUB["n_bench_chains_valid"]))
print("GATE 3", "PASSED" if gate3 else "FAILED")
''')

md("## Cell 8 - GATE 4 + ARM A: re-run the screen on every surviving benchmark chain, to a fixpoint")
code(r'''
AA3_TO_1 = {"ALA":"A","ARG":"R","ASN":"N","ASP":"D","CYS":"C","GLN":"Q","GLU":"E","GLY":"G",
            "HIS":"H","ILE":"I","LEU":"L","LYS":"K","MET":"M","PHE":"F","PRO":"P","SER":"S",
            "THR":"T","TRP":"W","TYR":"Y","VAL":"V","MSE":"M"}
from Bio.PDB import PDBParser, MMCIFParser
import shutil, subprocess, urllib.request, gzip
RAW = Path("/tmp/raw391"); RAW.mkdir(parents=True, exist_ok=True)

def fetch_rcsb(pid):
    for ext in ("pdb", "cif"):
        p = RAW / ("%s.%s.gz" % (pid, ext))
        if p.exists() and p.stat().st_size > 500: return p
    for ext in ("pdb", "cif"):
        try:
            with urllib.request.urlopen("https://files.rcsb.org/download/%s.%s.gz" % (pid, ext), timeout=60) as r:
                b = r.read()
            if len(b) > 500:
                p = RAW / ("%s.%s.gz" % (pid, ext)); p.write_bytes(b); return p
        except Exception: continue
    return None

def model_of(pid, path):
    parser = MMCIFParser(QUIET=True) if ".cif" in path.name else PDBParser(QUIET=True, PERMISSIVE=True)
    with gzip.open(path, "rt") as fh:
        return next(parser.get_structure(pid, fh).get_models())

def seq_of(chain):
    res = [r for r in chain if r.get_resname().strip().upper() in AA3_TO_1 and "CA" in r]
    if not res: return None
    return "".join(AA3_TO_1.get(r.get_resname().strip().upper(), "X") for r in res)

# --- training side: the Phase 10 blob carries sequences (Phase 15 screened with d.seq) ----------
train_seqs = {}
no_train_seq = []
for d in dataset:
    s = getattr(d, "seq", None)
    k = "%s_%s" % (str(d.pdb_id), str(d.chain_id))
    if s: train_seqs[k] = str(s)
    else: no_train_seq.append(k)
print("training sequences from the blob: %d of %d (missing %d)" % (len(train_seqs), len(dataset), len(no_train_seq)))

# --- benchmark side: from the cache if it carries them, else fetched -----------------------------
bench_seqs, from_cache, missing = {}, 0, []
need_pids = {}
for k in sorted(valid_keys):
    src, pid, cid = k
    s = raw_cache[k].get("seq") if isinstance(raw_cache[k], dict) else None
    kk = "%s_%s" % (str(pid), str(cid))
    if s:
        bench_seqs[kk] = str(s); from_cache += 1
    else:
        need_pids.setdefault(str(pid), []).append((kk, str(cid)))
print("benchmark sequences already in the cache: %d of %d; fetching %d structures"
      % (from_cache, len(valid_keys), len(need_pids)))

if need_pids:
    t0 = time.time()
    with ThreadPoolExecutor(max_workers=16) as ex:
        paths = dict(zip(need_pids, ex.map(fetch_rcsb, list(need_pids))))
    print("  fetched %d of %d in %.1f min" % (sum(p is not None for p in paths.values()), len(need_pids),
                                              (time.time() - t0) / 60))
    t0 = time.time()
    for pid, want in need_pids.items():
        p = paths.get(pid)
        if p is None:
            missing.extend(kk for kk, _ in want); continue
        try:
            model = model_of(pid, p)
        except Exception:
            missing.extend(kk for kk, _ in want); continue
        for kk, cid in want:
            ch = None
            for cand in (cid, cid.upper(), cid.lower(), " "):
                if cand in model: ch = model[cand]; break
            s = seq_of(ch) if ch is not None else None
            if s: bench_seqs[kk] = s
            else: missing.append(kk)
    print("  parsed in %.1f min" % ((time.time() - t0) / 60))

print("benchmark sequences: %d of %d chains | unresolved %d" % (len(bench_seqs), len(valid_keys), len(missing)))
gate4 = (len(missing) == 0) and (len(no_train_seq) == 0) and len(bench_seqs) == len(valid_keys)
if missing: print("  unresolved:", missing[:12])
if no_train_seq: print("  training chains with no sequence:", no_train_seq[:12])
print("GATE 4", "PASSED" if gate4 else "FAILED")
''')

md("## Cell 9 - ARM A: cluster, flag, iterate to a fixpoint")
code(r'''
MM = None
try:
    subprocess.run("curl -sL https://github.com/soedinglab/MMseqs2/releases/download/20-ae60e/mmseqs-linux-avx2.tar.gz -o /tmp/mm.tar.gz "
                   "&& tar xzf /tmp/mm.tar.gz -C /tmp", shell=True, check=True, timeout=900)
    c = Path("/tmp/mmseqs/bin/mmseqs")
    if c.exists(): os.chmod(c, 0o755); MM = str(c)
except Exception as e:
    print("mmseqs2 unavailable:", type(e).__name__)
assert MM, "mmseqs2 is required"

RUNS = 0
def cluster(lines, tag):
    global RUNS
    RUNS += 1
    W = Path("/tmp/h391_%s" % tag); shutil.rmtree(W, ignore_errors=True); W.mkdir()
    (W / "all.fasta").write_text("".join(lines))
    subprocess.run([MM, "easy-cluster", str(W / "all.fasta"), str(W / "res"), str(W / "tmp"),
                    "--min-seq-id", "0.30", "-c", "0.8", "--cov-mode", "1", "-v", "1"],
                   check=True, capture_output=True, timeout=14400)
    rep = {}
    for line in (W / "res_cluster.tsv").read_text().splitlines():
        a, b = line.split("\t"); rep.setdefault(a, []).append(b)
    for r_, mem in rep.items():
        if r_ not in mem: mem.append(r_)
    print("    [%s] %d sequences -> %d clusters" % (tag, sum(len(v) for v in rep.values()), len(rep)))
    return rep

fa = lambda pre, d, keys: ["".join([">", pre, "__", k, "\n", d[k], "\n"]) for k in keys]
TRAIN_LINES = fa("TRAIN", train_seqs, sorted(train_seqs))

def leaked(rep):
    out = {}
    for mem in rep.values():
        tr = [m for m in mem if m.startswith("TRAIN__")]
        if tr:
            for m in mem:
                if m.startswith("BENCH__"): out[m[len("BENCH__"):]] = sorted(tr)
    return out

alive = sorted(bench_seqs)
rounds, all_leaked, witness = [], {}, {}
for r in range(1, 13):
    rep = cluster(TRAIN_LINES + fa("BENCH", bench_seqs, alive), "r%d" % r)
    lk = leaked(rep); del rep
    print("  [round %d] %d benchmark chains in -> %d leaked" % (r, len(alive), len(lk)))
    rounds.append(dict(round=r, n_in=len(alive), n_leaked=len(lk), leaked=sorted(lk)))
    if not lk: break
    all_leaked.update({k: r for k in lk}); witness.update(lk)
    alive = [k for k in alive if k not in lk]
n_round1 = rounds[0]["n_leaked"]
print("V1 residual leaks: round 1 %d | fixpoint %d chains over %d rounds (%d mmseqs runs)"
      % (n_round1, len(all_leaked), len(rounds), RUNS))
''')

md("## Cell 10 - ARM B: the split, and the verdicts")
code(r'''
# a STRUCTURE is residual-leaked if any of its scored-candidate chains is
leaked_struct = set()
for k in sorted(valid_keys):
    src, pid, cid = k
    if "%s_%s" % (str(pid), str(cid)) in all_leaked: leaked_struct.add((src, pid))
leaked_scored = sorted(leaked_struct & scored)
print("residual-leaked chains %d -> structures %d, of which scored %d"
      % (len(all_leaked), len(leaked_struct), len(leaked_scored)))
for src in ("coach420", "holo4k"):
    print("  %-9s scored %4d | residual-leaked %3d | clean %4d"
          % (src, sum(1 for k in scored if k[0] == src),
             sum(1 for k in leaked_scored if k[0] == src),
             sum(1 for k in scored if k[0] == src and k not in leaked_struct)))

def rate_on(h, keep):
    v = [x for k, x in h.items() if keep(k)]
    return float(np.mean(v)) if v else float("nan")

SUB = [("all_scored", lambda k: True),
       ("clean", lambda k: k not in leaked_struct),
       ("residual_leaked", lambda k: k in leaked_struct),
       ("clean_coach420", lambda k: k[0] == "coach420" and k not in leaked_struct),
       ("clean_holo4k", lambda k: k[0] == "holo4k" and k not in leaked_struct)]
COMPS = [("full", "no-topo"), ("geom", "no-topo"), ("geom", "full"),
         ("geom+topo", "geom"), ("geom+topo", "full")]

rng = np.random.default_rng(391)
arm_rows, comp_rows = [], []
print("\n%-18s%6s   %s" % ("subset", "n", "".join("%12s" % a for a in ARMS)))
for name, keep in SUB:
    n = sum(1 for k in scored if keep(k))
    ps = {a: np.array([rate_on(hits_for(a, (s,)), keep) for s in range(8)]) for a in ARMS}
    es = {a: rate_on(ens_h[a], keep) for a in ARMS}
    for a in ARMS:
        arm_rows.append(dict(subset=name, arm=a, n=n, per_seed_mean=float(ps[a].mean()),
                             per_seed_sd=float(ps[a].std()), ensemble=es[a],
                             per_seed=[float(x) for x in ps[a]]))
    print("%-18s%6d   %s" % (name, n, "".join("%12.4f" % es[a] for a in ARMS)))
    if n < 2: continue
    ks = sorted(k for k in scored if keep(k))
    for a, b in COMPS:
        d = ps[a] - ps[b]
        ha = np.array([ens_h[a][k] for k in ks], float); hb = np.array([ens_h[b][k] for k in ks], float)
        idx = rng.integers(0, len(ha), size=(5000, len(ha)))
        bs = ha[idx].mean(1) - hb[idx].mean(1)
        lo, hi = np.percentile(bs, [2.5, 97.5])
        comp_rows.append(dict(subset=name, a=a, b=b, n=n, mean_seed_delta=float(d.mean()),
                              wins=int((d > 0).sum()), ens_delta=float(ha.mean() - hb.mean()),
                              ens_lo=float(lo), ens_hi=float(hi)))

print("\n%-18s%-22s%6s%16s%7s   %s" % ("subset", "comparison (a - b)", "n", "per-seed delta", "wins", "ensemble delta [95%]"))
for r in comp_rows:
    star = "" if (r["ens_lo"] <= 0 <= r["ens_hi"]) else "  *"
    print("%-18s%-22s%6d%+16.4f%5d/8   %+.4f [%+.4f, %+.4f]%s"
          % (r["subset"], r["a"] + " - " + r["b"], r["n"], r["mean_seed_delta"], r["wins"],
             r["ens_delta"], r["ens_lo"], r["ens_hi"], star))

v4 = {}
nl = len(leaked_scored)
if nl >= 2:
    ks_c = sorted(k for k in scored if k not in leaked_struct); ks_l = sorted(leaked_scored)
    r2 = np.random.default_rng(3910)
    print("\n%-12s%9s%9s%12s   %s" % ("arm", "clean", "leaked", "difference", "95% bootstrap"))
    for a in ARMS:
        hc = np.array([ens_h[a][k] for k in ks_c], float); hl = np.array([ens_h[a][k] for k in ks_l], float)
        ic = r2.integers(0, len(hc), size=(10000, len(hc))); il = r2.integers(0, len(hl), size=(10000, len(hl)))
        bs = hc[ic].mean(1) - hl[il].mean(1); lo, hi = np.percentile(bs, [2.5, 97.5])
        v4[a] = dict(clean=float(hc.mean()), leaked=float(hl.mean()), n_clean=len(hc), n_leaked=len(hl),
                     diff=float(hc.mean() - hl.mean()), lo=float(lo), hi=float(hi), frac_pos=float((bs > 0).mean()))
        print("%-12s%9.4f%9.4f%+12.4f   [%+.4f, %+.4f]  P(>0) = %.3f"
              % (a, hc.mean(), hl.mean(), hc.mean() - hl.mean(), lo, hi, (bs > 0).mean()))
    if nl < 30: print("  UNDERPOWERED: %d leaked structures (prereg391.md section 4)" % nl)
else:
    print("\nV4 not computable: %d residual-leaked scored structures" % nl)

print("\n=== verdicts ===")
print("V1 residual leaks after Phase 15's single pass: round 1 %d chains | fixpoint %d chains, %d rounds"
      % (n_round1, len(all_leaked), len(rounds)))
print("V2 Phase 236 on the residual-free subset: %s"
      % ("identical to published -- no residual to remove" if not leaked_scored
         else ", ".join("%s %.4f" % (a, [r for r in arm_rows if r["subset"] == "clean" and r["arm"] == a][0]["ensemble"]) for a in ARMS)))
print("V3 clean by benchmark: coach420 %d, holo4k %d structures"
      % (sum(1 for k in scored if k[0] == "coach420" and k not in leaked_struct),
         sum(1 for k in scored if k[0] == "holo4k" and k not in leaked_struct)))
print("V4 %s" % ("clean vs residual-leaked computed above" if v4 else "not computable"))

out = dict(gate1=bool(gate1), gate2=bool(gate2), gate3=bool(gate3), gate4=bool(gate4),
           n_grouped=len(by_structure), n_scored=len(scored),
           n_scored_coach420=sum(1 for k in scored if k[0] == "coach420"),
           n_scored_holo4k=sum(1 for k in scored if k[0] == "holo4k"),
           structures_with_no_rate=[list(k) for k in no_rate],
           n_train_chains=len(dataset), n_bench_chains=len(valid_keys),
           n_train_seqs=len(train_seqs), n_bench_seqs=len(bench_seqs),
           unresolved_bench=missing, unresolved_train=no_train_seq,
           mmseqs_runs=RUNS, rounds=rounds,
           residual_leaked_chains={k: v for k, v in sorted(all_leaked.items())},
           residual_witness={k: v for k, v in sorted(witness.items())},
           residual_leaked_structures=[list(k) for k in sorted(leaked_struct)],
           residual_leaked_scored=[list(k) for k in leaked_scored],
           arms=arm_rows, contrasts=comp_rows, v4_clean_vs_leaked=v4,
           published=PUB)
json.dump(out, open(WORK / "phase391_reverify.json", "w"), indent=1)
import pandas as pd
pd.DataFrame(arm_rows).to_csv(WORK / "phase391_arms.csv", index=False)
pd.DataFrame(comp_rows).to_csv(WORK / "phase391_contrasts.csv", index=False)
print("wrote phase391_reverify.json, phase391_arms.csv, phase391_contrasts.csv")
''')

nb = {"cells": C, "metadata": {"kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
      "language_info": {"name": "python", "version": "3.11"}}, "nbformat": 4, "nbformat_minor": 5}
D = HERE / "391"; D.mkdir(exist_ok=True)
o = D / "phase391.ipynb"
o.write_text(json.dumps(nb, indent=1) + "\n")

import ast
for i, c in enumerate(C):
    if c["cell_type"] == "code" and not c["source"].lstrip().startswith("!"):
        try:
            ast.parse(c["source"])
        except SyntaxError as e:
            raise SystemExit("cell %d does not compile: %s" % (i, e))
print("all code cells compile")

meta = {"id": "blackpearls1/phase391-bench-screen-reverify", "title": "Phase391 Bench Screen Reverify",
        "code_file": o.name, "language": "python", "kernel_type": "notebook", "is_private": True,
        "enable_gpu": True, "machine_shape": "NvidiaTeslaT4", "enable_tpu": False, "enable_internet": True,
        "dataset_sources": [], "competition_sources": [],
        "kernel_sources": ["blackpearls1/tda-egnn-phase6b-topology-scale", "blackpearls1/tda-egnn-phase10-esm-boost",
                           "blackpearls1/tda-egnn-phase15-localized-sota-validation",
                           "blackpearls1/phase229-geometry-main-pool", "blackpearls1/phase235-benchmark-geometry",
                           "blackpearls1/phase236-localization-geometry-control"]}
(D / "kernel-metadata.json").write_text(json.dumps(meta, indent=2) + "\n")
print("wrote %s (%.1f KB, %d cells)" % (o, o.stat().st_size / 1024, len(C)))
