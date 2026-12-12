#!/usr/bin/env python3
"""Phase 378: run the FIXED analyze277.py and analyze311.py in place, against their own frozen dumps.

The kernel reconstructs the directory layout the two scripts expect, embeds them verbatim (base64, so
nothing is reformatted in transit), and invokes them as subprocesses with their real command lines. No
scoring logic is reimplemented here: the kernel only compares the files the scripts write against the
gate targets fixed in prereg378.md. Each script runs twice, with `legacy` and with `auto` flags.
usage: python3 build_nb378.py
"""
import base64, json
from pathlib import Path

CP = Path(__file__).resolve().parents[1]

# every file the two scripts touch, at the served path they expect relative to the repo root
TREE = {
    "phase277/analyze277.py": "phase277/analyze277.py",
    "phase311/analyze311.py": "phase311/analyze311.py",
    "phase377/homflags.py": "phase377/homflags.py",
    "phase277/results/phase277c_homology.json": "phase277/results/phase277c_homology.json",
    "phase374/out/phase374_homology.json": "phase374/out/phase374_homology.json",
    "phase376/out/phase376_homology.json": "phase376/out/phase376_homology.json",
    "phase276/phase276a_crypticity_labels.json": "phase276/phase276a_crypticity_labels.json",
}
BLOBS = {k: base64.b64encode((CP / v).read_bytes()).decode() for k, v in TREE.items()}

PUB311 = json.load(open(CP / "phase311/phase311_summary.json"))
P377 = json.load(open(CP / "phase377/out/phase377_rescored.json"))

# gate A, analyze277: transcribed from phase277_analysis.txt, which prints 4 decimals
GATE_A_277 = {
    ("pocketminer", "all"):   dict(n_proteins=34, n_res=1735, n_pos=563, pr=0.8968, roc=0.9252),
    ("pocketminer", "clean"): dict(n_proteins=6, n_res=365, n_pos=104, pr=0.8870, roc=0.9198),
    ("csb_cryptic", "all"):   dict(n_proteins=98, n_res=21666, n_pos=1523, pr=0.3633, roc=0.8326,
                                   pr_prot=0.4763, roc_prot=0.8249),
    ("csb_cryptic", "clean"): dict(n_proteins=16, n_res=3143, n_pos=270, pr=0.3105, roc=0.7573,
                                   pr_prot=0.3744, roc_prot=0.7403),
}
# gate A, analyze311: full precision, straight from the published summary
GATE_A_311 = {k: PUB311[k] for k in ("pocketminer_all", "pocketminer_clean", "csb_cryptic_all",
                                     "csb_cryptic_clean", "cryptobench_strict", "cryptobench_test")}
# gate B: Phase 377's corrected figures, full precision. PocketMiner's target is the KEYFIX group.
_a, _b = P377["phase277d"], P377["phase311"]
GATE_B_277 = {
    ("pocketminer", "clean"): dict(n_proteins=9, n_res=521, n_pos=158,
                                   roc=_a["pocketminer_clean_new_keyfix"]["roc_seed_mean"],
                                   pr=_a["pocketminer_clean_new_keyfix"]["pr_seed_mean"]),
    ("csb_cryptic", "clean"): dict(n_proteins=25, n_res=4821, n_pos=379,
                                   roc=_a["csb_cryptic_clean_new"]["roc_seed_mean"],
                                   pr=_a["csb_cryptic_clean_new"]["pr_seed_mean"],
                                   roc_prot=_a["csb_cryptic_clean_new"]["roc_prot_seed"],
                                   pr_prot=_a["csb_cryptic_clean_new"]["pr_prot_seed"]),
}
GATE_B_311 = {
    "pocketminer_clean": {k: _b["pocketminer_clean_new_keyfix"][k]
                          for k in ("n_res", "n_pos", "roc_seed_mean", "pr_seed_mean", "roc_ens", "pr_ens")},
    "csb_cryptic_clean": {k: _b["csb_cryptic_clean_new"][k]
                          for k in ("n_res", "n_pos", "roc_seed_mean", "pr_seed_mean", "roc_ens", "pr_ens")},
}
GATE_B_311["pocketminer_clean"]["n_proteins"] = 9
GATE_B_311["csb_cryptic_clean"]["n_proteins"] = 25
GATE_B_311["csb_cryptic_clean"]["protein_roc_ens"] = _b["csb_cryptic_clean_new"]["roc_prot_ens"]

CELLS = []
def code(s): CELLS.append(s.strip("\n"))

code('''
import base64, json, os, subprocess, sys
from pathlib import Path
import numpy as np, pandas as pd

ROOT = Path("/kaggle/working/cp")
BLOBS = json.loads(r"""%s""")
for rel, b64 in BLOBS.items():
    p = ROOT / rel
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_bytes(base64.b64decode(b64))
print("reconstructed %%d files under %%s" %% (len(BLOBS), ROOT))
for rel in sorted(BLOBS):
    print("   %%7d  %%s" %% ((ROOT / rel).stat().st_size, rel))

def locate(f):
    c = []
    for r in (Path("/kaggle/input"), Path("/kaggle/working")):
        if r.exists(): c.extend(r.rglob(f))
    if not c: raise FileNotFoundError(f)
    return max(c, key=lambda p: p.stat().st_size)
D277 = locate("phase277d_full_preds.pt"); D311 = locate("phase311_ext_preds.pt")
print("\\ndumps:", D277, "|", D311)

RESULTS, FAILS, LOGS = {}, [], {}
def chk(label, got, want, tol):
    ok = (got == want) if isinstance(want, int) and isinstance(got, (int, np.integer)) else abs(float(got) - float(want)) <= tol
    print("    %%-46s got %%-22s want %%-22s %%s" %% (label, got, want, "ok" if ok else "MISMATCH"))
    if not ok: FAILS.append("%%s: got %%s, want %%s" %% (label, got, want))
    return ok

def run(args, tag):
    print("\\n$ " + " ".join(str(a) for a in args))
    r = subprocess.run([sys.executable, "-I"] + [str(a) for a in args], capture_output=True, text=True, cwd=str(ROOT))
    LOGS[tag] = r.stdout + ("\\n--- stderr ---\\n" + r.stderr if r.stderr.strip() else "")
    print(r.stdout)
    if r.returncode != 0:
        print("--- stderr ---\\n" + r.stderr[-4000:])
        FAILS.append("%%s exited %%d" %% (tag, r.returncode))
    return r
''' % json.dumps(BLOBS))

code('''
GATE_A_277 = {tuple(k.split("|")): v for k, v in json.loads(r"""%s""").items()}
GATE_B_277 = {tuple(k.split("|")): v for k, v in json.loads(r"""%s""").items()}
GATE_A_311 = json.loads(r"""%s""")
GATE_B_311 = json.loads(r"""%s""")
TOL_PUB277, TOL_EXACT = 6e-5, 1e-6
''' % (json.dumps({"|".join(k): v for k, v in GATE_A_277.items()}),
       json.dumps({"|".join(k): v for k, v in GATE_B_277.items()}),
       json.dumps(GATE_A_311), json.dumps(GATE_B_311)))

code('''
def read277(prefix):
    """Read the three per-seed csvs analyze277.py writes and reduce them exactly as it prints them."""
    pm = pd.read_csv(prefix + "_pocketminer_pooled_per_seed.csv")
    cs = pd.read_csv(prefix + "_csb_pooled_per_seed.csv")
    pr = pd.read_csv(prefix + "_csb_protein_per_seed.csv")
    out = {}
    for name, df in (("pocketminer", pm), ("csb_cryptic", cs)):
        for subset in ("all", "clean"):
            s = df[df.subset == subset]
            if not len(s): continue
            r = dict(n_proteins=int(s.n_proteins.iloc[0]), n_res=int(s.n_res.iloc[0]), n_pos=int(s.n_pos.iloc[0]),
                     pr=float(s.pr.mean()), roc=float(s.roc.mean()))
            if name == "csb_cryptic":
                rows = pr[pr.clean] if subset == "clean" else pr
                g = rows.groupby("seed").agg(pr=("pr", "mean"), roc=("roc", "mean"))
                r["pr_prot"] = float(g.pr.mean()); r["roc_prot"] = float(g.roc.mean())
            out[(name, subset)] = r
    return out

def gate277(prefix, gate, tol, tag):
    if not os.path.exists(prefix + "_csb_pooled_per_seed.csv"):
        FAILS.append("%s: the script wrote no csvs, so this gate could not run" % tag)
        print("  %s -- NOT RUN, no csvs" % tag); return {}
    got = read277(prefix)
    print("  %s" % tag)
    for key, want in gate.items():
        if key not in got:
            FAILS.append("%s: %s missing from the csvs" % (tag, key)); print("    %s MISSING" % (key,)); continue
        for f, w in want.items():
            chk("%s %s %s" % (key[0], key[1], f), got[key][f], w, 0 if isinstance(w, int) else tol)
    return got

def gate311(path, gate, tol, tag):
    if not os.path.exists(path):
        FAILS.append("%s: the script wrote no json, so this gate could not run" % tag)
        print("  %s -- NOT RUN, no json" % tag); return {}
    got = json.load(open(path))
    print("  %s" % tag)
    for sect, want in gate.items():
        for f, w in want.items():
            chk("%s.%s" % (sect, f), got[sect][f], w, 0 if isinstance(w, int) else tol)
    return got
''')

code('''
print("=" * 100)
print("GATE A -- the fixed scripts with LEGACY flags must reproduce what was published")
print("=" * 100)
run(["phase277/analyze277.py", D277, "legacy", "/kaggle/working/a277_legacy"], "277_legacy")
RESULTS["a277_legacy"] = gate277("/kaggle/working/a277_legacy", GATE_A_277, TOL_PUB277,
                                 "analyze277.py legacy vs phase277_analysis.txt (tol 6e-5)")
nA1 = len(FAILS)

run(["phase311/analyze311.py", D311, "/kaggle/working/a311_legacy.json", "--flags", "legacy"], "311_legacy")
RESULTS["a311_legacy"] = gate311("/kaggle/working/a311_legacy.json", GATE_A_311, TOL_EXACT,
                                 "analyze311.py legacy vs phase311_summary.json (tol 1e-6)")
print("\\nGATE A: %s" % ("PASSED" if not FAILS else "FAILED -- %d mismatches" % len(FAILS)))
GATE_A_OK = not FAILS
''')

code('''
print("=" * 100)
print("GATE B -- the fixed scripts with AUTO flags must agree with Phase 377's independent kernel")
print("=" * 100)
_before = len(FAILS)
run(["phase277/analyze277.py", D277, "auto", "/kaggle/working/a277_auto"], "277_auto")
RESULTS["a277_auto"] = gate277("/kaggle/working/a277_auto", GATE_B_277, TOL_EXACT,
                               "analyze277.py auto vs phase377_rescored.json (tol 1e-6)")
run(["phase311/analyze311.py", D311, "/kaggle/working/a311_auto.json", "--flags", "auto"], "311_auto")
RESULTS["a311_auto"] = gate311("/kaggle/working/a311_auto.json", GATE_B_311, TOL_EXACT,
                               "analyze311.py auto vs phase377_rescored.json (tol 1e-6)")
GATE_B_OK = len(FAILS) == _before
print("\\nGATE B: %s" % ("PASSED" if GATE_B_OK else "FAILED -- %d mismatches" % (len(FAILS) - _before)))
''')

code('''
print("=" * 100)
print("GATE C -- the join must report itself")
print("=" * 100)
WANT_NORM = {"2ossA": "2oss", "3gz0A": "3gz0", "4apeA": "4ape", "5uojA": "5uoj", "5zn5A": "5zn5"}
_before = len(FAILS)
for tag in ("277_legacy", "277_auto", "311_legacy", "311_auto"):
    log = LOGS.get(tag, "")
    hits = [k for k in WANT_NORM if "%s->%s" % (k, WANT_NORM[k]) in log]
    unmatched = "UNMATCHED" in log
    print("  %-12s normalised keys reported %d/5   unmatched reported: %s" % (tag, len(hits), unmatched))
    if len(hits) != 5: FAILS.append("%s: reported %d/5 normalised keys" % (tag, len(hits)))
    if unmatched: FAILS.append("%s: reported an unmatched chain" % tag)
for tag, path, want_pm, want_csb in (("311_legacy", "/kaggle/working/a311_legacy.json", "phase277", "phase277"),
                                     ("311_auto", "/kaggle/working/a311_auto.json", "phase376", "phase374")):
    if not os.path.exists(path):
        FAILS.append("%s: no json to check flag provenance in" % tag); print("  %-12s no json" % tag); continue
    d = json.load(open(path))
    src = d.get("_flag_sources", {})
    print("  %-12s _flag_sources pm_leak=%s csb_leak=%s" % (tag, src.get("pm_leak"), src.get("csb_leak")))
    for fs, want in (("pm_leak", want_pm), ("csb_leak", want_csb)):
        if want not in str(src.get(fs, "")):
            FAILS.append("%s: %s came from %r, expected a %s file" % (tag, fs, src.get(fs), want))
    n = d.get("_pm_keys_normalised", {})
    if n != WANT_NORM: FAILS.append("%s: _pm_keys_normalised = %r" % (tag, n))
GATE_C_OK = len(FAILS) == _before
print("\\nGATE C: %s" % ("PASSED" if GATE_C_OK else "FAILED"))
''')

code('''
print("=" * 100)
out = dict(gate_a=bool(GATE_A_OK), gate_b=bool(GATE_B_OK), gate_c=bool(GATE_C_OK), failures=FAILS,
           results={"%s|%s|%s" % (r, k[0], k[1]) if isinstance(k, tuple) else "%s|%s" % (r, k): v
                    for r, d in RESULTS.items() for k, v in d.items()},
           logs=LOGS)
import shutil; shutil.rmtree(ROOT, ignore_errors=True)
json.dump(out, open("/kaggle/working/phase378_verify.json", "w"), indent=1)
print("GATE A %s   GATE B %s   GATE C %s" % tuple("PASSED" if g else "FAILED" for g in (GATE_A_OK, GATE_B_OK, GATE_C_OK)))
if FAILS:
    print("\\nFAILURES (%d):" % len(FAILS))
    for f in FAILS: print("  -", f)
else:
    print("\\nall gates passed: the fixed scripts reproduce every published figure under legacy flags and")
    print("agree with Phase 377 under the corrected ones, with the PocketMiner clean group at 9 chains.")
print("saved -> phase378_verify.json")
''')

NB = {"cells": [{"cell_type": "code", "execution_count": None, "metadata": {}, "outputs": [], "source": c}
                for c in CELLS],
      "metadata": {"kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
                   "language_info": {"name": "python", "version": "3.11.0"}},
      "nbformat": 4, "nbformat_minor": 5}
D = CP / "phase378/378"
D.mkdir(parents=True, exist_ok=True)
json.dump(NB, open(D / "phase378_verify.ipynb", "w"), indent=1)
json.dump({"id": "blackpearls1/phase378-verify-fixed-analysis-scripts",
           "title": "Phase378 Verify Fixed Analysis Scripts",
           "code_file": "phase378_verify.ipynb", "language": "python", "kernel_type": "notebook",
           "is_private": True, "enable_gpu": False, "enable_tpu": False, "enable_internet": False,
           "dataset_sources": [], "competition_sources": [],
           "kernel_sources": ["blackpearls1/phase277d-external-validation",
                              "blackpearls1/phase311-stack3-external"]},
          open(D / "kernel-metadata.json", "w"), indent=1)
print("wrote", D)
