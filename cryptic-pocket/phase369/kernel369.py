"""Phase 369: per-chain AUCs for the 98 csb_cryptic proteins, run on Kaggle.

Phases 321-324 scored this cohort but stored only aggregates (pooled ROC 0.8669, per-protein
0.8483 with the released weights), so the 98 chains cannot be placed on the Phase 367 crypticity
axis and the per-protein figure carries no interval. This re-runs the released tool chain by chain
and saves per-residue probabilities, so the question never needs re-running again.

Pre-registered gates, fixed before the run, against the recorded Phase 324 aggregates:
  1. total residues scored == 21666
  2. total positives      == 1523
  3. pooled ROC-AUC within 0.005 of 0.8669
Gate 1 and 2 test that the labels built here from site_residues are the labels used then; gate 3
tests the inference path. If they fail, the per-chain numbers are not comparable and are reported
as such rather than used.
"""
import gc, json, os, subprocess, sys, time

SPEC = json.loads(r'''[{"acc":"P00649","apo":"1GOU","ch":"A","sites":[26,53,54,55,56,57,58,59,61,72,74,82,86,101,102]},{"acc":"Q07820","apo":"2NL9","ch":"A","sites":[203,207,224,227,228,235,246,249,253,254,263,266,267,270,271,274,290,294]},{"acc":"Q9NR31","apo":"2GAO","ch":"A","sites":[33,34,35,36,37,38,39,40,41,75,134,135,137,138,178,179,180,181,182]},{"acc":"P00669","apo":"1BSR","ch":"A","sites":[7,11,12,41,43,44,45,65,67,69,71,72,83,109,118,119,120,121,122,123]},{"acc":"P14489","apo":"1E4D","ch":"A","sites":[66,67,69,73,117,120,154,155]},{"acc":"P15570","apo":"1BEO","ch":"A","sites":[12,15,16,18,19,24,33,35,36,41,42,47,50,59,60,63,75,76,77,80,82,84,87,88,91]},{"acc":"P52270","apo":"1TCD","ch":"A","sites":[69,70,71,75,103,104,105,109,113]},{"acc":"Q01698","apo":"1TUI","ch":"A","sites":[67,239,271,272,273,274,285,286,287]},{"acc":"Q86YS6","apo":"2HUP","ch":"A","sites":[26,27,28,31,32,74,75,76,77]},{"acc":"P07617","apo":"1EAM","ch":"A","sites":[22,180,182,183,204,205,206]},{"acc":"O60678","apo":"2FYT","ch":"A","sites":[387,389,392,393,396,420,422,424,466,467,501,503]},{"acc":"P27213","apo":"1B6Z","ch":"A","sites":[23,25,39,42,48,50,105,106,107,133,134,137]},{"acc":"Q04760","apo":"7WT1","ch":"A","sites":[17,35,37,60,62,67,69,71,92,99,101,103,122,126,149,150,157,160,162,170,174,179,182]},{"acc":"Q9BRQ0","apo":"2XB1","ch":"A","sites":[331,332,333,354,358,359,377,379,380,381]},{"acc":"O14508","apo":"2C9W","ch":"A","sites":[55,56,59,73,74,75,76,77,83,92,93,94,95,96,106,110,111,149,150]},{"acc":"P00431","apo":"1A2F","ch":"A","sites":[175,176,177,178,179,180,189,190,202,230,231,232,235]},{"acc":"Q96A44","apo":"2V24","ch":"A","sites":[50,53,54,80,81,82,83,125,126,127,128,142,147,161,162,164,165,170,171,173,192,197,226]},{"acc":"O60603","apo":"2Z80","ch":"A","sites":[266,270,273,282,284]},{"acc":"P11474","apo":"1XB7","ch":"A","sites":[321,324,327,328,331,362,365,366,369,382,386,388,396,397,398,405,491,495,498,500]},{"acc":"Q9Y6W6","apo":"1ZZW","ch":"A","sites":[413,416,417,420,431,432,435,439,445,446,447,448,449,451,452,453,455,456]},{"acc":"O15247","apo":"2R4V","ch":"A","sites":[32,110,111,113,114,117,182,185,186,189]},{"acc":"P23905","apo":"1GCA","ch":"A","sites":[10,14,16,17,66,91,92,107,109,110,112,149,152,154,158,183,210,211,235,236,256,261,295]},{"acc":"P05046","apo":"1G9F","ch":"A","sites":[85,88,105,106,107,128,130,132,212,213,214,215,216]},{"acc":"P0ABD8","apo":"4HR7","ch":"B","sites":[92,94,95,96,97,117,119,122,124]},{"acc":"Q13838","apo":"1T5I","ch":"A","sites":[262,281,284,285,351,356,357,358,359,374,375,376,377,385,386,387,414,415]},{"acc":"Q86UU0","apo":"2XB1","ch":"A","sites":[331,332,333,354,358,359,377,379,380,381]},{"acc":"P20606","apo":"6X90","ch":"A","sites":[30,31,32,33,34,35,36,37,38,39,73,74,75,76,77,132,133,135,136,171,172,173,174]},{"acc":"P39958","apo":"3CPI","ch":"G","sites":[127,128,129,130,131,134,135,137,140,145,148,149,152,192,197,220,221,224,225]},{"acc":"P9WLL7","apo":"2ASF","ch":"A","sites":[23,36,38,39,40,41,53,54,55,56,58,59,60,61,63,64,67,76,78,79,80,81,104,126,128]},{"acc":"Q6USC4","apo":"1PP0","ch":"A","sites":[40,47,50,51,60,61,62,63,89,90,92,131,133,158,162,163,164,165,168,169,178,187,188]},{"acc":"O33599","apo":"1QWY","ch":"A","sites":[204,210,214,240,259,260,286,287,291,293]},{"acc":"O57693","apo":"1KY8","ch":"A","sites":[72,76,79,133,154,155,156,157,184,185]},{"acc":"P04015","apo":"1R6K","ch":"A","sites":[19,29,32,33,36,63,64,67,68,71,72,94,95,97,98,99,100,101]},{"acc":"P10056","apo":"1PPO","ch":"A","sites":[19,22,23,24,25,26,61,64,65,66,67,68,133,157,159,160,181]},{"acc":"Q8TZR3","apo":"1JG1","ch":"A","sites":[68,72,73,98,99,100,101,120,121,122,123,126,147,148,149,150,165,166,219,220,221,222,223]},{"acc":"O53780","apo":"6E5D","ch":"A","sites":[121,152,153,154,169,171,172,173,180,182,183,184,185,186,201,203,207,210,213,214,217,220,221]},{"acc":"P07954","apo":"36AD","ch":"A","sites":[145,147,186,187,188,278,405]},{"acc":"P0A6Z6","apo":"1Q5V","ch":"A","sites":[16,19,20,23,25,31,34,35,38]},{"acc":"P32639","apo":"3HIB","ch":"A","sites":[1971,1974,1978,1981,2106,2143,2145,2153]},{"acc":"P33317","apo":"3HHQ","ch":"A","sites":[65,68,69,70,80,81,82,83,84,85,88,91,92,93,95]},{"acc":"P96830","apo":"1YWF","ch":"A","sites":[57,59,60,63,64,80,81,83,125,126,129,133,136,160,161,162,163,164,165,166,167,199,203,206,207,210,211,223,227,231,232]},{"acc":"Q65ZI1","apo":"2DQC","ch":"L","sites":[34,36,46,49,50,89,91,96]},{"acc":"Q9TY95","apo":"2WBF","ch":"X","sites":[590,593,594,595,596,597,639,755,756,757,761,762,763,808,809,810,811]},{"acc":"P09917","apo":"3O8Y","ch":"A","sites":[171,177,363,367,406,554,557,607,672]},{"acc":"P18670","apo":"1KU8","ch":"A","sites":[1,47,78,80,120,121,122,123,124,125]},{"acc":"P9WHK9","apo":"5HKL","ch":"A","sites":[38,69,70,71,72,94,95,120,121,122,123,124,125,126,127,128,129]},{"acc":"Q13490","apo":"3D9T","ch":"A","sites":[292,294,297,298,299,306,307,308,309,310,311,314,319,322,323,324]},{"acc":"Q9Y237","apo":"3UI4","ch":"A","sites":[42,44,74,82,85,89,90,91,94,120,123]},{"acc":"O58376","apo":"1J31","ch":"A","sites":[42,48,113,117,120,147,149,171,172,173,177]},{"acc":"P05896","apo":"1AZ5","ch":"A","sites":[8,23,25,27,28,29,30,32,46,47,81,82,84]},{"acc":"P20337","apo":"3DZ8","ch":"A","sites":[29,30,31,32,33,34,35,36,37,38,47,48,49,50,51,52,53,54,77,78,79,80,81,135,136,138,139,164,165,166,167]},{"acc":"P61320","apo":"1IWM","ch":"A","sites":[37,46,50,52,62,64,73,101,105,107,109,111,114,115,118,178]},{"acc":"P9WG29","apo":"3EO5","ch":"A","sites":[291,292,293,294,299,301,303,305,309,310,311,312,315,343,351,352,353,354,358]},{"acc":"Q9HXT9","apo":"3I5B","ch":"A","sites":[239,240,241,242,243,245,259,260,262,263,266,267,269,270]},{"acc":"P35963","apo":"3OQ7","ch":"A","sites":[8,23,27,28,29,30,32,48,49,53,81,82,84]},{"acc":"P68826","apo":"1LM4","ch":"A","sites":[56,57,58,59,60,61,62,65,105,109,110,112,113,147,150,151,154,155,158]},{"acc":"P9WQA3","apo":"4A21","ch":"A","sites":[27,51,95,96,252,253,254,255,274,275,276,277,278]},{"acc":"Q70GK9","apo":"1RQP","ch":"A","sites":[16,17,50,75,76,77,78,80,155,156,157,158,159,213,215,254,276,277,278,279,280]},{"acc":"Q91Z05","apo":"1I9I","ch":"H","sites":[33,35,47,50,52,58,97,98,102,103,104,105]},{"acc":"Q9V1G0","apo":"1KJZ","ch":"A","sites":[18,19,20,21,22,23,24,25,26,145,146,148,149,179,180,181,182,183]},{"acc":"P06280","apo":"3HG2","ch":"A","sites":[47,92,93,134,142,143,168,170,203,206,207,227,231,266,267]},{"acc":"P27353","apo":"1MHY","ch":"D","sites":[110,113,114,117,144,147,188,192,204,208,209,213,216,217,243,246]},{"acc":"P30617","apo":"1JPC","ch":"A","sites":[5,26,28,30,32,34,37,39,42,44,46,57,59,61,63,65,71,74,76,78,83,89,91,93,95,97,100,103,107]},{"acc":"P52687","apo":"2J80","ch":"A","sites":[7,8,9,10,11,12,132]},{"acc":"Q16602","apo":"3AQF","ch":"B","sites":[38,41,70,71,72,92,94,95,119,120,121,122,123,124,125,128]},{"acc":"Q63J95","apo":"2Y78","ch":"A","sites":[33,43,44,49,53,61,62,63,66,88,89,94,97,98,106]},{"acc":"Q81VW8","apo":"1TWS","ch":"A","sites":[25,66,101,120,122,143,145,184,186,187,189,214,216,217,218,220,254,256]},{"acc":"Q9UUB1","apo":"1KZ1","ch":"A","sites":[25,28,60,61,62,63,64,86,87,88,92,94,98,117,118,119,122,133,142,146]},{"acc":"P0A722","apo":"1LXA","ch":"A","sites":[73,74,75,76,99,122,124,125,140,141,142,143,144,158,159,160,161,162,176,177,178,190,191]},{"acc":"Q05909","apo":"3JXG","ch":"A","sites":[59,66,91,92,114,116,227,230,231,232]},{"acc":"Q97UY8","apo":"1OXS","ch":"C","sites":[13,14,18,20,38,39,40,41,42,43,44,45,46,89,166,199]},{"acc":"P18105","apo":"3DC4","ch":"A","sites":[14,17,19,56,87,88,89,90,91,92,93,94,95,96,109,204,226,227,228,229]},{"acc":"Q8AXY1","apo":"1U73","ch":"A","sites":[2,5,20,23,28,29,30,31,45,48,49,52,119]},{"acc":"G3XD33","apo":"3MOK","ch":"A","sites":[32,33,34,37,39,43,44,46,51,56,75,77,83,85,129,134,137,138,141]},{"acc":"Q5HED0","apo":"4JM7","ch":"A","sites":[37,46,50,54,82,88,101,103]},{"acc":"P14894","apo":"1WUV","ch":"A","sites":[88,113,114,115,124,125,126,129,130,137,139,178,179,180,181]},{"acc":"P37487","apo":"1WPN","ch":"A","sites":[4,23,26,27,30,32,72,93,110,126,130]},{"acc":"A1E4A3","apo":"3ZV8","ch":"A","sites":[22,23,24,25,38,40,41,71,125,126,127,128,142,143,144,145,146,147,161,162,163,164,165,170]},{"acc":"P53563","apo":"1AF3","ch":"A","sites":[93,96,97,100,101,104,105,108,116,120,126,129,130,136,137,138,139,141,142,143,145,146,165,169,172,176,191,194,195]},{"acc":"Q5SKM8","apo":"6HWN","ch":"A","sites":[66,67,68,69,70,71,96,97,98,99,101,122,123,124,125,126,127,142,149]},{"acc":"Q5SLR4","apo":"1UM9","ch":"A","sites":[66,95,128,129,131,143,144]},{"acc":"Q9FA38","apo":"1Y5Y","ch":"A","sites":[11,22,24,47,48,49,50,52,53,54,55,58,71,72,73,74,75,76,77,78,80,84,88,119,122]},{"acc":"P15693","apo":"4KJD","ch":"A","sites":[42,91,93,166,316,358,432]},{"acc":"Q51507","apo":"2H9C","ch":"A","sites":[17,31,35,53,57,83,86,87,90]},{"acc":"Q8NI60","apo":"4PED","ch":"A","sites":[279,336,337,338,339,340,341,344,356,358,405,411,431,445,446,447,448,490,492,493,495,506,507]},{"acc":"P54507","apo":"5OF2","ch":"A","sites":[53,54,55,66,67,68,70,198,226]},{"acc":"O31801","apo":"2XCD","ch":"A","sites":[27,63,64,74,76,79,80,81,85,91,92,93,94,95,112]},{"acc":"O57728","apo":"1VDZ","ch":"A","sites":[215,233,234,235,238,240,241,242,243,246,417,418,419,422,427,428,429,505,506,507,508]},{"acc":"P13449","apo":"1AHJ","ch":"B","sites":[37,40,52,55,56,72,76]},{"acc":"Q2FXC2","apo":"2W7S","ch":"A","sites":[23,39,40,149,150,151,152,153,154,169,170,171,172,178,181]},{"acc":"Q9VAA9","apo":"6KCO","ch":"A","sites":[18,20,23,24,26,43,46,48,49,50]},{"acc":"P0A077","apo":"1LKF","ch":"A","sites":[173,176,179,191,194,195,196,197,198]},{"acc":"Q9NPD8","apo":"1YH2","ch":"A","sites":[70,71,72,73,74,79,80,81,82,83,146]},{"acc":"Q2G0P5","apo":"9TXC","ch":"A","sites":[1,2,3,4,5,6,14,80,88,92,95,96,100,101,102,103]},{"acc":"A0ACD6B9A8","apo":"1VJG","ch":"A","sites":[9,11,33,34,37,38,43,79,189,192,193,196,201,202,204]},{"acc":"Q12834","apo":"4GGA","ch":"A","sites":[176,177,178,179,197,200,202,207,208,209,210,215,216,217,255,256,280,292,302,303,317,338,339,340,345,453,454]},{"acc":"Q5L3Y2","apo":"4WXY","ch":"A","sites":[24,43,45,102,147,152,212,213,214,233,234,235]},{"acc":"Q9HW02","apo":"5VVW","ch":"A","sites":[124,125,128,129,189,190,192,226,229,246,288,289,291,292]},{"acc":"A0A0H3JRN6","apo":"5KAV","ch":"A","sites":[113,116,117,120,121,127,128,129,131,133,153,154]}]''')
print("chains to score:", len(SPEC), flush=True)

OUT = "/kaggle/working/p369_csb98.json"

# Locate the attached weights dataset rather than assuming its mount path: v1 of this kernel
# failed with ModuleNotFoundError because /kaggle/input/cryptic-pocket-weights/code was not where
# the package actually sits. Search for crypticpocket/__init__.py and report what is present.
print("--- /kaggle/input ---", flush=True)
for root, dirs, files in os.walk("/kaggle/input"):
    depth = root.count(os.sep) - 2
    if depth <= 2:
        print("  " * depth + os.path.basename(root) + "/",
              sorted(files)[:8], ("+%d more" % (len(files) - 8)) if len(files) > 8 else "",
              flush=True)
    if depth > 2:
        dirs[:] = []

PKG = None
for root, dirs, files in os.walk("/kaggle/input"):
    if os.path.basename(root) == "crypticpocket" and "__init__.py" in files:
        PKG = os.path.dirname(root); break
if PKG is None:
    sys.exit("could not find crypticpocket package under /kaggle/input")
sys.path.insert(0, PKG)
WEIGHTS = os.path.dirname(PKG) if os.path.basename(PKG) == "code" else PKG
# the weights themselves (tool_assets.json + stack3_seed*.pt) may sit beside or above the code
for cand in (WEIGHTS, PKG, os.path.dirname(PKG)):
    if os.path.exists(os.path.join(cand, "tool_assets.json")):
        WEIGHTS = cand; break
print("package dir:", PKG, flush=True)
print("weights dir:", WEIGHTS, "contains tool_assets.json:",
      os.path.exists(os.path.join(WEIGHTS, "tool_assets.json")), flush=True)

# (import name, pip specs to try in order). Kaggle's Python 3.13 image ships none of these:
# v2 failed on biopython, which the release's structure.py needs for MMCIFParser/PDBParser.
# transformers 5.x is already present and is a major version above the release's ">=4.40"; if the
# language-model calls break on it, pin "transformers<5" here.
for mod, specs in (("gudhi", ("gudhi",)),
                   ("Bio", ("biopython==1.84", "biopython")),
                   ("transformers", ("transformers",)),
                   ("sentencepiece", ("sentencepiece",))):
    try:
        __import__(mod); continue
    except ImportError:
        pass
    for spec in specs:
        print("installing", spec, flush=True)
        r = subprocess.run([sys.executable, "-m", "pip", "install", "-q", spec],
                           capture_output=True, text=True)
        if r.returncode == 0:
            try:
                __import__(mod); print("  ok:", spec, flush=True); break
            except ImportError:
                pass
        print("  failed:", spec, (r.stderr or "")[-300:], flush=True)

import numpy as np
import torch
from scipy.stats import rankdata
for m in ("gudhi", "transformers", "sentencepiece", "Bio"):
    try:
        mod = __import__(m); print("  %-14s %s" % (m, getattr(mod, "__version__", "ok")), flush=True)
    except Exception as e:
        print("  %-14s MISSING: %s" % (m, type(e).__name__), flush=True)
print("python", sys.version.split()[0], "| torch", torch.__version__, flush=True)
from crypticpocket import predict

dev = "cuda" if torch.cuda.is_available() else "cpu"
print("device:", dev, flush=True)

done = {}
if os.path.exists(OUT):
    done = json.load(open(OUT)).get("chains", {})
    print("resuming with", len(done), "chains already done", flush=True)


def auc_of(y, p):
    y = np.asarray(y, float); p = np.asarray(p, float)
    n1 = y.sum(); n0 = len(y) - n1
    if n1 == 0 or n0 == 0:
        return None
    return float((rankdata(p)[y == 1].sum() - n1 * (n1 + 1) / 2) / (n1 * n0))


t0 = time.time()
for i, s in enumerate(SPEC):
    key = "%s_%s" % (s["apo"].lower(), s["ch"])
    if key in done:
        continue
    try:
        from crypticpocket.fetch import fetch_entry
        from pathlib import Path
        path = fetch_entry(s["apo"], Path("/kaggle/working/cache"))
        if path is None:
            done[key] = dict(error="download failed"); continue
        # v3 lost 19 of 99 chains to CUDA OOM: the four language models are reloaded per chain and
        # the T4's 14.56 GiB fills up. Free between chains, and fall back to CPU for any chain that
        # still will not fit (slower, same numbers).
        res = None
        for att in ([dev, "cpu"] if dev == "cuda" else [dev]):
            try:
                res = predict(path, s["ch"], WEIGHTS, pdb_id=s["apo"], uniprot=s["acc"],
                              siblings="ligand-free", alphafold=True, device=att,
                              cache="/kaggle/working/cache", n_pockets=3)
                if att != dev:
                    print("   scored on %s after OOM" % att, flush=True)
                break
            except RuntimeError as e:
                if "out of memory" not in str(e).lower():
                    raise
                print("   OOM on %s; freeing" % att, flush=True)
                gc.collect()
                if torch.cuda.is_available():
                    torch.cuda.empty_cache()
        if res is None:
            done[key] = dict(error="OOM on both cuda and cpu")
            json.dump(dict(chains=done), open(OUT, "w"))
            continue
        want = {int(x) for x in s["sites"]}
        rows = res["rows"]
        y = [1 if int(r["resnum"]) in want else 0 for r in rows]
        p = [float(r["probability"]) for r in rows]
        done[key] = dict(n_res=len(rows), n_pos=int(sum(y)), auc=auc_of(y, p),
                         n_structures=len(res["summary"]["structures"]),
                         resnum=[int(r["resnum"]) for r in rows],
                         y=y, p=[round(v, 6) for v in p])
        print("[%2d/%d] %-9s n=%4d pos=%3d auc=%s  (%.0fs)"
              % (i + 1, len(SPEC), key, len(rows), sum(y),
                 ("%.4f" % done[key]["auc"]) if done[key]["auc"] is not None else "na",
                 time.time() - t0), flush=True)
        del res
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
    except Exception as e:
        done[key] = dict(error="%s: %s" % (type(e).__name__, str(e)[:200]))
        print("[%2d/%d] %-9s FAILED %s" % (i + 1, len(SPEC), key, str(e)[:120]), flush=True)
    json.dump(dict(chains=done), open(OUT, "w"))

ok = {k: v for k, v in done.items() if "auc" in v and v["auc"] is not None}
print("\nscored %d of %d chains" % (len(ok), len(SPEC)), flush=True)
ally = [b for v in ok.values() for b in v["y"]]
allp = [b for v in ok.values() for b in v["p"]]
pooled = auc_of(ally, allp)
per_prot = float(np.mean([v["auc"] for v in ok.values()]))
rng = np.random.default_rng(369)
keys = list(ok)
boot = [float(np.mean([ok[keys[j]]["auc"] for j in rng.integers(0, len(keys), len(keys))]))
        for _ in range(10000)]
lo, hi = float(np.percentile(boot, 2.5)), float(np.percentile(boot, 97.5))
g1 = len(ally) == 21666
g2 = int(sum(ally)) == 1523
g3 = pooled is not None and abs(pooled - 0.8669) <= 0.005
print("total residues %d (gate1 21666: %s)" % (len(ally), g1))
print("total positives %d (gate2 1523: %s)" % (int(sum(ally)), g2))
print("pooled ROC %.4f (gate3 0.8669+-0.005: %s)" % (pooled, g3))
print("per-protein ROC %.4f  95%% CI [%.4f, %.4f]  (recorded 0.8483, no interval)" % (per_prot, lo, hi))
json.dump(dict(chains=done, pooled_roc=pooled, per_protein_roc=per_prot,
               per_protein_ci=[lo, hi], n_scored=len(ok), n_res=len(ally),
               n_pos=int(sum(ally)), gates=dict(n_res=bool(g1), n_pos=bool(g2), pooled=bool(g3))),
          open(OUT, "w"))
print("wrote", OUT)
