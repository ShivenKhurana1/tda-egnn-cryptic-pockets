#!/usr/bin/env python3
"""Phase 405: verify the pin of OSF ids ta2ju (CryptoBench dataset.json) and 37ztm (noncryptic-pockets.json).

V1 the bytes, V2 the labels, V4 the coverage, against prereg405.md. Reads the downloads as untrusted data: it is handed
their directory as an argument and never imports from it. usage: verify405.py <download_dir> <records.pkl> [out.json]"""
import hashlib, json, pickle, shutil, subprocess, sys, tempfile
from pathlib import Path

CP = Path(__file__).resolve().parents[1]
DL = Path(sys.argv[1]).resolve()
PKL = Path(sys.argv[2]).resolve()
OUT = Path(sys.argv[3]).resolve() if len(sys.argv) > 3 else CP / "phase405/out/phase405_osf_pin.json"
sys.path.insert(0, str(CP.parent / "tool"))
from crypticpocket.structure import chain_parse  # noqa: E402

# what OSF's own API records for each file, read before anything was downloaded (prereg405.md section 2)
OSF = {
    "dataset": dict(guid="ta2ju", file_id="66c328c87352852f68dbeac4", name="dataset.json", size=8386019,
                    md5="753201b8b2e54301d67943c845567970",
                    sha256="79519369a1d32b63efd86b907013cacb5e02a68e4d711cdde20a23cdfe16ba7c",
                    committed="phase276/cryptobench_dataset.json"),
    "noncryptic": dict(guid="37ztm", file_id="66c32918467db4bc475da14e", name="noncryptic-pockets.json", size=18879987,
                       md5="04f8ca369a5d599a445d25ee4b22d32f",
                       sha256="680f9d2d62917f60b753a4b96b4e384ddf9bb1c5d8268e5ac90cbdb8da9e9c72",
                       committed="phase294/noncryptic-pockets.json"),
}
NC348 = "35522fe00ecaed8c08ec096685773253e9ae1213b5a20b17b0cd9049c50a625c"   # committed phase348/phase348_noncryptic.json

def digest(p):
    b = Path(p).read_bytes()
    return dict(size=len(b), md5=hashlib.md5(b).hexdigest(), sha256=hashlib.sha256(b).hexdigest())

R = {"v1": {}, "v2": {}, "v4": {}}

# ---- V1 -------------------------------------------------------------------------------------------------------
print("== V1 -- the bytes")
v1 = True
for tag, meta in OSF.items():
    loc = digest(CP / meta["committed"])
    row = {"osf": {k: meta[k] for k in ("size", "md5", "sha256")}, "committed": loc, "downloads": {}}
    for ref in ("bare", "rev1"):
        f = DL / ("%s__%s.json" % (tag, ref))
        d = digest(f)
        row["downloads"][ref] = d
        ok = d["size"] == meta["size"] and d["md5"] == meta["md5"] and d["sha256"] == meta["sha256"] and d == loc
        v1 = v1 and ok
        print("   %-10s %-4s  %9d bytes  sha256 %s  %s" % (tag, ref, d["size"], d["sha256"][:16] + "...", "ok" if ok else "MISMATCH"))
    R["v1"][tag] = row
print("   committed copy == OSF's recorded hashes for both files:",
      all(digest(CP / m["committed"])["sha256"] == m["sha256"] for m in OSF.values()))
R["v1"]["verdict"] = "PASSED" if v1 else "FAILED"
print("   V1", R["v1"]["verdict"])

# ---- V2a -- labels348.py end to end on the downloaded non-cryptic file -----------------------------------------
print("== V2a -- labels348.py on the downloaded noncryptic-pockets.json")
tmp = Path(tempfile.mkdtemp(prefix="p405_"))
(tmp / "phase294").mkdir(); (tmp / "phase348").mkdir(); (tmp / "outdir").mkdir()
shutil.copy(DL / "noncryptic__rev1.json", tmp / "phase294" / "noncryptic-pockets.json")
shutil.copy(CP / "phase348" / "labels348.py", tmp / "phase348" / "labels348.py")
produced = tmp / "outdir" / "phase348_noncryptic.json"
subprocess.run([sys.executable, "-I", str(tmp / "phase348" / "labels348.py"), str(produced)], check=True, cwd=str(tmp / "outdir"))
got = digest(produced)["sha256"]
v2a = got == NC348 == digest(CP / "phase348/phase348_noncryptic.json")["sha256"]
print("   produced sha256 %s\n   committed sha256 %s\n   identical: %s" % (got, NC348, v2a))
R["v2"]["labels348"] = {"produced_sha256": got, "committed_sha256": NC348, "identical": v2a}

# ---- V2b -- rebuild the 760 CV label vectors from the downloaded dataset.json -----------------------------------
print("== V2b -- rebuilding the CV label vectors from the downloaded dataset.json")
D = json.loads((DL / "dataset__rev1.json").read_bytes())
R["v4"]["dataset_pdb_ids"] = len(D)
R["v4"]["dataset_entries"] = sum(len(v) for v in D.values())
rows = pickle.load(open(PKL, "rb"))
cv = [r for r in rows if r.get("group") == "cv"]
bad, checked, missing = [], 0, []
for r in cv:
    pdb, ch = str(r["key"]).split("_")
    ents = [x for x in D.get(pdb, []) if x["is_main_holo_structure"] and x["apo_chain"] == ch]
    if len(ents) != 1:
        missing.append(r["key"]); continue
    sel = {s.split("_", 1)[1] for s in ents[0]["apo_pocket_selection"] if s.split("_", 1)[0] == ch}
    c = chain_parse(CP / ("phase325/stage/%s.cif" % pdb), ch)
    y = [("%s%s" % (i["resnum"], i["icode"])) in sel for i in c["ids"]]
    ref = [bool(v) for v in r["y"]]
    checked += 1
    if y != ref:
        bad.append({"key": r["key"], "rebuilt_pos": int(sum(y)), "stored_pos": int(sum(ref)), "len": [len(y), len(ref)]})
v2b = len(cv) == 760 and not missing and not bad and checked == 760
print("   cv records %d | rebuilt and compared %d | main-holo entry missing %d | label vectors differing %d"
      % (len(cv), checked, len(missing), len(bad)))
if bad:
    print("   first mismatches:", bad[:5])
R["v2"]["cv_labels"] = {"n_cv": len(cv), "checked": checked, "missing_entry": missing[:20],
                        "n_missing": len(missing), "mismatches": bad[:20], "n_mismatch": len(bad)}
R["v2"]["verdict"] = "PASSED" if (v2a and v2b) else "FAILED"
print("   V2", R["v2"]["verdict"])

# ---- V4 -- coverage --------------------------------------------------------------------------------------------
print("== V4 -- coverage")
N = json.loads((DL / "noncryptic__rev1.json").read_bytes())
R["v4"]["noncryptic_pdb_ids"] = len(N)
R["v4"]["noncryptic_entries"] = sum(len(v) for v in N.values())
cv_pdbs = {str(r["key"]).split("_")[0] for r in cv}
used_ds = {str(r["key"]).split("_")[0] for r in rows if str(r["key"]).split("_")[0] in D}
R["v4"]["dataset_ids_used_by_records"] = len(used_ds)
R["v4"]["noncryptic_ids_touching_cv"] = len(set(N) & cv_pdbs)
R["v4"]["noncryptic_ids_unused_by_cv"] = len(set(N) - cv_pdbs)
for k, v in R["v4"].items():
    print("   %-32s %s" % (k, v))

R["verdicts"] = {"V1": R["v1"]["verdict"], "V2": R["v2"]["verdict"]}
OUT.parent.mkdir(parents=True, exist_ok=True)
OUT.write_text(json.dumps(R, indent=1, sort_keys=True) + "\n")
print("wrote", OUT)
shutil.rmtree(tmp, ignore_errors=True)
