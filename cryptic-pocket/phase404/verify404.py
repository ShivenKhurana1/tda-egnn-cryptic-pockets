#!/usr/bin/env python3
"""Phase 404: verify that the pinned folds.json reproduces Phase 397c's 181/193/191/195 split.

Usage: verify404.py <downloads dir> <p327_records.pkl> <out json>
Run with -I: the fold file is downloaded data.
"""
import hashlib, json, pickle, sys
from collections import Counter
from pathlib import Path

DL, PKL, OUT = Path(sys.argv[1]), Path(sys.argv[2]), Path(sys.argv[3])
OSF = {"file_id": "66c328d97352852f68dbead5", "revision_count": 1, "name": "folds.json",
       "size": 17826, "md5": "536fe2cc06d9cb0713791b756ebcf5f9",
       "sha256": "ced97a50b55504007216165167a1b3995312434ee50f7f93f8728fca3c6ac67d"}
res = {"osf": OSF, "pinned_url": "https://osf.io/download/5s93p/?revision=1"}

# ---- V1 ------------------------------------------------------------------------------------------
H = {}
for tag in ("bare", "rev1"):
    b = (DL / ("folds__%s.json" % tag)).read_bytes()
    H[tag] = {"bytes": len(b), "sha256": hashlib.sha256(b).hexdigest(),
              "md5": hashlib.md5(b).hexdigest()}
    print("  %-5s %d bytes  sha256 %s  md5 %s" % (tag, H[tag]["bytes"], H[tag]["sha256"][:16], H[tag]["md5"][:16]))
v1 = all(H[t]["sha256"] == OSF["sha256"] and H[t]["md5"] == OSF["md5"] and H[t]["bytes"] == OSF["size"]
         for t in H) and H["bare"] == H["rev1"]
print("V1 %s -- the bytes match OSF's own recorded hashes at both the bare URL and ?revision=1"
      % ("PASSED" if v1 else "FAILED"))

folds = json.loads((DL / "folds__rev1.json").read_bytes())
keys = sorted(folds)
per_fold_pdb = {k: len(folds[k]) for k in keys}
print("  keys: %s" % keys)
print("  pdb ids per key: %s  (total %d)" % (per_fold_pdb, sum(per_fold_pdb.values())))

# ---- V2: the 760 CV chains, split by these folds ---------------------------------------------------
fold_of = {pid: int(k.split("-")[1]) for k, v in folds.items() if k.startswith("train-") for pid in v}
R = pickle.load(open(PKL, "rb"))
cv = [r for r in R if r.get("group") == "cv"]
print("  records pickle: %d records, %d in group 'cv'" % (len(R), len(cv)))
missing = sorted({str(r["key"]).split("_")[0] for r in cv} - set(fold_of))
got = Counter(fold_of[str(r["key"]).split("_")[0]] for r in cv if str(r["key"]).split("_")[0] in fold_of)
sizes = [got.get(f, 0) for f in range(4)]
PUB = [181, 193, 191, 195]
print("  published (phase397c)  fold sizes %s  (sum %d)" % (PUB, sum(PUB)))
print("  pinned folds.json      fold sizes %s  (sum %d)" % (sizes, sum(sizes)))
print("  CV pdb ids absent from the fold file: %d %s" % (len(missing), missing[:5]))
v2 = sizes == PUB and not missing and len(cv) == 760
print("V2 %s -- the pinned file is the partition phase 397c read" % ("PASSED" if v2 else "FAILED"))

# ---- V4 --------------------------------------------------------------------------------------------
cv_pdbs = {str(r["key"]).split("_")[0] for r in cv}
all_pdbs = {p for v in folds.values() for p in v}
print("  V4: file holds %d pdb ids; the CV 760 uses %d distinct; %d ids in the file are unused here"
      % (len(all_pdbs), len(cv_pdbs), len(all_pdbs - cv_pdbs)))

res.update({"hashes_downloaded": H, "keys": keys, "pdb_ids_per_key": per_fold_pdb,
            "published_fold_sizes": PUB, "pinned_fold_sizes": sizes,
            "cv_records": len(cv), "cv_pdbs_missing_from_file": missing,
            "file_pdb_ids": len(all_pdbs), "cv_distinct_pdbs": len(cv_pdbs),
            "V1_bytes_match_osf": v1, "V2_reproduces_397c": v2})
OUT.write_text(json.dumps(res, indent=1, sort_keys=True))
print("wrote", OUT)
assert v1, "V1 failed: do not pin"
