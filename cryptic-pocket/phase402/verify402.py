#!/usr/bin/env python3
"""Phase 402: verify that the pinned gvp PocketMiner dataset reproduces the published 35/35/61.

Usage: verify402.py <downloads dir> <repo cryptic-pocket dir> <out json>

The label dictionary is NEVER unpickled (see prereg402.md section 4): its key set is recovered by
walking the pickle opcode stream with pickletools.genops, which parses without executing.
"""
import collections, hashlib, io, json, pickletools, re, sys
from pathlib import Path
import numpy as np

DL, CP, OUT = Path(sys.argv[1]), Path(sys.argv[2]), Path(sys.argv[3])
HEAD = "187062df3c94127e991669768009141a08fd5d8b"
INTRO = "4e277120df44"
REFS = ("pocket_pred", HEAD, INTRO)
res = {"pinned_commit": HEAD, "data_commit": INTRO}

# ---- V1: content identity of the two arrays -----------------------------------------------------
SHA = {}
for stem in ("test_apo_ids_with_chainids", "test_label_dictionary"):
    for ref in REFS:
        SHA[(stem, ref)] = hashlib.sha256((DL / ("%s__%s.npy" % (stem, ref))).read_bytes()).hexdigest()
v1 = all(SHA[(s, REFS[0])] == SHA[(s, r)] for s in ("test_apo_ids_with_chainids", "test_label_dictionary") for r in REFS)
for s in ("test_apo_ids_with_chainids", "test_label_dictionary"):
    same = all(SHA[(s, REFS[0])] == SHA[(s, r)] for r in REFS)
    print("  %-30s sha256 %s  %s" % (s, SHA[(s, "pocket_pred")][:16],
                                     "identical at branch / %s / %s" % (HEAD[:8], INTRO) if same else "DIFFERS"))
print("V1 %s -- the pinned SHA serves the same bytes the branch does" % ("PASSED" if v1 else "FAILED"))
res["sha256"] = {"%s@%s" % (s, r): SHA[(s, r)] for (s, r) in SHA}
res["V1_content_identity"] = v1

# ---- the ids array, without pickle ---------------------------------------------------------------
ids = np.load(DL / ("test_apo_ids_with_chainids__%s.npy" % HEAD), allow_pickle=False)
ids = [str(x) for x in ids]
print("  ids array: %d entries, loaded with allow_pickle=False" % len(ids))

# ---- the apo-structures listing, compared by name and git blob sha ---------------------------------
LIST = {}
for ref in REFS:
    j = json.loads((DL / ("listing__%s.json" % ref)).read_text())
    assert isinstance(j, list), "listing at %s is not a directory listing: %r" % (ref, j)
    LIST[ref] = {e["name"]: e["sha"] for e in j}
list_same = all(LIST[REFS[0]] == LIST[r] for r in REFS)
print("  apo-structures: %d files at the branch; names+blob shas %s across branch / %s / %s"
      % (len(LIST["pocket_pred"]), "identical" if list_same else "DIFFER", HEAD[:8], INTRO))
files = sorted(LIST[HEAD])

# ---- match_file, lifted verbatim out of build_nb277a.py ---------------------------------------------
src = (CP / "phase277/build_nb277a.py").read_text()
m = re.search(r"\ndef match_file\(idc\):(?:.*\n)*?    return exact\[0\].*\n", src)
assert m, "match_file not found in build_nb277a.py -- the lift target moved"
ns = {"files": files}
exec(compile(m.group(0), "<match_file lifted from build_nb277a.py>", "exec"), ns)
match_file = ns["match_file"]
print("  match_file lifted from build_nb277a.py, unmodified")
resolved = {i: match_file(i) for i in ids}
n_res = sum(1 for v in resolved.values() if v is not None)
print("  resolved %d/%d structures with the builder's own matcher" % (n_res, len(ids)))

# ---- label dictionary keys, by opcode walk, never executed -------------------------------------------
p = DL / ("test_label_dictionary__%s.npy" % HEAD)
with open(p, "rb") as fh:
    ver = np.lib.format.read_magic(fh)
    shape, fortran, dtype = np.lib.format._read_array_header(fh, ver)
    payload = fh.read()
print("  label dict npy header: shape %r dtype %r  (0-d object array, as expected: %s)"
      % (shape, dtype.str if hasattr(dtype, "str") else dtype, shape == () and dtype == object))
# The keys are numpy unicode scalars, not Python strings: each is stored as a SHORT_BINBYTES
# payload of 4 bytes per character (UTF-32-LE), with its own "U4"/"U5" dtype constant alongside.
# Recover them by decoding every byte payload whose length is a multiple of 4 and which decodes to
# clean ASCII, and cross-check the count against the dtype constants. Nothing is executed.
keys, dts = [], collections.Counter()
for op, arg, pos in pickletools.genops(io.BytesIO(payload)):
    if isinstance(arg, str) and re.fullmatch(r"U[0-9]+", arg):
        dts[arg] += 1
    if op.name in ("SHORT_BINBYTES", "BINBYTES") and isinstance(arg, bytes) \
            and len(arg) % 4 == 0 and 4 <= len(arg) <= 40:
        try:
            t = arg.decode("utf-32-le")
        except Exception:
            continue
        if t and all(c.isalnum() and c.isascii() for c in t):
            keys.append(t)
n_dtype = sum(dts.values())
print("  pickle opcode walk: %d unicode-scalar keys recovered, %d unicode dtype constants %s"
      % (len(keys), n_dtype, dict(dts)))
keys_ok = len(keys) == len(set(keys)) == n_dtype == len(ids)
# how the keys relate to the ids, which no phase recorded either
by4 = {i[:4]: i for i in ids}
matched = [k for k in keys if k in by4 or k in ids or k[:4] in by4]
print("  every key maps to an id: %s  (keys that are the bare 4-char pdb id: %d; full id: %d)"
      % (len(matched) == len(keys), sum(1 for k in keys if k in by4), sum(1 for k in keys if k in ids)))
present = keys

# ---- V2 ------------------------------------------------------------------------------------------
PUBLISHED = {"test_proteins": 35, "label_dict_entries": 35, "apo_structure_files": 61, "resolved": 35}
got = {"test_proteins": len(ids), "label_dict_entries": len(present),
       "apo_structure_files": len(LIST[HEAD]), "resolved": n_res}
for k in PUBLISHED:
    print("  %-20s published %4d   pinned %4d   %s"
          % (k, PUBLISHED[k], got[k], "ok" if PUBLISHED[k] == got[k] else "DIFFERS"))
v2 = got == PUBLISHED and list_same and keys_ok
print("V2 %s -- the pinned dataset is the dataset phases 277a/277c/280a/311/321e/376 read"
      % ("PASSED" if v2 else "FAILED"))

# ---- V3 / V4 ----------------------------------------------------------------------------------------
listing_md5 = hashlib.md5(json.dumps(sorted(LIST[HEAD].items()), sort_keys=True).encode()).hexdigest()
print("  apo-structures listing md5 (names+blob shas): %s" % listing_md5)
used = {v for v in resolved.values() if v is not None}
unused = [f for f in files if f not in used]
print("  V4: %d of the %d files are read; %d are never read by any builder" % (len(used), len(files), len(unused)))

res.update({"published_counts": PUBLISHED, "pinned_counts": got, "listing_same_across_refs": list_same,
            "label_keys_recovered_without_unpickling": keys_ok, "apo_listing_md5": listing_md5,
            "files_used": sorted(used), "files_unused": unused, "V2_reproduction": v2})
OUT.write_text(json.dumps(res, indent=1, sort_keys=True))
print("wrote", OUT)
assert v1, "V1 failed: do not pin"
