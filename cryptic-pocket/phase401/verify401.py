#!/usr/bin/env python3
"""Phase 401: verify that the pinned COACH420/HOLO4K lists reproduce the published counts.

Usage: verify401.py <downloads dir> <repo cryptic-pocket dir> <out json>

The parse function is not reimplemented here: it is lifted verbatim out of
phase387/build_nb387.py, with only its one network line swapped for a local read, so that a count
difference can only come from the file and never from the parser.
"""
import hashlib, json, re, sys
from pathlib import Path

DL, CP, OUT = Path(sys.argv[1]), Path(sys.argv[2]), Path(sys.argv[3])
HEAD = "0236ecb38cbb60b89849a1ea36fbd9ee93f3e906"
INTRO = "e25657650e9f"
REFS = ("master", HEAD, INTRO)

# ---- lift parse_ds out of the builder -----------------------------------------------------------
src = (CP / "phase387/build_nb387.py").read_text()
m = re.search(r"\ndef parse_ds\(url\):\n(?:.*\n)*?    return out\n", src)
assert m, "parse_ds not found in build_nb387.py -- the lift target moved"
body = m.group(0)
fetch_line = "    lines = urllib.request.urlopen(url, timeout=60).read().decode().splitlines()\n"
assert body.count(fetch_line) == 1, "the fetch line is not where it was; refusing to substitute"
local = body.replace(fetch_line, "    lines = open(url).read().splitlines()\n")
# the substitution must change exactly that one line and nothing else
assert sum(1 for a, b in zip(body.split("\n"), local.split("\n")) if a != b) == 1, \
    "the substitution touched more than the fetch line"
ns = {}
exec(compile(local, "<parse_ds lifted from build_nb387.py>", "exec"), ns)
parse_ds = ns["parse_ds"]
print("parse_ds lifted from build_nb387.py; only the fetch line was localised")

# ---- V1: content identity across refs ------------------------------------------------------------
SHA, R = {}, {}
for f in ("coach420", "holo4k"):
    for ref in REFS:
        p = DL / ("%s__%s.ds" % (f, ref))
        b = p.read_bytes()
        SHA[(f, ref)] = hashlib.sha256(b).hexdigest()
        R[(f, ref)] = parse_ds(str(p))
v1 = all(SHA[(f, REFS[0])] == SHA[(f, r)] for f in ("coach420", "holo4k") for r in REFS)
for f in ("coach420", "holo4k"):
    print("  %-9s sha256 %s  %s" % (f, SHA[(f, "master")][:16],
                                    "identical at master / %s / %s" % (HEAD[:8], INTRO)
                                    if all(SHA[(f, "master")] == SHA[(f, r)] for r in REFS) else "DIFFERS"))
print("V1 %s -- the pinned SHA serves the same bytes master does" % ("PASSED" if v1 else "FAILED"))

# ---- V2: count reproduction ----------------------------------------------------------------------
PUBLISHED = {"coach420_entries": 420, "holo4k_entries": 4009, "holo4k_unique": 4009}
coach, holo = R[("coach420", HEAD)], R[("holo4k", HEAD)]
got = {"coach420_entries": len(coach), "holo4k_entries": len(holo),
       "holo4k_unique": len({p for p, _ in holo})}
for k in PUBLISHED:
    print("  %-17s published %5d   pinned %5d   %s"
          % (k, PUBLISHED[k], got[k], "ok" if PUBLISHED[k] == got[k] else "DIFFERS"))
v2 = got == PUBLISHED
print("V2 %s -- the pinned lists are the lists phases 387/388/389 read" % ("PASSED" if v2 else "FAILED"))

# ---- V3: provenance no phase stored ----------------------------------------------------------------
md5 = {f: hashlib.md5(repr(R[(f, HEAD)]).encode()).hexdigest() for f in ("coach420", "holo4k")}
for f in ("coach420", "holo4k"):
    print("  %-9s parsed-list md5 %s" % (f, md5[f]))

# ---- V4: chain granularity --------------------------------------------------------------------------
gran = {f: {"with_chain": sum(1 for _, c in R[(f, HEAD)] if c),
            "without_chain": sum(1 for _, c in R[(f, HEAD)] if not c),
            "unique_pdb": len({p for p, _ in R[(f, HEAD)]})} for f in ("coach420", "holo4k")}
for f in ("coach420", "holo4k"):
    g = gran[f]
    print("  %-9s %d entries with a chain letter, %d without, %d unique PDB ids"
          % (f, g["with_chain"], g["without_chain"], g["unique_pdb"]))

OUT.write_text(json.dumps({
    "pinned_commit": HEAD, "file_introducing_commit": INTRO,
    "sha256": {"%s@%s" % (f, r): SHA[(f, r)] for (f, r) in SHA},
    "parsed_list_md5": md5, "published_counts": PUBLISHED, "pinned_counts": got,
    "granularity": gran, "V1_content_identity": v1, "V2_count_reproduction": v2,
}, indent=1, sort_keys=True))
print("wrote", OUT)
assert v1, "V1 failed: do not pin"
