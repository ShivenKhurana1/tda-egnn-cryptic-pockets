#!/usr/bin/env python3
"""Phase 403: verify that the version-pinned micromamba URL serves what Phase 281 reported.

Usage: verify403.py <downloads dir> <extract dir> <out json>

The archives are untrusted: only bin/micromamba is extracted, every member path is checked for
traversal first, and nothing is executed -- the binary is linux-64 and this machine is macOS, so the
version is read out of the file rather than run.
"""
import hashlib, json, re, sys, tarfile
from pathlib import Path

DL, EX, OUT = Path(sys.argv[1]), Path(sys.argv[2]), Path(sys.argv[3])
PINNED, SIZE_CF = "2.9.0", 6988090
res = {"pinned_version": PINNED, "pinned_url":
       "https://micro.mamba.pm/api/micromamba/linux-64/%s" % PINNED,
       "fallback_url": "https://conda.anaconda.org/conda-forge/linux-64/micromamba-2.9.0-0.tar.bz2"}

def sha256(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()

info = {}
for ref in (PINNED, "latest"):
    tb = DL / ("micromamba__%s.tar.bz2" % ref)
    with tarfile.open(tb, "r:bz2") as t:
        names = t.getnames()
        bad = [n for n in names if n.startswith("/") or ".." in Path(n).parts]
        assert not bad, "archive %s has unsafe member paths: %s" % (ref, bad[:3])
        assert "bin/micromamba" in names, "no bin/micromamba in the %s archive" % ref
        m = t.getmember("bin/micromamba")
        d = EX / ref; d.mkdir(parents=True, exist_ok=True)
        with t.extractfile(m) as fh:
            blob = fh.read()
        (d / "micromamba").write_bytes(blob)
    # the version is read out of the binary, never executed
    vs = sorted({v.decode() for v in re.findall(rb"\b\d+\.\d+\.\d+\b", blob)
                 if re.fullmatch(rb"[12]\.\d{1,2}\.\d{1,2}", v)})
    info[ref] = {"tarball_sha256": sha256(tb), "tarball_bytes": tb.stat().st_size,
                 "binary_sha256": hashlib.sha256(blob).hexdigest(), "binary_bytes": len(blob),
                 "elf64_x86_64": blob[:4] == b"\x7fELF" and blob[4] == 2 and blob[18:20] == b"\x3e\x00",
                 "version_strings_in_binary": vs, "members": len(names)}
    print("  %-7s tarball %d bytes sha256 %s" % (ref, info[ref]["tarball_bytes"], info[ref]["tarball_sha256"][:16]))
    print("          bin/micromamba %d bytes, ELF 64-bit x86-64: %s" % (info[ref]["binary_bytes"], info[ref]["elf64_x86_64"]))

# ---- V1 ------------------------------------------------------------------------------------------
p = info[PINNED]
size_ok = p["tarball_bytes"] == SIZE_CF
elf_ok = p["elf64_x86_64"]
ver_ok = PINNED in p["version_strings_in_binary"]
print("  V1: size matches conda-forge's %d: %s | ELF x86-64: %s | '%s' embedded in the binary: %s"
      % (SIZE_CF, size_ok, elf_ok, PINNED, ver_ok))
print("      version-shaped strings found in the pinned binary: %s" % p["version_strings_in_binary"][:12])
v1 = bool(size_ok and elf_ok and ver_ok)
print("V1 %s -- the pinned URL serves the micromamba Phase 281 reported installing" % ("PASSED" if v1 else "FAILED"))

# ---- V2 ------------------------------------------------------------------------------------------
l = info["latest"]
moved = l["tarball_sha256"] != p["tarball_sha256"]
l_ver = [v for v in l["version_strings_in_binary"] if v not in p["version_strings_in_binary"]]
print("  V2: latest differs from the pinned tarball: %s | version strings only in latest: %s"
      % (moved, l_ver[:8]))
print("V2 %s -- re-running phases 278/281 today would install a different micromamba"
      % ("PASSED" if moved else "FAILED"))

res.update({"per_ref": info, "V1_serves_published_version": v1, "V2_latest_has_moved": moved,
            "conda_forge_recorded_size": SIZE_CF})
OUT.write_text(json.dumps(res, indent=1, sort_keys=True))
print("wrote", OUT)
assert v1, "V1 failed: do not pin to this URL"
