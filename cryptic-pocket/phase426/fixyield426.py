#!/usr/bin/env python3
"""Phase 426 fixup 2: the pagination cap produced false "clean" calls in yield426.py.

DEFECT. The per-accession sibling search requests 500 rows and does not paginate. A protein with more
than 500 PDB entries is therefore screened against an arbitrary 500 of them, and if none of those
happens to be a pre-cutoff liganded entry the row is called clean. `P0DTD1` -- SARS-CoV-2 replicase
polyprotein 1ab, the Mpro fragment-screening campaigns -- has thousands of entries and hundreds of
pre-2023 liganded ones, and all 14 of its sampled entries were called clean with `n_pre_ligand = 0`.
They are all false.

Same class as the defect fixup426.py fixed: the screen could not see the contaminating entries and
called the row clean by default. Rows whose sibling search hit the cap are reclassified `unscreened`;
the original flags are kept as `clean_v1_capped`.

NOT affected: the CryptoBench screen in siblings426.py. Exactly one of its 52 rows reached the cap
(`8cgk_l`, UniProt Q13426) and it was classified contaminated on the entries that were visible, so no
false clean is possible there and the 21-clean count stands. Asserted below.

usage: fixyield426.py <yield.json> <siblings.json>
"""
import collections, json, sys
from pathlib import Path

Y_P, S_P = Path(sys.argv[1]), Path(sys.argv[2])
Y, S = json.loads(Y_P.read_text()), json.loads(S_P.read_text())
CAP = 500

capped = [r for r in S["rows"] if r["n_entries"] >= CAP]
assert all(not r["clean"] for r in capped), [r["holo"] for r in capped if r["clean"]]
print("GATE C PASSED -- %d CryptoBench row(s) reached the cap (%s) and none is called clean"
      % (len(capped), ", ".join(r["holo"] for r in capped)))

n_fix = 0
for r in Y["rows"]:
    if r.get("stage") != "paired":
        continue
    r["clean_v1_capped"] = r.get("clean")
    if r.get("n_sib", 0) >= CAP:
        r["unscreened"] = True
        r["clean"] = False
        n_fix += 1
    else:
        r["unscreened"] = False

pa = [r for r in Y["rows"] if r.get("stage") == "paired"]
scr = [r for r in pa if not r["unscreened"]]
cl = [r for r in scr if r["clean"]]
prot = collections.Counter(r["uniprot"] for r in cl)

Y["cap"] = CAP
Y["fixup"] = ("rows whose per-accession sibling search reached the %d-row pagination cap are "
              "`unscreened`, not clean; original flags kept as clean_v1_capped" % CAP)
Y["n_unscreened"] = len(pa) - len(scr)
Y["n_clean"] = len(cl)
Y["rate_clean_given_screened"] = len(cl) / len(scr)
Y["distinct_uniprot_clean"] = len(prot)
Y_P.write_text(json.dumps(Y, indent=1))

print("reclassified %d pairable rows from clean to unscreened" % n_fix)
print("  capped proteins in the sample: %s"
      % dict(collections.Counter(r["uniprot"] for r in pa if r["unscreened"])))
print()
print("sample of %d post-cutoff liganded entries:" % Y["n_sample"])
print("  pairable (>= 1 apo sibling found)      %3d  = %.1f%%   [lower bound; the cap can only hide "
      "apo siblings, not invent them]" % (len(pa), 100 * len(pa) / Y["n_sample"]))
print("  of those, sibling search complete      %3d" % len(scr))
print("  of those, sibling-clean                %3d  = %.1f%%" % (len(cl), 100 * len(cl) / len(scr)))
print("  distinct proteins among the clean      %3d  (cluster sizes %s)"
      % (len(prot), dict(sorted(collections.Counter(prot.values()).items()))))
print()
print("CROSS-CHECK of the clean rate, two independent frames:")
n1 = sum(1 for r in S["rows"] if r["clean"])
n2 = sum(1 for r in S["rows"] if not r["unscreened"])
print("  CryptoBench post-cutoff pairs   %2d / %2d = %.1f%%" % (n1, n2, 100 * n1 / n2))
print("  random RCSB sample, cap-fixed   %2d / %2d = %.1f%%" % (len(cl), len(scr), 100 * len(cl) / len(scr)))
print()
print("entries that must be screened to reach N distinct clean proteins, at %.1f per 100 sampled:"
      % (100 * len(prot) / Y["n_sample"]))
for n in (20, 50, 100):
    print("   %3d proteins -> ~%d entries screened" % (n, round(n * Y["n_sample"] / len(prot), -1)))
