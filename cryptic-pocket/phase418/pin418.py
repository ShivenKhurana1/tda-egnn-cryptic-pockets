#!/usr/bin/env python3
"""Phase 418: identify and pin the two rolling data sources, as prereg418.md fixes it.

Two stages, in this order:

  survey  -- re-derive the release Phase 314a used, from the run's own artifact rather than from prose. Reads
             phase314/conservation_stats.json's uniref50_n, scans UniProt's ARCHIVED per-release notes (311 bytes
             each, immutable) for the release whose cluster count matches it, and reads the live note to see
             whether the source has moved. Reads BioLiP's recorded counts from phase342a_stats.json and the
             Phase 342a log, and the live file's Last-Modified and Content-Length. Writes out/phase418_survey.json.
  patch   -- insert the gates. Every anchor must occur exactly once in its file, every patched file must still
             parse, and the whole patch is rejected if any site is refused (prereg418.md section 5).

Neither source offers a revision parameter or a published hash of the file as used, so this is a version
ASSERTION and not a content pin; prereg418.md section 0 states the asymmetry against Phases 400-407.

usage: pin418.py survey|patch [--apply]"""
import json, re, subprocess, sys, ast
from pathlib import Path

CP = Path(__file__).resolve().parent.parent
OUT = CP / "phase418" / "out"
UA = "research-script/1.0"
BASE = "https://ftp.uniprot.org/pub/databases/uniprot"
LIVE_NOTE = BASE + "/uniref/uniref50/uniref50.release_note"
ARCH_NOTE = BASE + "/previous_releases/release-%s/uniref/uniref50.release_note"
BIOLIP_URL = "https://zhanggroup.org/BioLiP/download/BioLiP.txt.gz"
# the window to scan: this project's runs are 2025-2026, and 2024_01 is comfortably before the earliest
RELEASES = ["2024_0%d" % i for i in range(1, 7)] + ["2025_0%d" % i for i in range(1, 5)] + \
           ["2026_0%d" % i for i in range(1, 5)]


def curl(url, head=False):
    a = ["curl", "-sfL", "-A", UA, "--max-time", "60"]
    if head:
        a += ["-I"]
    r = subprocess.run(a + [url], capture_output=True, text=True)
    return r.stdout if r.returncode == 0 else ""


def parse_note(t):
    rel = re.search(r"Release:\s*([0-9]{4}_[0-9]{2})", t)
    cl = re.search(r"Number of clusters:\s*([0-9,]+)", t)
    return (rel.group(1) if rel else None,
            int(cl.group(1).replace(",", "")) if cl else None)


def survey():
    s = {}
    rec = json.loads((CP / "phase314" / "conservation_stats.json").read_text())["uniref50_n"]
    s["uniref50_recorded_n"] = rec
    print("phase314/conservation_stats.json uniref50_n = %d" % rec)

    notes = {}
    for r in RELEASES:
        rel, cl = parse_note(curl(ARCH_NOTE % r))
        notes[r] = {"release": rel, "clusters": cl}
        print("  %-8s clusters=%s" % (r, "{:,}".format(cl) if cl else "UNAVAILABLE"))
    s["archived_notes"] = notes
    hits = [r for r, v in notes.items() if v["clusters"] == rec]
    assert len(hits) == 1, "the recorded count matches %d archived releases, not exactly one: %s" % (len(hits), hits)
    s["uniref50_release"] = hits[0]
    # the archived note is the upstream authority; the release string inside it must agree with its own path
    assert notes[hits[0]]["release"] == hits[0], "archived note for %s names release %s" % (hits[0], notes[hits[0]]["release"])
    print("identified: Phase 314a used UniProt release %s (%d clusters)" % (hits[0], rec))

    lr, lc = parse_note(curl(LIVE_NOTE))
    s["uniref50_live"] = {"release": lr, "clusters": lc}
    s["uniref50_moved"] = lr != hits[0]
    print("live release %s (%s clusters) -- moved: %s" % (lr, "{:,}".format(lc) if lc else "?", lr != hits[0]))

    st = json.loads((CP / "phase342" / "phase342a_stats.json").read_text())
    log = (CP / "phase342" / "p342a_retrieval.log").read_text()
    m = re.search(r"BioLiP rows kept (\d+), chains with a small-molecule site (\d+)", log)
    assert m, "the Phase 342a log does not record the BioLiP counts"
    rows, chains = int(m.group(1)), int(m.group(2))
    assert chains == st["biolip_chains"], "the log and phase342a_stats.json disagree on the chain count"
    s["biolip_recorded"] = {"rows": rows, "chains": chains}
    print("phase342a: BioLiP rows %d, chains %d" % (rows, chains))

    h = curl(BIOLIP_URL, head=True)
    s["biolip_live"] = {
        "content_length": next((int(l.split(":", 1)[1]) for l in h.splitlines()
                                if l.lower().startswith("content-length")), None),
        "last_modified": next((l.split(":", 1)[1].strip() for l in h.splitlines()
                               if l.lower().startswith("last-modified")), None),
    }
    print("BioLiP live: %s bytes, last modified %s" % (s["biolip_live"]["content_length"],
                                                      s["biolip_live"]["last_modified"]))
    s["biolip_has_upstream_identity"] = False   # no release number, no dated snapshot, no archive (section 1)
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "phase418_survey.json").write_text(json.dumps(s, indent=1, sort_keys=True))
    print("\nwrote %s" % (OUT / "phase418_survey.json"))
    return s


UNIREF_GATE = '''
# Phase 418: UniRef50 is a rolling release. It has no revision parameter and no published hash of the file as it
# was used, so this is a version assertion, not a content pin. The constants are the release Phase 314a actually
# ran against, derived from phase314/conservation_stats.json's uniref50_n and matched against UniProt's own
# archived release note. The live URL always serves whatever is current, so when the source has moved this gate
# fails instead of letting a different release pass as the same one. An exact rerun would need
# previous_releases/release-%(rel)s/uniref/uniref%(rel)s.tar.gz (136 GB); the standalone FASTA is not archived.
UNIREF_RELEASE = "%(rel)s"
UNIREF_CLUSTERS = %(n)d
import re as _re418
def _note418(u):
    t = subprocess.run(["curl", "-sfL", "--max-time", "60", u], capture_output=True, text=True).stdout
    a = _re418.search(r"Release:\\s*([0-9]{4}_[0-9]{2})", t); b = _re418.search(r"Number of clusters:\\s*([0-9,]+)", t)
    return (a.group(1) if a else None), (int(b.group(1).replace(",", "")) if b else None)
_ar, _ac = _note418("https://ftp.uniprot.org/pub/databases/uniprot/previous_releases/release-" + UNIREF_RELEASE + "/uniref/uniref50.release_note")
assert (_ar, _ac) == (UNIREF_RELEASE, UNIREF_CLUSTERS), f"archived note for {UNIREF_RELEASE} reads {_ar}/{_ac}, recorded {UNIREF_CLUSTERS}"
_lr, _lc = _note418("https://ftp.uniprot.org/pub/databases/uniprot/uniref/uniref50/uniref50.release_note")
assert _lr == UNIREF_RELEASE, f"UniRef50 has moved: the live URL serves {_lr} ({_lc} clusters), Phase 314a used {UNIREF_RELEASE} ({UNIREF_CLUSTERS}). The published conservation features cannot be reproduced from the live URL."
print(f"UniRef50 release gate: live {_lr} == recorded {UNIREF_RELEASE}, {_lc:,} clusters", flush=True)'''

BIOLIP_GATE = '''
# Phase 418: BioLiP publishes no release number, no dated snapshot and no archive, so the counts its own parse
# produces are the only identity this source admits -- which means this gate can only fire after the download,
# not before it. These are what Phase 342a ran against, from phase342/p342a_retrieval.log and
# phase342/phase342a_stats.json. A drift fails here rather than passing as the same database.
BIOLIP_ROWS = %(rows)d
BIOLIP_CHAINS = %(chains)d
assert (n, len(SITES)) == (BIOLIP_ROWS, BIOLIP_CHAINS), f"BioLiP has moved: this file gives {n} rows over {len(SITES)} chains, Phase 342a used {BIOLIP_ROWS} over {BIOLIP_CHAINS}. The published retrieval votes cannot be reproduced from the live URL."
print(f"BioLiP identity gate: {n} rows, {len(SITES)} chains, both as recorded", flush=True)'''

BIOLIP_HEAD = '''
# Phase 418: identify the file in this run's own log, since BioLiP offers no version string of any kind
sh("curl -sfLI --max-time 60 https://zhanggroup.org/BioLiP/download/BioLiP.txt.gz | grep -iE 'content-length|last-modified' || true")'''


def patch(apply):
    s = json.loads((OUT / "phase418_survey.json").read_text())
    rel, n = s["uniref50_release"], s["uniref50_recorded_n"]
    rows, chains = s["biolip_recorded"]["rows"], s["biolip_recorded"]["chains"]

    edits = [
        ("phase314/build_nb314a.py",
         'URL = "https://ftp.uniprot.org/pub/databases/uniprot/uniref/uniref50/uniref50.fasta.gz"',
         'URL = "https://ftp.uniprot.org/pub/databases/uniprot/uniref/uniref50/uniref50.fasta.gz"'
         + (UNIREF_GATE % {"rel": rel, "n": n})),
        ("phase314/build_nb314a.py",
         'print(f"UniRef50 database: {n_db:,} sequences [{(time.time()-t)/60:.1f}m]", flush=True)',
         'assert n_db == UNIREF_CLUSTERS, f"the database has {n_db} entries, release {UNIREF_RELEASE} has {UNIREF_CLUSTERS} clusters"\n'
         'print(f"UniRef50 database: {n_db:,} sequences [{(time.time()-t)/60:.1f}m]", flush=True)'),
        ("phase314/build_nb314a.py",
         "(UniProt current release, streamed into the database)",
         "(UniProt release %s, pinned by Phase 418, streamed into the database)" % rel),
        ("phase342/build_nb342a.py",
         'sh("cd /kaggle/temp && wget -q https://zhanggroup.org/BioLiP/download/BioLiP.txt.gz")',
         BIOLIP_HEAD.strip("\n") + '\nsh("cd /kaggle/temp && wget -q https://zhanggroup.org/BioLiP/download/BioLiP.txt.gz")'),
        ("phase342/build_nb342a.py",
         'print(f"BioLiP rows kept {n}, chains with a small-molecule site {len(SITES)}, {time.time() - t0:.0f}s")',
         'print(f"BioLiP rows kept {n}, chains with a small-molecule site {len(SITES)}, {time.time() - t0:.0f}s")'
         + (BIOLIP_GATE % {"rows": rows, "chains": chains})),
    ]

    refused, texts = [], {}
    for path, old, new in edits:
        t = texts.get(path) or (CP / path).read_text()
        c = t.count(old)
        if c != 1:
            refused.append("%s: anchor occurs %d times -- %s" % (path, c, old[:70]))
            continue
        texts[path] = t.replace(old, new, 1)

    for path, t in texts.items():
        try:
            ast.parse(t)
        except SyntaxError as e:
            refused.append("%s: does not parse after the edits -- %s" % (path, e))

    for r in refused:
        print("REFUSED  " + r)
    print("\nsites patched %d | files %d | refused %d" % (len(edits) - len(refused), len(texts), len(refused)))
    if refused:
        print("the whole patch is rejected (prereg418.md section 5)")
        return 1
    if apply:
        for path, t in texts.items():
            (CP / path).write_text(t)
            print("wrote %s" % path)
    else:
        print("dry run; pass --apply to write")
    return 0


if __name__ == "__main__":
    cmd = sys.argv[1] if len(sys.argv) > 1 else "survey"
    sys.exit(survey() and 0 if cmd == "survey" else patch("--apply" in sys.argv))
