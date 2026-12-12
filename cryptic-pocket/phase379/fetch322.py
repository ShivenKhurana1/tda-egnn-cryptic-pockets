"""List or download the Phase 322b / 322e kernel outputs, the two prediction dumps that
`phase327/records327.py` needs to rebuild `p327_records.pkl`. The pickle itself was removed in the
storage cleanup; the staged apo structures and P2Rank output it also needs were deliberately kept.
The Kaggle token authenticates with Bearer, not HTTP Basic.
usage: python3 fetch322.py list|get <dest-dir>
"""
import json, sys, urllib.request, urllib.error
from pathlib import Path

SLUGS = ("blackpearls1/phase322e-afdb-all", "blackpearls1/phase322b-afdb-cv")
WANT = ("phase322e_all_preds.pt", "phase322b_cv_preds.pt")
TOK = json.load(open(Path.home() / ".kaggle/kaggle.json"))["key"]
API = "https://www.kaggle.com/api/v1"


def call(path):
    req = urllib.request.Request(API + path, headers={"Authorization": "Bearer " + TOK})
    try:
        with urllib.request.urlopen(req, timeout=180) as r:
            return json.loads(r.read().decode())
    except urllib.error.HTTPError as e:
        return {"_http": e.code, "_body": e.read().decode()[:400]}


def listing(slug):
    tok, files = None, []
    while True:
        q = "/kernels/output?userName=%s&kernelSlug=%s" % tuple(slug.split("/"))
        if tok:
            q += "&pageToken=" + tok
        r = call(q)
        if "_http" in r:
            print(slug, "HTTP", r["_http"], r["_body"][:200]); return []
        files += r.get("files", [])
        tok = r.get("nextPageToken")
        if not tok:
            return files


cmd = sys.argv[1] if len(sys.argv) > 1 else "list"
for slug in SLUGS:
    fs = listing(slug)
    print("\n%s: %d files" % (slug, len(fs)))
    for f in fs:
        print("  %-40s %12s" % (f.get("fileName"), f.get("totalBytes", "?")))
    if cmd == "get":
        dest = Path(sys.argv[2]); dest.mkdir(parents=True, exist_ok=True)
        for f in fs:
            if f.get("fileName") in WANT:
                p = dest / f["fileName"]
                urllib.request.urlretrieve(f["url"], p)
                print("fetched ->", p, p.stat().st_size, "bytes")
