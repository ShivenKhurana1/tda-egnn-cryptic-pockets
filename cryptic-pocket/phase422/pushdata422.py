#!/usr/bin/env python3
"""Upload the Phase 422 training inputs as a private Kaggle dataset.

The repo's kernels have always chained through kernel_sources from earlier kernel outputs, so there is no
dataset-upload path yet. Phase 422 needs one: the records are built locally from CIF files that are not on
Kaggle, so the cavity tensors have to be shipped rather than recomputed there.

usage: pushdata422.py probe|create|status [<dir>]
  probe   upload one small file and create a throwaway dataset, to confirm the endpoint shapes
  create  upload the real files and create blackpearls1/phase422-cavity-tensors
"""
import json, os, sys, time, urllib.request, urllib.error
from pathlib import Path

TOK = json.load(open(Path.home() / ".kaggle/kaggle.json"))["key"]
OWNER = json.load(open(Path.home() / ".kaggle/kaggle.json"))["username"]
API = "https://www.kaggle.com/api/v1"
HDR = {"Authorization": "Bearer " + TOK}


def call(path, body=None, method=None):
    req = urllib.request.Request(
        API + path, method=method or ("POST" if body is not None else "GET"),
        data=json.dumps(body).encode() if body is not None else None,
        headers=dict(HDR, **({"Content-Type": "application/json"} if body is not None else {})))
    try:
        with urllib.request.urlopen(req, timeout=300) as r:
            return json.loads(r.read().decode() or "{}")
    except urllib.error.HTTPError as e:
        return {"_http": e.code, "_body": e.read().decode()[:900]}


def upload(path):
    """Three steps: ask for an upload slot, PUT the bytes, keep the token for the create call."""
    p = Path(path)
    n, mt = p.stat().st_size, int(p.stat().st_mtime)
    # The modern blob endpoint, not the legacy /datasets/upload/file/{len}/{mtime}: the legacy path returns
    # a token that /datasets/create/new rejects with "Path must be non-null". Probed both; only this works.
    r = call("/blobs/upload", {"type": "dataset", "name": p.name,
                               "contentLength": n, "lastModified": mt})
    if "createUrl" not in r:
        return {"_step": "slot", **r}
    body = p.read_bytes()
    put = urllib.request.Request(r["createUrl"], method="PUT", data=body,
                                 headers={"Content-Length": str(n)})
    t0 = time.time()
    try:
        with urllib.request.urlopen(put, timeout=1800) as resp:
            resp.read()
    except urllib.error.HTTPError as e:
        return {"_step": "put", "_http": e.code, "_body": e.read().decode()[:900]}
    print("    PUT %s  %.1f MB in %.0fs" % (p.name, n / 1e6, time.time() - t0), flush=True)
    return {"token": r["token"]}


cmd = sys.argv[1] if len(sys.argv) > 1 else "status"

if cmd == "probe":
    tmp = Path(os.environ.get("TMPDIR", "/tmp")) / "phase422_probe.txt"
    tmp.write_text("phase 422 endpoint probe\n")
    print("1. upload slot + PUT", flush=True)
    u = upload(tmp)
    print("   ", json.dumps(u)[:400], flush=True)
    if "token" not in u:
        sys.exit("probe stopped: the upload step did not return a token")
    print("2. create", flush=True)
    r = call("/datasets/create/new", {
        "title": "phase422 probe", "slug": "phase422-probe", "ownerSlug": OWNER,
        "licenseName": "CC0-1.0", "isPrivate": True, "convertToCsv": False, "categoryIds": [],
        "subtitle": "", "description": "Phase 422 probe",
        "files": [{"token": u["token"], "description": "", "columns": []}]})
    print("   ", json.dumps(r)[:600], flush=True)

elif cmd == "create":
    D = Path(sys.argv[2])
    files = sorted(f for f in D.iterdir() if f.is_file())
    print("uploading %d files, %.1f MB total" % (len(files), sum(f.stat().st_size for f in files) / 1e6),
          flush=True)
    toks = []
    for f in files:
        u = upload(f)
        if "token" not in u:
            sys.exit("upload failed for %s: %s" % (f.name, json.dumps(u)[:500]))
        toks.append({"token": u["token"], "description": "", "columns": []})
    r = call("/datasets/create/new", {
        "title": "phase422 cavity tensors", "slug": "phase422-cavity-tensors", "ownerSlug": OWNER,
        "licenseName": "CC0-1.0", "isPrivate": True, "convertToCsv": False, "categoryIds": [],
        "subtitle": "", "description": "Cap-64 alpha-sphere cavity tensors, per-cell features and "
                                      "judgements, and the adopted reference, for Phase 422's G4 runs.",
        "files": toks})
    print(json.dumps(r, indent=1)[:900], flush=True)

else:
    print(json.dumps(call("/datasets/view/%s/phase422-cavity-tensors" % OWNER), indent=1)[:900])
