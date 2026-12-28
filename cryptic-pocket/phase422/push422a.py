"""Push and poll the Phase 422a validation and timing kernel. The Kaggle token authenticates with Bearer, not HTTP Basic.
usage: python3 push422a.py push|status|output
"""
import json, os, sys, urllib.request, urllib.error
from pathlib import Path

CP = Path(__file__).resolve().parents[1]
D = CP / "phase422/422a"
META = json.load(open(D / "kernel-metadata.json"))
SLUG = META["id"]
TOK = json.load(open(Path.home() / ".kaggle/kaggle.json"))["key"]
API = "https://www.kaggle.com/api/v1"


def call(path, body=None):
    req = urllib.request.Request(API + path, method="POST" if body is not None else "GET",
                                 data=json.dumps(body).encode() if body is not None else None,
                                 headers={"Authorization": "Bearer " + TOK, "Content-Type": "application/json"})
    try:
        with urllib.request.urlopen(req, timeout=180) as r:
            return json.loads(r.read().decode())
    except urllib.error.HTTPError as e:
        return {"_http": e.code, "_body": e.read().decode()[:600]}


cmd = sys.argv[1] if len(sys.argv) > 1 else "status"

if cmd == "push":
    body = {"slug": SLUG, "newTitle": META["title"],
            "text": (D / META["code_file"]).read_text(),
            "language": META["language"], "kernelType": META["kernel_type"],
            "isPrivate": META["is_private"], "enableGpu": META["enable_gpu"],
            "enableTpu": META["enable_tpu"], "enableInternet": META["enable_internet"],
            "datasetDataSources": META["dataset_sources"], "competitionDataSources": META["competition_sources"],
            "kernelDataSources": META["kernel_sources"]}
    print(json.dumps(call("/kernels/push", body), indent=1)[:900])
elif cmd == "status":
    print(json.dumps(call("/kernels/status?userName=%s&kernelSlug=%s" % tuple(SLUG.split("/"))), indent=1)[:600])
elif cmd == "output":
    tok, files, logs = None, [], None
    while True:
        q = "/kernels/output?userName=%s&kernelSlug=%s" % tuple(SLUG.split("/"))
        if tok: q += "&pageToken=" + tok
        r = call(q)
        if "_http" in r: print(json.dumps(r)); break
        files += r.get("files", []); logs = logs or r.get("log")
        tok = r.get("nextPageToken")
        if not tok: break
    print("files:", [f.get("fileName") for f in files])
    out = CP / "phase422/out"; out.mkdir(exist_ok=True)
    for f in files:
        if f.get("fileName", "").endswith(".json"):
            urllib.request.urlretrieve(f["url"], out / f["fileName"])
            print("fetched ->", out / f["fileName"])
    if logs: (out / "log.txt").write_text(logs if isinstance(logs, str) else json.dumps(logs)); print("log ->", out / "log.txt")
