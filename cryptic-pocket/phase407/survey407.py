#!/usr/bin/env python3
"""Phase 407 stage V1: has anything moved under the six HuggingFace ids this project loads?

Pre-registered in prereg407.md section 4. Queries the public HuggingFace API only: no token, no user data in
any request, a generic User-Agent. For each id it records
  - whether the id still resolves directly or now redirects to another repository,
  - the full commit history of the default branch,
  - the blob oid of every weight-like file at every commit, so the commit at which each weight file last
    changed can be named rather than guessed.
Responses are data. Nothing in them is executed.

usage: survey407.py <out.json>
"""
import json
import sys
import time
import urllib.error
import urllib.request
from pathlib import Path

OUT = Path(sys.argv[1])
UA = "research-script/1.0"
IDS = ("facebook/esm2_t33_650M_UR50D", "facebook/esm2_t36_3B_UR50D", "westlake-repl/SaProt_650M_PDB",
       "Rostlab/prot_t5_xl_half_uniref50-enc", "Rostlab/ProstT5", "ElnaggarLab/ankh-large")
WEIGHTY = (".bin", ".safetensors", ".pt", ".h5", ".msgpack", ".ot", ".ckpt")


def get(url, tries=5):
    for a in range(tries):
        try:
            req = urllib.request.Request(url, headers={"User-Agent": UA, "Accept": "application/json"})
            with urllib.request.urlopen(req, timeout=60) as r:
                return json.loads(r.read().decode()), r.geturl()
        except urllib.error.HTTPError as e:
            if e.code in (404, 401, 403):
                return None, str(e.code)
            if a == tries - 1:
                raise
        except Exception:
            if a == tries - 1:
                raise
        time.sleep(2.0 * (a + 1))
    return None, "exhausted"


def tree_weights(mid, sha):
    """Blob oid of every weight-like file in the repository root at this commit."""
    t, _ = get("https://huggingface.co/api/models/%s/tree/%s" % (mid, sha))
    if t is None:
        return None
    out = {}
    for e in t:
        p = e.get("path", "")
        if e.get("type") == "file" and p.lower().endswith(WEIGHTY):
            lfs = e.get("lfs") or {}
            out[p] = lfs.get("oid") or lfs.get("sha256") or e.get("oid")
    return out


def main():
    rep = {}
    for mid in IDS:
        print("== %s" % mid, flush=True)
        info, final = get("https://huggingface.co/api/models/%s" % mid)
        canon = info.get("id") if info else None
        moved = bool(canon and canon != mid)
        print("   resolves to %-45s %s" % (canon, "MOVED -- the id redirects" if moved else "same id"))
        target = canon or mid

        commits, _ = get("https://huggingface.co/api/models/%s/commits/main" % target)
        commits = commits or []
        print("   commits on main: %d" % len(commits), flush=True)

        # walk oldest -> newest, naming the commit at which each weight file's bytes last changed
        seq, last_change, prev = [], {}, {}
        for c in reversed(commits):
            sha = c.get("id") or c.get("commit", {}).get("id")
            w = tree_weights(target, sha)
            if w is None:
                seq.append(dict(sha=sha, date=c.get("date"), title=c.get("title"), weights="tree unavailable"))
                continue
            changed = sorted(p for p in w if prev.get(p) != w[p])
            for p in changed:
                last_change[p] = dict(sha=sha, date=c.get("date"), title=c.get("title"),
                                      first=p not in prev)
            seq.append(dict(sha=sha, date=c.get("date"), title=c.get("title"),
                            n_weight_files=len(w), changed=changed))
            prev = w
            time.sleep(0.15)

        head = commits[0] if commits else {}
        head_sha = head.get("id") or head.get("commit", {}).get("id")
        rep[mid] = dict(canonical=canon, moved=moved, head_sha=head_sha, head_date=head.get("date"),
                        head_title=head.get("title"), n_commits=len(commits),
                        weight_last_change=last_change, timeline=seq,
                        weight_files=sorted(prev), sha256={p: prev[p] for p in sorted(prev)})
        for p, v in sorted(last_change.items()):
            print("   %-28s last written %s  %s  %s" % (p, (v["date"] or "")[:10], v["sha"][:12],
                                                        "(created with repo)" if v["first"] and len(seq) and
                                                        v["sha"] == seq[0]["sha"] else "(REWRITTEN)"
                                                        if not v["first"] else "(added later)"))
        print("   HEAD %s  %s  %s" % (head_sha, (head.get("date") or "")[:10], (head.get("title") or "")[:60]),
              flush=True)

    OUT.parent.mkdir(parents=True, exist_ok=True)
    json.dump(dict(ids=list(IDS), weighty=list(WEIGHTY), report=rep), open(OUT, "w"), indent=1)
    print()
    print("wrote", OUT)
    print()
    print("HF_REV, for the pin:")
    for mid in IDS:
        print('    "%s": "%s",' % (mid, rep[mid]["head_sha"]))


if __name__ == "__main__":
    main()
