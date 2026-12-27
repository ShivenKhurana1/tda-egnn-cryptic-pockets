#!/usr/bin/env python3
"""Phase 407 stage V2: add an explicit `revision=` to every HuggingFace load in the builders.

Pre-registered in prereg407.md. The shas come from phase407/out/phase407_survey.json, which this script reads
rather than re-querying, so the pin and the survey cannot disagree.

Design, per prereg407.md section 1: each call site gains `revision=HF_REV[X]` immediately after its first
positional argument, where X is that argument's exact text -- a name or a string literal at every site, never
a call, so re-evaluating it is safe. Keying on the id means that changing a model id without changing the sha
raises KeyError instead of silently fetching a sha that belongs to another repository.

Two deviations from section 1, both declared rather than discovered afterwards:
  - section 1 says HF_REV is "defined in the same generated cell, above the first load". The patch defines it
    before each maximal run of consecutive load lines, at that run's own indentation, because several builders
    load inside functions in cells that need not contain the first load, and a text patcher cannot see cell
    boundaries. A per-run definition is provably in scope; a single one is not.
  - HF_REV is written with `dict([(k, v), ...])` and not a brace literal, because four builders hold their
    load lines inside f-strings (`ESM_NAME = "{CFG["esm_name"]}"`) where `{` and `}` would have to be doubled.

usage: pin407.py <survey.json> [--apply]
"""
import ast
import json
import re
import sys
from pathlib import Path

CP = Path(__file__).resolve().parents[1]
SURVEY = Path(sys.argv[1])
APPLY = "--apply" in sys.argv

IDS = ("facebook/esm2_t33_650M_UR50D", "facebook/esm2_t36_3B_UR50D", "westlake-repl/SaProt_650M_PDB",
       "Rostlab/prot_t5_xl_half_uniref50-enc", "Rostlab/ProstT5", "ElnaggarLab/ankh-large")

# the one line that must NOT be patched: it is the SEARCH string of a .replace() over text spliced from the
# archived Phase 48 notebook, which this project never edits. Patching it would make the replace a silent
# no-op -- the Phase 397 failure mode. prereg407.md section 1 records this coupling.
SKIP = {("phase333/build_nb333a.py", 'e16 = e16.replace("esm = AutoModel.from_pretrained(ESM_NAME)')}


def first_arg_end(s, i):
    """Index just past the first positional argument of a call whose '(' is at s[i]. Balances brackets and
    skips quoted strings, including escapes."""
    d, j, q = 0, i + 1, None
    while j < len(s):
        c = s[j]
        if q:
            if c == "\\":
                j += 2; continue
            if c == q:
                q = None
            j += 1; continue
        if c in "\"'":
            q = c; j += 1; continue
        if c in "([{":
            d += 1
        elif c in ")]}":
            if d == 0:
                return j
            d -= 1
        elif c == "," and d == 0:
            return j
        j += 1
    return -1


def patch_line(line):
    """Return (new_line, [first-arg texts]) with revision= inserted at every unpinned from_pretrained call."""
    args, out, k = [], line, 0
    while True:
        m = re.search(r"from_pretrained\(", out[k:])
        if not m:
            return out, args
        op = k + m.end() - 1
        e = first_arg_end(out, op)
        if e < 0:
            return out, args
        arg = out[op + 1:e].strip()
        ins = ", revision=HF_REV[%s]" % arg
        out = out[:e] + ins + out[e:]
        args.append(arg)
        k = e + len(ins)


def main():
    rep = json.load(open(SURVEY))["report"]
    assert sorted(rep) == sorted(IDS), "survey covers a different id set"
    hf = [(i, rep[i]["head_sha"]) for i in IDS]
    for i, sha in hf:
        assert re.fullmatch(r"[0-9a-f]{40}", sha or ""), "bad sha for %s: %r" % (i, sha)
    DEFN = "HF_REV = dict([%s])   # Phase 407: HuggingFace repositories are mutable; pin the commit, not the branch" % (
        ", ".join('("%s", "%s")' % (i, s) for i, s in hf))
    assert "{" not in DEFN and "}" not in DEFN, "brace in HF_REV would break the f-string builders"

    # this script's own docstring and SKIP table quote from_pretrained lines; it is not a builder.
    SELF = {"phase407/pin407.py"}
    files = sorted({p for p in CP.rglob("*.py")
                    if "from_pretrained" in p.read_text() and str(p.relative_to(CP)) not in SELF})
    tot_sites, tot_defs, refused, resolved, touched = 0, 0, [], {}, []
    for p in files:
        rel = str(p.relative_to(CP))
        src = p.read_text()
        lines = src.split("\n")
        hits = []
        for n, ln in enumerate(lines):
            if "from_pretrained" not in ln or "revision=" in ln:
                continue
            if any(rel == f and ln.strip().startswith(pre) for f, pre in SKIP):
                print("   %-34s line %-4d SKIPPED (archived .replace search string)" % (rel, n + 1))
                continue
            hits.append(n)
        if not hits:
            continue

        new = list(lines)
        for n in hits:
            pl, args = patch_line(lines[n])
            # statement guard: the line must keep every ';'-separated statement and gain nothing else
            if pl.count(";") != lines[n].count(";") or len(args) != lines[n].count("from_pretrained("):
                refused.append("%s:%d statement guard" % (rel, n + 1)); continue
            new[n] = pl
            tot_sites += len(args)
            for a in args:
                resolved.setdefault(rel, []).append((n + 1, a))

        # one HF_REV per maximal run of consecutive patched lines, at that run's indentation.
        # 333a is excluded: its load lines are inside a .replace() argument list, not statements, so a bare
        # definition beside them does not parse. It gets HF_REV through the replacement text, below.
        runs = [] if rel == "phase333/build_nb333a.py" else None
        if runs is None:
            runs = []
        if rel != "phase333/build_nb333a.py":
            for n in hits:
                if runs and n == runs[-1][-1] + 1:
                    runs[-1].append(n)
                else:
                    runs.append([n])
        for run in reversed(runs):
            n = run[0]
            ind = new[n][:len(new[n]) - len(new[n].lstrip())]
            new.insert(n, ind + DEFN)
            tot_defs += 1

        out = "\n".join(new)
        try:
            ast.parse(out)
        except SyntaxError as e:
            refused.append("%s does not parse after the patch: %s" % (rel, e)); continue
        touched.append((rel, out))

    # ---- phase333/build_nb333a.py: the replacement text needs HF_REV in the generated notebook too
    p333 = CP / "phase333" / "build_nb333a.py"
    s333 = next((s for r, s in touched if r == "phase333/build_nb333a.py"), None)
    if s333 is not None:
        anchor = "'ESM_DTYPE = torch.float16 if DEVICE.type == \"cuda\" else torch.float32   # fp16 matmul is not usable on CPU\\n'"
        if anchor in s333 and "HF_REV = dict" not in s333.split(anchor)[0][-400:]:
            # DEFN carries double quotes around every id and sha and no apostrophe, so the literal that
            # wraps it in the builder must be single-quoted. Version 1 used double quotes and 333a stopped
            # parsing; the ast.parse here is what caught it.
            s333 = s333.replace(anchor, "'%s\\n'\n                  " % DEFN + anchor, 1)
            ast.parse(s333)
            touched = [(r, s333 if r == "phase333/build_nb333a.py" else s) for r, s in touched]
            print("   phase333/build_nb333a.py: HF_REV prepended to the .replace() replacement text")
        else:
            refused.append("phase333/build_nb333a.py: ESM_DTYPE anchor not found")

    print()
    print("sites patched %d | HF_REV definitions inserted %d | files %d | refused %d"
          % (tot_sites, tot_defs, len(touched), len(refused)))
    for r in refused:
        print("   REFUSED", r)
    print()
    print("first-argument resolution, per site:")
    for rel in sorted(resolved):
        print("  %-36s %s" % (rel, ", ".join("%d:%s" % (n, a if len(a) < 30 else a[:27] + "...")
                                             for n, a in resolved[rel])))
    if APPLY and not refused:
        for rel, out in touched:
            (CP / rel).write_text(out)
        print()
        print("APPLIED to %d files" % len(touched))
    elif APPLY:
        print()
        print("NOT APPLIED -- the whole patch is rejected while any site is refused (prereg407.md section 5)")


if __name__ == "__main__":
    main()
