#!/usr/bin/env python3
"""Phase 418 verification, on the GENERATED notebooks rather than the builders, as prereg418.md section 6 fixes it.

D1 every generated code cell compiles.
D2 the gate constants in the notebooks equal the figures stored in the run artifacts -- read from the AST, not by
   text search, because Phase 407 C2 showed a text check passing where the AST check did not.
D3 the assertions are reachable at the top level of the cell that performs the download, not merely defined
   inside a function.
D4 no committed .ipynb is modified.

usage: verify418.py <scratch_dir>"""
import ast, json, re, subprocess, sys
from pathlib import Path

CP = Path(__file__).resolve().parent.parent
SCRATCH = Path(sys.argv[1]).resolve()
BUILDERS = {"phase314/build_nb314a.py": ("314a", "UniRef50"),
            "phase342/build_nb342a.py": ("342a", "BioLiP")}


def strip_magics(s):
    # NOTE: startswith, not lstrip().startswith -- the lstrip form blanks printf continuation lines (Phase 411)
    return "\n".join("" if ln.startswith(("!", "%")) else ln for ln in s.split("\n"))


def consts_and_asserts(tree):
    """Top-level constant assignments and the number of top-level Assert statements in one cell."""
    c, n = {}, 0
    for node in tree.body:
        if isinstance(node, ast.Assign) and len(node.targets) == 1 and isinstance(node.targets[0], ast.Name):
            if isinstance(node.value, ast.Constant):
                c[node.targets[0].id] = node.value.value
        if isinstance(node, ast.Assert):
            n += 1
    return c, n


def main():
    SCRATCH.mkdir(parents=True, exist_ok=True)
    fails, cells, loads = [], 0, 0
    seen = {}

    for rel, (slug, what) in BUILDERS.items():
        d = SCRATCH / ("nb418_" + slug)
        subprocess.run(["rm", "-rf", str(d)], check=True)
        d.mkdir(parents=True)
        r = subprocess.run([sys.executable, str(CP / rel), str(d)], capture_output=True, text=True)
        if r.returncode != 0:
            fails.append("%s: builder failed -- %s" % (rel, (r.stderr or r.stdout).strip().split("\n")[-1]))
            continue
        nbs = sorted(d.rglob("*.ipynb"))
        if not nbs:
            fails.append("%s: produced no notebook" % rel)
            continue
        for nb in nbs:
            doc = json.loads(nb.read_text())
            for i, cell in enumerate(doc["cells"]):
                if cell["cell_type"] != "code":
                    continue
                cells += 1
                src = strip_magics("".join(cell["source"]))
                try:
                    tree = ast.parse(src)
                except SyntaxError as e:
                    fails.append("D1 %s cell %d: %s" % (nb.name, i, e))
                    continue
                c, nass = consts_and_asserts(tree)
                for k in ("UNIREF_RELEASE", "UNIREF_CLUSTERS", "BIOLIP_ROWS", "BIOLIP_CHAINS"):
                    if k in c:
                        seen[k] = c[k]
                        loads += 1
                        # D3: the gate must assert in this same cell, at the top level
                        if nass == 0:
                            fails.append("D3 %s cell %d: %s defined with no top-level assertion" % (nb.name, i, k))
                        # and the cell must be the one that downloads
                        if "uniprot" not in src.lower() and "biolip" not in src.lower():
                            fails.append("D3 %s cell %d: %s is not in the download cell" % (nb.name, i, k))

    print("D1 %s -- %d generated code cells compile" % ("PASSED" if not any(f.startswith("D1") for f in fails) else "FAILED", cells))

    rec_n = json.loads((CP / "phase314" / "conservation_stats.json").read_text())["uniref50_n"]
    surv = json.loads((CP / "phase418" / "out" / "phase418_survey.json").read_text())
    st = json.loads((CP / "phase342" / "phase342a_stats.json").read_text())
    m = re.search(r"BioLiP rows kept (\d+), chains with a small-molecule site (\d+)",
                  (CP / "phase342" / "p342a_retrieval.log").read_text())
    want = {"UNIREF_RELEASE": surv["uniref50_release"], "UNIREF_CLUSTERS": rec_n,
            "BIOLIP_ROWS": int(m.group(1)), "BIOLIP_CHAINS": st["biolip_chains"]}
    for k, v in want.items():
        if k not in seen:
            fails.append("D2 %s is not defined in any generated notebook" % k)
        elif seen[k] != v:
            fails.append("D2 %s is %r in the notebook, %r in the artifact" % (k, seen[k], v))
    print("D2 %s -- %d gate constants match the stored artifacts" % ("PASSED" if not any(f.startswith("D2") for f in fails) else "FAILED", len(want)))
    print("D3 %s -- every gate asserts at the top level of its download cell" % ("PASSED" if not any(f.startswith("D3") for f in fails) else "FAILED"))

    dirty = subprocess.run(["git", "status", "--porcelain", "--", "*.ipynb"],
                           cwd=str(CP.parent), capture_output=True, text=True).stdout.strip()
    if dirty:
        fails.append("D4 committed notebooks modified:\n" + dirty)
    print("D4 %s -- no committed .ipynb modified" % ("PASSED" if not dirty else "FAILED"))

    print("\nnotebooks checked from %d builders | code cells %d | gate constants found %d" % (len(BUILDERS), cells, loads))
    for f in fails:
        print("  FAIL " + f)
    print("CHECKS " + ("ALL PASSED" if not fails else "FAILED (%d)" % len(fails)))
    return 1 if fails else 0


if __name__ == "__main__":
    sys.exit(main())
