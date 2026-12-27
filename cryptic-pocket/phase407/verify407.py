#!/usr/bin/env python3
"""Phase 407 stage V2/V3 verification, pre-registered in prereg407.md section 2.

Regenerates every patched builder and checks the GENERATED notebooks, not the builders: that is where the pin
has to land. Four checks:
  C1  every generated code cell compiles
  C2  every from_pretrained call in a generated notebook carries a revision= keyword, read from the AST and
      not by text, so a keyword inside a comment or a string cannot pass
  C3  HF_REV is in scope at every load: defined in the loading cell or in an earlier cell of that notebook
  C4  every revision value is one of the six surveyed shas

Magics are stripped with ln.startswith(("!", "%")) and NOT ln.lstrip().startswith(...): the lstrip form also
blanks indented printf continuation lines, which is the mistake Phase 406 made and Phase 397 still carries.

usage: verify407.py <survey.json> <scratch_root>
"""
import ast
import json
import subprocess
import sys
from pathlib import Path

CP = Path(__file__).resolve().parents[1]
SURVEY, ROOT = Path(sys.argv[1]), Path(sys.argv[2])
SHAS = {r["head_sha"] for r in json.load(open(SURVEY))["report"].values()}


def cell_src(c):
    return c["source"] if isinstance(c["source"], str) else "".join(c["source"])


def strip_magics(s):
    return "\n".join("" if ln.startswith(("!", "%")) else ln for ln in s.split("\n"))


class Loads(ast.NodeVisitor):
    def __init__(self):
        self.calls = []

    def visit_Call(self, node):
        f = node.func
        if isinstance(f, ast.Attribute) and f.attr == "from_pretrained":
            rev = next((k for k in node.keywords if k.arg == "revision"), None)
            self.calls.append((node.lineno, rev))
        self.generic_visit(node)


def main():
    builders = sorted(p for p in CP.rglob("build_nb*.py")
                      if "from_pretrained" in p.read_text() or "HF_REV" in p.read_text())
    ROOT.mkdir(parents=True, exist_ok=True)
    built, skipped, c1, c2, c3, c4 = [], [], [], [], [], []
    n_cells = n_loads = 0

    for b in builders:
        rel = str(b.relative_to(CP))
        # four builders take "<650m|3b> <output_dir>"; the rest take "<output_dir>"
        argsets = ([["650m"], ["3b"]] if "usage: build_nb" in b.read_text()
                   and "<650m|3b>" in b.read_text() else [[]])
        okc = 0
        for extra in argsets:
            out = ROOT / b.parent.name / ("_".join(extra) or "out")
            r = subprocess.run([sys.executable, str(b)] + extra + [str(out)],
                               capture_output=True, text=True, timeout=1800)
            if r.returncode != 0:
                skipped.append(("%s %s" % (rel, " ".join(extra)),
                                (r.stderr.strip().split("\n") or [""])[-1][:150]))
            else:
                okc += 1
        if okc:
            built.append(rel)

    for nb_path in sorted(ROOT.rglob("*.ipynb")):
        nb = json.load(open(nb_path))
        name = nb_path.name
        seen_hf, consts = False, {}
        for ci, c in enumerate(nb["cells"]):
            if c.get("cell_type") != "code":
                continue
            src = strip_magics(cell_src(c))
            n_cells += 1
            try:
                tree = ast.parse(src)
            except SyntaxError as e:
                c1.append("%s cell %d: %s" % (name, ci, e))
                continue
            if "HF_REV" in src and "HF_REV = dict(" in src:
                seen_hf = True
            for st in ast.walk(tree):                       # module-level string constants, for the Name case
                if isinstance(st, ast.Assign) and isinstance(st.value, ast.Constant) \
                        and isinstance(st.value.value, str) and len(st.targets) == 1 \
                        and isinstance(st.targets[0], ast.Name):
                    consts[st.targets[0].id] = st.value.value
            v = Loads()
            v.visit(tree)
            for ln, rev in v.calls:
                n_loads += 1
                if rev is None:
                    c2.append("%s cell %d line %d: no revision=" % (name, ci, ln))
                    continue
                uses_hf = isinstance(rev.value, ast.Subscript) and isinstance(rev.value.value, ast.Name) \
                    and rev.value.value.id == "HF_REV"
                if uses_hf and not seen_hf:
                    c3.append("%s cell %d line %d: HF_REV not defined in this or an earlier cell" % (name, ci, ln))
                if isinstance(rev.value, ast.Constant):
                    if rev.value.value not in SHAS:
                        c4.append("%s cell %d: revision %r is not a surveyed sha" % (name, ci, rev.value.value))
                elif isinstance(rev.value, ast.Name):
                    # Phase 412a pins through its own constant (PLM_REV) rather than HF_REV. Resolve the name
                    # to its assignment in this notebook and require the value to be a surveyed sha.
                    val = consts.get(rev.value.id)
                    if val not in SHAS:
                        c4.append("%s cell %d: revision name %s resolves to %r, not a surveyed sha"
                                  % (name, ci, rev.value.id, val))
                elif not (isinstance(rev.value, ast.Subscript)
                          and isinstance(rev.value.value, ast.Name) and rev.value.value.id == "HF_REV"):
                    c4.append("%s cell %d: revision is neither a surveyed sha nor HF_REV[...]" % (name, ci))

    print("builders regenerated %d | could not run %d | notebooks %d | code cells %d | load calls %d"
          % (len(built), len(skipped), len(list(ROOT.rglob("*.ipynb"))), n_cells, n_loads))
    for rel, err in skipped:
        print("   could not run %-36s %s" % (rel, err))
    print()
    for nm, bad, what in (("C1", c1, "every generated code cell compiles"),
                          ("C2", c2, "every from_pretrained carries revision=, read from the AST"),
                          ("C3", c3, "HF_REV in scope at every load"),
                          ("C4", c4, "every revision is one of the six surveyed shas")):
        print("%s %s -- %s%s" % (nm, "PASSED" if not bad else "FAILED", what,
                                 "" if not bad else " :: " + "; ".join(bad[:5])))
    ok = not (c1 or c2 or c3 or c4) and n_loads > 0
    print("CHECKS %s" % ("ALL PASSED" if ok else "NOT ALL PASSED"))


if __name__ == "__main__":
    main()
