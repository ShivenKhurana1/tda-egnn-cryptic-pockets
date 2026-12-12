"""Local test of the fixed join. Needs no prediction dump: it replays the 34 PocketMiner keys that
Phase 377 observed in both dumps against the old and new lookups.

Checks, in order:
  1. under the SUPERSEDED Phase 277c flags the fixed lookup gives exactly the old buggy lookup's clean
     set -- the key bug was latent there, so no published number was affected by it;
  2. under the AUTHORITATIVE flags the old lookup gives 8 clean chains and the fixed one gives 9, the
     difference being 4apeA;
  3. a key with no flag at all raises instead of being called leaked.
usage: python3 -I test_homflags.py
"""
import io, os, sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import json
from homflags import load_flags, make_lookup, describe

CP = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DUMP_KEYS = json.load(open(os.path.join(CP, "phase377/out/phase377_rescored.json")))["phase277d"]["pm_keys_in_dump"]
assert len(DUMP_KEYS) == 34, len(DUMP_KEYS)

old_style = lambda flags, k: not flags.get(k, True)          # the join as published
fails = []

for which, paths, exp_old, exp_new in (("legacy (Phase 277c)", ["legacy"], 6, 6),
                                       ("authoritative (Phase 374/376)", [], 8, 9)):
    hom = load_flags(*paths)
    print("\n### %s" % which)
    describe(hom)
    pm = hom["pm_leak"]
    clean_old = sorted(k for k in DUMP_KEYS if old_style(pm, k))
    look = make_lookup(pm, label="pm_leak")
    clean_new = sorted(k for k in DUMP_KEYS if not look(k))
    look.report()
    print("  old join: %d clean %s" % (len(clean_old), clean_old))
    print("  fixed:    %d clean %s" % (len(clean_new), clean_new))
    print("  recovered by the fix:", sorted(set(clean_new) - set(clean_old)) or "none")
    for nm, got, want in (("old", len(clean_old), exp_old), ("fixed", len(clean_new), exp_new)):
        if got != want:
            fails.append("%s: %s join gave %d clean, expected %d" % (which, nm, got, want))
    if which.startswith("legacy") and clean_old != clean_new:
        fails.append("legacy: the fix changed the clean set, so the key bug was NOT latent there")
    if which.startswith("authoritative") and sorted(set(clean_new) - set(clean_old)) != ["4apeA"]:
        fails.append("authoritative: expected the fix to recover exactly 4apeA")

print("\n### an unflagged chain must raise, not default to leaked")
look = make_lookup({"1abcA": True}, label="toy")
try:
    look("9zzzZ")
    fails.append("an unflagged key did not raise")
    print("  FAIL: no exception")
except KeyError as e:
    print("  raised as expected:", str(e)[:90] + "...")
look_loose = make_lookup({"1abcA": True}, label="toy", strict=False)
if look_loose("9zzzZ") is not True:
    fails.append("strict=False did not reproduce the default-to-leaked behaviour")
print("  strict=False still defaults to leaked, for reproducing published numbers")

print("\n### the --flags option pair must not be read as the optional third positional")
from homflags import split_flags_arg
CASES = [
    (["a311.py", "preds.pt", "out.json", "--flags", "legacy"], ["a311.py", "preds.pt", "out.json"], "legacy"),
    (["a311.py", "preds.pt", "out.json"], ["a311.py", "preds.pt", "out.json"], "auto"),
    (["a311.py", "preds.pt", "out.json", "p310.pt", "--flags", "auto"],
     ["a311.py", "preds.pt", "out.json", "p310.pt"], "auto"),
    (["a311.py", "preds.pt", "out.json", "--flags", "p1.json,p2.json", "p310.pt"],
     ["a311.py", "preds.pt", "out.json", "p310.pt"], "p1.json,p2.json"),
]
for argv, want_av, want_fa in CASES:
    av, fa = split_flags_arg(argv)
    ok = av == want_av and fa == want_fa
    print("  %-62s -> %d positional, flags=%s  %s" % (" ".join(argv[1:]), len(av) - 1, fa, "ok" if ok else "FAIL"))
    if not ok:
        fails.append("split_flags_arg(%r) = (%r, %r), wanted (%r, %r)" % (argv, av, fa, want_av, want_fa))
    if len(av) > 3 and av[3].startswith("--"):
        fails.append("split_flags_arg(%r) left an option where the optional dump path is read" % (argv,))
try:
    split_flags_arg(["a311.py", "preds.pt", "out.json", "--flags"])
    fails.append("--flags with no value did not raise")
except SystemExit:
    print("  --flags with no value raises, rather than reading past the end")

import re as _re
_src = io.open(os.path.join(CP, "phase311/analyze311.py"), encoding="utf-8").read()
_after = _src.split("AV, _fa = split_flags_arg(sys.argv)", 1)[1]
_stray = _re.findall(r"sys\.argv\[\d+\]", _after)
print("  positional reads still going through sys.argv after the strip: %s" % (_stray or "none"))
if _stray:
    fails.append("analyze311.py still reads %s instead of AV" % ", ".join(sorted(set(_stray))))

print("\n%s" % ("ALL CHECKS PASSED" if not fails else "FAILURES:\n  " + "\n  ".join(fails)))
sys.exit(1 if fails else 0)
