"""Homology-flag lookup for the external-set analysis scripts.

Replaces the join both `analyze277.py` and `analyze311.py` used:

    pm_clean  = lambda k: not hom["pm_leak"].get(k, True)
    csb_clean = lambda k: not hom["csb_leak"].get(f"{k[0]}_{k[1]}", True)

Two defects in that one line.

1. `.get(key, True)` turns a **failed key match into a leak call**. A missing flag and a positive flag
   become indistinguishable, so a join that silently stops working looks like a dataset that is simply
   more leaked than before.
2. The PocketMiner flag map keys 6 of its 35 chains with no chain letter -- `1btp`, `2oss`, `3gz0`,
   `4ape`, `5uoj`, `5zn5` -- because PocketMiner's own `test_apo_ids_with_chainids.npy` omits it, while
   the prediction dumps key them `2ossA`, `4apeA` and so on. 5 of the 34 usable chains therefore never
   matched and fell through to the default.

Under the superseded Phase 277c flags the bug was **latent**: all 6 short-keyed chains were flagged
leaked, so the default agreed with the flag and no published number was affected. It became consequential
only once Phase 376 re-screened against the pool the checkpoints actually trained on and `4ape` came out
clean -- at which point the broken join silently dropped it from the clean group. See
`phase377/RESULTS377.md` §4.

This module resolves keys explicitly and **raises on an unmatched chain** rather than guessing. Pass
`strict=False` only to reproduce the old behaviour deliberately.

Authoritative flag files, in the order this module prefers them:
  pm_leak      phase376/out/phase376_homology.json   (Phase 376, 7,004-chain pool)
  csb_leak     phase374/out/phase374_homology.json   (Phase 374, 7,004-chain pool)
  cbtest_leak  phase374/out/phase374_homology.json
Superseded, kept for reproducing published numbers:
  phase277/results/phase277c_homology.json           (7,339-chain pool: 21% false-positive leak calls)
"""
import json
import os

CP = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
AUTHORITATIVE = ["phase374/out/phase374_homology.json", "phase376/out/phase376_homology.json"]
LEGACY = ["phase277/results/phase277c_homology.json"]
FLAG_SETS = ("pm_leak", "csb_leak", "cbtest_leak")


def load_flags(*paths):
    """Merge flag files; for each flag set the first file that defines it wins. Records provenance.

    With no arguments, loads the authoritative Phase 374/376 files. Pass "legacy" for the superseded
    Phase 277c file, or any explicit paths (absolute, or relative to the cryptic-pocket root).
    """
    if not paths:
        paths = AUTHORITATIVE
    elif len(paths) == 1 and paths[0] == "legacy":
        paths = LEGACY
    out, src = {}, {}
    for p in paths:
        full = p if os.path.isabs(p) else os.path.join(CP, p)
        d = json.load(open(full))
        for fs in FLAG_SETS:
            if fs in d and fs not in out:
                out[fs] = dict(d[fs]); src[fs] = p
    missing = [fs for fs in FLAG_SETS if fs not in out]
    out["_sources"] = src
    out["_missing"] = missing
    return out


def split_flags_arg(argv):
    """Pull a `--flags X` option pair out of argv and return (argv without it, X, default "auto").

    Needed because analyze311.py takes an OPTIONAL third positional (the Phase 310 dump) and tested for
    it with `len(sys.argv) > 3`. Appending `--flags legacy` made argv[3] the literal string "--flags",
    which the script then tried to torch.load. Strip the pair before any positional is read.
    """
    av = list(argv)
    if "--flags" not in av:
        return av, "auto"
    i = av.index("--flags")
    if i + 1 >= len(av):
        raise SystemExit("--flags needs a value: auto, legacy, or a comma-separated list of paths")
    return av[:i] + av[i + 2:], av[i + 1]


def _candidates(key, flags):
    """Exact match first; then the 4-character PDB id, for the chain-letterless PocketMiner keys."""
    if key in flags:
        return [key]
    return [c for c in (key[:4],) if c in flags]


def make_lookup(flags, label="flags", strict=True, verbose=True):
    """Return is_leaked(key) -> bool. Raises KeyError on an unmatched key when strict."""
    normalised, unmatched = {}, []

    def is_leaked(key):
        c = _candidates(key, flags)
        if len(c) == 1:
            if c[0] != key:
                normalised[key] = c[0]
            return bool(flags[c[0]])
        if not c:
            unmatched.append(key)
            if strict:
                raise KeyError(
                    "%s: no homology flag for %r. A missing flag is not a leak call; add the chain to "
                    "the flag file or re-screen it. Pass strict=False only to reproduce the old "
                    "default-to-leaked behaviour." % (label, key))
            return True
        raise KeyError("%s: %r matches several flag keys %r -- ambiguous, refusing to guess"
                       % (label, key, c))

    is_leaked.normalised = normalised
    is_leaked.unmatched = unmatched
    is_leaked.report = lambda: _report(label, flags, normalised, unmatched) if verbose else None
    return is_leaked


def _report(label, flags, normalised, unmatched):
    print("  %s: %d flags, %d leaked" % (label, len(flags), sum(bool(v) for v in flags.values())))
    if normalised:
        print("    matched by dropping the chain letter (%d): %s"
              % (len(normalised), ", ".join("%s->%s" % kv for kv in sorted(normalised.items()))))
    if unmatched:
        print("    UNMATCHED (%d): %s" % (len(unmatched), ", ".join(sorted(unmatched))))


def describe(hom):
    print("homology flags:")
    for fs, p in sorted(hom["_sources"].items()):
        print("  %-12s <- %s  (%d chains, %d leaked)"
              % (fs, p, len(hom[fs]), sum(bool(v) for v in hom[fs].values())))
    if hom["_missing"]:
        print("  not provided:", ", ".join(hom["_missing"]))
