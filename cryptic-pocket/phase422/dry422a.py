"""Local CPU dry run of the 422a notebook: cells 0-4, with IN repointed and the timed epoch truncated.
Catches a port error before a GPU session is spent. Not a gate; the kernel runs its own.
"""
import json, sys, pathlib
nb = json.loads(pathlib.Path(sys.argv[1]).read_text())
src = ["".join(c["source"]) for c in nb["cells"]]
src[0] = src[0].replace('IN = Path("/kaggle/input/phase422-cavity-tensors")',
                        'IN = Path(%r)' % sys.argv[2])
g = {"__name__": "__main__"}
for i in (0, 1, 2, 3):
    print("---- cell %d ----" % i, flush=True)
    exec(compile(src[i], "cell%d" % i, "exec"), g)
# a few real steps at reduced capacity, to prove the loop runs end to end
exec(compile(src[4].split("EP_FULL, SD_FULL")[0], "cell4_defs", "exec"), g)
r = g["timed_epoch"](g["CELLS"][0], g["CAP_419"], 32, limit=8)
print("timed_epoch(limit=8):", {k: (round(v, 3) if isinstance(v, float) else v) for k, v in r.items()})
r2 = g["timed_epoch"](g["CELLS"][0], g["CAP_FULL"], 64, limit=8)
print("timed_epoch FULL(limit=8):", {k: (round(v, 3) if isinstance(v, float) else v) for k, v in r2.items()})
print("DRY RUN OK")
