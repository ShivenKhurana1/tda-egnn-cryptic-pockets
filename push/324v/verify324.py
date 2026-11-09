# Phase 324v: full reference check of the public release (language models included) and an end-to-end prediction, CPU only
import subprocess, sys, time
from pathlib import Path
subprocess.run([sys.executable, "-m", "pip", "install", "-q", "gudhi", "biopython==1.84", "sentencepiece"], check=True)
REL = next(Path("/kaggle/input").rglob("tool_assets.json")).parent; CODE = REL / "code"
print("release", REL, sorted(p.name for p in REL.iterdir()), flush=True)
t = time.time()
r = subprocess.run([sys.executable, str(CODE / "verify_reference.py"), str(REL), str(REL / "tool_reference.pt"), "--cache", "/kaggle/working/cache"])
print(f"verify exit {r.returncode} in {time.time() - t:.0f}s", flush=True)
t = time.time()
r = subprocess.run([sys.executable, str(CODE / "predict.py"), "--pdb", "1ALB", "--chain", "A", "--weights", str(REL), "--out", "/kaggle/working/out_1alb",
                    "--cache", "/kaggle/working/cache"])
print(f"predict exit {r.returncode} in {time.time() - t:.0f}s", flush=True)
print("done")
