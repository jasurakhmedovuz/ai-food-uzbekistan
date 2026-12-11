"""
End-to-end pipeline test on SYNTHETIC images in a temporary folder.
Works on Windows, macOS and Linux:   python scripts/smoke_test.py
Takes ~1-3 minutes on CPU. Proves every module runs on your machine.
NEVER report these numbers — the images are coloured shapes, not food.
"""
import glob
import os
import subprocess
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
work = os.environ.get("UZFOOD_WORKDIR") or tempfile.mkdtemp(prefix="uzfood_smoke_")
env = dict(os.environ, UZFOOD_WORKDIR=work)
print(f">> smoke workdir: {work}")

steps = [
    ["-m", "src.data_collection", "make-smoke-data", "--n", "30"],
    ["-m", "src.data_collection", "collect"],
    ["-m", "src.preprocessing", "clean"],
    ["-m", "src.data_collection", "split"],
    ["-m", "src.preprocessing", "visualize"],
    ["-m", "src.baseline"],
    ["-m", "src.train", "--all", "--epochs", "3", "--workers", "0"],
]
for args in steps:
    print("\n>> python " + " ".join(args), flush=True)
    subprocess.run([sys.executable, *args], cwd=ROOT, env=env, check=True)

img = sorted(glob.glob(os.path.join(work, "data", "processed", "plov", "*.jpg")))[0]
subprocess.run([sys.executable, "-m", "src.inference", img, "--gradcam",
                os.path.join(work, "gradcam.png")], cwd=ROOT, env=env, check=True)
subprocess.run([sys.executable, "-m", "pytest"], cwd=ROOT, env=env, check=True)
print(f"\n>> SMOKE TEST PASSED. Outputs in {work}")
print(f">> To see the app on smoke data:  UZFOOD_WORKDIR={work} streamlit run app.py")
