# WHY: Locate and inspect the supplied weight arrays; no network is evaluated.
import os
from pathlib import Path
import numpy as np

print("cwd:", os.getcwd())
for root in (Path("/work"), Path("/mnt/data")):
    if root.exists():
        print("Files under", root)
        for p in sorted(root.rglob("*")):
            if p.is_file():
                print(p, p.stat().st_size)
if "W" in globals():
    obj = globals()["W"]
    print("W type:", type(obj))
    if hasattr(obj, "keys"):
        print("W keys:", list(obj.keys()))
