# WHY: Locate the supplied weight arrays without evaluating any network.
from pathlib import Path
import numpy as np

for root in (Path("/work"), Path("/mnt/data")):
    if root.exists():
        print("DIRECTORY", root)
        for p in sorted(root.rglob("*")):
            if p.is_file():
                print(p, "bytes=", p.stat().st_size)

if "W" in globals():
    obj = globals()["W"]
    print("PRELOADED W:", type(obj))
    if hasattr(obj, "keys"):
        print("KEYS:", list(obj.keys()))
