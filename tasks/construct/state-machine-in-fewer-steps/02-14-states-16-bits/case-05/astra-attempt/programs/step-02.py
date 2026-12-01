# WHY: Locate the supplied arrays; this only inspects files and metadata, not network behavior.
import os
from pathlib import Path
print("cwd:", os.getcwd())
print("W available:", "W" in globals())
if "W" in globals():
    print("W type:", type(W))
    if hasattr(W, "keys"):
        print("W keys:", list(W.keys()))
for root in [Path("/work"), Path("/mnt/data")]:
    if root.exists():
        print("Files under", root)
        for p in sorted(root.rglob("*")):
            if p.is_file():
                print(p, p.stat().st_size)
