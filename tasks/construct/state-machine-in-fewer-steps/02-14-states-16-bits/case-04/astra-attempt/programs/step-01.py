# WHY: Locate the supplied read-only arrays without evaluating any network.
from pathlib import Path
import os
print("cwd:", os.getcwd())
for root in [Path("/work"), Path("/W"), Path("/work/W")]:
    print("PATH", root, "exists", root.exists())
    if root.exists():
        print([(p.name, "dir" if p.is_dir() else "file") for p in root.iterdir()])
