# WHY: Locate and inspect only the supplied arrays; no network is evaluated.
import os
import numpy as np

print("cwd:", os.getcwd())
for root in ("/work", "/mnt/data"):
    if os.path.exists(root):
        for path, dirs, files in os.walk(root):
            if path.count(os.sep) > 4:
                dirs[:] = []
                continue
            for name in files:
                print(os.path.join(path, name))
if "W" in globals():
    print("W object:", type(W))
    if hasattr(W, "keys"):
        print("W keys:", list(W.keys()))
