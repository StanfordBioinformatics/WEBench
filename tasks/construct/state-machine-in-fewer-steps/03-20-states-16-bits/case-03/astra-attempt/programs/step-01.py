# WHY: Locate the supplied arrays and inspect their shapes and encoding conditioning.
import os
import numpy as np

print("cwd:", os.getcwd())
for root in ["/work", "/weights", "/data"]:
    if os.path.isdir(root):
        for path, dirs, files in os.walk(root):
            if path.count(os.sep) > 4:
                dirs[:] = []
                continue
            for f in files:
                print(os.path.join(path, f))
if "W" in globals():
    print("W type:", type(W))
    if hasattr(W, "keys"):
        print("W keys:", list(W.keys()))
