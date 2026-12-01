# WHY: Inspect the environment and see what W is.
import numpy as np
try:
    print("type(W):", type(W))
    if isinstance(W, dict):
        print("keys:", list(W.keys()))
    else:
        print("dir:", [x for x in dir(W) if not x.startswith('_')])
except Exception as e:
    print("Error:", e)
