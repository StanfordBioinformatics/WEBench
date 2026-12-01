# WHY: locate the preloaded arrays (likely a dict W) and inspect shapes/statistics
import numpy as np, os
names = [n for n in sorted(globals())]
print(names)
try:
    W
except NameError:
    print("no W")
else:
    print(type(W))
    try:
        print(sorted(W.keys()))
    except Exception as e:
        print("keys err", e)
