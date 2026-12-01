# WHY: Examine what the variables are
import numpy as np
print(type(W))
if isinstance(W, dict):
    print("Keys:", list(W.keys()))
    for k, v in W.items():
        print(k, type(v), getattr(v, 'shape', None))
else:
    print(W)
