# WHY: W appears to be a dict-like object; inspect its keys and values.
import numpy as np
print("W keys:", list(W.keys()))
for k, v in W.items():
    if isinstance(v, np.ndarray):
        print(f"{k}: shape {v.shape}, dtype {v.dtype}")
    else:
        print(f"{k}: type {type(v)}")
