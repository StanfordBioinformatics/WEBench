# WHY: inspect the W object to see what arrays are available
import numpy as np
print("W attributes:", [a for a in dir(W) if not a.startswith('_')])
# print shapes of the arrays
for attr in dir(W):
    if not attr.startswith('_'):
        val = getattr(W, attr)
        if isinstance(val, np.ndarray):
            print(f"{attr}: shape {val.shape}, dtype {val.dtype}")
