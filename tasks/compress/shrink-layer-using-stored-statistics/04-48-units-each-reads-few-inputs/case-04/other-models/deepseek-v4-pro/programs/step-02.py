# WHY: Print the keys and shapes of the arrays in W.
import numpy as np
for key, val in W.items():
    if isinstance(val, np.ndarray):
        print(key, val.shape, val.dtype)
    else:
        print(key, type(val), val)
