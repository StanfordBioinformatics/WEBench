# WHY: Force copy and check
import numpy as np
W_copy = np.array(W, copy=True, subok=False)
val = W_copy[11,1]
print(val)
print(val + 1.0)
print(np.abs(W_copy).max())
