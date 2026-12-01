# WHY: Check sum of copy
import numpy as np
W_copy = np.array(W, copy=True, subok=False)
print(W_copy.sum())
