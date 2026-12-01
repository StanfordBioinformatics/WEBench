# WHY: Find index of max absolute value in W
import numpy as np
idx = np.unravel_index(np.argmax(np.abs(W)), W.shape)
print(idx)
val = W[idx]
print(val)
print(val == 0.0)
print(val != 0.0)
