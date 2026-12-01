# WHY: Check bytes of max element
import numpy as np
W_copy = np.array(W, copy=True, subok=False)
val = W_copy[11,1]
print(val.tobytes())
# Also check the bytes of the whole array
print(W_copy.tobytes()[:100])
