# WHY: Inspect the supplied arrays without evaluating either network.
import numpy as np
print(type(W))
print(list(W.keys()))
for k in W:
    a = W[k]
    print(k, np.shape(a), np.min(a), np.max(a), np.count_nonzero(a))
