# WHY: Inspect only supplied weights and constants to identify an exact algebraic merge.
import numpy as np
print("Names:", list(W.keys()))
for name in W:
    a = np.asarray(W[name])
    print(name, a.shape)
    print(a)
