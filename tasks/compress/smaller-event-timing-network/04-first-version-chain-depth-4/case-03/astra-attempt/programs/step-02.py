# WHY: Read the supplied weights and initial state to identify their algebraic structure.
import numpy as np
print(type(W))
if hasattr(W, "keys"):
    print(list(W.keys()))
    for name in W.keys():
        a = np.asarray(W[name])
        print(name, a.shape, a.dtype)
        print(a)
else:
    print(W)
