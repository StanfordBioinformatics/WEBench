# WHY: Inspect supplied weight tensors to identify algebraic gauge transformations and redundant units.
import numpy as np
print("keys:", list(W.keys()))
np.set_printoptions(precision=12, suppress=True, linewidth=180)
for name in W:
    print(name, np.asarray(W[name]).shape)
    print(W[name])
