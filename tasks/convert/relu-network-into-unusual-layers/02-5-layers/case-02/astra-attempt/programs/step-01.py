# WHY: Inspect the supplied weights and architecture to identify an algebraic conversion.
import numpy as np
np.set_printoptions(precision=12, linewidth=180, suppress=True)
print("keys:", list(W.keys()))
for k in W:
    print(k, np.asarray(W[k]).shape)
    print(np.asarray(W[k]))
