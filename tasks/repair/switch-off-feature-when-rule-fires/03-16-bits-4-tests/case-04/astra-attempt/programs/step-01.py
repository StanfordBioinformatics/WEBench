# WHY: Inspect supplied weights and shapes; no network is evaluated.
import numpy as np
np.set_printoptions(precision=8, suppress=True, linewidth=160)
print("keys:", list(W.keys()))
for name in W:
    print("\n", name, np.shape(W[name]))
    print(W[name])
