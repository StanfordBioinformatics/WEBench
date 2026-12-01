# WHY: Inspect supplied weights and selector without running either network.
import numpy as np
np.set_printoptions(precision=15, suppress=True, linewidth=180)
print("Keys:", list(W.keys()))
for name in W:
    print(name, np.asarray(W[name]).shape)
    print(np.asarray(W[name]))
