# WHY: Inspect only the supplied weight tensors to identify an integer gauge.
import numpy as np
np.set_printoptions(precision=15, linewidth=180, suppress=True)
print("Keys:", list(W.keys()))
for key in W:
    print(key, np.asarray(W[key]).shape)
    print(np.asarray(W[key]))
