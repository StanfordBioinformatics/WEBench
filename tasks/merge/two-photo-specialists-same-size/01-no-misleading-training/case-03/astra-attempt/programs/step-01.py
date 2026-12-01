# WHY: Inspect supplied weight shapes, magnitudes, and sparsity without running any network.
import numpy as np
print(type(W))
for k in W:
    x = np.asarray(W[k])
    print(k, x.shape, "norm", round(float(np.linalg.norm(x)), 5),
          "max", round(float(np.max(np.abs(x))), 5),
          "zero", round(float(np.mean(x == 0)), 5),
          "small", [round(float(np.mean(np.abs(x) < t)), 4) for t in [1e-5, 1e-4, 1e-3, 1e-2]])
