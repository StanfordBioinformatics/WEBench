# WHY: Inspect supplied weights and sparsity without running any network.
import numpy as np
print("keys", list(W.keys()))
for k in W:
    x = np.asarray(W[k])
    a = np.abs(x)
    print(k, x.shape, "norm", float(np.linalg.norm(x)), "max", float(a.max()),
          "zero%", float(np.mean(a == 0)*100),
          "abs percentiles", np.percentile(a, [0,25,50,75,90,99]).round(7))
