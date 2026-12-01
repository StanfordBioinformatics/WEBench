# WHY: Inspect supplied tensor shapes and weight-only statistics without evaluating the network.
import numpy as np
for name in W:
    a = np.asarray(W[name])
    print(name, a.shape, "range", float(a.min()), float(a.max()),
          "mean", float(a.mean()), "std", float(a.std()),
          "norm", float(np.linalg.norm(a)))
print("pairs_onehot:")
print(W["pairs_onehot"])
