# WHY: Inspect supplied tensor shapes and statistics without evaluating the network.
import numpy as np
print("Arrays:", sorted(W.keys()))
for k in sorted(W.keys()):
    a = np.asarray(W[k])
    print(k, a.shape, a.dtype, "min", float(a.min()), "max", float(a.max()),
          "mean", float(a.mean()), "std", float(a.std()))
print("pairs_onehot:\n", W["pairs_onehot"])
