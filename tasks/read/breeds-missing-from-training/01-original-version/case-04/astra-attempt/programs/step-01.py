# WHY: Inspect the supplied arrays and basic weight statistics without running the network.
import numpy as np
print("Arrays:", sorted(W.keys()))
for name in W:
    a = np.asarray(W[name])
    print(name, a.shape, a.dtype,
          "min/max", (float(a.min()), float(a.max())),
          "mean/std", (float(a.mean()), float(a.std())))
print("pairs_onehot:")
print(np.asarray(W["pairs_onehot"]))
