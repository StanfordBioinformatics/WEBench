# WHY: Inspect supplied weight shapes, scales, and biases without evaluating the network.
import numpy as np
print(type(W))
for k in W:
    a = np.asarray(W[k])
    print(k, a.shape, "mean", round(float(a.mean()),6),
          "std", round(float(a.std()),6), "min", round(float(a.min()),6),
          "max", round(float(a.max()),6))
np.savez("/work/weights.npz", **{k: np.asarray(W[k]) for k in W})
