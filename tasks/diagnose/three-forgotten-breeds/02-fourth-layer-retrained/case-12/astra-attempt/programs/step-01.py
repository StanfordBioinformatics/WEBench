# WHY: Inspect tensor scales and shapes without running the network.
import numpy as np, os
os.makedirs('/work', exist_ok=True)
print(type(W))
for k in W:
    a = np.asarray(W[k])
    print(k, a.shape, "mean", round(float(a.mean()),6),
          "std", round(float(a.std()),6), "norm", round(float(np.linalg.norm(a)),4),
          "range", (round(float(a.min()),4), round(float(a.max()),4)))
np.savez('/work/weights.npz', **{k: np.asarray(W[k]) for k in W})
