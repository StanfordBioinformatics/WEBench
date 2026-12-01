# WHY: Inspect supplied weight shapes and distributions, without evaluating the network.
import numpy as np
from pathlib import Path
print(type(W))
print(list(W.keys()))
for k in W:
    a = np.asarray(W[k])
    print(k, a.shape, "mean/std", np.round([a.mean(), a.std()], 6),
          "range", np.round([a.min(), a.max()], 6))
np.savez("/work/weights.npz", **{k: np.asarray(W[k]) for k in W})
