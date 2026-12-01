# WHY: Inspect the supplied tensors and summarize their distributions without running the network.
import numpy as np
from pathlib import Path
print(type(W))
print(list(W.keys()))
for k in W:
    a = np.asarray(W[k])
    print(k, a.shape, "mean", float(a.mean()), "std", float(a.std()),
          "min", float(a.min()), "max", float(a.max()))
np.savez('/work/weights.npz', **{k:np.asarray(W[k]) for k in W})
