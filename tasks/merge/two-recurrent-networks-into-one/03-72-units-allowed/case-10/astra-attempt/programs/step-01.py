# WHY: Inspect the supplied weight tensors and their structural sparsity, without running either network.
import numpy as np
from pathlib import Path
print(type(W))
print(list(W.keys()))
for k in W:
    a = np.asarray(W[k])
    print(k, a.shape, "min/max", float(a.min()), float(a.max()),
          "norm", float(np.linalg.norm(a)), "zeros", float(np.mean(a == 0)))
np.savez('/work/sources.npz', **{k: np.asarray(W[k]) for k in W})
