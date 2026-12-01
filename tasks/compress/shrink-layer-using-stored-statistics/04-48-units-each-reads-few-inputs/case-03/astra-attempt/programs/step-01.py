# WHY: Inspect only the supplied weights and constants to plan the analytic compression.
import numpy as np
from pathlib import Path
print(type(W))
print(list(W.keys()))
for k in W:
    a = np.asarray(W[k])
    print(k, a.shape, a.dtype, "range", float(a.min()), float(a.max()),
          "norm", float(np.linalg.norm(a)))
np.savez("/work/source_weights.npz", **{k: np.asarray(W[k]) for k in W})
print("W1 rank:", np.linalg.matrix_rank(W["W1"]))
print("g1:", W["g1"])
print("be1:", W["be1"])
print("gate:", W["gate"])
