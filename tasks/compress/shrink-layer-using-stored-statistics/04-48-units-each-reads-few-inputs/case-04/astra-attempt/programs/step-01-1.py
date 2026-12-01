# WHY: Inspect supplied weight tensors and normalization constants; no network inputs are evaluated.
import numpy as np
for k in W:
    a = np.asarray(W[k])
    print(k, a.shape, a.dtype, "range", (a.min(), a.max()), "norm", np.linalg.norm(a))
print("g1:", W["g1"])
print("be1:", W["be1"])
print("gate/rank:", W["gate"], W["rank"])
np.savez("/work/source_weights.npz", **{k: W[k] for k in W})
