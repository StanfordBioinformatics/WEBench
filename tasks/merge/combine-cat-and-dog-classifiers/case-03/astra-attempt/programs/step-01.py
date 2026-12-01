# WHY: Inspect supplied weight shapes, scales, sparsity, and channel norms without running either network.
import numpy as np, os
print(type(W))
print(list(W.keys()))
for k in W:
    a = np.asarray(W[k])
    print(k, a.shape, "mean", float(a.mean()), "std", float(a.std()),
          "min", float(a.min()), "max", float(a.max()), "zero", float(np.mean(a==0)))
np.savez('/work/sources.npz', **{k:np.asarray(W[k]) for k in W})
print("work:", os.listdir('/work'))
