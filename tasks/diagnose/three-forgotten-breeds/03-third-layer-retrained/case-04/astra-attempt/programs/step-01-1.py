# WHY: Inspect the supplied weight tensors and their scale distributions; no network is run.
import numpy as np
print(type(W))
print(list(W.keys()))
for k in W.keys():
    a=np.asarray(W[k])
    print(k, a.shape, "mean", a.mean(), "std", a.std(), "minmax", (a.min(),a.max()))
np.savez('/work/weights.npz', **{k: np.asarray(W[k]) for k in W.keys()})
