# WHY: Inspect the supplied weight arrays and their algebraic structure without running either network.
import numpy as np
print(type(W))
print(list(W.keys()))
for k in W:
    a=np.asarray(W[k])
    print(k, a.shape, "range", float(a.min()), float(a.max()), "norm", float(np.linalg.norm(a)), "zeros", int(np.sum(a==0)))
np.savez('/work/sources.npz', **{k:np.asarray(W[k]) for k in W})
