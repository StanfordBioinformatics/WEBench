# WHY: Inspect the supplied arrays and weight sparsity without evaluating the network.
import numpy as np
print(type(W))
print(list(W.keys()))
for k in W:
    a=np.asarray(W[k])
    print(k, a.shape, a.dtype, "range", (a.min(),a.max()), "nonzero", np.count_nonzero(a))
print("lo",W["lo"])
print("hi",W["hi"])
np.savez("/work/weights.npz",**{k:np.asarray(W[k]) for k in W})
