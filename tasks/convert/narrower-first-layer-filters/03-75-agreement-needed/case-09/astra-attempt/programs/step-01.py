# WHY: Inspect supplied weights and first-layer spatial structure without running the network.
import numpy as np
from pathlib import Path

print("W type:", type(W))
print("names:", list(W.keys()))
w = np.asarray(W["conv1_w"], dtype=np.float64)
b = np.asarray(W["conv1_b"], dtype=np.float64)
np.savez("/work/source_weights.npz", **{k: np.asarray(v) for k,v in W.items()})
print("conv1 norm:", np.linalg.norm(w), "bias:", b)
print("energy by spatial position:\n", (w*w).sum(axis=(0,1)))
print("DC sums per output, RGB:\n", w.sum(axis=(2,3)))
print("filter norms:", np.linalg.norm(w.reshape(32,-1),axis=1))
print("outer-column energy fraction per filter:",
      (w[:,:,:,[0,4]]**2).sum(axis=(1,2,3)) / (w*w).sum(axis=(1,2,3)))
for k in W:
    a = np.asarray(W[k])
    print(k, a.shape, "range", (a.min(),a.max()), "norm", np.linalg.norm(a))
print("first 8 kernels, summed over RGB:\n", w[:8].sum(axis=1))
