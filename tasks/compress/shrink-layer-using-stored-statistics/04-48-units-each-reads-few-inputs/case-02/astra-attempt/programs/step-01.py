# WHY: Inspect supplied weights and normalization tensors to set up analytic moment inversion.
import numpy as np
print("Names:", list(W.keys()))
for name in W:
    a = np.asarray(W[name])
    print(name, a.shape, a.dtype, "min/max", a.min(), a.max())
np.savez("/work/source_weights.npz", **{k:np.asarray(v) for k,v in W.items()})
A = np.asarray(W["W1"])
print("W1 singular values:", np.linalg.svd(A,compute_uv=False))
print("g1:", W["g1"])
print("be1:", W["be1"])
print("g2:", W["g2"])
