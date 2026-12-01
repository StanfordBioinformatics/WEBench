# WHY: Inspect supplied arrays and weight spectra without running the network.
import numpy as np
print(type(W))
print(list(W.keys()))
for name in W:
    A = np.asarray(W[name])
    print(name, A.shape, "norm", np.linalg.norm(A), "range", (A.min(), A.max()))
A = np.asarray(W["W"])
s = np.linalg.svd(A, compute_uv=False)
print("W singular values:", s)
print("rank32 relative squared residual:", np.sum(s[32:]**2)/np.sum(s**2))
print("bias quantiles:", np.quantile(W["b"], [0,.1,.25,.5,.75,.9,1]))
print("input mean image:\n", np.mean(W["X_cal"], axis=0).reshape(8,8))
np.save("/work/X_cal.npy", W["X_cal"])
