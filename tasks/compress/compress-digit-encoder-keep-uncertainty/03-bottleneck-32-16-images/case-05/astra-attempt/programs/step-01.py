# WHY: Inspect the supplied arrays, weight spectra, and calibration moments without running the network.
import numpy as np, os
print(type(W))
print(list(W.keys()))
for k in W:
    z = np.asarray(W[k])
    print(k, z.shape, z.dtype, "norm", float(np.linalg.norm(z)), "range", (float(z.min()), float(z.max())))
A = np.asarray(W["W"])
s = np.linalg.svd(A, compute_uv=False)
print("W singular values:", np.round(s, 5))
X = np.asarray(W["X_cal"])
mean = X.mean(axis=0)
cov = (X-mean).T@(X-mean)/len(X)
print("calibration mean image:\n", np.round(mean.reshape(8,8),3))
print("calibration pixel standard deviations:\n", np.round(np.sqrt(np.diag(cov)).reshape(8,8),3))
print("b:", np.round(W["b"],3))
os.makedirs("/work", exist_ok=True)
np.savez("/work/source_arrays.npz", **{k:np.asarray(W[k]) for k in W})
np.save("/work/cal.npy", X)
