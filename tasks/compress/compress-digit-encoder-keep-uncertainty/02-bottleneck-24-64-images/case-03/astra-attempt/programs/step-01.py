# WHY: Inspect the supplied arrays and weight spectra without evaluating any network.
import numpy as np
print(type(W))
print(list(W.keys()))
for name in W:
    arr = np.asarray(W[name])
    print(name, arr.shape, arr.dtype, "norm", np.linalg.norm(arr),
          "range", (arr.min(), arr.max()))
np.savez("/work/source_arrays.npz", **{k: np.asarray(v) for k,v in W.items()})
for name in ["W", "M", "L", "D1", "D2"]:
    s = np.linalg.svd(np.asarray(W[name]), compute_uv=False)
    print(name, "singular values:", s)
X = np.asarray(W["X_cal"])
mean = X.mean(axis=0)
cov = (X-mean).T @ (X-mean) / len(X)
np.savez("/work/input_stats.npz", mean=mean, cov=cov, second=cov+np.outer(mean,mean))
print("Input covariance eigenvalues:", np.linalg.eigvalsh(cov)[::-1])
