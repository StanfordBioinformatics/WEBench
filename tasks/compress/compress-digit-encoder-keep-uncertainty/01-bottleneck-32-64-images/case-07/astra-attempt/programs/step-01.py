# WHY: Inspect supplied tensors and input summary statistics; no network is evaluated.
import numpy as np, os
print(type(W))
print(list(W.keys()))
for name in W:
    q = np.asarray(W[name])
    print(name, q.shape, q.dtype, "range", float(q.min()), float(q.max()), "norm", float(np.linalg.norm(q)))
os.makedirs("/work", exist_ok=True)
np.savez("/work/source_arrays.npz", **{k: np.asarray(v) for k,v in W.items()})
A = np.asarray(W["W"])
X = np.asarray(W["X_cal"])
mean = X.mean(axis=0)
cov = (X-mean).T @ (X-mean) / len(X)
second = X.T@X/len(X)
np.savez("/work/input_stats.npz", mean=mean, cov=cov, second=second)
print("W singular values", np.linalg.svd(A, compute_uv=False))
print("input covariance eigenvalues", np.linalg.eigvalsh(cov)[::-1])
print("input mean", mean.reshape(8,8))
print("input sd", np.sqrt(np.diag(cov)).reshape(8,8))
for k in ["M","L","D1","D2"]:
    print(k, "singular values", np.linalg.svd(W[k], compute_uv=False))
print("b", W["b"])
