# WHY: Inspect weights and input summary statistics to guide an analytic low-rank construction.
import numpy as np
print(type(W))
print(list(W.keys()))
for k in W:
    v = np.asarray(W[k])
    print(k, v.shape, v.dtype, "min", float(v.min()), "max", float(v.max()), "norm", float(np.linalg.norm(v)))
np.savez("/work/source_arrays.npz", **{k: np.asarray(W[k]) for k in W})
s = np.linalg.svd(W["W"], compute_uv=False)
print("W singular values:", s)
x = np.asarray(W["X_cal"])
print("Input mean image:\n", x.mean(axis=0).reshape(8,8))
print("Second-moment eigenvalues:", np.linalg.eigvalsh(x.T @ x / len(x))[::-1])
print("Bias:", np.asarray(W["b"]))
print("M singular values:", np.linalg.svd(W["M"], compute_uv=False))
print("L singular values:", np.linalg.svd(W["L"], compute_uv=False))
