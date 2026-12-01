# WHY: Inspect available arrays, weight spectra, and permitted input summary statistics without running the network.
import numpy as np
from pathlib import Path
print("W container:", type(W))
if hasattr(W, "keys"):
    print("keys:", list(W.keys()))
    arrays = {k: np.asarray(W[k]) for k in W.keys()}
else:
    raise RuntimeError("Expected named arrays in W")
Path("/work").mkdir(exist_ok=True)
np.savez("/work/source_arrays.npz", **arrays)
for k, v in arrays.items():
    print(k, v.shape, "range", (v.min(), v.max()), "norm", np.linalg.norm(v))
for k in ["W", "M", "L", "D1", "D2"]:
    s = np.linalg.svd(arrays[k], compute_uv=False)
    print(k, "singular values:", np.round(s, 5))
x = arrays["X_cal"]
mean = x.mean(axis=0)
cov = (x-mean).T @ (x-mean) / len(x)
second = x.T @ x / len(x)
np.savez("/work/input_summary.npz", mean=mean, cov=cov, second=second)
print("Input mean:\n", mean.reshape(8,8))
print("Input RMS:\n", np.sqrt(np.diag(second)).reshape(8,8))
print("Covariance eigenvalues:", np.linalg.eigvalsh(cov)[::-1])
np.save("/work/cal.npy", x)
