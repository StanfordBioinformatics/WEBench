# WHY: Inspect supplied weights and input summary statistics without evaluating the network.
import numpy as np
from pathlib import Path
Path("/work").mkdir(exist_ok=True)
print(type(W))
print(list(W.keys()))
for k, v in W.items():
    v = np.asarray(v)
    print(k, v.shape, "min/max", float(v.min()), float(v.max()),
          "norm", float(np.linalg.norm(v)))
A = np.asarray(W["W"])
X = np.asarray(W["X_cal"])
mean = X.mean(axis=0)
C = (X.T @ X) / len(X)
cov = C - np.outer(mean, mean)
np.savez("/work/input_stats.npz", mean=mean, second=C, covariance=cov)
np.save("/work/cal.npy", X)
for name, mat in [("W", A), ("input second moment", C), ("input covariance", cov)]:
    s = np.linalg.svd(mat, compute_uv=False)
    print(name, "spectrum", np.round(s, 6))
    if name == "W":
        print("rank24 relative squared tail", (s[24:] @ s[24:])/(s@s))
# Domain-wide preactivation bounds; these do not evaluate any input.
b = np.asarray(W["b"])
lo = b + np.minimum(A, 0).sum(axis=1)
hi = b + np.maximum(A, 0).sum(axis=1)
print("domain-certified always-active/inactive", int((lo >= 0).sum()), int((hi <= 0).sum()))
