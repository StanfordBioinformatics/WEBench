# WHY: Inspect supplied weights and allowed calibration summary statistics without running the network.
import numpy as np
from pathlib import Path
print(type(W))
print(list(W.keys()))
for k in W:
    arr = np.asarray(W[k])
    print(k, arr.shape, arr.dtype, "norm", np.linalg.norm(arr), "range", (arr.min(), arr.max()))
np.savez("/work/source_arrays.npz", **{k: np.asarray(v) for k,v in W.items()})
A = np.asarray(W["W"])
X = np.asarray(W["X_cal"])
mean = X.mean(axis=0)
C = (X-mean).T @ (X-mean)/len(X)
S = C + np.outer(mean,mean)
np.savez("/work/input_summaries.npz", mean=mean, covariance=C, second_moment=S)
print("W singular values:", np.linalg.svd(A,compute_uv=False))
print("covariance eigenvalues:", np.linalg.eigvalsh(C)[::-1])
print("mean image:\n",mean.reshape(8,8))
print("input std:\n",np.sqrt(np.diag(C)).reshape(8,8))
print("b percentiles",np.percentile(W["b"],[0,10,25,50,75,90,100]))
print("M row norms",np.linalg.norm(W["M"],axis=1))
print("L row norms",np.linalg.norm(W["L"],axis=1))
print("D1/D2 spectral norms",np.linalg.norm(W["D1"],2),np.linalg.norm(W["D2"],2))
