# WHY: Inspect supplied arrays and compute weight/data summary statistics, without running the network.
import numpy as np
from pathlib import Path
print(type(W))
print(list(W.keys()))
for name in W:
    arr=np.asarray(W[name])
    print(name, arr.shape, arr.dtype, "norm", np.linalg.norm(arr),
          "range", (arr.min(), arr.max()))
np.savez("/work/source_arrays.npz", **{k:np.asarray(v) for k,v in W.items()})
X=np.asarray(W["X_cal"])
mean=X.mean(axis=0)
cov=(X-mean).T@(X-mean)/len(X)
second=cov+np.outer(mean,mean)
np.savez("/work/statistics.npz",mean=mean,cov=cov,second=second)
for name in ["W","M","L","D1","D2"]:
    s=np.linalg.svd(np.asarray(W[name]),compute_uv=False)
    print(name,"singular values:", np.round(s,4))
print("Covariance eigenvalues:",np.round(np.linalg.eigvalsh(cov)[::-1],5))
print("W biases",np.round(W["b"],3))
print("M a",np.round(W["a"],3))
print("L d",np.round(W["d"],3))
