# WHY: Inspect supplied arrays and weight spectra without running the network.
import numpy as np
from pathlib import Path
print(type(W))
print(list(W.keys()))
for k in W:
    q=np.asarray(W[k])
    print(k, q.shape, q.dtype, "norm", np.linalg.norm(q), "range", (q.min(), q.max()))
np.savez("/work/source_arrays.npz", **{k:np.asarray(W[k]) for k in W})
A=np.asarray(W["W"])
for name,B in [("W",A),("M",W["M"]),("L",W["L"]),("D1",W["D1"]),("D2",W["D2"])]:
    s=np.linalg.svd(B,compute_uv=False)
    print(name, "singular values", np.round(s,5))
X=np.asarray(W["X_cal"])
np.save("/work/cal.npy",X)
mean=X.mean(axis=0)
cov=(X-mean).T@(X-mean)/len(X)
np.savez("/work/cal_stats.npz",mean=mean,cov=cov)
print("Calibration mean:\n",np.round(mean.reshape(8,8),3))
print("Calibration covariance trace", np.trace(cov))
