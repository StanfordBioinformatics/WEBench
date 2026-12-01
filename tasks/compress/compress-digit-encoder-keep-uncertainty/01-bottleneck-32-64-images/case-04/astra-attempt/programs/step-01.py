# WHY: Inspect supplied arrays, weight spectra, and permitted calibration summary statistics.
import numpy as np
from pathlib import Path
print(type(W))
print(list(W.keys()))
for k in W:
    z=np.asarray(W[k])
    print(k, z.shape, z.dtype, "norm", float(np.linalg.norm(z)),
          "range", float(np.min(z)),float(np.max(z)))
A=np.asarray(W["W"])
X=np.asarray(W["X_cal"])
m=X.mean(axis=0)
C=(X-m).T@(X-m)/len(X)
S=X.T@X/len(X)
print("W singular values:", np.linalg.svd(A,compute_uv=False))
print("input covariance eigenvalues:",np.linalg.eigvalsh(C)[::-1])
print("input means:", m.reshape(8,8))
print("input std:",np.sqrt(np.diag(C)).reshape(8,8))
print("W column norms:",np.linalg.norm(A,axis=0).reshape(8,8))
Path("/work").mkdir(exist_ok=True)
np.savez("/work/input_statistics.npz",mean=m,cov=C,second=S)
np.save("/work/calibration.npy",X)
