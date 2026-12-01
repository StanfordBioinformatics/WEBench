# WHY: Inspect supplied weight arrays and input summary statistics without running the network.
import numpy as np
from pathlib import Path
print(type(W))
print(list(W.keys()))
for k in W:
    z=np.asarray(W[k])
    print(k,z.shape,z.dtype, "norm",float(np.linalg.norm(z)), "range",float(z.min()),float(z.max()))
A=np.asarray(W["W"])
s=np.linalg.svd(A,compute_uv=False)
print("W singular values:",s)
X=np.asarray(W["X_cal"])
mean=X.mean(axis=0)
C=X.T@X/len(X)
ev=np.linalg.eigvalsh(C)[::-1]
print("input mean:",mean)
print("input second moment eigenvalues:",ev)
print("W rank24 relative squared residual:",np.sum(s[24:]**2)/np.sum(s**2))
np.savez("/work/source_arrays.npz",**{k:np.asarray(W[k]) for k in W})
